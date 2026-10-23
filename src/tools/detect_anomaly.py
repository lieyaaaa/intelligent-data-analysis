"""工具：detect_anomaly —— 异常/离群点识别。

**不依赖 LLM 也能工作**（统计方法直接判定），LLM 只用于可选的业务归因。

三种判定策略（与《业务规章制度》中的异常判定规则一致）：

===========  ==========================================  ==============
策略          条件                                        适用
===========  ==========================================  ==============
``iqr``       超出 Q1-1.5·IQR 或 Q3+1.5·IQR               偏态分布，默认
``zscore``    偏离均值超过 3 倍标准差                        近似正态
``jump``      相邻期环比波动 > 50% 且绝对变动 > 阈值        时间序列突变
``auto``      有日期列走 iqr+jump，否则 iqr                智能默认
===========  ==========================================  ==============

强制约束（来自业务规章）：
- 样本量 < 8 的列不做统计判定，只标注"样本不足"。
- 输出必须包含「位置 + 偏离幅度 + 判定策略」三要素。
"""

from __future__ import annotations

import logging
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.agent.llm import LLMClient, LLMError, Message  # noqa: E402
from src.agent.prompts import ANOMALY_PROMPT  # noqa: E402
from src.data.loader import Dataset  # noqa: E402
from src.tools.base import ToolOutcome, make_tool  # noqa: E402
from src.tools.sandbox import configure_matplotlib  # noqa: E402

configure_matplotlib()  # 保证中文标题/轴标签不乱码

logger = logging.getLogger(__name__)

TOOL_NAME = "detect_anomaly"
TOOL_DESCRIPTION = (
    "对数据集做异常/离群点检测。支持 IQR（四分位距，默认）、Z-Score（标准差）、"
    "JUMP（时间序列环比突变）三种策略，也可用 auto 自动选择。"
    "当用户问「有没有异常」「找出离群值」「哪些数值不正常」「有没有突增突降」时使用。"
    "参数 columns 可指定要检测的列（逗号分隔），留空则检测全部数值列。"
)

MIN_SAMPLE_SIZE = 8
MAX_DETAIL_ROWS = 50
JUMP_THRESHOLD = 0.5
JUMP_MIN_ABS = 10000.0


# ----------------------------------------------------------------------
# 各策略实现（纯函数，便于单测）
# ----------------------------------------------------------------------
def detect_iqr(series: pd.Series, factor: float = 1.5) -> tuple[pd.Series, dict[str, float]]:
    """四分位距法。返回 (布尔掩码, 边界信息)。"""
    clean = pd.to_numeric(series, errors="coerce")
    q1, q3 = clean.quantile(0.25), clean.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - factor * iqr, q3 + factor * iqr
    mask = clean.notna() & ((clean < lower) | (clean > upper))
    return mask, {
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "lower": float(lower),
        "upper": float(upper),
    }


def detect_zscore(series: pd.Series, threshold: float = 3.0) -> tuple[pd.Series, dict[str, float]]:
    """Z-Score 法。标准差为 0 时不报异常。"""
    clean = pd.to_numeric(series, errors="coerce")
    mean, std = float(clean.mean()), float(clean.std(ddof=0))
    if not np.isfinite(std) or std == 0:
        return pd.Series(False, index=series.index), {"mean": mean, "std": 0.0, "threshold": threshold}
    z = (clean - mean) / std
    mask = clean.notna() & (z.abs() > threshold)
    return mask, {"mean": mean, "std": std, "threshold": threshold}


def detect_jump(
    values: pd.Series,
    threshold: float = JUMP_THRESHOLD,
    min_abs_change: float = JUMP_MIN_ABS,
) -> tuple[pd.Series, dict[str, float]]:
    """相邻期环比突变：|变化率| > threshold 且 |绝对变化| > min_abs_change。"""
    clean = pd.to_numeric(values, errors="coerce")
    prev = clean.shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        change_rate = (clean - prev) / prev.abs().replace(0, np.nan)
    abs_change = (clean - prev).abs()
    mask = change_rate.notna() & (change_rate.abs() > threshold) & (abs_change > min_abs_change)
    return mask.fillna(False), {"threshold": threshold, "min_abs_change": min_abs_change}


def _normalize_columns(columns: str | Iterable[str] | None) -> list[str]:
    if columns is None:
        return []
    if isinstance(columns, str):
        return [c.strip() for c in columns.replace("，", ",").split(",") if c.strip()]
    return [str(c).strip() for c in columns if str(c).strip()]


def _relative_deviation(value: float, baseline: float) -> float:
    if baseline == 0 or not np.isfinite(baseline):
        return float("inf") if value else 0.0
    return abs(value - baseline) / abs(baseline)


# ----------------------------------------------------------------------
# 主实现
# ----------------------------------------------------------------------
def detect_anomaly_impl(
    dataset: Dataset | None = None,
    question: str = "",
    method: str = "auto",
    columns: str | Iterable[str] | None = None,
    llm: LLMClient | None = None,
    iqr_factor: float = 1.5,
    z_threshold: float = 3.0,
    max_detail_rows: int = MAX_DETAIL_ROWS,
) -> ToolOutcome:
    """异常检测主流程。

    参数顺序把 ``dataset`` 放第一位，方便测试直接按位置调用；
    LangChain 工具封装会用关键字参数适配 LLM 的调用习惯。
    """
    try:
        if dataset is None or not isinstance(getattr(dataset, "df", None), pd.DataFrame):
            return ToolOutcome(ok=False, tool=TOOL_NAME, error="没有可用的数据集，请先上传文件")

        df: pd.DataFrame = dataset.df
        if df.empty:
            return ToolOutcome(ok=False, tool=TOOL_NAME, error="数据集为空，无法检测异常")

        requested = _normalize_columns(columns)
        numeric_cols = list(df.select_dtypes(include="number").columns)
        if requested:
            invalid = [c for c in requested if c not in df.columns]
            numeric_cols = [c for c in requested if c in numeric_cols]
            if invalid:
                note = f"以下列不存在或不参与数值检测：{', '.join(invalid)}"
            else:
                note = ""
        else:
            note = ""

        if not numeric_cols:
            return ToolOutcome(
                ok=False,
                tool=TOOL_NAME,
                error="数据集中没有可检测的数值列" + (f"（{note}）" if note else ""),
                summary="没有可检测的数值列",
            )

        method = (method or "auto").lower().strip()
        if method not in {"auto", "iqr", "zscore", "jump"}:
            method = "auto"

        date_col = next(
            (c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])), None
        )
        use_jump = method in ("jump", "auto") and date_col is not None
        effective = "iqr" if method == "auto" else method

        records: list[dict[str, Any]] = []
        column_stats: list[dict[str, Any]] = []

        for col in numeric_cols:
            series = df[col]
            clean = pd.to_numeric(series, errors="coerce")
            n_valid = int(clean.notna().sum())

            if n_valid < MIN_SAMPLE_SIZE:
                column_stats.append(
                    {
                        "列名": col,
                        "有效样本": n_valid,
                        "判定策略": "跳过",
                        "异常数": 0,
                        "说明": f"样本量 {n_valid} < {MIN_SAMPLE_SIZE}，不做统计判定（业务规章要求）",
                    }
                )
                continue

            strategies: list[tuple[str, pd.Series, dict[str, float]]] = []
            if effective == "zscore":
                strategies.append(("zscore", *detect_zscore(clean, z_threshold)))
            else:
                strategies.append(("iqr", *detect_iqr(clean, iqr_factor)))
                if use_jump:
                    ordered = df.sort_values(date_col)[col]
                    jump_mask, jump_info = detect_jump(pd.to_numeric(ordered, errors="coerce"))
                    strategies.append(("jump", jump_mask, jump_info))

            mean = float(clean.mean())
            std = float(clean.std(ddof=0)) if n_valid > 1 else 0.0
            column_anomaly_count = 0

            for strategy_name, mask, info in strategies:
                if mask is None or not mask.any():
                    continue
                for idx in mask[mask].index:
                    value = float(clean.loc[idx])
                    baseline = info.get("mean", mean)
                    deviation = _relative_deviation(value, baseline)
                    if strategy_name == "iqr":
                        bound = info["upper"] if value > info["upper"] else info["lower"]
                        position = f"越界（界值 {bound:.4g}）"
                    elif strategy_name == "zscore":
                        z = (value - info["mean"]) / info["std"] if info["std"] else 0.0
                        position = f"z = {z:.2f}"
                    else:
                        position = f"环比波动（阈值 {info['threshold']:.0%}, 最小绝对变动 {info['min_abs_change']:.0f}）"
                    records.append(
                        {
                            "列名": col,
                            "行号": str(idx),
                            "异常值": round(value, 4),
                            "判定策略": strategy_name,
                            "位置/偏离": position,
                            "相对偏离": "∞" if not np.isfinite(deviation) else f"{deviation:.1%}",
                            "_dev": deviation if np.isfinite(deviation) else 1e9,
                        }
                    )
                    column_anomaly_count += 1

            column_stats.append(
                {
                    "列名": col,
                    "有效样本": n_valid,
                    "判定策略": "+".join(s[0] for s in strategies),
                    "均值": round(mean, 4),
                    "标准差": round(std, 4),
                    "异常数": column_anomaly_count,
                }
            )

        # ---- 汇总 ----
        detail = pd.DataFrame(records)
        total = len(detail)
        if total:
            detail = detail.sort_values("_dev", ascending=False).head(max_detail_rows)

        markdown_lines = [f"**异常检测报告**（策略：{method}，检测列数：{len(numeric_cols)}）", ""]
        if question:
            markdown_lines = [f"**异常检测报告**｜你的问题：{question}", f"策略：`{method}`", ""]
        if note:
            markdown_lines.append(f"> {note}\n")

        stats_df = pd.DataFrame(column_stats)
        try:
            markdown_lines.append("### 一、各列检测基线\n\n" + stats_df.to_markdown(index=False))
        except Exception:  # noqa: BLE001
            markdown_lines.append("### 一、各列检测基线\n\n" + stats_df.to_string(index=False))

        if total == 0:
            markdown_lines.append(
                f"\n### 二、异常明细\n\n未检测到异常点（在 {method} 策略下，"
                f"共检查 {sum(int(s.get('有效样本', 0)) for s in column_stats)} 个有效样本）。"
            )
            summary = f"未检测到异常：{len(numeric_cols)} 个数值列全部落在正常区间内"
            figures = _render_boxplots(df, numeric_cols)
            return ToolOutcome(
                ok=True,
                tool=TOOL_NAME,
                summary=summary,
                markdown="\n".join(markdown_lines),
                data={"anomalies": [], "column_stats": column_stats, "total": 0},
                figures=figures,
                attempts=1,
                meta={"method": method, "date_column": date_col},
            )

        show = detail.drop(columns=["_dev"])
        try:
            table = show.to_markdown(index=False)
        except Exception:  # noqa: BLE001
            table = show.to_string(index=False)
        markdown_lines.append(
            f"\n### 二、异常明细（共 {total} 条，展示前 {len(show)} 条，按偏离幅度降序）\n\n{table}"
        )

        # ---- 可选 LLM 归因 ----
        interpretation = ""
        if llm is not None and getattr(llm, "available", False):
            try:
                prompt = ANOMALY_PROMPT.format(
                    question=question or "（用户未指定，做通用异常排查）",
                    method=method,
                    anomalies=table[:3000],
                    baseline=stats_df.to_string(index=False)[:1500],
                )
                interpretation = llm.invoke([Message("user", prompt)])
                markdown_lines.append(f"\n### 三、业务解读\n\n{interpretation}")
            except LLMError as exc:
                logger.info("异常归因调用 LLM 失败：%s", exc)
                markdown_lines.append("\n### 三、业务解读\n\n（大模型归因不可用，请参考上方明细人工判断）")
            except Exception as exc:  # noqa: BLE001
                logger.warning("异常归因异常：%s", exc)
                markdown_lines.append("\n### 三、业务解读\n\n（归因失败，请参考上方明细人工判断）")

        figures = _render_boxplots(df, [c for c in numeric_cols if c in set(detail["列名"])])

        summary = (
            f"检测到 {total} 个异常点，涉及 {detail['列名'].nunique()} 个列"
            f"（策略 {method}），最严重的偏离达 "
            f"{detail['相对偏离'].iloc[0] if len(detail) else 'N/A'}"
        )

        return ToolOutcome(
            ok=True,
            tool=TOOL_NAME,
            summary=summary,
            markdown="\n".join(markdown_lines),
            data={
                "anomalies": detail.drop(columns=["_dev"]).to_dict(orient="records"),
                "column_stats": column_stats,
                "total": total,
                "method": method,
                "date_column": date_col,
                "interpretation": interpretation,
            },
            figures=figures,
            attempts=1,
            meta={"method": method, "truncated": total > len(show)},
        )

    except Exception as exc:  # noqa: BLE001 - 工具永不向调用方抛异常
        logger.exception("detect_anomaly 执行失败")
        return ToolOutcome(
            ok=False,
            tool=TOOL_NAME,
            error=f"异常检测失败：{type(exc).__name__}: {exc}",
            summary="异常检测失败",
        )


def _render_boxplots(df: pd.DataFrame, columns: list[str], max_cols: int = 4) -> list[str]:
    """给异常列画箱线图，直观展示离群点。失败返回空列表。"""
    cols = columns[:max_cols]
    if not cols:
        return []
    try:
        from src.config import get_settings

        chart_dir = get_settings().chart_dir
        chart_dir.mkdir(parents=True, exist_ok=True)
        stamp = pd.Timestamp.now().strftime("%Y%m%d%H%M%S%f")[:18]

        fig, axes = plt.subplots(1, len(cols), figsize=(4.0 * len(cols), 3.8))
        axes_list = [axes] if len(cols) == 1 else list(axes)
        for ax, col in zip(axes_list, cols):
            data = pd.to_numeric(df[col], errors="coerce").dropna()
            # 不传 vert / orientation：默认即垂直箱线图，同时兼容新旧 matplotlib
            ax.boxplot(data, patch_artist=True, boxprops={"facecolor": "#A0CBE8"})
            ax.set_title(f"{col} 箱线图", fontsize=11)
            ax.set_ylabel(col)
            ax.tick_params(labelsize=9)
        fig.suptitle("异常列箱线图（圆点为离群点）", fontsize=12)
        fig.tight_layout()
        path = chart_dir / f"anomaly_box_{stamp}.png"
        fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return [str(path)]
    except Exception as exc:  # noqa: BLE001
        logger.debug("箱线图生成失败：%s", exc)
        plt.close("all")
        return []


def make_detect_anomaly_tool(
    dataset: Dataset | None = None,
    llm: LLMClient | None = None,
    **kwargs: Any,
) -> Any:
    """构造 detect_anomaly 工具。

    注意参数顺序：LLM 看到的是 ``columns`` 在前，内部再转成位置参数调用 ``_impl``。
    """

    def _run(columns: str = "", method: str = "auto", question: str = "") -> str:
        outcome = detect_anomaly_impl(
            dataset=dataset,
            question=question,
            method=method,
            columns=columns,
            llm=llm,
            **kwargs,
        )
        return outcome.to_llm_text()

    return make_tool(
        name=TOOL_NAME,
        description=TOOL_DESCRIPTION,
        func=_run,
        args_schema={
            "columns": {"type": str, "default": "", "desc": "要检测的列名，逗号分隔；留空=全部数值列"},
            "method": {"type": str, "default": "auto", "desc": "iqr | zscore | jump | auto"},
            "question": {"type": str, "default": "", "desc": "用户问题原文，用于生成业务解读"},
        },
    )


detect_anomaly = make_detect_anomaly_tool
