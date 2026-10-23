"""工具：visualize_data —— 自然语言生成图表。

与 ``query_data`` 的区别：
- 提示词强制要求产出**规范图表**（中文标题/轴标签/调色板/Top12 截断）；
- 沙盒执行时开启 ``save_figures=True``，把 Matplotlib figure 落盘为 PNG；
- 返回体里带 ``figures`` 路径列表，前端据此渲染图片。

降级策略：LLM 不可用或代码执行全失败时，退化为**通用 EDA 图表包**
（数值列分布直方图 + 类别列 Top10 条形图），保证"任何情况下用户都能看到图"。
若连通用图表都画不出来（没有数值列/类别列），则返回纯表格输出。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.agent.llm import LLMClient, LLMError, Message, extract_code_block  # noqa: E402
from src.agent.prompts import (  # noqa: E402
    SYSTEM_PROMPT,
    VISUALIZE_PROMPT,
    VISUALIZE_REPAIR_PROMPT,
    render_history,
)
from src.data.loader import Dataset, is_text_series  # noqa: E402
from src.tools.base import ToolOutcome, make_tool  # noqa: E402
from src.tools.query_data import build_degraded_table, render_result  # noqa: E402
from src.tools.sandbox import configure_matplotlib, run_pandas_code  # noqa: E402

configure_matplotlib()  # 保证中文标题/轴标签不乱码

logger = logging.getLogger(__name__)

TOOL_NAME = "visualize_data"
TOOL_DESCRIPTION = (
    "根据自然语言需求为数据集生成图表（趋势折线、对比条形、分布直方图/箱线图、占比饼图、"
    "相关性热点图等），并返回图片文件路径。当用户说「画个图」「可视化」「趋势图」"
    "「对比一下」时使用。参数 question 是绘图需求的原文描述。"
)

# 通用 EDA 图表最多渲染的对象数
_TOP_N = 10


def _chart_dir() -> Path:
    from src.config import get_settings

    return get_settings().chart_dir


# ----------------------------------------------------------------------
# 降级：通用 EDA 图表包
# ----------------------------------------------------------------------
def build_fallback_charts(df: pd.DataFrame, question: str = "", reason: str = "") -> list[str]:
    """不依赖 LLM 的通用图表：数值列直方图 + 类别列 Top10 条形图。"""
    figures: list[str] = []
    try:
        chart_dir = _chart_dir()
        chart_dir.mkdir(parents=True, exist_ok=True)

        stamp = pd.Timestamp.now().strftime("%Y%m%d%H%M%S%f")[:18]
        numeric_cols = list(df.select_dtypes(include="number").columns)[:4]
        cat_cols = [
            c for c in df.columns if is_text_series(df[c]) and 1 < df[c].nunique(dropna=True) <= 100
        ][:2]

        # 1) 数值列分布
        if numeric_cols:
            fig, axes = plt.subplots(1, len(numeric_cols), figsize=(4.2 * len(numeric_cols), 3.6))
            axes_list = [axes] if len(numeric_cols) == 1 else list(axes)
            for ax, col in zip(axes_list, numeric_cols):
                series = df[col].dropna()
                ax.hist(series, bins=min(30, max(5, int(len(series) ** 0.5))), color="#4C78A8")
                ax.set_title(f"{col} 分布", fontsize=11)
                ax.set_xlabel(col)
                ax.set_ylabel("频数")
                ax.tick_params(labelsize=9)
            fig.suptitle(f"数值列分布概览（降级模式）｜{question[:40]}", fontsize=12)
            fig.tight_layout()
            path = chart_dir / f"fallback_dist_{stamp}.png"
            fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            figures.append(str(path))

        # 2) 类别列 Top10
        for col in cat_cols:
            try:
                counts = df[col].value_counts(dropna=True).head(_TOP_N)
                fig, ax = plt.subplots(figsize=(8, max(3.2, 0.42 * len(counts))))
                ax.barh([str(i) for i in counts.index][::-1], counts.values[::-1], color="#F58518")
                ax.set_title(f"{col} 出现频次 Top{len(counts)}（降级模式）", fontsize=12)
                ax.set_xlabel("出现次数")
                ax.tick_params(labelsize=9)
                fig.tight_layout()
                path = chart_dir / f"fallback_cat_{col}_{stamp}.png"
                fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="white")
                plt.close(fig)
                figures.append(str(path))
            except Exception:  # noqa: BLE001 - 单列失败不影响其他图
                plt.close("all")
                continue

        # 3) 时间趋势（若存在日期列 + 数值列）
        date_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])][:1]
        if date_cols and numeric_cols:
            try:
                dcol, vcol = date_cols[0], numeric_cols[0]
                ts = df[[dcol, vcol]].dropna()
                if len(ts) > 1:
                    monthly = ts.set_index(dcol)[vcol].resample("MS").sum()
                    fig, ax = plt.subplots(figsize=(9, 4))
                    ax.plot(monthly.index, monthly.values, marker="o", color="#54A24B")
                    ax.set_title(f"{vcol} 月度趋势（降级模式）", fontsize=12)
                    ax.set_xlabel(dcol)
                    ax.set_ylabel(vcol)
                    fig.autofmt_xdate()
                    fig.tight_layout()
                    path = chart_dir / f"fallback_trend_{stamp}.png"
                    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="white")
                    plt.close(fig)
                    figures.append(str(path))
            except Exception:  # noqa: BLE001
                plt.close("all")

        if reason:
            logger.info("降级图表已生成（%s）：%d 张", reason, len(figures))
    except Exception as exc:  # noqa: BLE001 - 图表兜底也不能炸
        logger.warning("降级图表生成失败：%s", exc)
        plt.close("all")
    return figures


# ----------------------------------------------------------------------
# 代码生成 / 修复
# ----------------------------------------------------------------------
def generate_chart_code(
    question: str,
    dataset: Dataset,
    llm: LLMClient,
    history: str = "",
    extra_requirement: str = "",
) -> str:
    prompt = VISUALIZE_PROMPT.format(
        schema=dataset.schema_text(),
        preview_rows=5,
        preview=dataset.preview(5),
        history=history or "（无）",
        question=question,
        extra_requirement=extra_requirement or "无",
    )
    text = llm.invoke([Message("system", SYSTEM_PROMPT), Message("user", prompt)])
    code = extract_code_block(text)
    if not code:
        raise LLMError("模型未返回绘图代码")
    return code


def repair_chart_code(question: str, dataset: Dataset, code: str, error: str, llm: LLMClient) -> str:
    prompt = VISUALIZE_REPAIR_PROMPT.format(
        schema=dataset.schema_text(),
        question=question,
        code=code,
        error=error[:1500],
    )
    text = llm.invoke([Message("system", SYSTEM_PROMPT), Message("user", prompt)])
    fixed = extract_code_block(text)
    if not fixed:
        raise LLMError("模型未返回修复后的绘图代码")
    return fixed


# ----------------------------------------------------------------------
# 主实现
# ----------------------------------------------------------------------
def visualize_data_impl(
    question: str,
    dataset: Dataset | None,
    llm: LLMClient | None = None,
    *,
    history: str = "",
    history_items: list[dict[str, Any]] | None = None,
    max_rounds: int = 2,
    timeout: int | None = None,
) -> ToolOutcome:
    """自然语言绘图主流程。"""
    if dataset is None or not isinstance(getattr(dataset, "df", None), pd.DataFrame):
        return ToolOutcome(ok=False, tool=TOOL_NAME, error="没有可用的数据集，请先上传文件")
    if not question or not str(question).strip():
        return ToolOutcome(ok=False, tool=TOOL_NAME, error="绘图需求为空，请描述你想看什么图")

    df: pd.DataFrame = dataset.df
    question = str(question).strip()

    from src.config import get_settings

    settings = get_settings()
    timeout = timeout or settings.sandbox_timeout
    chart_dir = settings.chart_dir

    # ---- 无 LLM：通用图表降级 ----
    if llm is None or not getattr(llm, "available", False):
        figures = build_fallback_charts(df, question, reason="llm_unavailable")
        if not figures:
            markdown, payload = build_degraded_table(df, question, reason="无可用数值列/类别列，无法绘图")
            return ToolOutcome(
                ok=True,
                tool=TOOL_NAME,
                summary="数据不适合绘图，已降级为纯表格输出",
                markdown=markdown,
                data=payload,
                degraded=True,
                meta={"reason": "no_plottable_columns"},
            )
        return ToolOutcome(
            ok=True,
            tool=TOOL_NAME,
            summary=f"降级模式：已生成 {len(figures)} 张通用概览图（未按需求定制）",
            markdown=f"降级模式：未配置大模型，已输出 {len(figures)} 张通用 EDA 图表。\n\n"
            + "\n".join(f"- `{p}`" for p in figures),
            figures=figures,
            degraded=True,
            meta={"reason": "llm_unavailable"},
        )

    history_text = history or render_history(history_items)

    # ---- 生成绘图代码 ----
    try:
        code = generate_chart_code(question, dataset, llm, history=history_text)
    except (LLMError, Exception) as exc:  # noqa: BLE001
        figures = build_fallback_charts(df, question, reason=f"codegen_failed: {exc}")
        reason = f"大模型生成绘图代码失败（{exc}）"
        if figures:
            return ToolOutcome(
                ok=True,
                tool=TOOL_NAME,
                summary=f"绘图代码生成失败，已降级为通用概览图（{len(figures)} 张）",
                markdown=reason + "\n\n" + "\n".join(f"- `{p}`" for p in figures),
                figures=figures,
                degraded=True,
                error=str(exc),
                meta={"reason": "codegen_failed"},
            )
        markdown, payload = build_degraded_table(df, question, reason=reason)
        return ToolOutcome(
            ok=True,
            tool=TOOL_NAME,
            summary="绘图失败，已降级为纯表格输出",
            markdown=markdown,
            data=payload,
            degraded=True,
            error=str(exc),
            meta={"reason": "codegen_failed"},
        )

    # ---- 执行 + 自纠错 ----
    attempts = 0
    last_error = ""
    executed_code = code

    for round_index in range(max_rounds + 1):
        attempts += 1
        result = run_pandas_code(
            executed_code,
            df,
            timeout=timeout,
            chart_dir=str(chart_dir),
            save_figures=True,
        )

        if result.ok and result.figures:
            markdown, payload = render_result(result.result)
            figs = "\n".join(f"- `{p}`" for p in result.figures)
            markdown = f"**已生成 {len(result.figures)} 张图表**\n\n{figs}\n\n### 作图数据底表\n\n{markdown}"
            return ToolOutcome(
                ok=True,
                tool=TOOL_NAME,
                summary=f"已按需求生成 {len(result.figures)} 张图表：{question[:60]}",
                markdown=markdown,
                data=payload,
                code=executed_code,
                figures=result.figures,
                attempts=attempts,
                meta={"rounds_used": round_index},
            )

        if result.ok and not result.figures:
            last_error = "代码执行成功但没有产生任何图形（可能忘记创建 figure 或只返回了数据）"
        else:
            last_error = result.error

        logger.info("绘图第 %d 次失败：%s", attempts, (last_error or "").splitlines()[0])

        if round_index >= max_rounds:
            break

        try:
            executed_code = repair_chart_code(question, dataset, executed_code, last_error, llm)
        except Exception as exc:  # noqa: BLE001
            last_error = f"{last_error}\n[自纠错失败] {type(exc).__name__}: {exc}"
            break

    # ---- 全失败：通用图表降级 ----
    figures = build_fallback_charts(df, question, reason="execution_failed")
    if figures:
        return ToolOutcome(
            ok=True,
            tool=TOOL_NAME,
            summary=f"定制绘图失败，已降级为通用概览图（{len(figures)} 张）",
            markdown=f"**定制绘图 {attempts} 次仍失败，已输出通用概览图**\n\n"
            + "\n".join(f"- `{p}`" for p in figures)
            + f"\n\n**最后一次错误**\n\n```\n{last_error[:1000]}\n```",
            figures=figures,
            code=executed_code,
            error=last_error,
            degraded=True,
            attempts=attempts,
            meta={"reason": "execution_failed"},
        )

    markdown, payload = build_degraded_table(df, question, reason="绘图与降级图表均失败")
    return ToolOutcome(
        ok=True,
        tool=TOOL_NAME,
        summary="绘制图表失败，已降级为纯表格输出",
        markdown=markdown,
        data=payload,
        code=executed_code,
        error=last_error,
        degraded=True,
        attempts=attempts,
        meta={"reason": "execution_failed"},
    )


def make_visualize_data_tool(dataset: Dataset, llm: LLMClient | None = None, **kwargs: Any) -> Any:
    """构造绑定到某个数据集的 visualize_data 工具。"""

    def _run(question: str) -> str:
        outcome = visualize_data_impl(question, dataset, llm, **kwargs)
        return outcome.to_llm_text()

    return make_tool(
        name=TOOL_NAME,
        description=TOOL_DESCRIPTION,
        func=_run,
        args_schema={"question": {"type": str, "default": "", "desc": "绘图需求原文"}},
    )


visualize_data = make_visualize_data_tool
