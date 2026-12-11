"""结果可视化：基于查询结果 DataFrame 出图（可选旁路）。

只消费 SQL 查询返回的结果集，不回读原始库；图表落盘到 ``chart_dir``。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.tools.base import ToolOutcome

logger = logging.getLogger(__name__)
TOOL_DESCRIPTION = "把查询结果渲染为折线/条形/柱状图，返回图表文件路径"


def _configure_font() -> None:
    candidates = ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "Arial Unicode MS"]
    try:
        from matplotlib import font_manager

        installed = {f.name for f in font_manager.fontManager.ttflist}
        chosen = next((n for n in candidates if n in installed), "")
    except Exception:  # noqa: BLE001
        chosen = ""
    plt.rcParams["font.sans-serif"] = ([chosen] if chosen else []) + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def visualize_impl(
    result: Any,
    question: str = "",
    chart_dir: str | None = None,
    kind: str = "auto",
) -> ToolOutcome:
    """``result`` 为 QueryResult 或含 columns/rows 的 dict。"""
    _configure_font()
    columns = result.columns if hasattr(result, "columns") else (result.get("columns") if isinstance(result, dict) else [])
    rows = result.rows if hasattr(result, "rows") else (result.get("rows") if isinstance(result, dict) else [])
    if not columns or not rows:
        return ToolOutcome(ok=False, tool="visualize_data", error="结果集为空，无法作图")

    df = pd.DataFrame(rows[:100], columns=columns)
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not numeric_cols:
        return ToolOutcome(ok=False, tool="visualize_data", error="结果集中没有数值列，无法作图")

    category_cols = [c for c in df.columns if c not in numeric_cols]
    target_x = category_cols[0] if category_cols else None
    target_y = numeric_cols[0]

    out_dir = Path(chart_dir or "./data/charts")
    out_dir.mkdir(parents=True, exist_ok=True)
    figures: list[str] = []
    try:
        fig, ax = plt.subplots(figsize=(9, 5))
        if target_x and len(df[target_x].unique()) <= 20:
            plot_df = df.groupby(target_x)[target_y].sum().reset_index()
            ax.bar(plot_df[target_x].astype(str), plot_df[target_y], color="#4C78A8")
            ax.set_xlabel(target_x)
            ax.set_ylabel(target_y)
            plt.xticks(rotation=30, ha="right")
        else:
            ax.plot(df[target_y].astype(float).values, color="#4C78A8")
            ax.set_ylabel(target_y)
        ax.set_title(question[:40] or target_y)
        name = f"chart_{pd.Timestamp.now().strftime('%Y%m%d%H%M%S%f')[:18]}.png"
        path = out_dir / name
        fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="white")
        figures.append(str(path))
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        logger.warning("作图失败：%s", exc)
        return ToolOutcome(ok=False, tool="visualize_data", error=f"作图失败：{exc}")

    return ToolOutcome(
        ok=True,
        tool="visualize_data",
        summary=f"已生成 {len(figures)} 张图表",
        figures=figures,
        data={"columns": columns, "rows": len(rows)},
    )
