"""异常检测：对查询结果数值列做 IQR / Z-Score 纯统计判定（不依赖 LLM）。"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.tools.base import ToolOutcome

logger = logging.getLogger(__name__)
TOOL_DESCRIPTION = "在结果集数值列上识别 IQR / Z-Score 离群点"


def _iqr_mask(series: pd.Series) -> pd.Series:
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return pd.Series(False, index=series.index)
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return (series < low) | (series > high)


def _zscore_mask(series: pd.Series) -> pd.Series:
    std = series.std()
    if std == 0 or np.isnan(std):
        return pd.Series(False, index=series.index)
    z = (series - series.mean()) / std
    return z.abs() > 3


def anomaly_impl(result: Any, question: str = "", method: str = "auto") -> ToolOutcome:
    columns = result.columns if hasattr(result, "columns") else (result.get("columns") if isinstance(result, dict) else [])
    rows = result.rows if hasattr(result, "rows") else (result.get("rows") if isinstance(result, dict) else [])
    if not columns or not rows:
        return ToolOutcome(ok=False, tool="detect_anomaly", error="结果集为空")

    df = pd.DataFrame(rows, columns=columns)
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(df) < 10:
        return ToolOutcome(ok=True, tool="detect_anomaly", summary="样本不足 10 行，跳过统计判定", markdown="样本量过小，不做离群判定。", data={"anomalies": []})

    anomalies: list[dict[str, Any]] = []
    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) < 10:
            continue
        mask = _iqr_mask(series) if method in ("auto", "iqr") else _zscore_mask(series)
        for idx in series[mask].index:
            anomalies.append({"column": col, "row": int(idx), "value": series.loc[idx], "method": "IQR"})

    if not anomalies:
        return ToolOutcome(ok=True, tool="detect_anomaly", summary="未检出明显离群点", markdown="数值列未发现超出 IQR 边界的离群点。", data={"anomalies": []})

    preview = anomalies[:20]
    markdown = "| 列 | 行号 | 取值 | 判定策略 |\n| --- | --- | --- | --- |\n" + "\n".join(
        f"| {a['column']} | {a['row']} | {a['value']:.2f} | {a['method']} |" for a in preview
    )
    return ToolOutcome(
        ok=True,
        tool="detect_anomaly",
        summary=f"检出 {len(anomalies)} 个离群点",
        markdown=markdown,
        data={"anomalies": anomalies},
    )
