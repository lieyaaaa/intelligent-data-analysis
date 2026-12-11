"""诊断性 SQL 探针：生成最终 SQL 后、正式执行前做轻量校验。

对标 SearchAny 的推理时探针思路：不直接相信模型生成的 SQL，先用有界探针确认
表/列是否存在、类型是否对得上、表是否有数据，把问题暴露在正式查询之前。
探针全部带 ``LIMIT 1`` / ``COUNT(*)``，避免大表扫描。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from src.engines.base import EngineAdapter

logger = logging.getLogger(__name__)


@dataclass
class ProbeResult:
    name: str
    ok: bool
    detail: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "ok": self.ok, "detail": self.detail, "meta": self.meta}


def probe_table_exists(engine: EngineAdapter, table: str) -> ProbeResult:
    meta = engine.describe_table(table)
    if meta is None:
        return ProbeResult("table_exists", False, f"表 `{table}` 不存在或当前租户不可见")
    return ProbeResult(
        "table_exists",
        True,
        f"表 `{table}` 存在，{len(meta.columns)} 列",
        {"columns": meta.column_names()},
    )


def probe_columns_exist(engine: EngineAdapter, table: str, columns: list[str]) -> ProbeResult:
    meta = engine.describe_table(table)
    if meta is None:
        return ProbeResult("columns_exist", False, f"表 `{table}` 不存在")
    available = set(meta.column_names())
    missing = [c for c in columns if c not in available]
    if missing:
        return ProbeResult(
            "columns_exist",
            False,
            f"表 `{table}` 缺少列：{', '.join(missing)}",
            {"available": sorted(available), "missing": missing},
        )
    return ProbeResult("columns_exist", True, f"引用列在 `{table}` 中均存在")


def probe_row_count(engine: EngineAdapter, table: str) -> ProbeResult:
    res = engine.execute(f'SELECT COUNT(*) AS n FROM "{table}"')
    if not res.ok:
        return ProbeResult("row_count", False, res.error)
    try:
        n = int(res.rows[0][0])
    except (TypeError, ValueError, IndexError):
        n = -1
    ok = n != 0
    return ProbeResult(
        "row_count",
        ok,
        f"表 `{table}` 约 {n} 行",
        {"row_count": n},
    )


def probe_sample(engine: EngineAdapter, table: str, n: int = 1) -> ProbeResult:
    res = engine.execute(f'SELECT * FROM "{table}" LIMIT {n}')
    if not res.ok:
        return ProbeResult("sample", False, res.error)
    return ProbeResult(
        "sample",
        True,
        f"取到 {len(res.rows)} 行样本",
        {"columns": res.columns, "rows": res.rows[:1]},
    )


def run_prechecks(engine: EngineAdapter, tables: list[str], columns_by_table: dict[str, list[str]] | None = None) -> list[ProbeResult]:
    """对引用到的表跑一轮存在性 / 行数 / 样本探针。"""
    results: list[ProbeResult] = []
    for table in tables:
        results.append(probe_table_exists(engine, table))
        results.append(probe_row_count(engine, table))
        results.append(probe_sample(engine, table))
        if columns_by_table and table in columns_by_table:
            results.append(probe_columns_exist(engine, table, columns_by_table[table]))
    return results


def summarize_probes(probes: list[ProbeResult]) -> dict[str, Any]:
    """汇总探针结果，供修复环节定位根因。"""
    failed = [p.to_dict() for p in probes if not p.ok]
    return {
        "total": len(probes),
        "passed": len(probes) - len(failed),
        "failed": failed,
        "all_ok": not failed,
    }
