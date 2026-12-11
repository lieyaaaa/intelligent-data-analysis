"""轻量级数据剖析：在生成 SQL 之前先摸清表的规模、空值、基数、取值样本。

设计取舍（对标 Apex-SQL 的轻量剖析思路，但保持本地可跑）：
- 不做全表重统计：行数用 ``COUNT(*)``，列级统计基于有界样本，避免大表拖垮内存；
- 剖析结果按 (引擎, 租户, 表) 缓存，同一轮对话不重复扫描；
- 产出既可供检索排序，也可渲染成 SQL 生成 prompt 里的 Schema 块。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from src.engines.base import ColumnMeta, EngineAdapter, TableMeta

logger = logging.getLogger(__name__)

_cache: dict[str, TableMeta] = {}


def _cache_key(engine: str, tenant: str, table: str) -> str:
    return f"{engine}|{tenant}|{table}"


def _infer_kind(dtype: str, distinct_ratio: float, nunique: int) -> str:
    dtype_l = (dtype or "").lower()
    if any(x in dtype_l for x in ("int", "bigint", "smallint", "numeric", "decimal", "double", "float", "real")):
        return "numeric"
    if any(x in dtype_l for x in ("date", "timestamp", "datetime")):
        return "datetime"
    if "bool" in dtype_l:
        return "bool"
    if nunique > 0 and distinct_ratio <= 0.5 and nunique <= 50:
        return "categorical"
    return "text"


def profile_table(engine: EngineAdapter, table: str, sample_rows: int = 200, use_cache: bool = True) -> TableMeta | None:
    """剖析单表，返回带统计信息的 ``TableMeta``。"""
    key = _cache_key(engine.engine_name, engine.tenant, table)
    if use_cache and key in _cache:
        return _cache[key]

    meta = engine.describe_table(table)
    if meta is None:
        return None

    # 1) 行数
    row_count: int | None = None
    count_res = engine.execute(f'SELECT COUNT(*) AS n FROM "{table}"')
    if count_res.ok and count_res.rows:
        try:
            row_count = int(count_res.rows[0][0])
        except (TypeError, ValueError):
            row_count = None
    meta.row_count = row_count

    # 2) 有界样本：空值率 / 唯一值 / 样本值
    sample_res = engine.execute(f'SELECT * FROM "{table}" LIMIT {max(1, sample_rows)}')
    sample_records: list[dict[str, Any]] = []
    if sample_res.ok:
        sample_records = sample_res.to_records()

    sample_len = len(sample_records)
    enriched: list[ColumnMeta] = []
    for col in meta.columns:
        values = [rec.get(col.name) for rec in sample_records if rec.get(col.name) is not None]
        null_ratio = round(1 - len(values) / sample_len, 4) if sample_len else 0.0
        nunique = len({str(v) for v in values})
        distinct_ratio = round(nunique / sample_len, 4) if sample_len else 0.0
        col.null_ratio = null_ratio
        col.unique_count = nunique
        col.kind = _infer_kind(col.dtype, distinct_ratio, nunique)
        col.sample_values = [_short(v) for v in values[:5]]
        enriched.append(col)
    meta.columns = enriched

    _cache[key] = meta
    return meta


def _short(value: Any, limit: int = 40) -> Any:
    if value is None:
        return None
    text = str(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def profile_tables(engine: EngineAdapter, tables: list[str], sample_rows: int = 200) -> list[TableMeta]:
    """批量剖析给定表；不存在的表跳过。"""
    result: list[TableMeta] = []
    for table in tables:
        meta = profile_table(engine, table, sample_rows=sample_rows)
        if meta is not None:
            result.append(meta)
    return result


def render_schema_block(tables: list[TableMeta], max_tables: int = 12) -> str:
    """把剖析结果渲染成供 SQL 生成阅读的文本块。"""
    lines: list[str] = []
    for meta in tables[:max_tables]:
        rows = f"{meta.row_count} 行" if meta.row_count is not None else "行数未知"
        lines.append(f"## 表 `{meta.name}`（{rows}）{meta.description}")
        lines.append("| 列名 | 类型 | 业务类型 | 空值率 | 唯一值 | 样本值 |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for col in meta.columns:
            samples = ", ".join(str(s) for s in col.sample_values[:3] if s is not None) or "-"
            lines.append(
                f"| {col.name} | {col.dtype or '-'} | {col.kind} | "
                f"{col.null_ratio:.0%} | {col.unique_count} | {samples} |"
            )
        lines.append("")
    return "\n".join(lines).strip()


def reset_profile_cache() -> None:
    """测试用：清空剖析缓存。"""
    _cache.clear()
