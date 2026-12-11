"""关键 Query 的 DuckDB 交叉验证（对标 WrenAI 的旁路复核思路）。

在一个**独立的内存 DuckDB 连接**里复算同一条 SQL，和主引擎结果做结果集比对：
列名、行数、首屏行是否一致。定位是"主引擎方言/驱动问题"还是"SQL 本身口径问题"。

取舍：只对需要复核的关键 Query 触发，避免每条查询都双跑一倍开销；
比对做数值归一（浮点取整、空值统一），不做严格的类型等值。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.engines.base import QueryResult
from src.engines.duckdb_adapter import DuckDBAdapter

logger = logging.getLogger(__name__)


@dataclass
class CrossValidateReport:
    ran: bool = False
    columns_match: bool = False
    row_count_match: bool = False
    head_match: bool = False
    score: float = 0.0
    note: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ran": self.ran,
            "columns_match": self.columns_match,
            "row_count_match": self.row_count_match,
            "head_match": self.head_match,
            "score": round(self.score, 4),
            "note": self.note,
            "meta": self.meta,
        }


def _norm(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float):
        return round(value, 4)
    return str(value).strip() if isinstance(value, str) else value


def _normalize_rows(result: QueryResult) -> list[tuple[Any, ...]]:
    return [tuple(_norm(v) for v in row) for row in result.rows]


def compare_results(primary: QueryResult, replica: QueryResult, ordered: bool = False, head_n: int = 10) -> CrossValidateReport:
    if not primary.ok or not replica.ok:
        return CrossValidateReport(ran=True, note="主引擎或旁路结果失败，未比对", meta={"primary_error": primary.error, "replica_error": replica.error})

    columns_match = [c.lower() for c in primary.columns] == [c.lower() for c in replica.columns]
    row_count_match = primary.row_count == replica.row_count

    p_rows = _normalize_rows(primary)
    r_rows = _normalize_rows(replica)
    if ordered:
        head_match = p_rows[:head_n] == r_rows[:head_n]
    else:
        head_match = sorted(map(str, p_rows[:head_n])) == sorted(map(str, r_rows[:head_n]))

    checks = [columns_match, row_count_match, head_match]
    score = sum(checks) / len(checks)
    note = "结果集一致" if score == 1.0 else "结果集存在差异，需复核口径或方言"
    return CrossValidateReport(
        ran=True,
        columns_match=columns_match,
        row_count_match=row_count_match,
        head_match=head_match,
        score=score,
        note=note,
        meta={
            "primary_rows": primary.row_count,
            "replica_rows": replica.row_count,
            "primary_head": p_rows[:3],
            "replica_head": r_rows[:3],
        },
    )


def crossvalidate_sql(
    sql: str,
    primary: QueryResult,
    data_dir: str | Path,
    *,
    ordered: bool = False,
    dialect: str = "duckdb",
) -> CrossValidateReport:
    """在独立 DuckDB 旁路复算并比对。数据目录不存在时跳过。"""
    directory = Path(data_dir)
    if not directory.exists():
        return CrossValidateReport(note="未提供本地数据目录，跳过交叉验证")
    try:
        replica_adapter = DuckDBAdapter(data_dir=directory)
        replica = replica_adapter.execute(sql)
        report = compare_results(primary, replica, ordered=ordered)
        replica_adapter.close()
        return report
    except Exception as exc:  # noqa: BLE001
        logger.warning("交叉验证失败：%s", exc)
        return CrossValidateReport(note=f"交叉验证异常：{type(exc).__name__}: {exc}")
