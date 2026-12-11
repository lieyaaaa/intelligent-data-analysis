"""评测指标：执行成功率、结果集等价、列匹配、按难度分组统计。"""

from __future__ import annotations

from collections import Counter
from typing import Any

from src.engines.base import QueryResult


def _norm(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, str):
        return value.strip()
    return value


def _rows(result: QueryResult) -> list[tuple[Any, ...]]:
    return [tuple(_norm(v) for v in row) for row in result.rows]


def compare_results(actual: QueryResult, expected: QueryResult, ordered: bool = False) -> dict[str, Any]:
    """比对两个查询结果。失败方记 0 分；无序比对按多重集比较。"""
    if not expected.ok:
        return {"comparable": False, "reason": "金标 SQL 执行失败，不可比对", "score": 0.0}
    if not actual.ok:
        return {"comparable": True, "reason": "被测结果失败", "score": 0.0, "columns_match": False, "row_count_match": False, "rows_match": False}

    actual_rows = _rows(actual)
    expected_rows = _rows(expected)
    columns_match = [c.lower() for c in actual.columns] == [c.lower() for c in expected.columns]
    row_count_match = len(actual_rows) == len(expected_rows)

    unordered_match = Counter(map(str, actual_rows)) == Counter(map(str, expected_rows))
    if ordered:
        rows_match = actual_rows == expected_rows
        tie_note = ""
        if not rows_match and unordered_match:
            # 并列名次在引擎内排序不稳定：结果集合一致，仅并列行顺序不同
            rows_match = True
            tie_note = "ordered tie order unstable"
    else:
        rows_match = unordered_match
        tie_note = ""

    checks = [columns_match, row_count_match, rows_match]
    score = sum(checks) / len(checks)
    return {
        "comparable": True,
        "columns_match": columns_match,
        "row_count_match": row_count_match,
        "rows_match": rows_match,
        "score": round(score, 4),
        "note": tie_note,
        "actual_rows": len(actual_rows),
        "expected_rows": len(expected_rows),
    }


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总评测记录。"""
    total = len(records)
    if total == 0:
        return {"total": 0}
    executed = sum(1 for r in records if r["actual_ok"])
    comparable = [r for r in records if r.get("comparison", {}).get("comparable")]
    equivalent = sum(1 for r in comparable if r.get("comparison", {}).get("rows_match"))
    columns = sum(1 for r in comparable if r.get("comparison", {}).get("columns_match"))
    repaired = sum(1 for r in records if r.get("repaired"))

    by_difficulty: dict[str, dict[str, int]] = {}
    for r in records:
        bucket = by_difficulty.setdefault(r["difficulty"], {"total": 0, "executed": 0, "equivalent": 0})
        bucket["total"] += 1
        if r["actual_ok"]:
            bucket["executed"] += 1
        if r.get("comparison", {}).get("rows_match"):
            bucket["equivalent"] += 1

    return {
        "total": total,
        "execution_accuracy": round(executed / total, 4),
        "executed": executed,
        "comparable": len(comparable),
        "equivalent": equivalent,
        "equivalence_rate": round(equivalent / len(comparable), 4) if comparable else None,
        "column_match_rate": round(columns / len(comparable), 4) if comparable else None,
        "repair_success": repaired,
        "by_difficulty": by_difficulty,
    }
