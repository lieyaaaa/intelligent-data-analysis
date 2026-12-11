"""失败 SQL 的诊断与有界修复循环。

对标 SearchAny 的「失败查询诊断 + 修复」思路：
1. 把引擎报错归类成可读根因（表/列不存在、歧义、类型、语法、空结果、超时…）；
2. 把根因 + 探针结果 + 表结构回灌给模型，有界轮次重写 SQL；
3. 每轮都过 AST 守卫，修复不越权、不写入。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from src.agent.llm import LLMClient, LLMError, Message
from src.agent.prompts import SQL_REPAIR_PROMPT
from src.sql.ast_guard import GuardResult, guard_sql

logger = logging.getLogger(__name__)

_SQL_FENCE = re.compile(r"```(?:sql|SQL)?\s*(.*?)```", re.DOTALL)


def extract_sql_block(text: str) -> str:
    """从模型回复中抽出 SQL；无围栏则整段返回。"""
    if not text:
        return ""
    match = _SQL_FENCE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def diagnose(error: str) -> dict[str, str]:
    """把报错归类为根因类别 + 可读说明。"""
    lowered = (error or "").lower()
    categories = [
        ("table_not_found", ["does not exist", "no such table", "relation", "not found", "unknown table"]),
        ("column_not_found", ["column", "no such column", "unknown column", "does not have column"]),
        ("ambiguous", ["ambiguous", "is ambiguous", "reference"]),
        ("type_cast", ["cast", "type", "mismatch", "conversion", "numeric"]),
        ("syntax", ["syntax error", "parse", "unexpected", "near"]),
        ("division", ["division by zero", "nullif"]),
        ("timeout", ["timeout", "timed out", "killed"]),
        ("empty", ["no rows", "empty"]),
    ]
    for category, keywords in categories:
        if any(k in lowered for k in keywords):
            return {"category": category, "detail": error[:300]}
    return {"category": "unknown", "detail": error[:300]}


@dataclass
class RepairAttempt:
    round: int
    sql: str
    guard: GuardResult | None = None
    execute_error: str = ""
    diagnosis: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "sql": self.sql,
            "guard_ok": bool(self.guard and self.guard.ok),
            "execute_error": self.execute_error,
            "diagnosis": self.diagnosis,
        }


@dataclass
class RepairReport:
    success: bool
    final_sql: str = ""
    attempts: list[RepairAttempt] = field(default_factory=list)
    diagnosis: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "final_sql": self.final_sql,
            "attempts": [a.to_dict() for a in self.attempts],
            "diagnosis": self.diagnosis,
        }


def repair_sql(
    engine: Any,
    llm: LLMClient | None,
    question: str,
    schema_block: str,
    failed_sql: str,
    error: str,
    probes_summary: dict[str, Any] | None = None,
    *,
    dialect: str = "duckdb",
    max_rounds: int = 2,
    row_limit: int = 500,
    allowed_tables: set[str] | None = None,
) -> RepairReport:
    """有界修复循环。``engine`` 需实现 ``execute(sql) -> QueryResult``。"""
    report = RepairReport(success=False, diagnosis=diagnose(error))
    current_sql = failed_sql
    current_error = error

    if llm is None or not getattr(llm, "available", False):
        # 无模型：不做修复，仅记录诊断
        report.attempts.append(
            RepairAttempt(round=0, sql=current_sql, execute_error=current_error, diagnosis=report.diagnosis)
        )
        return report

    for round_index in range(1, max_rounds + 1):
        prompt = SQL_REPAIR_PROMPT.format(
            dialect=dialect,
            schema=schema_block[:4000],
            question=question,
            sql=current_sql,
            error=current_error,
            probes=probes_summary or {"all_ok": True},
        )
        try:
            raw = llm.invoke([Message("system", "你是 SQL 修复专家。"), Message("user", prompt)])
            candidate = extract_sql_block(raw)
        except LLMError as exc:
            report.attempts.append(
                RepairAttempt(round=round_index, sql=current_sql, execute_error=f"LLM 修复失败：{exc}", diagnosis=report.diagnosis)
            )
            break

        if not candidate:
            report.attempts.append(
                RepairAttempt(round=round_index, sql=current_sql, execute_error="模型未返回 SQL", diagnosis=report.diagnosis)
            )
            break

        guard = guard_sql(candidate, dialect=dialect, row_limit=row_limit, allowed_tables=allowed_tables)
        attempt = RepairAttempt(round=round_index, sql=candidate, guard=guard, diagnosis=diagnose(current_error))
        if not guard.ok:
            attempt.execute_error = "; ".join(guard.errors)
            report.attempts.append(attempt)
            current_error = attempt.execute_error
            continue

        result = engine.execute(guard.cleaned_sql)
        if result.ok:
            attempt.execute_error = ""
            report.attempts.append(attempt)
            report.success = True
            report.final_sql = guard.cleaned_sql
            return report

        attempt.execute_error = result.error
        report.attempts.append(attempt)
        current_sql = guard.cleaned_sql
        current_error = result.error
        report.diagnosis = diagnose(result.error)

    report.final_sql = current_sql
    return report
