"""SQL 静态守卫：AST 解析、只读校验、表/列血缘提取、方言归一与 LIMIT 兜底。

取舍说明：原方案提到的 Apache Calcite 是 JVM/Java 生态，Python Agent 内直接引入
需要额外起 Java 进程，重且跨平台不稳。这里改用 **SQLGlot（纯 Python）** 完成同类能力：
AST 解析、语句类型白名单、引用表/列提取、方言检查与 LIMIT 注入。
Calcite 仅作为文档中记录的可选 JVM 桥接方向（见 KNOWN_ISSUES / 架构说明）。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import sqlglot
from sqlglot import exp

logger = logging.getLogger(__name__)

# 允许的语句类型：只接受只读 SELECT（含 WITH ... SELECT）
_READONLY_TYPES = (exp.Select, exp.CTE)
# 明确拒绝的写入 / DDL / 权限 / 文件落地语句（节点名按 sqlglot 版本安全取）
_FORBIDDEN_TYPES: tuple[type[exp.Expression], ...] = tuple(
    node
    for name in (
        "Insert", "Update", "Delete", "Merge", "Create", "Drop", "Alter", "Command",
        "Grant", "Revoke", "Set", "TruncateTable", "Copy", "Unload", "Export",
        "Use", "Attach", "Detach", "Install", "LoadData", "Unload",
    )
    if (node := getattr(exp, name, None)) is not None
)

# 拒绝出现的文件落地 / 危险函数片段
_FORBIDDEN_PATTERNS = (
    "into outfile",
    "into dumpfile",
    "copy to",
    "copy ",
    "to_csv",
    "read_csv_auto",
    "write_csv",
    "exec(",
    "system(",
    "shell ",
)


@dataclass
class GuardResult:
    ok: bool = False
    cleaned_sql: str = ""
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    dialect: str = ""
    ast: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "cleaned_sql": self.cleaned_sql,
            "errors": self.errors,
            "warnings": self.warnings,
            "tables": self.tables,
            "columns": self.columns,
            "dialect": self.dialect,
        }


def _normalize_dialect(dialect: str) -> str:
    mapping = {"duckdb": "duckdb", "sqlite": "sqlite", "postgres": "postgres", "postgresql": "postgres"}
    return mapping.get((dialect or "generic").lower(), "generic")


def check_readonly(expression: exp.Expression) -> list[str]:
    """递归检查语句树是否只含只读节点，返回违规描述列表。"""
    errors: list[str] = []
    for node in expression.walk():
        if isinstance(node, _FORBIDDEN_TYPES):
            errors.append(f"禁止的写入/DDL 语句类型：{type(node).__name__}")
    return errors


def guard_sql(
    sql: str,
    dialect: str = "duckdb",
    row_limit: int | None = None,
    allowed_tables: set[str] | None = None,
) -> GuardResult:
    """对一段 SQL 做静态守卫。

    :param sql: 候选 SQL
    :param dialect: 目标方言（用于解析与归一）
    :param row_limit: 结果行数上限；无 LIMIT 时自动注入
    :param allowed_tables: 可见表白名单；越界引用记入错误
    """
    result = GuardResult(dialect=_normalize_dialect(dialect))
    if not sql or not sql.strip():
        result.errors.append("SQL 为空")
        return result

    lowered = sql.lower()
    for pattern in _FORBIDDEN_PATTERNS:
        if pattern in lowered:
            result.errors.append(f"SQL 包含被禁止的文件落地/危险片段：{pattern.strip()}")

    try:
        statements = sqlglot.parse(sql, read=_normalize_dialect(dialect) if dialect != "generic" else None)
    except Exception as exc:  # noqa: BLE001 - 解析失败即不可执行
        result.errors.append(f"SQL 解析失败：{type(exc).__name__}: {exc}")
        return result

    statements = [s for s in statements if s is not None]
    if not statements:
        result.errors.append("未能解析出任何语句")
        return result

    if len(statements) > 1:
        result.errors.append("只允许单条只读查询，不支持多语句批处理")

    statement = statements[0]
    result.ast = statement

    # 1) 语句类型只读校验
    if not isinstance(statement, exp.Select):
        result.errors.append(f"仅允许 SELECT 查询，当前为 {type(statement).__name__}")
    result.errors.extend(check_readonly(statement))

    # 2) 提取表 / 列血缘
    tables = sorted({t.name for t in statement.find_all(exp.Table) if t.name})
    columns = sorted({c.name for c in statement.find_all(exp.Column) if c.name})
    result.tables = tables
    result.columns = columns

    # 3) 表白名单校验（跨租户/越权保护）
    if allowed_tables is not None:
        unknown = [t for t in tables if t not in allowed_tables]
        if unknown:
            result.errors.append(f"引用了当前租户不可见的表：{', '.join(unknown)}")

    # 4) 方言归一 + LIMIT 兜底
    try:
        cleaned = statement.sql(dialect=_normalize_dialect(dialect) if dialect != "generic" else None)
    except Exception:  # noqa: BLE001
        cleaned = sql.strip()
    result.cleaned_sql = cleaned

    if row_limit and isinstance(statement, exp.Select) and statement.args.get("limit") is None:
        try:
            statement = statement.limit(row_limit)
            result.cleaned_sql = statement.sql(
                dialect=_normalize_dialect(dialect) if dialect != "generic" else None
            )
            result.warnings.append(f"未检测到 LIMIT，已自动注入 LIMIT {row_limit}")
        except Exception as exc:  # noqa: BLE001
            result.warnings.append(f"LIMIT 注入失败：{exc}")

    result.ok = not result.errors
    return result


def referenced_tables(sql: str, dialect: str = "duckdb") -> list[str]:
    """便捷提取引用表名（供探针/检索使用）。"""
    try:
        statements = sqlglot.parse(sql, read=dialect)
        tables: set[str] = set()
        for statement in statements:
            if statement is not None:
                tables.update(t.name for t in statement.find_all(exp.Table) if t.name)
        return sorted(tables)
    except Exception:  # noqa: BLE001
        return []
