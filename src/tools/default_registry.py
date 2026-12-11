"""默认工具注册表装配：HTTP 路由与 MCP stdio 共用同一批工具实现。

工具处理函数签名：``handler(context: dict, **payload) -> ToolOutcome``。
``context`` 由入口注入（engine / llm / settings / agent），保证工具不直接抱全局单例，
便于单测替换。
"""

from __future__ import annotations

from typing import Any

from src.engines.base import QueryResult
from src.profiling.profile import profile_table, render_schema_block
from src.sql.ast_guard import guard_sql
from src.tools.anomaly import anomaly_impl
from src.tools.base import ToolOutcome
from src.tools.knowledge import knowledge_impl
from src.tools.registry import ToolRegistry
from src.tools.visualize import visualize_impl


def _result_from_payload(payload: dict[str, Any]) -> QueryResult | None:
    result = payload.get("result")
    if isinstance(result, QueryResult):
        return result
    if isinstance(result, dict):
        return QueryResult(
            columns=result.get("columns", []),
            rows=result.get("rows", []),
            row_count=result.get("row_count", len(result.get("rows", []))),
            error=result.get("error", ""),
        )
    return None


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()

    registry.register_tool(
        "query_knowledge",
        "检索业务规章、指标口径与表结构说明书，返回带来源引用的片段。",
        lambda ctx, question="", **p: knowledge_impl(question=question),
        args_schema={
            "type": "object",
            "properties": {"question": {"type": "string", "description": "要查询的业务问题或口径"}},
            "required": ["question"],
        },
        category="knowledge",
    )

    registry.register_tool(
        "profile_table",
        "对指定表做轻量剖析：行数、空值率、基数、样本值，返回 Schema 块。",
        _profile_handler,
        args_schema={
            "type": "object",
            "properties": {
                "table": {"type": "string", "description": "表名"},
                "sample_rows": {"type": "integer", "description": "剖析采样行数", "default": 200},
            },
            "required": ["table"],
        },
        category="profiling",
    )

    registry.register_tool(
        "validate_sql",
        "对候选 SQL 做 AST 只读守卫、表/列血缘提取与 LIMIT 兜底校验。",
        _validate_sql_handler,
        args_schema={
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "候选 SQL"},
                "dialect": {"type": "string", "default": "duckdb"},
            },
            "required": ["sql"],
        },
        category="sql",
    )

    registry.register_tool(
        "detect_anomaly",
        "在结果集数值列上做 IQR/Z-Score 离群检测。",
        lambda ctx, **p: anomaly_impl(result=_result_from_payload(p), question=p.get("question", ""), method=p.get("method", "auto")),
        args_schema={
            "type": "object",
            "properties": {
                "result": {"type": "object", "description": "上一步查询结果（columns/rows）"},
                "question": {"type": "string"},
                "method": {"type": "string", "enum": ["auto", "iqr", "zscore"]},
            },
            "required": ["result"],
        },
        category="analysis",
    )

    registry.register_tool(
        "visualize_data",
        "把查询结果渲染为图表，返回图片路径。",
        lambda ctx, **p: visualize_impl(result=_result_from_payload(p), question=p.get("question", ""), chart_dir=p.get("chart_dir")),
        args_schema={
            "type": "object",
            "properties": {
                "result": {"type": "object"},
                "question": {"type": "string"},
                "kind": {"type": "string", "enum": ["auto", "bar", "line"]},
            },
            "required": ["result"],
        },
        category="visualization",
    )

    return registry


def _profile_handler(context: dict[str, Any], table: str, sample_rows: int = 200, **_: Any) -> ToolOutcome:
    engine = context.get("engine")
    if engine is None:
        return ToolOutcome(ok=False, tool="profile_table", error="上下文未注入引擎")
    meta = profile_table(engine, table, sample_rows=sample_rows)
    if meta is None:
        return ToolOutcome(ok=False, tool="profile_table", error=f"表 `{table}` 不存在")
    return ToolOutcome(
        ok=True,
        tool="profile_table",
        summary=f"表 `{table}` 剖析完成（{meta.row_count} 行）",
        markdown=render_schema_block([meta]),
        data={"table": meta.name, "row_count": meta.row_count, "columns": [c.name for c in meta.columns]},
    )


def _validate_sql_handler(context: dict[str, Any], sql: str, dialect: str = "duckdb", **_: Any) -> ToolOutcome:
    settings = context.get("settings")
    row_limit = getattr(settings, "sql_row_limit", 500) if settings else 500
    guard = guard_sql(sql, dialect=dialect, row_limit=row_limit)
    return ToolOutcome(
        ok=guard.ok,
        tool="validate_sql",
        summary="SQL 静态守卫通过" if guard.ok else "SQL 静态守卫未通过",
        markdown="\n".join(guard.warnings + guard.errors) or "校验通过",
        data=guard.to_dict(),
        code=guard.cleaned_sql,
        error="; ".join(guard.errors),
    )
