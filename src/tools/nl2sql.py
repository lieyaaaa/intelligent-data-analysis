"""NL2SQL 核心实现：意图路由、SQL 生成、结果表格化、结论合成。

纯函数实现，便于单测；编排由 ``agent/graph.py`` 状态机调用，HTTP/MCP 工具注册表
再包装同一套函数。
"""

from __future__ import annotations

import logging
from typing import Any

from src.agent.llm import LLMClient, LLMError, Message, parse_json_block
from src.agent.prompts import (
    CONCLUSION_PROMPT,
    FALLBACK_CONCLUSION,
    INTENT_PROMPT,
    SQL_GEN_PROMPT,
    SYSTEM_PROMPT,
)
from src.engines.base import QueryResult

logger = logging.getLogger(__name__)

INTENTS = ("query", "trend", "anomaly", "compare", "knowledge")

KEYWORDS: dict[str, tuple[str, ...]] = {
    "knowledge": ("口径", "怎么算", "如何计算", "定义", "规则", "制度", "表结构", "字段含义", "说明书", "流程", "规范"),
    "anomaly": ("异常", "离群", "outlier", "突增", "突降", "不正常", "波动大", "偏离", "可疑", "暴涨", "暴跌"),
    "compare": (
        "对比", "比较", "排名", "top", "环比", "同比", "贡献", "vs", "相比", "谁更高",
        "哪个更好", "占比", "份额", "比例", "分布",
    ),
    "trend": ("趋势", "走势", "变化", "增长", "下降", "月度", "每日", "时间轴", "曲线", "下滑", "上升"),
}


def rule_based_intent(question: str) -> dict[str, Any]:
    text = (question or "").lower()
    intent = "query"
    for candidate in ("knowledge", "anomaly", "compare", "trend"):
        if any(kw in text for kw in KEYWORDS[candidate]):
            intent = candidate
            break
    return {"intent": intent, "reason": "规则匹配兜底", "target_tables": [], "target_columns": []}


def plan_intent(llm: LLMClient | None, question: str, history: str = "") -> dict[str, Any]:
    """LLM 意图路由；不可用或解析失败时退回规则。"""
    fallback = rule_based_intent(question)
    if llm is None or not getattr(llm, "available", False):
        return fallback
    try:
        raw = llm.invoke(
            [Message("system", SYSTEM_PROMPT), Message("user", INTENT_PROMPT.format(question=question))]
        )
        data = parse_json_block(raw)
        intent = str(data.get("intent", "query")).lower().strip()
        if intent not in INTENTS:
            intent = fallback["intent"]
        return {
            "intent": intent,
            "reason": str(data.get("reason", ""))[:200],
            "target_tables": list(data.get("target_tables", [])),
            "target_columns": list(data.get("target_columns", [])),
        }
    except (LLMError, ValueError, TypeError, KeyError) as exc:
        logger.info("LLM 意图路由失败，退回规则：%s", exc)
        fallback["reason"] += f"（LLM 路由异常：{type(exc).__name__}）"
        return fallback
    except Exception as exc:  # noqa: BLE001
        logger.warning("意图路由未预期异常：%s", exc)
        return fallback


def generate_sql(
    llm: LLMClient | None,
    question: str,
    schema_block: str,
    knowledge: str,
    history: str,
    *,
    dialect: str = "duckdb",
    row_limit: int = 500,
) -> str:
    """让模型生成只读 SELECT；无模型时返回空串（走降级/探针链路）。"""
    if llm is None or not getattr(llm, "available", False):
        return ""
    prompt = SQL_GEN_PROMPT.format(
        dialect=dialect,
        schema=schema_block[:4000],
        knowledge=knowledge[:1500],
        history=history[:1000],
        question=question,
        row_limit=row_limit,
    )
    try:
        raw = llm.invoke([Message("system", SYSTEM_PROMPT), Message("user", prompt)])
        from src.sql.repair import extract_sql_block

        return extract_sql_block(raw)
    except LLMError as exc:
        logger.info("SQL 生成失败：%s", exc)
        return ""


def result_to_markdown(result: QueryResult, max_rows: int = 50) -> str:
    """把查询结果渲染成 Markdown 表格；失败/空结果给可读说明。"""
    if result is None:
        return "（无查询结果）"
    if not result.ok:
        return f"查询失败：{result.error}"
    if not result.rows:
        return "查询成功，但结果为空（0 行）。"
    try:
        import pandas as pd

        df = pd.DataFrame(result.rows[:max_rows], columns=result.columns)
        body = df.to_markdown(index=False)
        if result.row_count > max_rows:
            body += f"\n\n（仅展示前 {max_rows} 行，共 {result.row_count} 行）"
        return body
    except Exception:  # noqa: BLE001 - tabulate 缺失降级
        lines = ["| " + " | ".join(result.columns) + " |", "| " + " | ".join(["---"] * len(result.columns)) + " |"]
        for row in result.rows[:max_rows]:
            lines.append("| " + " | ".join(str(v) for v in row) + " |")
        return "\n".join(lines)


def synthesize(
    llm: LLMClient | None,
    question: str,
    intent: str,
    sql: str,
    result: QueryResult,
    knowledge: str,
) -> tuple[str, bool]:
    """合成三段式结论。返回 (文本, 是否降级)。"""
    table = result_to_markdown(result) if result else "（未执行查询）"
    if llm is None or not getattr(llm, "available", False):
        return f"{table}\n\n---\n\n{FALLBACK_CONCLUSION}", True
    try:
        prompt = CONCLUSION_PROMPT.format(
            question=question,
            intent=intent,
            sql=(sql or "（未生成 SQL）")[:2000],
            result=table[:4000],
            knowledge=knowledge[:1000],
        )
        answer = llm.invoke([Message("system", SYSTEM_PROMPT), Message("user", prompt)])
        if not answer or not answer.strip():
            raise LLMError("模型返回空结论")
        return answer, False
    except LLMError as exc:
        logger.info("结论合成失败：%s", exc)
        return f"{table}\n\n---\n\n> 结论生成失败（{exc}），以上为原始查询结果。\n\n{FALLBACK_CONCLUSION}", True
