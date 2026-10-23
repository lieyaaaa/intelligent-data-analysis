"""工具：query_knowledge —— 知识库检索（RAG）。

用途：
1. 回答业务口径类提问（"客单价怎么算"、"异常怎么判定"）。
2. 在 Text2Code / Text2SQL 之前召回「业务规章制度」与「表结构说明书」，
   把业务别名映射到真实列名，降低 LLM 臆造字段的概率。

设计：
- 检索层永远不抛异常，任何失败都返回 ``ok=False`` 的 ``ToolOutcome``。
- 知识库为空时不报错，而是给出明确的"知识库未加载"提示，由 Agent 决定是否继续。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.rag_knowledge.loader import KnowledgeBase, get_knowledge_base
from src.tools.base import ToolOutcome, make_tool

logger = logging.getLogger(__name__)

TOOL_NAME = "query_knowledge"
TOOL_DESCRIPTION = (
    "查询公司内部知识库（业务规章制度、指标口径、数据库表结构说明书）。"
    "当用户询问指标定义、计算口径、字段含义、业务规则，或需要把业务口语"
    "映射到数据库列名时使用。参数 query 为检索关键词或完整问题。"
)


def query_knowledge_impl(
    query: str,
    k: int = 3,
    knowledge_base: KnowledgeBase | None = None,
) -> ToolOutcome:
    """检索知识库并返回带来源的片段。

    :param query: 检索问题
    :param k: 返回条数
    :param knowledge_base: 可注入自定义知识库（测试用）
    """
    try:
        if not query or not str(query).strip():
            return ToolOutcome(
                ok=False,
                tool=TOOL_NAME,
                error="检索内容为空，请提供具体的问题或关键词",
                summary="检索内容为空",
            )

        kb = knowledge_base or get_knowledge_base()
        chunks = kb.retrieve(str(query).strip(), k=max(1, int(k)))

        if not chunks:
            stats = kb.stats()
            hint = (
                f"知识库已加载 {stats.get('documents', 0)} 篇文档 / {stats.get('chunks', 0)} 个片段，"
                "但未命中相关内容，请换用更具体的关键词。"
            )
            if stats.get("documents", 0) == 0:
                hint = (
                    f"知识库为空，请把业务文档放入目录：{stats.get('knowledge_dir')}"
                    "（支持 .md / .txt）后重试。"
                )
            return ToolOutcome(
                ok=True,
                tool=TOOL_NAME,
                summary=hint,
                markdown=hint,
                data={"hits": [], "stats": stats},
                degraded=False,
            )

        lines: list[str] = []
        for idx, chunk in enumerate(chunks, 1):
            lines.append(
                f"**[{idx}] 《{chunk.doc_title}》 / {chunk.heading}**（相似度 {chunk.score:.2f}）\n\n"
                f"{chunk.content}"
            )
        markdown = "\n\n---\n\n".join(lines)

        return ToolOutcome(
            ok=True,
            tool=TOOL_NAME,
            summary=f"命中 {len(chunks)} 条知识："
            + "；".join(f"《{c.doc_title}》{c.heading}" for c in chunks[:3]),
            markdown=markdown,
            data={
                "hits": [c.to_dict() for c in chunks],
                "stats": kb.stats(),
            },
        )
    except Exception as exc:  # noqa: BLE001 - 兜底：知识库不可用不能阻断主链路
        logger.exception("query_knowledge 执行失败")
        return ToolOutcome(
            ok=False,
            tool=TOOL_NAME,
            error=f"知识库检索失败：{type(exc).__name__}: {exc}",
            summary="知识库检索失败，已跳过参考资料",
        )


def make_query_knowledge_tool(knowledge_base: KnowledgeBase | None = None, default_k: int = 3) -> Any:
    """构造可绑定给 LangChain Agent 的工具实例。"""

    def _run(query: str, k: int = default_k) -> str:
        outcome = query_knowledge_impl(query, k=k, knowledge_base=knowledge_base)
        return outcome.to_llm_text()

    return make_tool(
        name=TOOL_NAME,
        description=TOOL_DESCRIPTION,
        func=_run,
        args_schema={
            "query": {"type": str, "default": "", "desc": "检索问题或关键词"},
            "k": {"type": int, "default": default_k, "desc": "返回条数，默认 3"},
        },
    )


query_knowledge = make_query_knowledge_tool


def warm_up(knowledge_dir: str | Path | None = None) -> dict[str, Any]:
    """预热：服务启动时调用，提前构建索引并返回统计信息。"""
    try:
        kb = get_knowledge_base(knowledge_dir, reload=True)
        return kb.stats()
    except Exception as exc:  # noqa: BLE001
        logger.warning("知识库预热失败：%s", exc)
        return {"error": str(exc)}
