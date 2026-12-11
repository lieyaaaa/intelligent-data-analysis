"""知识问答工具：走混合检索 + 阈值截断 + 来源引用。"""

from __future__ import annotations

import logging
from typing import Any

from src.rag_knowledge.loader import get_knowledge_base
from src.tools.base import ToolOutcome

logger = logging.getLogger(__name__)
TOOL_DESCRIPTION = "检索业务规章、指标口径与表结构说明书，返回带来源的片段"


def knowledge_impl(question: str, k: int | None = None) -> ToolOutcome:
    try:
        kb = get_knowledge_base()
        context = kb.as_context(question, k=k)
        if context.startswith("（知识库未收录"):
            return ToolOutcome(ok=True, tool="query_knowledge", summary="知识库未收录相关内容", markdown=context, degraded=True)
        chunks = kb.retrieve(question, k)
        sources = sorted({f"《{c.doc_title}》" for c in chunks})
        return ToolOutcome(
            ok=True,
            tool="query_knowledge",
            summary=f"命中 {len(chunks)} 个片段",
            markdown=context,
            data={"sources": sources, "chunks": len(chunks)},
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("知识检索失败：%s", exc)
        return ToolOutcome(ok=False, tool="query_knowledge", error=f"知识检索失败：{exc}")
