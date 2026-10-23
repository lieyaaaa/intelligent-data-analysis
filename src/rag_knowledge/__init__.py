"""知识库（RAG）：辅助 Text2SQL/Text2Code 的业务文档检索。

目录约定::

    src/rag_knowledge/
        __init__.py
        loader.py          # 文档加载与切块
        vectorstore.py     # 向量化与相似度检索（TF-IDF 兜底）
        docs/              # 业务方投放的原始文档（.md/.txt）
            业务规章制度.md
            数据库表结构说明书.md

对外主入口：``get_knowledge_base()`` 与 ``retrieve(query, k)``。
"""

from src.rag_knowledge.loader import Chunk, Document, KnowledgeBase, get_knowledge_base, split_markdown
from src.rag_knowledge.vectorstore import SimpleVectorIndex, build_index, tokenize

__all__ = [
    "Chunk",
    "Document",
    "KnowledgeBase",
    "get_knowledge_base",
    "split_markdown",
    "SimpleVectorIndex",
    "build_index",
    "tokenize",
]
