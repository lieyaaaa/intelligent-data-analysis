"""知识库文档加载与切块。

支持从 ``docs/`` 目录批量加载 ``.md`` / ``.txt``，按 Markdown 标题层级切块，
并保留「所属文档 / 标题路径」作为检索结果的可追溯来源。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from src.rag_knowledge.vectorstore import SimpleVectorIndex, build_index, describe

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt"}

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Document:
    doc_id: str
    title: str
    source: str
    content: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "source": self.source,
            "chars": len(self.content),
        }


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    heading: str
    content: str
    source: str = ""
    score: float = 0.0
    order: int = 0

    def to_dict(self, with_score: bool = True) -> dict[str, Any]:
        data = {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "doc_title": self.doc_title,
            "heading": self.heading,
            "content": self.content,
            "source": self.source,
            "order": self.order,
        }
        if with_score:
            data["score"] = round(self.score, 4)
        return data


def split_markdown(
    text: str,
    doc_id: str = "doc",
    doc_title: str = "",
    source: str = "",
    max_chars: int = 800,
) -> list[Chunk]:
    """按 Markdown 标题切块；超长小节再按段落二次切分。

    :param max_chars: 单块最大字符数，超过则按空行切段并重新打包
    """
    if not text or not text.strip():
        return []

    lines = text.splitlines()
    blocks: list[tuple[str, list[str]]] = []
    current_heading = doc_title or Path(source).stem or "正文"
    current_lines: list[str] = []
    heading_stack: list[tuple[int, str]] = []

    for line in lines:
        match = _HEADING.match(line.strip())
        if match:
            # 收尾上一块
            if current_lines and any(ln.strip() for ln in current_lines):
                blocks.append((current_heading, current_lines))
            current_lines = []
            level = len(match.group(1))
            title = match.group(2).strip()
            heading_stack = [h for h in heading_stack if h[0] < level]
            heading_stack.append((level, title))
            current_heading = " > ".join(h[1] for h in heading_stack)
        else:
            current_lines.append(line)

    if current_lines and any(ln.strip() for ln in current_lines):
        blocks.append((current_heading, current_lines))

    chunks: list[Chunk] = []
    for heading, body_lines in blocks:
        body = "\n".join(body_lines).strip()
        if not body:
            continue
        for piece_index, piece in enumerate(_pack(body, max_chars)):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}#{len(chunks)}",
                    doc_id=doc_id,
                    doc_title=doc_title,
                    heading=heading,
                    content=piece,
                    source=source,
                    order=len(chunks),
                )
            )
            if piece_index > 0:
                chunks[-1].heading = f"{heading}（续）"
    return chunks


def _pack(text: str, max_chars: int) -> list[str]:
    """把长文本按段落打包成不超过 max_chars 的片段。"""
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    packed: list[str] = []
    buffer = ""
    for para in paragraphs:
        if not buffer:
            buffer = para
        elif len(buffer) + len(para) + 2 <= max_chars:
            buffer = f"{buffer}\n\n{para}"
        else:
            packed.append(buffer)
            buffer = para
    if buffer:
        packed.append(buffer)

    # 单个段落仍超限时，硬切
    result: list[str] = []
    for piece in packed:
        if len(piece) <= max_chars:
            result.append(piece)
        else:
            result.extend(piece[i : i + max_chars] for i in range(0, len(piece), max_chars))
    return result or [text[:max_chars]]


class KnowledgeBase:
    """知识库门面：加载 → 切块 → 建索引 → 检索。"""

    def __init__(self, knowledge_dir: str | Path, retriever: str = "auto", top_k: int = 3) -> None:
        self.knowledge_dir = Path(knowledge_dir)
        self.retriever = retriever
        self.top_k = top_k
        self.documents: list[Document] = []
        self.chunks: list[Chunk] = []
        self.index: SimpleVectorIndex | None = None
        self.loaded: bool = False
        self.last_error: str = ""

    # ------------------------------------------------------------------
    def load(self, force: bool = False) -> "KnowledgeBase":
        """扫描目录并构建索引（幂等，可反复调用）。"""
        if self.loaded and not force:
            return self

        self.documents = []
        self.chunks = []

        try:
            files = self._discover()
        except OSError as exc:
            self.last_error = f"知识库目录读取失败：{exc}"
            logger.warning(self.last_error)
            files = []

        for path in files:
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                try:
                    text = path.read_text(encoding="gb18030")
                except (UnicodeDecodeError, OSError) as exc:
                    self.last_error = f"文件编码无法识别：{path.name}（{exc}）"
                    logger.warning(self.last_error)
                    continue
            except OSError as exc:
                self.last_error = f"文件读取失败：{path.name}（{exc}）"
                logger.warning(self.last_error)
                continue

            doc_id = path.stem
            title = self._extract_title(text) or path.stem
            relative = str(path.relative_to(self.knowledge_dir)) if self.knowledge_dir in path.parents else path.name
            self.documents.append(
                Document(doc_id=doc_id, title=title, source=relative, content=text)
            )
            self.chunks.extend(split_markdown(text, doc_id=doc_id, doc_title=title, source=relative))

        if self.chunks:
            try:
                self.index = build_index(
                    [c.content for c in self.chunks], use_embedding=self.retriever
                )
            except Exception as exc:  # noqa: BLE001 - 建索引失败退化为关键词检索
                self.last_error = f"索引构建失败，退化为关键词检索：{exc}"
                logger.warning(self.last_error)
                self.index = None

        self.loaded = True
        return self

    # ------------------------------------------------------------------
    def _discover(self) -> list[Path]:
        if not self.knowledge_dir.exists():
            self.last_error = f"知识库目录不存在：{self.knowledge_dir}"
            return []
        return sorted(
            p
            for p in self.knowledge_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
        )

    @staticmethod
    def _extract_title(text: str) -> str:
        for line in text.splitlines():
            match = _HEADING.match(line.strip())
            if match:
                return match.group(2).strip()
        return ""

    # ------------------------------------------------------------------
    def retrieve(self, query: str, k: int | None = None) -> list[Chunk]:
        """检索 TopK 相关片段。任何异常都返回空列表，绝不抛给调用方。"""
        try:
            self.load()
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            return []

        top_k = k or self.top_k
        if not self.chunks:
            return []

        hits: list[tuple[int, float]] = []
        if self.index is not None:
            try:
                hits = self.index.search(query, top_k)
            except Exception as exc:  # noqa: BLE001
                self.last_error = f"向量检索失败，退化为关键词检索：{exc}"
                hits = []
        if not hits:
            hits = self._keyword_search(query, top_k)

        results: list[Chunk] = []
        for idx, score in hits:
            if 0 <= idx < len(self.chunks):
                chunk = self.chunks[idx]
                results.append(
                    Chunk(
                        chunk_id=chunk.chunk_id,
                        doc_id=chunk.doc_id,
                        doc_title=chunk.doc_title,
                        heading=chunk.heading,
                        content=chunk.content,
                        source=chunk.source,
                        score=score,
                        order=chunk.order,
                    )
                )
        return results

    def _keyword_search(self, query: str, k: int) -> list[tuple[int, float]]:
        """兜底检索：统计查询字符在片段中的命中次数。"""
        from src.rag_knowledge.vectorstore import tokenize

        query_tokens = set(tokenize(query))
        if not query_tokens:
            return []
        scored: list[tuple[int, float]] = []
        for idx, chunk in enumerate(self.chunks):
            tokens = tokenize(chunk.content)
            if not tokens:
                continue
            overlap = sum(1 for t in tokens if t in query_tokens)
            if overlap:
                scored.append((idx, overlap / (len(tokens) ** 0.5)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]

    # ------------------------------------------------------------------
    def as_context(self, query: str, k: int | None = None, max_chars: int = 2500) -> str:
        """把检索结果渲染成可直接塞进 prompt 的文本块。"""
        chunks = self.retrieve(query, k)
        if not chunks:
            return "（知识库未命中相关内容）"
        parts: list[str] = []
        for i, chunk in enumerate(chunks, 1):
            parts.append(
                f"[{i}] 来源《{chunk.doc_title}》/{chunk.heading}（相似度 {chunk.score:.2f}）\n{chunk.content}"
            )
        text = "\n\n".join(parts)
        return text[:max_chars]

    def stats(self) -> dict[str, Any]:
        self.load()
        info: dict[str, Any] = {
            "knowledge_dir": str(self.knowledge_dir),
            "documents": len(self.documents),
            "chunks": len(self.chunks),
            "retriever": self.retriever,
            "last_error": self.last_error,
        }
        if self.index is not None:
            info.update(describe(self.index))
        else:
            info["mode"] = "keyword-fallback"
        return info

    def list_documents(self) -> list[dict[str, Any]]:
        self.load()
        return [d.to_dict() for d in self.documents]

    def iter_chunks(self) -> Iterable[Chunk]:
        self.load()
        return iter(self.chunks)


_kb: KnowledgeBase | None = None


def get_knowledge_base(knowledge_dir: str | Path | None = None, reload: bool = False) -> KnowledgeBase:
    """全局单例知识库。"""
    global _kb
    if _kb is None or reload:
        from src.config import get_settings

        settings = get_settings()
        _kb = KnowledgeBase(
            knowledge_dir or settings.knowledge_dir,
            retriever=settings.rag_retriever,
            top_k=settings.rag_top_k,
        )
    return _kb
