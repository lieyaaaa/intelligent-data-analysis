"""知识库文档加载、重叠切块与混合检索。

修复旧版缺陷：
- D-06 相似度阈值：低于阈值判为「未收录」，不硬答；
- D-15 MMR 去重，避免 top3 坍塌到同一文档；
- D-16 切块带重叠，避免表格行在 800 字处被硬切断。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from src.config import get_settings
from src.retrieval.hybrid import HybridIndex, RetrievalDoc, tokenize

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt"}
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    heading: str
    content: str
    source: str = ""
    score: float = 0.0


def _pack_with_overlap(text: str, max_chars: int = 800, overlap: int = 100) -> list[str]:
    """按段落打包，块之间保留 ``overlap`` 字符重叠。"""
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
            # 重叠：取上一块尾部片段拼到新块开头
            tail = buffer[-overlap:] if len(buffer) > overlap else buffer
            buffer = f"{tail}\n\n{para}"
    if buffer:
        packed.append(buffer)
    result: list[str] = []
    for piece in packed:
        if len(piece) <= max_chars:
            result.append(piece)
        else:
            for i in range(0, len(piece), max_chars - overlap):
                result.append(piece[i : i + max_chars])
    return result or [text[:max_chars]]


def split_markdown(
    text: str,
    doc_id: str = "doc",
    doc_title: str = "",
    source: str = "",
    max_chars: int = 800,
) -> list[Chunk]:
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
        for piece in _pack_with_overlap(body, max_chars):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}#{len(chunks)}",
                    doc_id=doc_id,
                    doc_title=doc_title,
                    heading=heading,
                    content=piece,
                    source=source,
                )
            )
    return chunks


class KnowledgeBase:
    """知识库门面：加载 → 重叠切块 → 混合索引 → 阈值检索。"""

    def __init__(self, knowledge_dir: str | Path, top_k: int = 3, threshold: float = 0.08) -> None:
        self.knowledge_dir = Path(knowledge_dir)
        self.top_k = top_k
        self.threshold = threshold
        self.documents: list[dict[str, Any]] = []
        self.chunks: list[Chunk] = []
        self.index: HybridIndex | None = None
        self.loaded = False
        self.last_error = ""

    def load(self, force: bool = False) -> "KnowledgeBase":
        if self.loaded and not force:
            return self
        self.documents, self.chunks = [], []
        files: list[Path] = []
        if self.knowledge_dir.exists():
            files = sorted(p for p in self.knowledge_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)
        else:
            self.last_error = f"知识库目录不存在：{self.knowledge_dir}"

        for path in files:
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                try:
                    text = path.read_text(encoding="gb18030")
                except (UnicodeDecodeError, OSError) as exc:
                    self.last_error = f"编码无法识别：{path.name}（{exc}）"
                    continue
            except OSError as exc:
                self.last_error = f"读取失败：{path.name}（{exc}）"
                continue
            doc_id = path.stem
            title = next((m.group(2) for ln in text.splitlines() if (m := _HEADING.match(ln.strip()))), doc_id)
            relative = str(path.relative_to(self.knowledge_dir)) if self.knowledge_dir in path.parents else path.name
            self.documents.append({"doc_id": doc_id, "title": title, "source": relative, "chars": len(text)})
            self.chunks.extend(split_markdown(text, doc_id=doc_id, doc_title=title, source=relative))

        if self.chunks:
            docs = [
                RetrievalDoc(
                    doc_id=c.chunk_id,
                    title=c.doc_title,
                    content=c.content,
                    source=c.source,
                    heading=c.heading,
                    metadata={"doc_id": c.doc_id, "heading": c.heading},
                )
                for c in self.chunks
            ]
            self.index = HybridIndex().fit(docs)
        self.loaded = True
        return self

    def retrieve(self, query: str, k: int | None = None) -> list[Chunk]:
        self.load()
        if self.index is None:
            return []
        hits = self.index.search(query, k=k or self.top_k, threshold=self.threshold)
        results: list[Chunk] = []
        for doc in hits:
            chunk = next((c for c in self.chunks if c.chunk_id == doc.doc_id), None)
            if chunk:
                chunk.score = doc.score
                results.append(chunk)
        return results

    def as_context(self, query: str, k: int | None = None, max_chars: int = 2500) -> str:
        chunks = self.retrieve(query, k)
        if not chunks:
            return "（知识库未收录相关内容）"
        parts = [f"[{i + 1}] 来源《{c.doc_title}》/{c.heading}（相关度 {c.score:.2f}）\n{c.content}" for i, c in enumerate(chunks)]
        return "\n\n".join(parts)[:max_chars]

    def stats(self) -> dict[str, Any]:
        self.load()
        return {
            "knowledge_dir": str(self.knowledge_dir),
            "documents": len(self.documents),
            "chunks": len(self.chunks),
            "threshold": self.threshold,
            "last_error": self.last_error,
        }

    def list_documents(self) -> list[dict[str, Any]]:
        self.load()
        return self.documents


_kb: KnowledgeBase | None = None


def get_knowledge_base(knowledge_dir: str | Path | None = None, reload: bool = False) -> KnowledgeBase:
    global _kb
    if _kb is None or reload:
        settings = get_settings()
        _kb = KnowledgeBase(
            knowledge_dir or settings.knowledge_dir,
            top_k=settings.rag_top_k,
            threshold=settings.rag_threshold,
        )
    return _kb


def warm_up() -> dict[str, Any]:
    """启动预热；返回统计信息。"""
    kb = get_knowledge_base()
    kb.load(force=True)
    return kb.stats()
