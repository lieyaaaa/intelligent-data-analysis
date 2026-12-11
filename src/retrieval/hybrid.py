"""零依赖混合检索：关键词命中 + 中文 bi-gram TF-IDF + 元数据过滤 + MMR 去重。

对标 Shopkeeper-agent 的混合检索思路，但不引入向量模型权重（按确认的取舍）：
- **关键词通道**：查询词在文档中的字面命中（表名/列名/别名/英文术语权重更高）；
- **TF-IDF 通道**：英文/数字按词、中文按二元组，余弦相似度；
- **元数据过滤**：按表名/列名/标签先收敛候选；
- **MMR 重排**：避免 TopK 全部坍塌到同一文档/同一表（修旧版 D-15）；
- **阈值截断**：低于 ``rag_threshold`` 的结果判为「知识库未收录」（修旧版 D-06）。

Embedding 通道为可插拔预留：``attach_embeddings`` 接口已留位，默认不启用。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

_CJK_RUN = re.compile(r"[一-鿿]+")
_WORD = re.compile(r"[a-zA-Z0-9_]+")


def tokenize(text: str) -> list[str]:
    """中英混排轻量分词：英文/数字按词，中文按二元组 + 整段特征。"""
    if not text:
        return []
    lowered = text.lower()
    tokens = _WORD.findall(lowered)
    for run in _CJK_RUN.findall(lowered):
        if len(run) == 1:
            tokens.append(run)
            continue
        tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
        tokens.append(run)
    return tokens


@dataclass
class RetrievalDoc:
    doc_id: str
    title: str
    content: str
    source: str = ""
    heading: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0
    score_breakdown: dict[str, float] = field(default_factory=dict)


class HybridIndex:
    """混合检索索引（纯 numpy，离线可跑）。"""

    def __init__(self, tfidf_weight: float = 0.6, keyword_weight: float = 0.4) -> None:
        self.docs: list[RetrievalDoc] = []
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0, dtype=np.float32)
        self.matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.tfidf_weight = tfidf_weight
        self.keyword_weight = keyword_weight
        self._embeddings: np.ndarray | None = None

    # ------------------------------------------------------------------
    def fit(self, docs: Sequence[RetrievalDoc]) -> "HybridIndex":
        self.docs = list(docs)
        tokenized = [tokenize(f"{d.title} {d.content} {d.heading}") for d in self.docs]
        df_counter: Counter[str] = Counter()
        for tokens in tokenized:
            df_counter.update(set(tokens))
        self.vocab = {term: idx for idx, term in enumerate(sorted(df_counter))}
        size = len(self.vocab)
        self.idf = np.zeros(size, dtype=np.float32)
        for term, idx in self.vocab.items():
            self.idf[idx] = math.log((1 + len(tokenized)) / (1 + df_counter[term])) + 1.0
        self.matrix = self._transform(tokenized)
        return self

    def _transform(self, tokenized: Sequence[list[str]]) -> np.ndarray:
        size = len(self.vocab)
        if size == 0:
            return np.zeros((len(tokenized), 0), dtype=np.float32)
        rows: list[np.ndarray] = []
        for tokens in tokenized:
            vector = np.zeros(size, dtype=np.float32)
            if tokens:
                counts = Counter(tokens)
                length = len(tokens)
                for term, count in counts.items():
                    if term in self.vocab:
                        vector[self.vocab[term]] = (count / length) * self.idf[self.vocab[term]]
            rows.append(vector)
        matrix = np.vstack(rows) if rows else np.zeros((0, size), dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    # ------------------------------------------------------------------
    def _keyword_scores(self, query: str) -> np.ndarray:
        """字面命中：查询 token 在文档中的覆盖率；元数据命中额外加权。"""
        query_tokens = set(tokenize(query))
        if not query_tokens:
            return np.zeros(len(self.docs), dtype=np.float32)
        scores: list[float] = []
        for doc in self.docs:
            doc_tokens = set(tokenize(f"{doc.title} {doc.content} {doc.heading}"))
            meta_blob = " ".join(str(v) for v in doc.metadata.values())
            meta_tokens = set(tokenize(meta_blob))
            overlap = len(query_tokens & doc_tokens)
            meta_overlap = len(query_tokens & meta_tokens)
            coverage = overlap / max(1, len(query_tokens))
            scores.append(min(1.0, coverage + 0.3 * meta_overlap / max(1, len(query_tokens))))
        return np.asarray(scores, dtype=np.float32)

    def _tfidf_scores(self, query: str) -> np.ndarray:
        if self.matrix.size == 0:
            return np.zeros(len(self.docs), dtype=np.float32)
        q_vec = self._transform([tokenize(query)])
        if q_vec.size == 0:
            return np.zeros(len(self.docs), dtype=np.float32)
        return (self.matrix @ q_vec[0]).ravel()

    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        k: int = 5,
        threshold: float = 0.08,
        metadata_filter: dict[str, Any] | None = None,
        mmr_lambda: float = 0.7,
    ) -> list[RetrievalDoc]:
        """混合打分 + MMR 重排 + 阈值截断。"""
        if not self.docs:
            return []

        tfidf = self._tfidf_scores(query)
        keyword = self._keyword_scores(query)
        combined = self.tfidf_weight * tfidf + self.keyword_weight * keyword

        # 元数据过滤：命中要求的表/列时保留，不匹配则降权而不是直接剔除（容错）
        if metadata_filter:
            combined = self._apply_metadata(combined, metadata_filter)

        # 阈值截断
        order = np.argsort(-combined)
        candidates = [i for i in order if combined[i] >= threshold]
        if not candidates:
            return []

        selected = self._mmr(candidates, combined, query, k, mmr_lambda)
        results: list[RetrievalDoc] = []
        for idx in selected:
            doc = self.docs[idx]
            doc.score = round(float(combined[idx]), 4)
            doc.score_breakdown = {
                "tfidf": round(float(tfidf[idx]), 4),
                "keyword": round(float(keyword[idx]), 4),
            }
            results.append(doc)
        return results

    def _apply_metadata(self, scores: np.ndarray, metadata_filter: dict[str, Any]) -> np.ndarray:
        boosted = scores.copy()
        for idx, doc in enumerate(self.docs):
            meta = doc.metadata
            for key, wanted in metadata_filter.items():
                if wanted and key in meta:
                    values = meta[key] if isinstance(meta[key], list) else [meta[key]]
                    if any(str(w).lower() in str(v).lower() for v in values for w in [wanted]):
                        boosted[idx] += 0.1
        return boosted

    def _mmr(
        self,
        candidates: list[int],
        scores: np.ndarray,
        query: str,
        k: int,
        lambda_: float,
    ) -> list[int]:
        """Maximal Marginal Relevance：相关性与多样性折中，避免同文档坍塌。"""
        if len(candidates) <= k:
            return candidates
        selected: list[int] = []
        remaining = list(candidates)
        query_tokens = set(tokenize(query))
        while remaining and len(selected) < k:
            best_idx, best_score = None, -1.0
            for idx in remaining:
                relevance = float(scores[idx])
                diversity = 0.0
                if selected:
                    doc_tokens = set(tokenize(self.docs[idx].content))
                    sims = []
                    for sel in selected:
                        sel_tokens = set(tokenize(self.docs[sel].content))
                        union = doc_tokens | sel_tokens
                        sim = len(doc_tokens & sel_tokens) / len(union) if union else 0.0
                        sims.append(sim)
                    diversity = max(sims)
                mmr = lambda_ * relevance - (1 - lambda_) * diversity
                if mmr > best_score:
                    best_score, best_idx = mmr, idx
            if best_idx is None:
                break
            selected.append(best_idx)
            remaining.remove(best_idx)
        return selected

    # 预留：接入外部 Embedding 后可在 search 中叠加向量通道
    def attach_embeddings(self, embeddings: np.ndarray) -> None:
        if embeddings is None or embeddings.size == 0:
            return
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._embeddings = embeddings / norms
