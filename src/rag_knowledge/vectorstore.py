"""轻量向量索引：字符 n-gram TF-IDF + 余弦相似度。

为什么不用 FAISS/Chroma：
- 知识库规模很小（业务规章 + 表结构说明书，通常几十个 chunk），
  自实现 TF-IDF 的检索质量足够，且**零额外依赖、零下载、离线可跑、可单测**。
- 如果配置了 OpenAI Key，``build_index`` 会尝试走真实 Embedding；
  失败自动回退到 TF-IDF，保证「永不因为向量服务挂掉而不可用」。

中文分词没有引入 jieba，改用「汉字字符二元组（bi-gram）+ 英文/数字词」
的方式构造特征，对短查询的业务术语召回效果稳定。
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_WORD = re.compile(r"[a-zA-Z0-9_]+")


def tokenize(text: str) -> list[str]:
    """面向中英混排的轻量分词：英文/数字按词，中文按字符二元组。"""
    if not text:
        return []
    lowered = text.lower()
    tokens: list[str] = _WORD.findall(lowered)
    for run in _CJK_RUN.findall(lowered):
        if len(run) == 1:
            tokens.append(run)
            continue
        tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
        tokens.append(run)  # 整段也作为一个特征，提升长术语命中权重
    return tokens


class SimpleVectorIndex:
    """TF-IDF 向量索引 + 余弦相似度检索。纯 numpy 实现。"""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0, dtype=np.float32)
        self.matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.n_docs: int = 0
        self._external_embeddings: np.ndarray | None = None

    # ------------------------------------------------------------------
    @staticmethod
    def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
        if matrix.size == 0:
            return matrix
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    def fit(self, corpus: Sequence[str]) -> "SimpleVectorIndex":
        """在语料上统计词表与 IDF。"""
        tokenized = [tokenize(doc) for doc in corpus]
        self.n_docs = len(tokenized)

        df_counter: Counter[str] = Counter()
        for tokens in tokenized:
            df_counter.update(set(tokens))

        # 词表：语料里出现过的所有 token
        self.vocab = {term: idx for idx, term in enumerate(sorted(df_counter))}
        size = len(self.vocab)
        self.idf = np.zeros(size, dtype=np.float32)
        for term, idx in self.vocab.items():
            df = df_counter[term]
            # 平滑 IDF，避免除零与极端权重
            self.idf[idx] = math.log((1 + self.n_docs) / (1 + df)) + 1.0

        self.matrix = self.transform(corpus)
        return self

    def transform(self, corpus: Sequence[str]) -> np.ndarray:
        """把文本转成 TF-IDF 向量（L2 归一化）。未在词表内的 token 直接忽略。"""
        size = len(self.vocab)
        if size == 0:
            return np.zeros((len(corpus), 0), dtype=np.float32)

        rows: list[np.ndarray] = []
        for doc in corpus:
            tokens = [t for t in tokenize(doc) if t in self.vocab]
            vector = np.zeros(size, dtype=np.float32)
            if tokens:
                counts = Counter(tokens)
                length = len(tokens)
                for term, count in counts.items():
                    vector[self.vocab[term]] = (count / length) * self.idf[self.vocab[term]]
            rows.append(vector)
        return self._l2_normalize(np.vstack(rows))

    # ------------------------------------------------------------------
    def attach_embeddings(self, embeddings: np.ndarray) -> None:
        """接入外部（真实模型）Embedding，检索时优先使用。"""
        if embeddings is None or embeddings.size == 0:
            return
        self._external_embeddings = self._l2_normalize(np.asarray(embeddings, dtype=np.float32))

    def search(self, query: str, k: int = 3) -> list[tuple[int, float]]:
        """返回 [(chunk_index, score), ...]，按分数降序。"""
        if self.n_docs == 0:
            return []

        if self._external_embeddings is not None:
            query_vec = _embed_query(query)
            if query_vec is not None:
                scores = self._external_embeddings @ query_vec
                order = np.argsort(-scores)[:k]
                return [(int(i), float(scores[i])) for i in order]

        if self.matrix.size == 0:
            return []
        query_vector = self.transform([query])
        if query_vector.size == 0:
            return []
        scores = (self.matrix @ query_vector[0]).ravel()
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]


def _embed_query(query: str) -> np.ndarray | None:
    """可选：用 OpenAI Embedding 编码查询。失败返回 None（自动回落 TF-IDF）。"""
    try:
        from src.config import get_settings

        settings = get_settings()
        if not settings.openai_api_key:
            return None
        import requests

        response = requests.post(
            settings.openai_base_url.rstrip("/") + "/embeddings",
            headers={
                "Authorization": f"Bearer {settings.openai_api_key}",
                "Content-Type": "application/json",
            },
            json={"model": "text-embedding-3-small", "input": [query]},
            timeout=20,
        )
        response.raise_for_status()
        vector = np.asarray(response.json()["data"][0]["embedding"], dtype=np.float32)
        norm = float(np.linalg.norm(vector)) or 1.0
        return vector / norm
    except Exception as exc:  # noqa: BLE001 - 任何异常都回落
        logger.debug("Embedding 查询失败，回落 TF-IDF：%s", exc)
        return None


def build_index(corpus: Sequence[str], use_embedding: str = "auto") -> SimpleVectorIndex:
    """构建索引。

    :param use_embedding: auto | embedding | tfidf
    """
    index = SimpleVectorIndex().fit(corpus)
    if use_embedding == "tfidf" or not corpus:
        return index
    if use_embedding in ("auto", "embedding"):
        embeddings = _embed_corpus(corpus)
        if embeddings is not None:
            index.attach_embeddings(embeddings)
    return index


def _embed_corpus(corpus: Sequence[str]) -> np.ndarray | None:
    """可选：批量 Embedding。任何异常都返回 None（回落 TF-IDF）。"""
    try:
        from src.config import get_settings

        settings = get_settings()
        if not settings.openai_api_key:
            return None
        import requests

        response = requests.post(
            settings.openai_base_url.rstrip("/") + "/embeddings",
            headers={
                "Authorization": f"Bearer {settings.openai_api_key}",
                "Content-Type": "application/json",
            },
            json={"model": "text-embedding-3-small", "input": list(corpus)},
            timeout=30,
        )
        response.raise_for_status()
        rows = response.json()["data"]
        vectors = [row["embedding"] for row in sorted(rows, key=lambda r: r["index"])]
        return np.asarray(vectors, dtype=np.float32)
    except Exception as exc:  # noqa: BLE001
        logger.debug("批量 Embedding 失败，回落 TF-IDF：%s", exc)
        return None


def cosine_topk(query_vec: np.ndarray, matrix: np.ndarray, k: int) -> list[tuple[int, float]]:
    """通用余弦 TopK（供外部复用/测试）。"""
    if matrix.size == 0 or query_vec.size == 0:
        return []
    scores = matrix @ query_vec
    order = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i])) for i in order]


def describe(index: SimpleVectorIndex) -> dict[str, Any]:
    return {
        "n_chunks": index.n_docs,
        "vocab_size": len(index.vocab),
        "mode": "embedding" if index._external_embeddings is not None else "tfidf",  # noqa: SLF001
    }
