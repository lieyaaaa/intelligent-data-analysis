"""混合检索测试：阈值截断、MMR 去重、关键词与 TF-IDF 通道。"""

from src.retrieval.hybrid import HybridIndex, RetrievalDoc, tokenize


def test_tokenize_mixed_cjk_english():
    tokens = tokenize("Alpha 品牌 收入 revenue")
    assert "alpha" in tokens
    assert "revenue" in tokens
    assert "品牌" in tokens or "品" in tokens


def test_search_returns_relevant_doc():
    docs = [
        RetrievalDoc("1", "收入口径", "净收入扣除退货后的金额，按品牌汇总 revenue", metadata={"tables": ["sales"]}),
        RetrievalDoc("2", "用户分群", "用户按 A/B 分群统计 signup", metadata={"tables": ["users"]}),
    ]
    index = HybridIndex().fit(docs)
    hits = index.search("品牌收入 revenue", k=2, threshold=0.0)
    assert hits
    assert hits[0].doc_id == "1"


def test_threshold_filters_irrelevant():
    docs = [RetrievalDoc("1", "食谱", "番茄炒蛋加盐出锅", metadata={})]
    index = HybridIndex().fit(docs)
    hits = index.search("数据库 SQL 引擎", k=2, threshold=0.5)
    assert hits == []


def test_mmr_prefers_diverse_docs():
    docs = [
        RetrievalDoc("1", "销售明细 A", "revenue brand region sales 订单", metadata={"tables": ["sales"]}),
        RetrievalDoc("2", "销售明细 B", "revenue brand region sales 订单", metadata={"tables": ["sales"]}),
        RetrievalDoc("3", "用户表", "user segment signup 注册", metadata={"tables": ["users"]}),
    ]
    index = HybridIndex().fit(docs)
    hits = index.search("revenue brand", k=2, threshold=0.0, mmr_lambda=0.5)
    assert len(hits) == 2
    assert len({h.doc_id for h in hits}) == 2
