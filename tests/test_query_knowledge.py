"""query_knowledge 工具 + RAG 检索层的单元测试。"""

from __future__ import annotations

from src.rag_knowledge.loader import KnowledgeBase, split_markdown
from src.rag_knowledge.vectorstore import SimpleVectorIndex, build_index, tokenize
from src.tools.query_knowledge import make_query_knowledge_tool, query_knowledge_impl


def _make_kb(tmp_path, docs: dict[str, str]) -> KnowledgeBase:
    folder = tmp_path / "kb"
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in docs.items():
        (folder / name).write_text(content, encoding="utf-8")
    return KnowledgeBase(folder, retriever="tfidf", top_k=3)


# ----------------------------------------------------------------------
# 检索层
# ----------------------------------------------------------------------
def test_tokenize_中英混排():
    tokens = tokenize("销售额 GMV 为 1000 元")
    assert "gmv" in tokens
    assert "1000" in tokens
    assert "销售" in tokens  # 二元组
    assert tokenize("") == []


def test_split_markdown_按标题切块():
    text = "# 标题一\n\n内容一\n\n## 子标题\n\n内容二\n\n# 标题二\n\n内容三"
    chunks = split_markdown(text, doc_id="d", doc_title="文档")
    assert len(chunks) == 3
    assert chunks[0].heading == "标题一"
    assert chunks[1].heading == "标题一 > 子标题"
    assert chunks[2].heading == "标题二"


def test_split_markdown_超长小节二次切分():
    text = "# 长文\n\n" + "\n\n".join(f"第{i}段内容" * 30 for i in range(20))
    chunks = split_markdown(text, doc_id="d", doc_title="文档", max_chars=300)
    assert len(chunks) > 1
    assert all(len(c.content) <= 320 for c in chunks)


def test_split_markdown_空文本():
    assert split_markdown("") == []
    assert split_markdown("   \n  ") == []


def test_vector_index_检索命中():
    corpus = ["销售额的计算口径是订单金额减去退款", "库存周转率按 365 天计算", "客户复购率的定义"]
    index = build_index(corpus, use_embedding="tfidf")
    hits = index.search("销售额怎么算", k=1)
    assert hits
    assert hits[0][0] == 0
    assert hits[0][1] > 0


def test_vector_index_空语料():
    index = SimpleVectorIndex().fit([])
    assert index.search("随便", k=3) == []


def test_vector_index_未登录词不报错():
    index = build_index(["销售额口径"], use_embedding="tfidf")
    assert index.search("zzz完全无关词zzz", k=3) == []


# ----------------------------------------------------------------------
# 工具正常路径
# ----------------------------------------------------------------------
def test_query_knowledge_命中真实知识库(settings_env):
    outcome = query_knowledge_impl("客单价怎么计算", k=2)
    assert outcome.ok
    assert outcome.data["hits"]
    assert "客单价" in outcome.markdown
    assert outcome.data["stats"]["documents"] >= 2


def test_query_knowledge_业务别名映射(settings_env):
    outcome = query_knowledge_impl("进价 映射到哪个字段", k=3)
    assert outcome.ok
    assert outcome.data["hits"]


def test_query_knowledge_k参数生效(settings_env):
    outcome = query_knowledge_impl("异常判定规则", k=1)
    assert outcome.ok
    assert len(outcome.data["hits"]) <= 1


def test_query_knowledge_自定义知识库(tmp_path):
    kb = _make_kb(
        tmp_path,
        {"制度.md": "# 促销制度\n\n## 折扣\n\n大促期间折扣率不得低于 5 折。"},
    )
    outcome = query_knowledge_impl("大促折扣限制", k=1, knowledge_base=kb)
    assert outcome.ok
    assert outcome.data["hits"]
    assert "5 折" in outcome.markdown


# ----------------------------------------------------------------------
# 工具异常 / 边界路径
# ----------------------------------------------------------------------
def test_query_knowledge_空查询(settings_env):
    outcome = query_knowledge_impl("   ")
    assert outcome.ok is False
    assert "检索内容为空" in outcome.error


def test_query_knowledge_空知识库给出提示(tmp_path):
    kb = _make_kb(tmp_path, {})
    outcome = query_knowledge_impl("任意问题", knowledge_base=kb)
    assert outcome.ok
    assert outcome.data["hits"] == []
    assert "知识库为空" in outcome.summary


def test_query_knowledge_目录不存在不抛异常(tmp_path):
    kb = KnowledgeBase(tmp_path / "不存在的目录")
    outcome = query_knowledge_impl("任意问题", knowledge_base=kb)
    assert outcome.ok
    assert outcome.data["hits"] == []
    assert "知识库为空" in outcome.summary


def test_query_knowledge_未命中给关键词提示(tmp_path):
    kb = _make_kb(tmp_path, {"a.md": "# 甲\n\n关于甲的内容"})
    outcome = query_knowledge_impl("zzz完全不相干的词汇zzz", knowledge_base=kb)
    assert outcome.ok
    assert outcome.data["hits"] == []
    assert "未命中" in outcome.summary


def test_make_query_knowledge_tool_可构造(settings_env):
    tool = make_query_knowledge_tool()
    assert tool.name == "query_knowledge"
    text = tool.invoke({"query": "客单价怎么算", "k": 2})
    assert "query_knowledge" in text


def test_knowledge_base_stats(settings_env):
    from src.rag_knowledge.loader import get_knowledge_base

    kb = get_knowledge_base()
    stats = kb.stats()
    assert stats["documents"] >= 2
    assert stats["chunks"] > 0
    assert stats["mode"] in {"tfidf", "embedding", "keyword-fallback"}
    assert kb.list_documents()
