"""状态机集成测试（FakeLLM，不联网）。"""

from src.agent.graph import AgentGraph, GraphDeps
from src.agent.state import GraphState
from src.retrieval.schema_catalog import SchemaCatalog


def _deps(duckdb_engine, settings, fake_llm):
    catalog = SchemaCatalog(settings.catalog_dir)
    catalog.build_index(duckdb_engine, sample_rows=100)
    return GraphDeps(engine=duckdb_engine, llm=fake_llm, catalog=catalog, settings=settings)


def test_graph_runs_full_query_pipeline(duckdb_engine, settings, fake_llm):
    fake_llm.push(
        '{"intent": "query", "reason": "测试路由", "target_tables": ["sales"], "target_columns": ["brand", "revenue"]}',
        "```sql\nSELECT brand, SUM(revenue) AS total FROM sales GROUP BY brand\n```",
        "### 一、现状\nAlpha 与 Beta 收入领先。",
    )
    deps = _deps(duckdb_engine, settings, fake_llm)
    state = GraphState(question="各品牌总收入是多少", tenant="default")
    AgentGraph(deps).run(state)

    assert state.intent == "query"
    assert state.result is not None
    assert state.result.ok, state.result.error
    assert "GROUP BY" in state.sql.upper()
    assert state.outcomes
    assert state.outcomes[0].ok


def test_graph_knowledge_intent_skips_sql(duckdb_engine, settings, fake_llm):
    fake_llm.push(
        '{"intent": "knowledge", "reason": "口径问题", "target_tables": [], "target_columns": []}',
        "### 一、现状\n净收入口径已说明。",
    )
    deps = _deps(duckdb_engine, settings, fake_llm)
    state = GraphState(question="净收入怎么算", tenant="default")
    AgentGraph(deps).run(state)
    assert state.intent == "knowledge"
    assert state.sql == ""
    assert state.result is None


def test_graph_empty_message_records_error(duckdb_engine, settings, fake_llm):
    deps = _deps(duckdb_engine, settings, fake_llm)
    state = GraphState(question="   ", tenant="default")
    AgentGraph(deps).run(state)
    assert state.errors
