"""NL2SQL 路由、结果表格化、结论降级测试。"""

from src.engines.base import QueryResult
from src.tools.nl2sql import plan_intent, result_to_markdown, rule_based_intent, synthesize


def test_rule_intent_keywords():
    assert rule_based_intent("各品牌收入占比")["intent"] == "compare"
    assert rule_based_intent("近三个月趋势怎么走")["intent"] == "trend"
    assert rule_based_intent("哪里有异常突增")["intent"] == "anomaly"
    assert rule_based_intent("净收入口径怎么算")["intent"] == "knowledge"
    assert rule_based_intent("列出订单明细")["intent"] == "query"


def test_plan_intent_falls_back_without_llm():
    plan = plan_intent(None, "对比两个区域")
    assert plan["intent"] == "compare"


def test_result_markdown_empty_and_error():
    assert "0 行" in result_to_markdown(QueryResult(columns=["a"], rows=[], row_count=0))
    assert "查询失败" in result_to_markdown(QueryResult(error="boom"))


def test_synthesize_fallback_without_llm():
    result = QueryResult(columns=["brand"], rows=[["Alpha"]], row_count=1)
    answer, degraded = synthesize(None, "问题", "query", "SELECT 1", result, "")
    assert degraded
    assert "降级" in answer or "未配置" in answer
