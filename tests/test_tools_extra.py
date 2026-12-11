"""异常检测、知识检索、剖析工具注册表补充测试。"""

from src.engines.base import QueryResult
from src.tools.anomaly import anomaly_impl
from src.tools.default_registry import build_default_registry
from src.tools.knowledge import knowledge_impl


def test_anomaly_detects_outlier():
    rows = [[i] for i in [10, 11, 9, 10, 12, 11, 10, 9, 12, 11, 10, 100]]
    result = QueryResult(columns=["v"], rows=rows, row_count=len(rows))
    outcome = anomaly_impl(result, method="iqr")
    assert outcome.ok
    assert outcome.data["anomalies"]


def test_anomaly_small_sample_skips():
    result = QueryResult(columns=["v"], rows=[[1], [2]], row_count=2)
    outcome = anomaly_impl(result)
    assert outcome.ok
    assert "样本" in outcome.summary


def test_knowledge_empty_directory_degrades(tmp_path, settings):
    outcome = knowledge_impl("任意问题")
    # 空目录/未收录时降级返回，不抛异常
    assert outcome.ok


def test_registry_profile_handler(duckdb_engine):
    registry = build_default_registry()
    outcome = registry.call("profile_table", {"table": "sales"}, {"engine": duckdb_engine})
    assert outcome.ok
    assert "sales" in outcome.markdown
