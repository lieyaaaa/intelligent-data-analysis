"""评测集加载与指标测试。"""

from src.eval.metrics import compare_results
from src.eval.ocg_dataset import OCGDataset, default_ocg_paths
from src.engines.base import QueryResult


def test_ocg_dataset_loads_questions():
    benchmark, database = default_ocg_paths(".")
    if not benchmark.exists():
        return  # 无数据集环境跳过
    dataset = OCGDataset(benchmark, database)
    assert len(dataset) > 0
    sample = dataset.questions[0]
    assert sample.qid and sample.question


def test_metrics_row_match_unordered():
    a = QueryResult(columns=["x", "y"], rows=[["a", 1], ["b", 2]], row_count=2)
    b = QueryResult(columns=["x", "y"], rows=[["b", 2], ["a", 1]], row_count=2)
    report = compare_results(a, b, ordered=False)
    assert report["rows_match"]


def test_metrics_detects_count_mismatch():
    a = QueryResult(columns=["x"], rows=[["a"]], row_count=1)
    b = QueryResult(columns=["x"], rows=[["a"], ["b"]], row_count=2)
    report = compare_results(a, b)
    assert not report["row_count_match"]


def test_metrics_uncomparable_when_expected_fails():
    a = QueryResult(columns=["x"], rows=[["a"]], row_count=1)
    b = QueryResult(error="金标失败")
    report = compare_results(a, b)
    assert not report["comparable"]
