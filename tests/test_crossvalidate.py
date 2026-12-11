"""DuckDB 旁路交叉验证测试。"""

from src.sql.crossvalidate import compare_results, crossvalidate_sql


def test_compare_matching_results(duckdb_engine):
    a = duckdb_engine.execute("SELECT region, COUNT(*) AS n FROM sales GROUP BY region")
    b = duckdb_engine.execute("SELECT region, COUNT(*) AS n FROM sales GROUP BY region")
    report = compare_results(a, b)
    assert report.head_match
    assert report.score == 1.0


def test_compare_divergent_results(duckdb_engine):
    a = duckdb_engine.execute("SELECT brand FROM sales LIMIT 2")
    b = duckdb_engine.execute("SELECT brand FROM sales LIMIT 3")
    report = compare_results(a, b)
    assert not report.row_count_match


def test_crossvalidate_runs_replica(duckdb_engine, tmp_data_dir):
    result = duckdb_engine.execute("SELECT COUNT(*) AS n FROM sales")
    report = crossvalidate_sql("SELECT COUNT(*) AS n FROM sales", result, tmp_data_dir)
    assert report.ran
    assert report.head_match
