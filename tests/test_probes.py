"""诊断探针测试。"""

from src.sql.probes import probe_columns_exist, probe_row_count, probe_table_exists, run_prechecks, summarize_probes


def test_table_exists_probe(duckdb_engine):
    assert probe_table_exists(duckdb_engine, "sales").ok
    assert not probe_table_exists(duckdb_engine, "ghost").ok


def test_columns_exist_probe(duckdb_engine):
    assert probe_columns_exist(duckdb_engine, "sales", ["brand", "revenue"]).ok
    missing = probe_columns_exist(duckdb_engine, "sales", ["not_a_col"])
    assert not missing.ok
    assert "not_a_col" in missing.detail


def test_row_count_probe(duckdb_engine):
    result = probe_row_count(duckdb_engine, "sales")
    assert result.ok
    assert result.meta["row_count"] == 5


def test_prechecks_summary(duckdb_engine):
    probes = run_prechecks(duckdb_engine, ["sales"], {"sales": ["brand"]})
    summary = summarize_probes(probes)
    assert summary["all_ok"]
    assert summary["passed"] == summary["total"]
