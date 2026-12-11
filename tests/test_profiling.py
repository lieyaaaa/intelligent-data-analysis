"""轻量剖析测试：行数、空值率、基数、类型推断。"""

from src.profiling.profile import profile_table, render_schema_block


def test_profile_table_basic(duckdb_engine):
    meta = profile_table(duckdb_engine, "sales", sample_rows=100)
    assert meta is not None
    assert meta.row_count == 5
    by_name = {c.name: c for c in meta.columns}
    assert by_name["revenue"].kind == "numeric"
    assert by_name["brand"].unique_count >= 2
    assert 0 <= by_name["revenue"].null_ratio <= 1


def test_profile_missing_table_returns_none(duckdb_engine):
    assert profile_table(duckdb_engine, "no_such_table") is None


def test_render_schema_block_contains_table_and_columns(duckdb_engine):
    meta = profile_table(duckdb_engine, "sales")
    block = render_schema_block([meta])
    assert "sales" in block
    assert "revenue" in block
