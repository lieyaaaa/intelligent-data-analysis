"""引擎适配器测试：DuckDB 挂载 CSV、SQLite 内存库、预留壳引擎。"""

from src.engines.duckdb_adapter import DuckDBAdapter
from src.engines.shells import NotImplementedEngine
from src.engines.sqlite_adapter import SQLiteAdapter


def test_duckdb_lists_attached_tables(duckdb_engine):
    tables = {t.name for t in duckdb_engine.list_tables()}
    assert {"sales", "users"} <= tables


def test_duckdb_execute_readonly_aggregation(duckdb_engine):
    result = duckdb_engine.execute("SELECT region, SUM(revenue) AS total FROM sales GROUP BY region ORDER BY total DESC")
    assert result.ok, result.error
    assert result.row_count == 3
    assert "total" in result.columns


def test_duckdb_handles_bad_sql_structured_error(duckdb_engine):
    result = duckdb_engine.execute("SELECT FROM nope")
    assert not result.ok
    assert result.error


def test_sqlite_in_memory_roundtrip():
    engine = SQLiteAdapter(":memory:")
    engine._con.execute("CREATE TABLE t (a INTEGER, b TEXT)")
    engine._con.execute("INSERT INTO t VALUES (1, 'x'), (2, 'y')")
    engine._con.commit()
    result = engine.execute("SELECT COUNT(*) FROM t")
    assert result.ok
    assert result.rows[0][0] == 2
    engine.close()


def test_reserved_engine_returns_structured_error():
    engine = NotImplementedEngine("mysql")
    assert not engine.ping()
    result = engine.execute("SELECT 1")
    assert not result.ok
    assert "尚未接通" in result.error
