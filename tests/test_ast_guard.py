"""SQL AST 守卫单元测试。"""

from src.sql.ast_guard import guard_sql, referenced_tables


def test_select_passes_and_extracts_tables():
    sql = "SELECT brand, SUM(revenue) FROM sales WHERE region = 'East' GROUP BY brand"
    result = guard_sql(sql, dialect="duckdb", row_limit=500)
    assert result.ok, result.errors
    assert "sales" in result.tables
    assert "brand" in result.columns


def test_rejects_insert():
    result = guard_sql("INSERT INTO sales VALUES ('X', 1, 1, 'East', '2025-01-01')")
    assert not result.ok
    assert any("写入" in e or "Insert" in e for e in result.errors)


def test_rejects_drop_and_update():
    assert not guard_sql("DROP TABLE sales").ok
    assert not guard_sql("UPDATE sales SET revenue = 0").ok
    assert not guard_sql("DELETE FROM sales").ok


def test_rejects_file_dump():
    result = guard_sql("SELECT * FROM sales INTO OUTFILE '/tmp/x.csv'")
    assert not result.ok


def test_injects_limit_when_missing():
    sql = "SELECT * FROM sales"
    result = guard_sql(sql, dialect="duckdb", row_limit=100)
    assert result.ok
    assert "LIMIT 100" in result.cleaned_sql.upper()


def test_rejects_unknown_table_when_whitelist_given():
    result = guard_sql(
        "SELECT * FROM unknown_table",
        allowed_tables={"sales", "users"},
    )
    assert not result.ok
    assert "不可见" in result.errors[0]


def test_rejects_multi_statement():
    result = guard_sql("SELECT * FROM sales; SELECT * FROM users")
    assert not result.ok


def test_referenced_tables_helper():
    tables = referenced_tables("SELECT a FROM sales s JOIN users u ON s.x = u.y")
    assert set(tables) == {"sales", "users"}


def test_empty_sql_fails():
    result = guard_sql("")
    assert not result.ok
