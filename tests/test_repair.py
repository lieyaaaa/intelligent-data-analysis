"""失败 SQL 诊断与修复循环测试。"""

from src.agent.llm import FakeLLMClient
from src.sql.repair import diagnose, extract_sql_block, repair_sql


def test_diagnose_classifies_table_and_column():
    assert diagnose("Table sales does not exist")["category"] == "table_not_found"
    assert diagnose("Column not_a_col unknown")["category"] == "column_not_found"
    assert diagnose("syntax error near FROM")["category"] == "syntax"


def test_extract_sql_block_strips_fence():
    text = "好的，修复如下：\n```sql\nSELECT 1\n```"
    assert extract_sql_block(text) == "SELECT 1"


def test_repair_success_with_fake_llm(duckdb_engine):
    llm = FakeLLMClient(["```sql\nSELECT brand, SUM(revenue) AS total FROM sales GROUP BY brand\n```"])
    report = repair_sql(
        duckdb_engine, llm, "各品牌收入", "sales",
        "SELECT brand FROM sales_bad", "no such table: sales_bad",
        dialect="duckdb", max_rounds=1, row_limit=500,
    )
    assert report.success
    assert report.final_sql.upper().startswith("SELECT")


def test_repair_fallback_without_llm(duckdb_engine):
    report = repair_sql(
        duckdb_engine, None, "问题", "sales", "SELECT * FROM ghost", "no such table",
        dialect="duckdb", max_rounds=1,
    )
    assert not report.success
    assert report.attempts
