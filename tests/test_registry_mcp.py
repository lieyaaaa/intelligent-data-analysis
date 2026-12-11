"""可插拔工具注册表与 MCP schema 导出测试。"""

from src.mcp.server import build_tool_schemas, call_tool
from src.tools.default_registry import build_default_registry


def test_registry_lists_default_tools():
    registry = build_default_registry()
    names = {t["name"] for t in registry.list_tools()}
    assert {"query_knowledge", "profile_table", "validate_sql", "detect_anomaly", "visualize_data"} <= names


def test_validate_sql_tool_passes():
    registry = build_default_registry()
    outcome = registry.call("validate_sql", {"sql": "SELECT 1"}, {})
    assert outcome.ok


def test_unknown_tool_returns_outcome_error():
    registry = build_default_registry()
    outcome = registry.call("no_such_tool", {})
    assert not outcome.ok


def test_mcp_schema_shape():
    registry = build_default_registry()
    schemas = build_tool_schemas(registry)
    for schema in schemas:
        assert {"name", "description", "inputSchema"} <= set(schema)
        assert schema["inputSchema"]["type"] == "object"


def test_call_tool_entrypoint():
    registry = build_default_registry()
    result = call_tool(registry, "validate_sql", {"sql": "SELECT 1"})
    assert result["ok"]
