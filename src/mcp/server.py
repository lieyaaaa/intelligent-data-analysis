"""MCP（Model Context Protocol）可插拔服务。

工具实现来自 ``src.tools`` 注册表；HTTP 与 MCP 共用同一批 handler。
``mcp`` SDK 为可选依赖（见 ``requirements-mcp.txt``）：未安装时，
``list_tools`` / ``call_tool`` 仍可被本地或其他传输复用，stdio 入口给出明确提示。

接入方式（客户端配置示例）：
``{ "mcpServers": { "data-agent": { "command": "python", "args": ["-m", "src.mcp.server"] } } }``
"""

from __future__ import annotations

import logging
from typing import Any

from src.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


def build_tool_schemas(registry: ToolRegistry) -> list[dict[str, Any]]:
    """导出 MCP / OpenAPI 通用的工具 schema 清单。"""
    return [
        {
            "name": entry["name"],
            "description": entry["description"],
            "inputSchema": entry["args_schema"] or {"type": "object", "properties": {}},
            "category": entry["category"],
        }
        for entry in registry.list_tools()
    ]


def call_tool(registry: ToolRegistry, name: str, arguments: dict[str, Any] | None = None, context: dict[str, Any] | None = None) -> dict[str, Any]:
    """统一工具调用入口（MCP / HTTP 共用）。"""
    outcome = registry.call(name, arguments or {}, context or {})
    return outcome.to_dict()


def create_mcp_server(registry: ToolRegistry):
    """构造 FastMCP 实例；未安装 mcp SDK 时返回 None。"""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:
        logger.warning("未安装 mcp SDK（pip install -r requirements-mcp.txt），stdio 服务不可用")
        return None

    mcp = FastMCP("smart-data-agent")

    for entry in registry.list_tools():
        name = entry["name"]
        schema = entry["args_schema"]

        def _handler(_name: str, **kwargs: Any) -> dict[str, Any]:
            return call_tool(registry, _name, kwargs)

        # 用闭包固定工具名，避免循环引用
        setattr(mcp, name, lambda _name=name, **kw: call_tool(registry, _name, kw))
        mcp.tool(name=name, description=entry["description"])(getattr(mcp, name))

    return mcp


def run_stdio(registry: ToolRegistry | None = None) -> int:
    """stdio 入口：``python -m src.mcp.server``。"""
    from src.tools.default_registry import build_default_registry

    registry = registry or build_default_registry()
    server = create_mcp_server(registry)
    if server is None:
        print("MCP SDK 未安装：请执行 python -m pip install -r requirements-mcp.txt")
        return 1
    server.run()  # type: ignore[attr-defined]
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(run_stdio())
