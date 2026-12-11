"""MCP 可插拔服务层。

实现见 :mod:`src.mcp.server`；包入口不做 eager 重导出，
避免 ``python -m src.mcp.server`` 触发 runpy 重复导入告警。
"""
