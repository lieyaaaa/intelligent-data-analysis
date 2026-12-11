"""工具层：统一返回契约、可插拔注册表、默认工具装配。"""

from src.tools.base import SimpleTool, ToolOutcome, tool_output_to_text
from src.tools.default_registry import build_default_registry
from src.tools.registry import ToolRegistry, get_registry, reset_registry

__all__ = [
    "SimpleTool",
    "ToolOutcome",
    "tool_output_to_text",
    "build_default_registry",
    "ToolRegistry",
    "get_registry",
    "reset_registry",
]
