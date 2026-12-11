"""可插拔工具注册表（HTTP 与 MCP 共用同一套实现）。

设计：工具以 ``ToolEntry`` 登记到 ``ToolRegistry``；FastAPI 路由与 MCP stdio server
都从同一张表取工具清单与处理函数，避免两套实现漂移。新增工具 = 写一个纯函数 +
``register_tool``，无需改动入口。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from src.tools.base import ToolOutcome


@dataclass
class ToolEntry:
    name: str
    description: str
    handler: Callable[..., ToolOutcome]
    args_schema: dict[str, Any] = field(default_factory=dict)
    category: str = "analysis"


class ToolRegistry:
    def __init__(self) -> None:
        self._entries: dict[str, ToolEntry] = {}

    def register(self, entry: ToolEntry) -> None:
        self._entries[entry.name] = entry

    def register_tool(
        self,
        name: str,
        description: str,
        handler: Callable[..., ToolOutcome],
        args_schema: dict[str, Any] | None = None,
        category: str = "analysis",
    ) -> None:
        self.register(
            ToolEntry(
                name=name,
                description=description,
                handler=handler,
                args_schema=args_schema or {},
                category=category,
            )
        )

    def get(self, name: str) -> ToolEntry | None:
        return self._entries.get(name)

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": entry.name,
                "description": entry.description,
                "args_schema": entry.args_schema,
                "category": entry.category,
            }
            for entry in self._entries.values()
        ]

    def call(self, name: str, payload: dict[str, Any] | None = None, context: dict[str, Any] | None = None) -> ToolOutcome:
        entry = self._entries.get(name)
        if entry is None:
            return ToolOutcome(ok=False, tool=name, error=f"未注册的工具：{name}")
        try:
            return entry.handler(context or {}, **(payload or {}))
        except TypeError as exc:
            return ToolOutcome(ok=False, tool=name, error=f"参数不匹配：{exc}")
        except Exception as exc:  # noqa: BLE001 - 工具永不向上抛
            return ToolOutcome(ok=False, tool=name, error=f"{type(exc).__name__}: {exc}")


# 全局默认注册表
_default_registry = ToolRegistry()


def get_registry() -> ToolRegistry:
    return _default_registry


def reset_registry() -> None:
    global _default_registry
    _default_registry = ToolRegistry()
