"""工具基类与统一的返回值约定。

为了让工具既能被 LangChain Agent 绑定，又能在**没装 langchain 的环境**（比如 CI 最小镜像）
里被单测直接调用，这里提供一个 ``SimpleTool`` 降级实现，接口与
``langchain_core.tools.StructuredTool`` 的关键部分保持一致：``name`` / ``description`` /
``args_schema`` / ``invoke()``。

统一返回值（``ToolOutcome``）是 Agent 与前端之间的契约，字段含义：

- ``ok``        : 本次工具调用是否成功
- ``tool``      : 工具名
- ``summary``   : 一句话结论，给 LLM 与前端气泡直接用
- ``markdown``  : 可直接渲染的 Markdown 表格/文本
- ``data``      : 结构化数据（DataFrame 序列化后的 dict）
- ``code``      : 实际执行的代码（可复现）
- ``figures``   : 生成的图表文件路径列表
- ``error``     : 失败原因
- ``degraded``  : 是否走了降级链路（无 LLM / 全部重试失败）
- ``attempts``  : 代码执行尝试次数（含自纠错）
- ``meta``      : 其他附加信息
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Callable


@dataclass
class ToolOutcome:
    ok: bool
    tool: str
    summary: str = ""
    markdown: str = ""
    data: Any = None
    code: str = ""
    figures: list[str] = field(default_factory=list)
    error: str = ""
    degraded: bool = False
    attempts: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, default=str)

    def to_llm_text(self) -> str:
        """给 LLM 看的紧凑文本表示，避免把整张表塞进上下文。"""
        parts = [f"[{self.tool}] ok={self.ok}"]
        if self.summary:
            parts.append(f"摘要：{self.summary}")
        if self.markdown:
            parts.append("结果：\n" + self.markdown[:4000])
        if self.code:
            parts.append("执行代码：\n" + self.code[:1500])
        if self.figures:
            parts.append("生成图表：" + ", ".join(self.figures))
        if self.error:
            parts.append("错误：" + self.error[:800])
        if self.degraded:
            parts.append("（本次为降级输出）")
        return "\n".join(parts)


@dataclass
class SimpleTool:
    """无 langchain 时的工具降级实现。"""

    name: str
    description: str
    func: Callable[..., Any]
    args_schema: dict[str, Any] = field(default_factory=dict)

    def invoke(self, payload: dict[str, Any] | str | None = None, config: Any = None) -> Any:
        if payload is None:
            payload = {}
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                payload = {"input": payload}
        if not isinstance(payload, dict):
            payload = {"input": payload}
        return self.func(**payload)

    def __call__(self, **kwargs: Any) -> Any:
        return self.func(**kwargs)


def make_tool(
    name: str,
    description: str,
    func: Callable[..., Any],
    args_schema: dict[str, Any] | None = None,
) -> Any:
    """优先用 LangChain 的 ``StructuredTool``，不可用时退化为 ``SimpleTool``。

    ``func`` 的入参必须是简单类型（str/int/bool），返回值统一为 ``str``（JSON 文本），
    这样无论哪条链路，LLM 拿到的观察值格式都一致。
    """
    schema = args_schema or {}
    try:
        from langchain_core.tools import StructuredTool
        from pydantic import create_model

        # 用 (python_type, default) -> pydantic 字段 的方式动态建模型
        fields: dict[str, Any] = {}
        for arg, spec in schema.items():
            py_type = spec.get("type", str) if isinstance(spec, dict) else str
            default = spec.get("default", ...) if isinstance(spec, dict) else ...
            fields[arg] = (py_type, default)
        model = create_model(f"{name}_Args", **fields)  # type: ignore[call-overload]

        return StructuredTool.from_function(
            func=func,
            name=name,
            description=description,
            args_schema=model,
        )
    except Exception:  # noqa: BLE001 - 没装 langchain 或 pydantic 版本不兼容
        return SimpleTool(name=name, description=description, func=func, args_schema=schema)


def tool_output_to_text(value: Any) -> str:
    """把工具的任意返回值收敛成字符串（给 LLM 的观察值）。"""
    if isinstance(value, str):
        return value
    if isinstance(value, ToolOutcome):
        return value.to_llm_text()
    if isinstance(value, dict):
        try:
            return json.dumps(value, ensure_ascii=False, default=str)[:6000]
        except (TypeError, ValueError):
            return str(value)[:6000]
    return str(value)[:6000]
