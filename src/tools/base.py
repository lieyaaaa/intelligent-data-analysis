"""工具基类与统一返回值约定。

``ToolOutcome`` 是 Agent / HTTP / MCP 之间的统一契约：
- ``ok`` 是否成功；``tool`` 工具名；``summary`` 一句话结论；
- ``markdown`` 可渲染文本；``data`` 结构化数据；``code`` 可复现 SQL/代码；
- ``figures`` 图表路径；``error`` 失败原因；``degraded`` 是否降级；
- ``attempts`` 尝试次数；``meta`` 附加信息。

工具实现下沉为纯函数（``*_impl``），单元测试直接调用，不依赖 HTTP / MCP / LLM。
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
        parts = [f"[{self.tool}] ok={self.ok}"]
        if self.summary:
            parts.append(f"摘要：{self.summary}")
        if self.markdown:
            parts.append("结果：\n" + self.markdown[:4000])
        if self.code:
            parts.append("执行语句：\n" + self.code[:1500])
        if self.figures:
            parts.append("生成图表：" + ", ".join(self.figures))
        if self.error:
            parts.append("错误：" + self.error[:800])
        if self.degraded:
            parts.append("（本次为降级输出）")
        return "\n".join(parts)


@dataclass
class SimpleTool:
    """无框架依赖的工具降级实现，接口对齐 MCP / LangChain Tool。"""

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


def tool_output_to_text(value: Any) -> str:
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
