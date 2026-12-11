"""多轮上下文记忆。

两层：
1. **短期窗口**：最近 N 轮（一轮 = 一条用户 + 一条助手）原文，保证指代消解；
2. **长期摘要**：超出窗口的历史由 LLM 压缩（无 LLM 时截断拼接兜底）。

修复旧版 D-13：``window_size`` 现在明确按**轮**计，渲染时取最近 ``2*window_size`` 条消息，
与文档口径一致。记忆本身不落库，持久化由 ``SessionStore`` 负责。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.agent.llm import LLMClient, LLMError, Message

SUMMARY_SYSTEM = "你是对话摘要助手，用中文精炼总结，保留关键结论、数字口径与用户偏好。"

SUMMARY_TEMPLATE = """请把下面的多轮对话压缩成不超过 200 字的中文摘要，保留：
- 用户关心的分析对象与指标
- 已经得出的关键数字结论
- 用户明确表达的偏好或约束（时间范围、单位、地区）

对话记录：
{history}

只输出摘要正文。"""


@dataclass
class ConversationMemory:
    """会话级记忆容器。``window_size`` 单位为**轮**。"""

    session_id: str = ""
    window_size: int = 3
    max_chars: int = 2000
    summary: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)

    def load(self, messages: list[Any]) -> "ConversationMemory":
        self.messages = [
            m.to_dict() if hasattr(m, "to_dict") else dict(m)  # type: ignore[arg-type]
            for m in (messages or [])
        ]
        return self

    def append(self, role: str, content: str, tool_name: str | None = None, payload: Any = None) -> None:
        self.messages.append(
            {"role": role, "content": content, "tool_name": tool_name, "payload": payload or {}}
        )

    def recent(self, limit: int | None = None) -> list[dict[str, Any]]:
        # 一轮两条消息，窗口按轮换算成消息条数
        rounds = limit if limit is not None else self.window_size
        return self.messages[-(2 * rounds):]

    def render(self, limit: int | None = None) -> str:
        parts: list[str] = []
        if self.summary:
            parts.append(f"【历史摘要】{self.summary}")
        recent = self.recent(limit)
        if recent:
            lines = []
            for item in recent:
                role = {"user": "用户", "assistant": "助手", "tool": "工具"}.get(item.get("role", ""), "其他")
                content = str(item.get("content", "")).strip().replace("\n", " ")
                if len(content) > 300:
                    content = content[:300] + "..."
                lines.append(f"{role}：{content}")
            parts.append("【最近对话】\n" + "\n".join(lines))
        text = "\n".join(parts) if parts else "（无历史对话）"
        return text[: self.max_chars]

    def maybe_summarize(self, llm: LLMClient | None) -> None:
        if len(self.messages) <= 2 * self.window_size:
            return
        overflow = self.messages[: -2 * self.window_size]
        raw = "\n".join(
            f"{'用户' if m.get('role') == 'user' else '助手'}：{str(m.get('content', ''))[:200]}"
            for m in overflow
        )[:4000]

        if llm is not None and getattr(llm, "available", False):
            try:
                self.summary = llm.invoke(
                    [Message("system", SUMMARY_SYSTEM), Message("user", SUMMARY_TEMPLATE.format(history=raw))]
                )[: self.max_chars]
                return
            except LLMError:
                pass

        merged = (self.summary + " " + raw).strip()
        self.summary = merged[-self.max_chars:]

    def to_prompt(self, llm: LLMClient | None = None) -> str:
        self.maybe_summarize(llm)
        return self.render()
