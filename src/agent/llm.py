"""LLM 客户端：统一封装 OpenAI 兼容协议（含本地部署 Qwen2.5 端点）。

工程要点：
- **不把模型权重加载进本进程**：本地 Qwen 由 Ollama / llama.cpp / vLLM 在独立进程
  暴露 OpenAI 兼容端点，本客户端只发 HTTP，进程不常驻权重（按确认的取舍 A）。
- 调用失败重试 N 次 + 指数退避；空响应也算失败。
- 未配置任何端点时 ``available=False``，Agent 走降级链路。
- ``FakeLLMClient`` 供单元测试注入预设回复，测试不联网。
- 预留 ``tools`` 入参：为后续 Tool-use 函数调用与 SFT 对齐留接口，当前文本链路不强制。
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """LLM 调用在重试耗尽后仍失败。"""


@dataclass
class Message:
    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


def _backoff(attempt: int) -> float:
    return min(0.2 * (2 ** (attempt - 1)), 4.0)


class LLMClient:
    """生产用 LLM 客户端（HTTP / OpenAI 兼容）。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._conf = self.settings.resolved_llm
        self._backend = "http" if self._conf else "disabled"

    # ------------------------------------------------------------------
    @property
    def available(self) -> bool:
        return bool(self._conf)

    @property
    def provider(self) -> str:
        return self._conf.get("provider", "none") if self._conf else "none"

    @property
    def model(self) -> str:
        return self._conf.get("model", "") if self._conf else ""

    @property
    def mode(self) -> str:
        if not self.available:
            return "disabled"
        return self._backend

    # ------------------------------------------------------------------
    def complete(
        self,
        prompt: str,
        system: str | None = None,
        *,
        temperature: float | None = None,
        max_retries: int | None = None,
    ) -> str:
        messages: list[Message] = []
        if system:
            messages.append(Message("system", system))
        messages.append(Message("user", prompt))
        return self.invoke(messages, temperature=temperature, max_retries=max_retries)

    def invoke(
        self,
        messages: list[Message] | list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_retries: int | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> str:
        """调用聊天补全。``tools`` 为函数调用预留；当前仅文本返回。"""
        if not self.available:
            raise LLMError("未配置可用的大模型端点（本地 Qwen 或 OpenAI 兼容服务）")

        normalized: list[dict[str, str]] = [m if isinstance(m, dict) else m.to_dict() for m in messages]
        retries = self.settings.llm_max_retries if max_retries is None else max_retries
        attempts = max(1, retries + 1)
        last_error: Exception | None = None

        for attempt in range(1, attempts + 1):
            try:
                text = self._invoke_http(normalized, temperature, tools)
                if text and text.strip():
                    return text.strip()
                last_error = LLMError("模型返回空内容")
            except Exception as exc:  # noqa: BLE001 - 统一转 LLMError
                last_error = exc
                logger.warning("LLM 第 %d/%d 次调用失败：%s", attempt, attempts, exc)

            if attempt < attempts:
                time.sleep(_backoff(attempt))

        raise LLMError(f"大模型调用失败（已重试 {retries} 次）：{last_error}") from last_error

    # ------------------------------------------------------------------
    def _invoke_http(
        self,
        messages: list[dict[str, str]],
        temperature: float | None,
        tools: list[dict[str, Any]] | None,
    ) -> str:
        import requests

        url = self._conf["base_url"].rstrip("/") + "/chat/completions"
        payload: dict[str, Any] = {
            "model": self._conf["model"],
            "messages": messages,
            "temperature": self.settings.llm_temperature if temperature is None else temperature,
            "max_tokens": self.settings.llm_max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {"Content-Type": "application/json"}
        if self._conf.get("api_key"):
            headers["Authorization"] = f"Bearer {self._conf['api_key']}"

        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=self.settings.llm_timeout,
        )
        if response.status_code >= 400:
            raise LLMError(f"HTTP {response.status_code}: {response.text[:300]}")
        data = response.json()
        message = data["choices"][0]["message"]
        # 兼容工具调用回包：当前取文本内容；tool_calls 预留解析位
        content = message.get("content")
        if content is None:
            tool_calls = message.get("tool_calls") or []
            if tool_calls:
                content = json.dumps(tool_calls, ensure_ascii=False)
            else:
                content = ""
        return str(content)

    # ------------------------------------------------------------------
    def health(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "provider": self.provider,
            "model": self.model,
            "mode": self.mode,
            "endpoint": self._conf.get("base_url", "") if self._conf else "",
        }


class FakeLLMClient(LLMClient):
    """测试替身：按顺序吐出预设回复，不联网、无延迟。"""

    def __init__(self, responses: list[str] | None = None, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._responses: list[str] = list(responses or [])
        self._conf = {"provider": "fake", "api_key": "fake", "base_url": "", "model": "fake"}
        self.calls: list[list[dict[str, str]]] = []

    @property
    def available(self) -> bool:
        return True

    def push(self, *responses: str) -> None:
        self._responses.extend(responses)

    def invoke(
        self,
        messages: list[Message] | list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_retries: int | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> str:
        normalized = [m if isinstance(m, dict) else m.to_dict() for m in messages]
        self.calls.append(normalized)
        if not self._responses:
            raise LLMError("FakeLLMClient 没有更多预设回复了")
        return self._responses.pop(0)


_client: LLMClient | None = None


def get_llm_client(settings: Settings | None = None, reload: bool = False) -> LLMClient:
    global _client
    if _client is None or reload:
        _client = LLMClient(settings)
    return _client


def set_llm_client(client: LLMClient) -> None:
    """测试注入用。"""
    global _client
    _client = client


def parse_json_block(text: str) -> dict[str, Any]:
    """从 LLM 回复中稳健抽出 JSON（容忍围栏与前后废话）。"""
    if not text:
        raise LLMError("空文本无法解析 JSON")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise LLMError(f"未找到 JSON 对象：{text[:200]}")
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMError(f"JSON 解析失败：{exc}") from exc
