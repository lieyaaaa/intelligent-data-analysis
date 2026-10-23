"""LLM 客户端：统一封装 OpenAI / DeepSeek（OpenAI 兼容协议）。

工程要求落实点：
- **LLM 调用失败重试 2 次**（``LLM_MAX_RETRIES``，即 1 次首发 + 2 次重试），指数退避。
- 优先使用 ``langchain_openai.ChatOpenAI``；若某环境没装 langchain，则退化为
  直接用 ``requests`` 打 OpenAI 兼容的 ``/chat/completions``，保证可用性。
- 未配置任何 API Key 时不抛异常，而是 ``available=False``，由 Agent 走降级链路。
- 提供 ``FakeLLMClient`` 供单元测试注入预设回复，测试不联网。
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
    """指数退避，封顶 4 秒，避免测试变慢。"""
    return min(0.2 * (2 ** (attempt - 1)), 4.0)


class LLMClient:
    """生产用 LLM 客户端。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._conf = self.settings.resolved_llm
        self._client: Any = None
        self._backend = ""
        if self._conf:
            self._client, self._backend = self._build_client()

    # ------------------------------------------------------------------
    def _build_client(self) -> tuple[Any, str]:
        try:
            from langchain_openai import ChatOpenAI

            client = ChatOpenAI(
                model=self._conf["model"],
                api_key=self._conf["api_key"],
                base_url=self._conf["base_url"],
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.llm_max_tokens,
                timeout=self.settings.llm_timeout,
                max_retries=0,  # 重试由本类统一控制，避免双重放大
            )
            return client, "langchain"
        except Exception as exc:  # noqa: BLE001 - 装不上/配置异常都退化
            logger.warning("初始化 langchain ChatOpenAI 失败，退化到 HTTP 模式：%s", exc)
            return None, "http"

    # ------------------------------------------------------------------
    @property
    def available(self) -> bool:
        return bool(self._conf) and bool(self._conf.get("api_key"))

    @property
    def provider(self) -> str:
        return self._conf.get("provider", "none") if self._conf else "none"

    @property
    def model(self) -> str:
        return self._conf.get("model", "") if self._conf else ""

    @property
    def mode(self) -> str:
        """供健康检查展示：langchain / http / disabled。"""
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
        """单轮补全，带重试。失败抛 ``LLMError``。"""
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
    ) -> str:
        if not self.available:
            raise LLMError("未配置可用的大模型 API Key，LLM 不可用")

        normalized: list[dict[str, str]] = [m if isinstance(m, dict) else m.to_dict() for m in messages]

        retries = self.settings.llm_max_retries if max_retries is None else max_retries
        attempts = max(1, retries + 1)
        last_error: Exception | None = None

        for attempt in range(1, attempts + 1):
            try:
                if self._backend == "langchain" and self._client is not None:
                    text = self._invoke_langchain(normalized, temperature)
                else:
                    text = self._invoke_http(normalized, temperature)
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
    def _invoke_langchain(self, messages: list[dict[str, str]], temperature: float | None) -> str:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        mapping = {"system": SystemMessage, "user": HumanMessage, "assistant": AIMessage}
        lc_messages = [mapping.get(m["role"], HumanMessage)(content=m["content"]) for m in messages]
        client = self._client.bind(temperature=temperature) if temperature is not None else self._client
        response = client.invoke(lc_messages)
        content = getattr(response, "content", response)
        if isinstance(content, list):  # 多模态分片
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part) for part in content
            )
        return str(content)

    def _invoke_http(self, messages: list[dict[str, str]], temperature: float | None) -> str:
        import requests

        url = self._conf["base_url"].rstrip("/") + "/chat/completions"
        payload = {
            "model": self._conf["model"],
            "messages": messages,
            "temperature": self.settings.llm_temperature if temperature is None else temperature,
            "max_tokens": self.settings.llm_max_tokens,
        }
        response = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {self._conf['api_key']}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self.settings.llm_timeout,
        )
        if response.status_code >= 400:
            raise LLMError(f"HTTP {response.status_code}: {response.text[:300]}")
        data = response.json()
        return data["choices"][0]["message"]["content"]

    # ------------------------------------------------------------------
    def health(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "provider": self.provider,
            "model": self.model,
            "mode": self.mode,
        }


class FakeLLMClient(LLMClient):
    """测试替身：按顺序吐出预设回复，不联网、无延迟。

    用法::

        fake = FakeLLMClient(["```python\\ndf['x'].sum()\\n```", "结论..."])
    """

    def __init__(self, responses: list[str] | None = None, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._responses: list[str] = list(responses or [])
        self._client = None
        self._backend = "fake"
        self.calls: list[list[dict[str, str]]] = []
        self._conf = {"provider": "fake", "api_key": "fake", "base_url": "", "model": "fake"}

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
    """从 LLM 回复中稳健地抽出 JSON（容忍 ```json 围栏与前后废话）。"""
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


def extract_code_block(text: str) -> str:
    """从 LLM 回复里抽出 ```python 代码块；没有围栏则整段返回。"""
    if not text:
        return ""
    cleaned = text.strip()
    if "```" not in cleaned:
        return cleaned
    blocks: list[str] = []
    current: list[str] | None = None
    for line in cleaned.splitlines():
        if line.strip().startswith("```"):
            if current is None:
                current = []
            else:
                blocks.append("\n".join(current))
                current = None
            continue
        if current is not None:
            current.append(line)
    if current:
        blocks.append("\n".join(current))
    if not blocks:
        return cleaned
    # 取最长的一段，通常是主代码
    return max(blocks, key=len).strip()
