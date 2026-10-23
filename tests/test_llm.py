"""LLM 客户端的单元测试：重试机制、降级、JSON/代码块解析。"""

from __future__ import annotations

import pytest

from src.agent.llm import (
    FakeLLMClient,
    LLMClient,
    LLMError,
    extract_code_block,
    parse_json_block,
)


@pytest.fixture
def llm_settings(tmp_path, monkeypatch):
    """构造一份「配了假 key」的配置，用于测试重试逻辑（不会真的联网）。"""
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("CHART_DIR", str(tmp_path / "charts"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 't.db').as_posix()}")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-for-test")
    monkeypatch.setenv("LLM_MAX_RETRIES", "2")
    monkeypatch.setenv("LLM_TIMEOUT", "1")
    from src.config import get_settings

    settings = get_settings(reload=True)
    yield settings
    get_settings(reload=True)


# ----------------------------------------------------------------------
# 可用性
# ----------------------------------------------------------------------
def test_未配置key时不可用(settings_env):
    client = LLMClient(settings_env)
    assert client.available is False
    assert client.mode == "disabled"
    assert client.health()["available"] is False
    with pytest.raises(LLMError, match="未配置"):
        client.complete("你好")


def test_配置key后可用(llm_settings):
    client = LLMClient(llm_settings)
    assert client.available is True
    assert client.provider == "openai"
    assert client.health()["model"]


# ----------------------------------------------------------------------
# 重试机制：需求要求「LLM 调用失败重试 2 次」= 总共 3 次尝试
# ----------------------------------------------------------------------
def test_失败重试2次共3次调用(llm_settings, monkeypatch):
    client = LLMClient(llm_settings)
    client._backend = "http"  # noqa: SLF001
    calls = {"n": 0}

    def always_fail(*args, **kwargs):
        calls["n"] += 1
        raise RuntimeError("网络不可达")

    monkeypatch.setattr(client, "_invoke_http", always_fail)
    monkeypatch.setattr("src.agent.llm.time.sleep", lambda *_: None)

    with pytest.raises(LLMError, match="已重试 2 次"):
        client.complete("你好")

    assert calls["n"] == 3


def test_第二次成功不再继续重试(llm_settings, monkeypatch):
    client = LLMClient(llm_settings)
    client._backend = "http"  # noqa: SLF001
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("首次失败")
        return "成功了"

    monkeypatch.setattr(client, "_invoke_http", flaky)
    monkeypatch.setattr("src.agent.llm.time.sleep", lambda *_: None)

    assert client.complete("你好") == "成功了"
    assert calls["n"] == 2


def test_空响应也视为失败并重试(llm_settings, monkeypatch):
    client = LLMClient(llm_settings)
    client._backend = "http"  # noqa: SLF001
    calls = {"n": 0}

    def empty_then_ok(*args, **kwargs):
        calls["n"] += 1
        return "   " if calls["n"] < 3 else "有效内容"

    monkeypatch.setattr(client, "_invoke_http", empty_then_ok)
    monkeypatch.setattr("src.agent.llm.time.sleep", lambda *_: None)

    assert client.complete("你好") == "有效内容"
    assert calls["n"] == 3


def test_自定义重试次数(llm_settings, monkeypatch):
    client = LLMClient(llm_settings)
    client._backend = "http"  # noqa: SLF001
    calls = {"n": 0}

    def always_fail(*args, **kwargs):
        calls["n"] += 1
        raise RuntimeError("挂了")

    monkeypatch.setattr(client, "_invoke_http", always_fail)
    monkeypatch.setattr("src.agent.llm.time.sleep", lambda *_: None)

    with pytest.raises(LLMError):
        client.complete("你好", max_retries=0)
    assert calls["n"] == 1


def test_HTTP后端错误码转LLMError(llm_settings, monkeypatch):
    client = LLMClient(llm_settings)
    client._backend = "http"  # noqa: SLF001

    class FakeResponse:
        status_code = 401
        text = "Unauthorized"

    monkeypatch.setattr("requests.post", lambda *a, **k: FakeResponse())
    monkeypatch.setattr("src.agent.llm.time.sleep", lambda *_: None)

    with pytest.raises(LLMError, match="已重试"):
        client.complete("你好")


# ----------------------------------------------------------------------
# FakeLLMClient
# ----------------------------------------------------------------------
def test_fake_client_按顺序返回(fake_llm_factory):
    fake = fake_llm_factory(["一", "二"])
    assert fake.available is True
    assert fake.complete("q1") == "一"
    assert fake.complete("q2") == "二"
    assert len(fake.calls) == 2


def test_fake_client_耗尽后报错(fake_llm_factory):
    fake = fake_llm_factory([])
    with pytest.raises(LLMError, match="没有更多预设回复"):
        fake.complete("q")


def test_fake_client_push补充回复(fake_llm_factory):
    fake = fake_llm_factory(["一"])
    fake.push("二")
    assert fake.complete("a") == "一"
    assert fake.complete("b") == "二"


# ----------------------------------------------------------------------
# 解析工具
# ----------------------------------------------------------------------
def test_parse_json_block_裸JSON():
    assert parse_json_block('{"a": 1}') == {"a": 1}


def test_parse_json_block_围栏JSON():
    text = '```json\n{"intent": "trend", "reason": "趋势"}\n```'
    assert parse_json_block(text)["intent"] == "trend"


def test_parse_json_block_前后有废话():
    text = '好的，我的判断是：{"intent": "anomaly"} 以上。'
    assert parse_json_block(text)["intent"] == "anomaly"


def test_parse_json_block_非法输入():
    with pytest.raises(LLMError):
        parse_json_block("完全没有 JSON")
    with pytest.raises(LLMError):
        parse_json_block("")


def test_extract_code_block_围栏():
    assert extract_code_block("```python\ndf.head()\n```") == "df.head()"


def test_extract_code_block_无围栏():
    assert extract_code_block("df.head()") == "df.head()"


def test_extract_code_block_多段取最长():
    text = "```\nx\n```\n```python\ndf.groupby('a').sum()\n```"
    assert "groupby" in extract_code_block(text)


def test_extract_code_block_空文本():
    assert extract_code_block("") == ""
    assert extract_code_block("   ") == ""
