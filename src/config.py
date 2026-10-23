"""全局配置。

设计要点：
1. 用 `python-dotenv` 加载 `.env`，用普通 dataclass 承载配置，
   避免引入 pydantic-settings 这类额外依赖，也让单元测试更容易构造隔离实例。
2. 所有目录在实例化时自动创建（mkdir -p），保证容器内首次启动可用。
3. 提供 `reload()` 便于测试时切换环境变量后重新读取。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录：src/config.py -> 上一级
BASE_DIR = Path(__file__).resolve().parent.parent

# override=True 让 .env 覆盖系统里可能存在的同名空变量
load_dotenv(BASE_DIR / ".env", override=False)


def _env(key: str, default: str = "") -> str:
    value = os.getenv(key)
    return default if value is None or value == "" else value


def _env_int(key: str, default: int) -> int:
    try:
        return int(_env(key, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(_env(key, str(default)))
    except (TypeError, ValueError):
        return default


@dataclass
class Settings:
    """运行时配置。字段名与 .env.example 中的变量一一对应。"""

    # ---- 路径 ----
    base_dir: Path = BASE_DIR
    upload_dir: Path = field(default_factory=lambda: Path(_env("UPLOAD_DIR", "./data/uploads")))
    chart_dir: Path = field(default_factory=lambda: Path(_env("CHART_DIR", "./data/charts")))
    knowledge_dir: Path = field(
        default_factory=lambda: Path(_env("KNOWLEDGE_DIR", "./src/rag_knowledge/docs"))
    )

    # ---- 大模型 ----
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "none").lower())
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    openai_base_url: str = field(default_factory=lambda: _env("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    openai_model: str = field(default_factory=lambda: _env("OPENAI_MODEL", "gpt-4o-mini"))
    deepseek_api_key: str = field(default_factory=lambda: _env("DEEPSEEK_API_KEY"))
    deepseek_base_url: str = field(
        default_factory=lambda: _env("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    )
    deepseek_model: str = field(default_factory=lambda: _env("DEEPSEEK_MODEL", "deepseek-chat"))
    llm_temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.0))
    llm_max_tokens: int = field(default_factory=lambda: _env_int("LLM_MAX_TOKENS", 2048))
    llm_timeout: int = field(default_factory=lambda: _env_int("LLM_TIMEOUT", 60))
    llm_max_retries: int = field(default_factory=lambda: _env_int("LLM_MAX_RETRIES", 2))

    # ---- 存储 ----
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL"))

    # ---- 数据限制 ----
    max_upload_mb: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_MB", 50))
    max_rows: int = field(default_factory=lambda: _env_int("MAX_ROWS", 100000))

    # ---- RAG ----
    rag_top_k: int = field(default_factory=lambda: _env_int("RAG_TOP_K", 3))
    rag_retriever: str = field(default_factory=lambda: _env("RAG_RETRIEVER", "auto").lower())

    # ---- 沙盒 ----
    sandbox_timeout: int = field(default_factory=lambda: _env_int("SANDBOX_TIMEOUT", 15))
    self_correct_max_rounds: int = field(default_factory=lambda: _env_int("SELF_CORRECT_MAX_ROUNDS", 2))

    # ---- Agent 模式 ----
    # planned：确定性规划（默认，推荐）| autonomous：LangChain 原生自由工具调用
    agent_mode: str = field(default_factory=lambda: _env("AGENT_MODE", "planned").lower())

    # ---- 服务 ----
    api_host: str = field(default_factory=lambda: _env("API_HOST", "0.0.0.0"))
    api_port: int = field(default_factory=lambda: _env_int("API_PORT", 8000))
    api_base_url: str = field(default_factory=lambda: _env("API_BASE_URL", "http://127.0.0.1:8000"))

    def __post_init__(self) -> None:
        # 相对路径一律相对项目根目录解析，避免 cwd 影响
        for attr in ("upload_dir", "chart_dir", "knowledge_dir"):
            value: Path = getattr(self, attr)
            if not value.is_absolute():
                value = self.base_dir / value
            setattr(self, attr, value)
        self.ensure_dirs()

    # ------------------------------------------------------------------
    def ensure_dirs(self) -> None:
        for path in (self.upload_dir, self.chart_dir):
            path.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    @property
    def llm_enabled(self) -> bool:
        """当前是否具备真实可调用的大模型。"""
        if self.llm_provider == "openai" and self.openai_api_key:
            return True
        if self.llm_provider == "deepseek" and self.deepseek_api_key:
            return True
        return self.llm_provider in {"openai", "deepseek"} and bool(
            self.openai_api_key or self.deepseek_api_key
        )

    @property
    def resolved_llm(self) -> dict:
        """返回实际生效的 LLM 连接参数。

        规则：
        - provider=deepseek 且有 key -> 用 DeepSeek
        - provider=openai 且有 key -> 用 OpenAI
        - provider 未指定/无 key，但存在任一 key -> 自动挑一个可用的
        - 都没有 -> 返回 {}，Agent 走降级模式
        """
        if self.llm_provider == "deepseek" and self.deepseek_api_key:
            return {
                "provider": "deepseek",
                "api_key": self.deepseek_api_key,
                "base_url": self.deepseek_base_url,
                "model": self.deepseek_model,
            }
        if self.llm_provider == "openai" and self.openai_api_key:
            return {
                "provider": "openai",
                "api_key": self.openai_api_key,
                "base_url": self.openai_base_url,
                "model": self.openai_model,
            }
        if self.deepseek_api_key:
            return {
                "provider": "deepseek",
                "api_key": self.deepseek_api_key,
                "base_url": self.deepseek_base_url,
                "model": self.deepseek_model,
            }
        if self.openai_api_key:
            return {
                "provider": "openai",
                "api_key": self.openai_api_key,
                "base_url": self.openai_base_url,
                "model": self.openai_model,
            }
        return {}

    @property
    def resolved_database_url(self) -> str:
        """未配置时降级为本地 SQLite，保证零依赖可跑。"""
        if self.database_url:
            return self.database_url
        return f"sqlite:///{(self.base_dir / 'data' / 'agent_store.db').as_posix()}"


_settings: Settings | None = None


def get_settings(reload: bool = False) -> Settings:
    """获取全局单例配置。测试中可传 reload=True 重新读取环境变量。"""
    global _settings
    if _settings is None or reload:
        _settings = Settings()
    return _settings
