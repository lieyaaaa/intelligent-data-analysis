"""全局配置。

设计要点：
1. 用 ``python-dotenv`` 加载 ``.env``，普通 dataclass 承载配置，避免 pydantic-settings
   这类额外依赖，也让单元测试更容易构造隔离实例。
2. 所有目录在实例化时自动创建（mkdir -p），保证容器内首次启动可用。
3. 提供 ``reload()`` 便于测试切换环境变量后重新读取。

v0.2.0 扩展：本地 Qwen（OpenAI 兼容端点）、多租户/API Key、多引擎目录、
SQL 只读 LIMIT、检索阈值、数据剖析与交叉验证开关、MCP 开关。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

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


def _env_bool(key: str, default: bool) -> bool:
    raw = _env(key, "").lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


@dataclass
class Settings:
    """运行时配置。字段名与 ``.env.example`` 中的变量一一对应。"""

    # ---- 路径 ----
    base_dir: Path = BASE_DIR
    upload_dir: Path = field(default_factory=lambda: Path(_env("UPLOAD_DIR", "./data/uploads")))
    chart_dir: Path = field(default_factory=lambda: Path(_env("CHART_DIR", "./data/charts")))
    knowledge_dir: Path = field(
        default_factory=lambda: Path(_env("KNOWLEDGE_DIR", "./src/rag_knowledge/docs"))
    )
    # 表/字段/关系目录（OCG 等评测集的 YAML 说明书）
    catalog_dir: Path = field(
        default_factory=lambda: Path(_env("CATALOG_DIR", "./ocg-text-to-sql/config"))
    )
    database_dir: Path = field(
        default_factory=lambda: Path(_env("DATABASE_DIR", "./ocg-text-to-sql/database"))
    )

    # ---- 大模型 ----
    # none | openai | deepseek | qwen_local
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "none").lower())
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    openai_base_url: str = field(
        default_factory=lambda: _env("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    openai_model: str = field(default_factory=lambda: _env("OPENAI_MODEL", "gpt-4o-mini"))
    deepseek_api_key: str = field(default_factory=lambda: _env("DEEPSEEK_API_KEY"))
    deepseek_base_url: str = field(
        default_factory=lambda: _env("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    )
    deepseek_model: str = field(default_factory=lambda: _env("DEEPSEEK_MODEL", "deepseek-chat"))
    # 本地部署 Qwen2.5（Ollama / llama.cpp / vLLM 暴露的 OpenAI 兼容端点）
    qwen_base_url: str = field(
        default_factory=lambda: _env("QWEN_BASE_URL", "http://127.0.0.1:11434/v1")
    )
    qwen_model: str = field(default_factory=lambda: _env("QWEN_MODEL", "Qwen2.5-7B-Instruct"))
    qwen_api_key: str = field(default_factory=lambda: _env("QWEN_API_KEY", "ollama"))
    llm_temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.0))
    llm_max_tokens: int = field(default_factory=lambda: _env_int("LLM_MAX_TOKENS", 2048))
    llm_timeout: int = field(default_factory=lambda: _env_int("LLM_TIMEOUT", 60))
    llm_max_retries: int = field(default_factory=lambda: _env_int("LLM_MAX_RETRIES", 2))

    # ---- 存储 ----
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL"))

    # ---- 数据限制 ----
    max_upload_mb: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_MB", 50))
    max_rows: int = field(default_factory=lambda: _env_int("MAX_ROWS", 100_000))
    # SQL 查询自动带上的行数上限（只读保护，避免全表扫描拖垮库）
    sql_row_limit: int = field(default_factory=lambda: _env_int("SQL_ROW_LIMIT", 500))
    query_timeout_sec: int = field(default_factory=lambda: _env_int("QUERY_TIMEOUT_SEC", 30))

    # ---- 检索 ----
    rag_top_k: int = field(default_factory=lambda: _env_int("RAG_TOP_K", 5))
    rag_threshold: float = field(default_factory=lambda: _env_float("RAG_THRESHOLD", 0.08))
    # hybrid（关键词+TF-IDF+MMR）| keyword | tfidf；embedding 为可插拔预留
    rag_retriever: str = field(default_factory=lambda: _env("RAG_RETRIEVER", "hybrid").lower())
    mmr_lambda: float = field(default_factory=lambda: _env_float("MMR_LAMBDA", 0.7))

    # ---- 剖析 / 探针 / 交叉验证 ----
    profile_sample_rows: int = field(default_factory=lambda: _env_int("PROFILE_SAMPLE_ROWS", 200))
    enable_probes: bool = field(default_factory=lambda: _env_bool("ENABLE_PROBES", True))
    enable_crossvalidate: bool = field(default_factory=lambda: _env_bool("ENABLE_CROSSVALIDATE", True))

    # ---- 沙盒（遗留 pandas EDA 子进程隔离）----
    sandbox_timeout: int = field(default_factory=lambda: _env_int("SANDBOX_TIMEOUT", 15))
    sandbox_max_mb: int = field(default_factory=lambda: _env_int("SANDBOX_MAX_MB", 512))
    self_correct_max_rounds: int = field(default_factory=lambda: _env_int("SELF_CORRECT_MAX_ROUNDS", 2))
    sql_repair_max_rounds: int = field(default_factory=lambda: _env_int("SQL_REPAIR_MAX_ROUNDS", 2))

    # ---- 多租户 / 鉴权 ----
    auth_enabled: bool = field(default_factory=lambda: _env_bool("AUTH_ENABLED", False))
    default_tenant: str = field(default_factory=lambda: _env("DEFAULT_TENANT", "default"))
    # JSON 数组：[{"tenant_id": "t1", "api_key": "...", "datasource": "duckdb://..."}]
    api_keys_raw: str = field(default_factory=lambda: _env("API_KEYS", "[]"))

    # ---- 引擎 ----
    default_engine: str = field(default_factory=lambda: _env("DEFAULT_ENGINE", "duckdb"))

    # ---- Agent ----
    # planned（确定性状态机，默认）| autonomous（预留）
    agent_mode: str = field(default_factory=lambda: _env("AGENT_MODE", "planned").lower())

    # ---- 服务 ----
    api_host: str = field(default_factory=lambda: _env("API_HOST", "0.0.0.0"))
    api_port: int = field(default_factory=lambda: _env_int("API_PORT", 8000))
    api_base_url: str = field(default_factory=lambda: _env("API_BASE_URL", "http://127.0.0.1:8000"))
    # CORS 白名单，逗号分隔；* 仅在明确关闭鉴权时使用
    cors_origins: str = field(default_factory=lambda: _env("CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501"))

    def __post_init__(self) -> None:
        for attr in ("upload_dir", "chart_dir", "knowledge_dir", "catalog_dir", "database_dir"):
            value: Path = getattr(self, attr)
            if not value.is_absolute():
                value = self.base_dir / value
            setattr(self, attr, value)
        self.ensure_dirs()

    def ensure_dirs(self) -> None:
        for path in (self.upload_dir, self.chart_dir):
            path.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    @property
    def api_keys(self) -> list[dict[str, str]]:
        """解析 API Key 配置；格式非法时返回空列表（fail-closed 见中间件）。"""
        try:
            data = json.loads(self.api_keys_raw or "[]")
            return [item for item in data if isinstance(item, dict) and item.get("api_key")]
        except (json.JSONDecodeError, TypeError, ValueError):
            return []

    @property
    def llm_enabled(self) -> bool:
        return bool(self.resolved_llm)

    @property
    def resolved_llm(self) -> dict[str, str]:
        """返回实际生效的 LLM 连接参数（OpenAI 兼容协议，本地 Qwen 同理）。

        优先级：显式 provider 配置 > 任意可用配置 > 空（降级模式）。
        """
        providers = [
            ("qwen_local", self.qwen_base_url, self.qwen_model, self.qwen_api_key),
            ("deepseek", self.deepseek_base_url, self.deepseek_model, self.deepseek_api_key),
            ("openai", self.openai_base_url, self.openai_model, self.openai_api_key),
        ]
        # 1) 按显式 provider 挑
        for name, base_url, model, key in providers:
            if self.llm_provider == name:
                # 本地 Qwen 允许空 key（Ollama 默认无鉴权）
                if name == "qwen_local" and base_url:
                    return {"provider": name, "base_url": base_url, "model": model, "api_key": key or "ollama"}
                if key:
                    return {"provider": name, "base_url": base_url, "model": model, "api_key": key}
        # 2) 兜底：只有远程带 Key 的配置自动启用；本地 Qwen 需显式 LLM_PROVIDER=qwen_local
        for name, base_url, model, key in providers:
            if name == "qwen_local":
                continue
            if key:
                return {"provider": name, "base_url": base_url, "model": model, "api_key": key}
        return {}

    @property
    def resolved_database_url(self) -> str:
        """未配置时降级为本地 SQLite，保证零依赖可跑。"""
        if self.database_url:
            return self.database_url
        return f"sqlite:///{(self.base_dir / 'data' / 'agent_store.db').as_posix()}"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


_settings: Settings | None = None


def get_settings(reload: bool = False) -> Settings:
    """获取全局单例配置。测试中可传 reload=True 重新读取环境变量。"""
    global _settings
    if _settings is None or reload:
        _settings = Settings()
    return _settings
