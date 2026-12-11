"""测试公共夹具：临时数据目录、DuckDB 引擎、FakeLLM、单例清理。"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agent.llm import FakeLLMClient
from src.config import Settings
from src.engines.duckdb_adapter import DuckDBAdapter
from src.engines.registry import reset_registry
from src.profiling.profile import reset_profile_cache


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    sales = tmp_path / "sales.csv"
    sales.write_text(
        "brand,revenue,units,region,order_date\n"
        "Alpha,1200,30,East,2025-01-05\n"
        "Alpha,1800,45,East,2025-02-10\n"
        "Beta,900,20,West,2025-01-15\n"
        "Beta,1500,35,West,2025-03-02\n"
        "Gamma,700,15,North,2025-02-20\n",
        encoding="utf-8",
    )
    users = tmp_path / "users.csv"
    users.write_text(
        "user_id,segment,signup_date\n"
        "u1,A,2025-01-01\nu2,B,2025-01-09\nu3,A,2025-02-11\n",
        encoding="utf-8",
    )
    return tmp_path


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        upload_dir=tmp_path / "uploads",
        chart_dir=tmp_path / "charts",
        knowledge_dir=tmp_path / "knowledge",
        catalog_dir=tmp_path / "catalog",
        database_dir=tmp_path,
        auth_enabled=False,
        default_tenant="default",
    )


@pytest.fixture
def duckdb_engine(tmp_data_dir: Path) -> DuckDBAdapter:
    engine = DuckDBAdapter(data_dir=tmp_data_dir)
    yield engine
    engine.close()


@pytest.fixture
def fake_llm() -> FakeLLMClient:
    return FakeLLMClient()


@pytest.fixture(autouse=True)
def _clean_singletons() -> Any:
    reset_registry()
    reset_profile_cache()
    yield
    reset_registry()
    reset_profile_cache()
