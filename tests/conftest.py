"""pytest 公共 fixture。

关键点：
1. 把项目根目录加入 ``sys.path``，让 ``import src.xxx`` 在任意 cwd 下可用。
2. ``settings_env`` 把 UPLOAD_DIR / CHART_DIR / DATABASE_URL 全部指向 tmp_path，
   并强制 ``LLM_PROVIDER=none``，保证**测试绝不联网、绝不污染工作区**。
3. ``reset_singletons`` 清掉各模块的全局单例，避免测试之间互相串数据。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DOCS_DIR = ROOT / "src" / "rag_knowledge" / "docs"


# ----------------------------------------------------------------------
# 单例重置
# ----------------------------------------------------------------------
def reset_singletons() -> None:
    """把各模块的全局单例置空，隔离测试。"""
    import src.agent.core as core
    import src.agent.llm as llm
    import src.data.loader as loader
    import src.data.session_store as store
    import src.rag_knowledge.loader as rag

    loader._registry = None  # noqa: SLF001
    store._store = None  # noqa: SLF001
    core._agent = None  # noqa: SLF001
    llm._client = None  # noqa: SLF001
    rag._kb = None  # noqa: SLF001


# ----------------------------------------------------------------------
# 配置隔离
# ----------------------------------------------------------------------
@pytest.fixture
def settings_env(tmp_path, monkeypatch):
    """把配置指向临时目录，并禁用大模型。"""
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("CHART_DIR", str(tmp_path / "charts"))
    monkeypatch.setenv("KNOWLEDGE_DIR", str(DOCS_DIR))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("SANDBOX_TIMEOUT", "10")
    monkeypatch.setenv("SELF_CORRECT_MAX_ROUNDS", "2")

    from src.config import get_settings

    reset_singletons()
    settings = get_settings(reload=True)
    yield settings

    reset_singletons()
    get_settings(reload=True)


# ----------------------------------------------------------------------
# 样例数据
# ----------------------------------------------------------------------
@pytest.fixture
def sample_df() -> pd.DataFrame:
    """一份含数值、类别、日期三列的小型销售数据，并注入 1 个明显离群值。"""
    dates = pd.date_range("2024-01-01", periods=36, freq="MS")
    cities = ["北京", "上海", "广州", "深圳", "杭州", "成都"]
    rows = []
    for i, date in enumerate(dates):
        for j, city in enumerate(cities):
            rows.append(
                {
                    "城市": city,
                    "渠道": "线上" if j % 2 == 0 else "线下",
                    "订单日期": date,
                    "销售额": 1000 + (i % 12) * 120 + j * 250,
                    "订单量": 10 + (i % 7) + j,
                    "成本额": 600 + (i % 12) * 70 + j * 120,
                }
            )
    df = pd.DataFrame(rows)
    df["销售额"] = df["销售额"].astype(float)  # 保证离群值以浮点形式注入
    df["成本额"] = df["成本额"].astype(float)
    # 注入离群值（IQR / Z-Score 都能抓到）
    df.loc[0, "销售额"] = 99999.0
    return df


@pytest.fixture
def large_sample_df() -> pd.DataFrame:
    """高基数文本列，用于"无可绘图列"场景。"""
    return pd.DataFrame(
        {
            "唯一标识": [f"id_{i:04d}" for i in range(200)],
            "备注": [f"备注内容 {i}" for i in range(200)],
        }
    )


@pytest.fixture
def dataset(settings_env, sample_df):
    """基于 sample_df 构建的 Dataset 对象（含 schema 推断）。"""
    from src.data.loader import Dataset, infer_schema

    return Dataset(
        dataset_id="test-dataset",
        name="sales.csv",
        path="",
        df=sample_df,
        schema=infer_schema(sample_df),
    )


@pytest.fixture
def numeric_df() -> pd.DataFrame:
    """纯数值、近似正态的 DataFrame（用于 Z-Score 无异常场景）。"""
    return pd.DataFrame({"a": [10, 11, 9, 10, 12, 10, 11, 9, 10, 10, 11, 10]})


@pytest.fixture
def fake_llm_factory():
    """构造 FakeLLMClient 的工厂。"""
    from src.agent.llm import FakeLLMClient

    def _make(responses: list[str] | None = None):
        return FakeLLMClient(responses or [])

    return _make
