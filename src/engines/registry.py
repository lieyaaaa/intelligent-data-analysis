"""引擎注册表：按名称构造适配器，并按 (引擎, DSN, 租户) 缓存连接。

多租户约定：每个适配器实例绑定一个 ``tenant``；列表/查询都只暴露该租户可见的表。
跨租户访问在 API 中间件与数据访问层做归属校验。
"""

from __future__ import annotations

import logging
from typing import Any

from src.config import get_settings
from src.engines.base import EngineAdapter
from src.engines.duckdb_adapter import DuckDBAdapter
from src.engines.shells import NotImplementedEngine, RESERVED_ENGINES
from src.engines.sqlite_adapter import SQLiteAdapter

logger = logging.getLogger(__name__)

_FACTORIES: dict[str, type[EngineAdapter]] = {
    "duckdb": DuckDBAdapter,
    "sqlite": SQLiteAdapter,
}

_cache: dict[str, EngineAdapter] = {}


def _cache_key(engine: str, dsn: str, tenant: str) -> str:
    return f"{engine}|{dsn}|{tenant}"


def available_engines() -> dict[str, str]:
    """返回本轮真实接通的引擎说明（预留引擎单列）。"""
    real = {"duckdb": "DuckDB 内存引擎（挂载本地 CSV/Parquet，只读）", "sqlite": "SQLite 本地库（只读）"}
    return {**real, **RESERVED_ENGINES}


def get_engine(
    engine: str | None = None,
    dsn: str = "",
    tenant: str | None = None,
    data_dir: str | None = None,
    reload: bool = False,
) -> EngineAdapter:
    """获取（或构造并缓存）一个引擎适配器。

    :param engine: 引擎名；缺省取 ``settings.default_engine``
    :param dsn: 连接串；DuckDB 留空用内存库，SQLite 为空走内存库
    :param tenant: 租户标识；缺省取 ``settings.default_tenant``
    :param data_dir: DuckDB 挂载的本地数据目录；缺省取 ``settings.database_dir``
    """
    settings = get_settings()
    engine = (engine or settings.default_engine).lower()
    tenant = tenant or settings.default_tenant

    key = _cache_key(engine, dsn, tenant)
    if not reload and key in _cache:
        return _cache[key]

    if engine in _FACTORIES:
        if engine == "duckdb":
            adapter = DuckDBAdapter(dsn=dsn, tenant=tenant, data_dir=data_dir or settings.database_dir)
        else:
            adapter = _FACTORIES[engine](dsn=dsn, tenant=tenant)
    elif engine in RESERVED_ENGINES:
        adapter = NotImplementedEngine(engine_name=engine, dsn=dsn, tenant=tenant)
    else:
        adapter = NotImplementedEngine(engine_name=engine, dsn=dsn, tenant=tenant)

    _cache[key] = adapter
    return adapter


def close_all() -> None:
    """释放所有缓存连接（测试/关停时调用）。"""
    for adapter in _cache.values():
        try:
            adapter.close()
        except Exception:  # noqa: BLE001
            pass
    _cache.clear()


def reset_registry() -> None:
    """测试用：清空缓存与单例。"""
    close_all()
