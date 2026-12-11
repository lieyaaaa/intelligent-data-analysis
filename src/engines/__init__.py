"""引擎适配层：多引擎只读访问，不搬迁客户数据。"""

from src.engines.base import ColumnMeta, EngineAdapter, QueryResult, TableMeta
from src.engines.registry import available_engines, get_engine, reset_registry

__all__ = [
    "ColumnMeta",
    "EngineAdapter",
    "QueryResult",
    "TableMeta",
    "available_engines",
    "get_engine",
    "reset_registry",
]
