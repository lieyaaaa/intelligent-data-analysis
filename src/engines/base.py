"""引擎适配器抽象层。

目标：Agent **不搬迁客户数据**，只通过统一的只读接口访问客户已有的多引擎、
多格式、多租户环境。新增引擎只需实现 ``EngineAdapter`` 接口并在注册表登记。

当前真实接通：``duckdb``（CSV/本地文件分析 + 交叉验证）、``sqlite``。
预留壳：MySQL / PostgreSQL / Trino / Spark / ClickHouse（见 ``shells.py``），
驱动与连接串由部署方提供，本轮不实际连通。
"""

from __future__ import annotations

import abc
import time
from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass
class ColumnMeta:
    """列级元信息（供 Schema 检索与 SQL 生成）。"""

    name: str
    dtype: str = ""
    kind: str = ""  # numeric | datetime | bool | categorical | text
    description: str = ""
    sample_values: list[Any] = field(default_factory=list)
    null_ratio: float = 0.0
    unique_count: int = 0


@dataclass
class TableMeta:
    """表级元信息。"""

    name: str
    description: str = ""
    row_count: int | None = None
    columns: list[ColumnMeta] = field(default_factory=list)
    tenant: str = "default"

    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


@dataclass
class QueryResult:
    """统一查询结果（只读）。"""

    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    error: str = ""
    engine: str = ""
    elapsed: float = 0.0
    sql: str = ""
    # 交叉验证等附加信息
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.error

    def to_records(self) -> list[dict[str, Any]]:
        return [dict(zip(self.columns, row)) for row in self.rows]


class EngineAdapter(abc.ABC):
    """引擎适配器接口。所有方法都应在失败时返回结构化错误，而不是抛到主链路。"""

    engine_name: str = "base"
    dialect: str = "generic"

    def __init__(self, dsn: str = "", tenant: str = "default", **kwargs: Any) -> None:
        self.dsn = dsn
        self.tenant = tenant
        self.options = kwargs

    @abc.abstractmethod
    def ping(self) -> bool:
        """连通性自检。"""

    @abc.abstractmethod
    def list_tables(self) -> list[TableMeta]:
        """列出当前租户可见的表（含列元信息）。"""

    @abc.abstractmethod
    def describe_table(self, table: str) -> TableMeta | None:
        """返回单表元信息；表不存在返回 None。"""

    @abc.abstractmethod
    def execute(self, sql: str, limit: int | None = None) -> QueryResult:
        """执行只读 SQL，返回 ``QueryResult``。"""

    def close(self) -> None:  # 可选释放资源
        return None

    # ------------------------------------------------------------------
    def __enter__(self) -> "EngineAdapter":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _timed(start: float) -> float:
    return round(time.perf_counter() - start, 4)
