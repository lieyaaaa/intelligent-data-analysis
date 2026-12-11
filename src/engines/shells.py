"""预留引擎壳：MySQL / PostgreSQL / Trino / Spark / ClickHouse 等。

本轮不安装对应驱动、不实际连通；部署到客户环境时：
1. 安装对应驱动（pymysql / psycopg2-binary / trino / pyspark / clickhouse-driver）；
2. 继承 ``EngineAdapter`` 实现 ``ping / list_tables / describe_table / execute``；
3. 在 ``registry.py`` 的 ``_FACTORIES`` 里登记即可。

这样做的取舍：避免在本地拖入重型驱动与 JVM/Spark 依赖，同时保留清晰的扩展点。
"""

from __future__ import annotations

from typing import Any

from src.engines.base import EngineAdapter, QueryResult, TableMeta


class NotImplementedEngine(EngineAdapter):
    """未接通引擎的占位适配器：所有调用返回结构化未配置错误。"""

    engine_name = "placeholder"
    dialect = "generic"

    def __init__(self, engine_name: str, dsn: str = "", tenant: str = "default", **kwargs: Any) -> None:
        super().__init__(dsn=dsn, tenant=tenant, **kwargs)
        self.engine_name = engine_name

    def ping(self) -> bool:
        return False

    def list_tables(self) -> list[TableMeta]:
        return []

    def describe_table(self, table: str) -> TableMeta | None:
        return None

    def execute(self, sql: str, limit: int | None = None) -> QueryResult:
        return QueryResult(
            error=f"引擎 {self.engine_name} 尚未接通：请安装驱动并实现对应适配器（见 shells.py）",
            engine=self.engine_name,
            sql=sql,
        )


# 预留引擎清单（名字 -> 展示说明）
RESERVED_ENGINES: dict[str, str] = {
    "mysql": "MySQL / 阿里云 RDS MySQL（驱动 pymysql）",
    "postgres": "PostgreSQL / 国产 PG 兼容库（驱动 psycopg2-binary）",
    "trino": "Trino / Presto 联邦查询（驱动 trino）",
    "spark": "Spark SQL / 湖仓引擎（驱动 pyspark）",
    "clickhouse": "ClickHouse 列存分析库（驱动 clickhouse-driver）",
}
