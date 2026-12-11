"""DuckDB 适配器：把本地 CSV/Parquet 目录挂载为只读表，不搬迁原始数据。

用途：
1. 评测/本地分析的默认引擎（OCG-120 的 CSV 直接 read_csv_auto 挂载）。
2. 作为 WrenAI 思路中的「交叉验证」旁路：在独立内存连接里复算关键 Query。

注意：写入类语句由 ``sql.ast_guard`` 前置拦截；本适配器只暴露 ``execute`` 只读查询。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.engines.base import ColumnMeta, EngineAdapter, QueryResult, TableMeta, _timed

logger = logging.getLogger(__name__)

_SKIP_SUFFIXES = {".sha256sums", ".meta.json"}


class DuckDBAdapter(EngineAdapter):
    engine_name = "duckdb"
    dialect = "duckdb"

    def __init__(
        self,
        dsn: str = "",
        tenant: str = "default",
        data_dir: str | Path | None = None,
        read_only: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(dsn=dsn, tenant=tenant, **kwargs)
        import duckdb

        self._duckdb = duckdb
        self.data_dir = Path(data_dir) if data_dir else None
        self.read_only = read_only
        # 内存连接：dsn 为空 -> :memory:；否则落到文件库
        self._con = duckdb.connect(dsn or ":memory:")
        self._tables: dict[str, TableMeta] = {}
        if self.data_dir and self.data_dir.exists():
            self._attach_csv_dir(self.data_dir)

    # ------------------------------------------------------------------
    def _attach_csv_dir(self, directory: Path) -> None:
        for path in sorted(directory.glob("*.csv")):
            if path.suffix.lower() in _SKIP_SUFFIXES:
                continue
            table = path.stem
            try:
                self._con.execute(
                    f'CREATE TABLE "{table}" AS SELECT * FROM read_csv_auto(?, sample_size=-1)',
                    [str(path)],
                )
                self._tables[table] = TableMeta(name=table, tenant=self.tenant)
            except Exception as exc:  # noqa: BLE001 - 坏 CSV 跳过，YAML 为准
                logger.warning("挂载 %s 失败：%s", path.name, exc)

    # ------------------------------------------------------------------
    def ping(self) -> bool:
        try:
            self._con.execute("SELECT 1")
            return True
        except Exception:  # noqa: BLE001
            return False

    def list_tables(self) -> list[TableMeta]:
        if not self._tables:
            try:
                rows = self._con.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema='main'"
                ).fetchall()
                self._tables = {r[0]: TableMeta(name=r[0], tenant=self.tenant) for r in rows}
            except Exception:  # noqa: BLE001
                return []
        for meta in self._tables.values():
            if not meta.columns:
                meta.columns = self._inspect_columns(meta.name)
        return list(self._tables.values())

    def _inspect_columns(self, table: str) -> list[ColumnMeta]:
        try:
            rows = self._con.execute(f'DESCRIBE "{table}"').fetchall()
            return [ColumnMeta(name=r[0], dtype=r[1]) for r in rows]
        except Exception:  # noqa: BLE001
            return []

    def describe_table(self, table: str) -> TableMeta | None:
        meta = self._tables.get(table)
        if meta is None:
            if table in {t.name for t in self.list_tables()}:
                meta = TableMeta(name=table, tenant=self.tenant)
                self._tables[table] = meta
            else:
                return None
        if not meta.columns:
            meta.columns = self._inspect_columns(table)
        return meta

    # ------------------------------------------------------------------
    def execute(self, sql: str, limit: int | None = None) -> QueryResult:
        import time

        started = time.perf_counter()
        if not sql or not sql.strip():
            return QueryResult(error="空 SQL", engine=self.engine_name)
        try:
            rel = self._con.execute(sql)
            columns = [desc[0] for desc in rel.description] if rel.description else []
            rows = rel.fetchall()
            truncated = False
            if limit is not None and len(rows) > limit:
                rows = rows[:limit]
                truncated = True
            return QueryResult(
                columns=columns,
                rows=[list(r) for r in rows],
                row_count=len(rows),
                truncated=truncated,
                engine=self.engine_name,
                elapsed=_timed(started),
                sql=sql,
            )
        except Exception as exc:  # noqa: BLE001 - 统一结构化错误
            return QueryResult(
                error=f"{type(exc).__name__}: {exc}",
                engine=self.engine_name,
                elapsed=_timed(started),
                sql=sql,
            )

    def close(self) -> None:
        try:
            self._con.close()
        except Exception:  # noqa: BLE001
            pass
