"""SQLite 适配器：本地文件库或内存库，零外部依赖，适合演示与单测。"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

from src.engines.base import ColumnMeta, EngineAdapter, QueryResult, TableMeta, _timed


class SQLiteAdapter(EngineAdapter):
    engine_name = "sqlite"
    dialect = "sqlite"

    def __init__(self, dsn: str = "", tenant: str = "default", **kwargs: Any) -> None:
        super().__init__(dsn=dsn, tenant=tenant, **kwargs)
        # dsn 为文件路径；":memory:" 或空 -> 内存库
        target = dsn if dsn and dsn != ":memory:" else ":memory:"
        if target != ":memory:":
            Path(target).parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(target, check_same_thread=False)
        self._con.row_factory = sqlite3.Row

    def ping(self) -> bool:
        try:
            self._con.execute("SELECT 1")
            return True
        except sqlite3.Error:
            return False

    def list_tables(self) -> list[TableMeta]:
        try:
            rows = self._con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
            return [TableMeta(name=r[0], tenant=self.tenant) for r in rows]
        except sqlite3.Error:
            return []

    def describe_table(self, table: str) -> TableMeta | None:
        if table not in {t.name for t in self.list_tables()}:
            return None
        try:
            rows = self._con.execute(f'PRAGMA table_info("{table}")').fetchall()
            columns = [ColumnMeta(name=r[1], dtype=r[2]) for r in rows]
            return TableMeta(name=table, columns=columns, tenant=self.tenant)
        except sqlite3.Error:
            return None

    def execute(self, sql: str, limit: int | None = None) -> QueryResult:
        started = time.perf_counter()
        if not sql or not sql.strip():
            return QueryResult(error="空 SQL", engine=self.engine_name)
        try:
            cur = self._con.execute(sql)
            columns = [d[0] for d in cur.description] if cur.description else []
            rows = cur.fetchall()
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
        except sqlite3.Error as exc:
            return QueryResult(
                error=f"sqlite3.Error: {exc}",
                engine=self.engine_name,
                elapsed=_timed(started),
                sql=sql,
            )

    def close(self) -> None:
        try:
            self._con.close()
        except sqlite3.Error:
            pass
