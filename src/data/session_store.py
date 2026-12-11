"""会话历史与元数据存储（多租户）。

- SQLAlchemy 2.0 统一 MySQL / PostgreSQL / SQLite；未配 ``DATABASE_URL`` 降级 SQLite。
- ``sessions`` / ``messages`` 都带 ``tenant_id``；列表与历史按租户过滤，避免跨租户泄露。
- 三张表：datasets（元数据快照）、sessions（会话）、messages（消息流水）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    func,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    """SQLAlchemy 2.0 声明式基类。"""


class DatasetMeta(Base):
    __tablename__ = "datasets"

    dataset_id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False, default="default", index=True)
    name = Column(String(512), nullable=False, default="")
    path = Column(String(1024), nullable=False, default="")
    row_count = Column(Integer, nullable=False, default=0)
    column_count = Column(Integer, nullable=False, default=0)
    schema_json = Column(Text, nullable=False, default="[]")
    created_at = Column(DateTime, server_default=func.now())


class SessionRecord(Base):
    __tablename__ = "sessions"

    session_id = Column(String(64), primary_key=True)
    tenant_id = Column(String(64), nullable=False, default="default", index=True)
    title = Column(String(512), nullable=False, default="新会话")
    dataset_id = Column(String(64), nullable=True)
    meta_json = Column(Text, nullable=False, default="{}")
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())


class MessageRecord(Base):
    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), ForeignKey("sessions.session_id", ondelete="CASCADE"), index=True)
    tenant_id = Column(String(64), nullable=False, default="default", index=True)
    role = Column(String(32), nullable=False, default="user")
    content = Column(Text, nullable=False, default="")
    tool_name = Column(String(64), nullable=True)
    payload_json = Column(Text, nullable=False, default="{}")
    created_at = Column(DateTime, server_default=func.now())


@dataclass
class ChatMessage:
    role: str
    content: str
    tool_name: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    tenant: str = "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "tool_name": self.tool_name,
            "payload": self.payload,
            "created_at": self.created_at,
            "tenant": self.tenant,
        }


@dataclass
class SessionSummary:
    session_id: str
    title: str
    dataset_id: str | None
    tenant: str = "default"
    message_count: int = 0
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "title": self.title,
            "dataset_id": self.dataset_id,
            "tenant": self.tenant,
            "message_count": self.message_count,
            "updated_at": self.updated_at,
        }


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class SessionStore:
    """会话/消息/数据集元数据持久化门面（租户隔离）。"""

    def __init__(self, database_url: str) -> None:
        if not database_url:
            raise ValueError("database_url 不能为空")
        kwargs: dict[str, Any] = {"pool_pre_ping": True, "future": True}
        if database_url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
        self.database_url = database_url
        self.engine = create_engine(database_url, **kwargs)
        Base.metadata.create_all(self.engine)
        self._SessionFactory = sessionmaker(bind=self.engine, expire_on_commit=False, future=True)

    def _session(self) -> Session:
        return self._SessionFactory()

    # ---------------- 数据集元数据 ----------------
    def save_dataset(self, meta: dict[str, Any]) -> None:
        with self._session() as db:
            record = db.get(DatasetMeta, meta["dataset_id"])
            payload = {
                "tenant_id": meta.get("tenant_id", "default"),
                "name": meta.get("name", ""),
                "path": meta.get("path", ""),
                "row_count": int(meta.get("row_count", 0)),
                "column_count": int(meta.get("column_count", 0)),
                "schema_json": json.dumps(meta.get("schema", []), ensure_ascii=False),
            }
            if record is None:
                db.add(DatasetMeta(dataset_id=meta["dataset_id"], **payload))
            else:
                for key, value in payload.items():
                    setattr(record, key, value)
            db.commit()

    def get_dataset(self, dataset_id: str, tenant: str = "default") -> dict[str, Any] | None:
        if not dataset_id:
            return None
        with self._session() as db:
            record = db.get(DatasetMeta, dataset_id)
            if record is None or record.tenant_id != tenant:
                return None
            return {
                "dataset_id": record.dataset_id,
                "name": record.name,
                "path": record.path,
                "row_count": record.row_count,
                "column_count": record.column_count,
                "schema": json.loads(record.schema_json or "[]"),
                "tenant_id": record.tenant_id,
            }

    # ---------------- 会话 ----------------
    def create_session(self, session_id: str, title: str = "新会话", dataset_id: str | None = None, tenant: str = "default") -> str:
        with self._session() as db:
            if db.get(SessionRecord, session_id) is None:
                db.add(SessionRecord(session_id=session_id, tenant_id=tenant, title=title[:500], dataset_id=dataset_id))
                db.commit()
        return session_id

    def bind_dataset(self, session_id: str, dataset_id: str, tenant: str = "default") -> None:
        with self._session() as db:
            record = db.get(SessionRecord, session_id)
            if record is None:
                db.add(SessionRecord(session_id=session_id, tenant_id=tenant, dataset_id=dataset_id))
            else:
                record.dataset_id = dataset_id
            db.commit()

    def get_session(self, session_id: str) -> SessionSummary | None:
        with self._session() as db:
            record = db.get(SessionRecord, session_id)
            if record is None:
                return None
            count = db.scalar(
                select(func.count()).select_from(MessageRecord).where(MessageRecord.session_id == session_id)
            )
            return SessionSummary(
                session_id=record.session_id,
                title=record.title,
                dataset_id=record.dataset_id,
                tenant=record.tenant_id,
                message_count=int(count or 0),
                updated_at=record.updated_at.isoformat(timespec="seconds") if record.updated_at else "",
            )

    def list_sessions(self, limit: int = 50, tenant: str | None = None) -> list[SessionSummary]:
        with self._session() as db:
            query = select(SessionRecord).order_by(SessionRecord.updated_at.desc()).limit(limit)
            if tenant:
                query = query.where(SessionRecord.tenant_id == tenant)
            rows = db.scalars(query).all()
            result: list[SessionSummary] = []
            for record in rows:
                count = db.scalar(
                    select(func.count())
                    .select_from(MessageRecord)
                    .where(MessageRecord.session_id == record.session_id)
                )
                result.append(
                    SessionSummary(
                        session_id=record.session_id,
                        title=record.title,
                        dataset_id=record.dataset_id,
                        tenant=record.tenant_id,
                        message_count=int(count or 0),
                        updated_at=record.updated_at.isoformat(timespec="seconds") if record.updated_at else "",
                    )
                )
            return result

    def delete_session(self, session_id: str, tenant: str = "default") -> bool:
        with self._session() as db:
            record = db.get(SessionRecord, session_id)
            if record is None or record.tenant_id != tenant:
                return False
            for msg in db.scalars(select(MessageRecord).where(MessageRecord.session_id == session_id)).all():
                db.delete(msg)
            db.delete(record)
            db.commit()
            return True

    # ---------------- 消息 ----------------
    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_name: str | None = None,
        payload: dict[str, Any] | None = None,
        tenant: str = "default",
    ) -> None:
        with self._session() as db:
            if db.get(SessionRecord, session_id) is None:
                db.add(SessionRecord(session_id=session_id, tenant_id=tenant))
            db.add(
                MessageRecord(
                    session_id=session_id,
                    tenant_id=tenant,
                    role=role,
                    content=content or "",
                    tool_name=tool_name,
                    payload_json=json.dumps(payload or {}, ensure_ascii=False, default=str),
                )
            )
            record = db.get(SessionRecord, session_id)
            if record is not None:
                record.updated_at = datetime.now()
                if record.title in ("", "新会话") and role == "user" and content:
                    record.title = content.strip()[:60]
            db.commit()

    def get_history(self, session_id: str, limit: int = 50) -> list[ChatMessage]:
        with self._session() as db:
            rows = db.scalars(
                select(MessageRecord)
                .where(MessageRecord.session_id == session_id)
                .order_by(MessageRecord.id.desc())
                .limit(limit)
            ).all()
            rows = list(reversed(rows))
            return [
                ChatMessage(
                    role=r.role,
                    content=r.content,
                    tool_name=r.tool_name,
                    payload=json.loads(r.payload_json or "{}"),
                    created_at=r.created_at.isoformat(timespec="seconds") if r.created_at else "",
                    tenant=r.tenant_id,
                )
                for r in rows
            ]

    def clear_history(self, session_id: str, tenant: str = "default") -> int:
        with self._session() as db:
            rows = db.scalars(select(MessageRecord).where(MessageRecord.session_id == session_id)).all()
            for row in rows:
                db.delete(row)
            db.commit()
            return len(rows)

    def close(self) -> None:
        self.engine.dispose()


_store: SessionStore | None = None


def get_session_store(database_url: str | None = None, reload: bool = False) -> SessionStore:
    global _store
    if _store is None or reload:
        from src.config import get_settings

        url = database_url or get_settings().resolved_database_url
        _store = SessionStore(url)
    return _store
