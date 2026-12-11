"""对外接口数据模型（Pydantic v2）。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., description="自然语言分析问题")
    session_id: str | None = Field(default=None, description="会话 ID；缺省新建")
    tenant: str | None = Field(default=None, description="租户标识；缺省取默认租户")
    engine: str | None = Field(default=None, description="引擎名：duckdb/sqlite/预留引擎")
    dsn: str = Field(default="", description="引擎连接串；内存库留空")
    persist: bool = Field(default=True, description="是否落会话历史")


class ChatResponse(BaseModel):
    ok: bool
    session_id: str
    tenant: str
    answer: str
    intent: str
    plan: dict[str, Any] = Field(default_factory=dict)
    tools_used: list[str] = Field(default_factory=list)
    outcomes: list[dict[str, Any]] = Field(default_factory=list)
    figures: list[str] = Field(default_factory=list)
    degraded: bool = False
    elapsed: float = 0.0
    errors: list[str] = Field(default_factory=list)
    result: dict[str, Any] | None = None
    sql: str = ""
    crossvalidation: dict[str, Any] | None = None
    error: str = ""


class SessionSummaryOut(BaseModel):
    session_id: str
    title: str
    dataset_id: str | None = None
    tenant: str = "default"
    message_count: int = 0
    updated_at: str = ""


class MessageOut(BaseModel):
    role: str
    content: str
    tool_name: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str = ""
    tenant: str = "default"


class ToolCallRequest(BaseModel):
    arguments: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str = "ok"
    llm: dict[str, Any] = Field(default_factory=dict)
    agent_mode: str
    default_engine: str
    engines: dict[str, str] = Field(default_factory=dict)
