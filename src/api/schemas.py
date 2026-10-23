"""请求 / 响应模型（Pydantic v2）。

所有接口的返回体都保持"永不 500"的原则：业务异常转成 ``ok=False`` 的正常响应，
只有真正的路由/参数错误才由 FastAPI 返回 4xx。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


# ----------------------------------------------------------------------
# 上传
# ----------------------------------------------------------------------
class DatasetInfo(BaseModel):
    """数据集元信息。

    注意：字段在 Python 层叫 ``schema_info``，但**对外 JSON 仍然是 ``schema``**。
    原因是 pydantic v2 的 ``BaseModel.schema`` 是内置（已弃用）方法，
    直接用 ``schema`` 作为字段名会触发
    ``Field name "schema" shadows an attribute in parent BaseModel`` 告警。
    """

    model_config = ConfigDict(populate_by_name=True)

    dataset_id: str
    name: str
    row_count: int = 0
    column_count: int = 0
    created_at: str = ""
    schema_info: list[dict[str, Any]] = Field(default_factory=list, alias="schema")


class UploadResponse(BaseModel):
    ok: bool = True
    message: str = ""
    dataset: DatasetInfo | None = None
    schema_text: str = ""
    preview: str = ""
    error: str = ""


# ----------------------------------------------------------------------
# 对话
# ----------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str = Field(..., description="用户自然语言问题")
    session_id: str | None = Field(None, description="会话 ID，留空则新建")
    dataset_id: str | None = Field(None, description="数据集 ID，留空则使用会话绑定的数据集")


class ChatResponse(BaseModel):
    ok: bool = True
    session_id: str = ""
    answer: str = ""
    intent: str = ""
    plan: dict[str, Any] = Field(default_factory=dict)
    tools_used: list[str] = Field(default_factory=list)
    outcomes: list[dict[str, Any]] = Field(default_factory=list)
    figures: list[str] = Field(default_factory=list)
    degraded: bool = False
    elapsed: float = 0.0
    memory: str = ""
    error: str = ""


# ----------------------------------------------------------------------
# 健康检查 / 元信息
# ----------------------------------------------------------------------
class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = ""
    llm: dict[str, Any] = Field(default_factory=dict)
    database: str = ""
    knowledge: dict[str, Any] = Field(default_factory=dict)
    datasets: int = 0
    agent_mode: str = "planned"


class SessionInfo(BaseModel):
    session_id: str
    title: str = ""
    dataset_id: str | None = None
    message_count: int = 0
    updated_at: str = ""


class MessageInfo(BaseModel):
    role: str
    content: str = ""
    tool_name: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str = ""


class SimpleResponse(BaseModel):
    ok: bool = True
    message: str = ""
    data: Any = None
