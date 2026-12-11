"""HTTP 路由：对话、会话、引擎/表目录、知识检索、工具调用与 MCP 清单。

鉴权与租户：
- ``AUTH_ENABLED=true`` 时校验 ``X-API-Key``，并从配置映射出租户；
- 关闭鉴权时，租户取 ``X-Tenant-Id`` 或默认租户（仅用于本地/内网演示）。
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import JSONResponse

from src.agent.service import AnalysisAgent, get_agent
from src.api.schemas import ChatRequest, ChatResponse, MessageOut, SessionSummaryOut, ToolCallRequest
from src.config import Settings, get_settings
from src.engines.registry import available_engines, get_engine
from src.mcp.server import build_tool_schemas
from src.rag_knowledge.loader import get_knowledge_base
from src.tools.default_registry import build_default_registry

logger = logging.getLogger(__name__)
router = APIRouter()


# ----------------------------------------------------------------------
# 鉴权 / 租户依赖
# ----------------------------------------------------------------------
def _resolve_tenant(
    settings: Settings,
    api_key: str | None,
    tenant_header: str | None,
) -> str:
    if not settings.auth_enabled:
        return tenant_header or settings.default_tenant
    if not api_key:
        raise HTTPException(status_code=401, detail="缺少 X-API-Key")
    for entry in settings.api_keys:
        if entry.get("api_key") == api_key:
            return entry.get("tenant_id", tenant_header or settings.default_tenant)
    raise HTTPException(status_code=403, detail="API Key 无效")


def tenant_dependency(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
) -> str:
    return _resolve_tenant(get_settings(), x_api_key, x_tenant_id)


def get_agent_instance() -> AnalysisAgent:
    return get_agent()


def _engine_context(tenant: str, engine: str | None, dsn: str) -> dict[str, Any]:
    settings = get_settings()
    adapter = get_engine(engine=engine, dsn=dsn, tenant=tenant)
    return {"engine": adapter, "settings": settings, "tenant": tenant}


# ----------------------------------------------------------------------
# 健康 / 目录
# ----------------------------------------------------------------------
@router.get("/health", response_model=dict)
def health(agent: AnalysisAgent = Depends(get_agent_instance)) -> dict[str, Any]:
    return {
        "status": "ok",
        "llm": agent.health()["llm"],
        "agent_mode": agent.health()["agent_mode"],
        "default_engine": agent.health()["default_engine"],
        "engines": available_engines(),
    }


@router.get("/engines")
def list_engines() -> dict[str, Any]:
    return {"engines": available_engines(), "default": get_settings().default_engine}


@router.get("/tables")
def list_tables(tenant: str = Depends(tenant_dependency), engine: str | None = None, dsn: str = "") -> dict[str, Any]:
    context = _engine_context(tenant, engine, dsn)
    adapter = context["engine"]
    tables = adapter.list_tables()
    return {
        "tenant": tenant,
        "engine": adapter.engine_name,
        "tables": [
            {"name": t.name, "row_count": t.row_count, "columns": [c.name for c in t.columns]}
            for t in tables
        ],
    }


@router.get("/knowledge")
def knowledge_stats(tenant: str = Depends(tenant_dependency)) -> dict[str, Any]:
    kb = get_knowledge_base()
    return {"tenant": tenant, **kb.stats(), "documents": kb.list_documents()}


# ----------------------------------------------------------------------
# 对话
# ----------------------------------------------------------------------
@router.post("/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    tenant: str = Depends(tenant_dependency),
    agent: AnalysisAgent = Depends(get_agent_instance),
) -> ChatResponse:
    result = agent.chat(
        payload.message,
        session_id=payload.session_id,
        tenant=payload.tenant or tenant,
        engine=payload.engine,
        dsn=payload.dsn,
        persist=payload.persist,
    )
    return ChatResponse(**result)


# ----------------------------------------------------------------------
# 会话
# ----------------------------------------------------------------------
@router.get("/sessions")
def list_sessions(tenant: str = Depends(tenant_dependency), agent: AnalysisAgent = Depends(get_agent_instance)) -> dict[str, Any]:
    sessions = agent.store.list_sessions(tenant=tenant)
    return {"sessions": [SessionSummaryOut(**s.to_dict()).model_dump() for s in sessions]}


@router.get("/sessions/{session_id}/messages")
def session_messages(session_id: str, tenant: str = Depends(tenant_dependency), agent: AnalysisAgent = Depends(get_agent_instance)) -> dict[str, Any]:
    messages = agent.store.get_history(session_id)
    own = [m for m in messages if m.tenant == tenant]
    return {"session_id": session_id, "tenant": tenant, "messages": [MessageOut(**m.to_dict()).model_dump() for m in own]}


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str, tenant: str = Depends(tenant_dependency), agent: AnalysisAgent = Depends(get_agent_instance)) -> dict[str, Any]:
    removed = agent.store.delete_session(session_id, tenant=tenant)
    return {"session_id": session_id, "deleted": removed}


# ----------------------------------------------------------------------
# 工具 / MCP 清单
# ----------------------------------------------------------------------
@router.get("/mcp/tools")
def mcp_tool_list(tenant: str = Depends(tenant_dependency)) -> dict[str, Any]:
    registry = build_default_registry()
    return {"tenant": tenant, "tools": build_tool_schemas(registry)}


@router.post("/tools/{tool_name}")
def call_tool_endpoint(
    tool_name: str,
    payload: ToolCallRequest,
    tenant: str = Depends(tenant_dependency),
    engine: str | None = None,
    dsn: str = "",
) -> JSONResponse:
    registry = build_default_registry()
    context = _engine_context(tenant, engine, dsn)
    outcome = registry.call(tool_name, payload.arguments, context)
    return JSONResponse(status_code=200 if outcome.ok else 400, content=outcome.to_dict())
