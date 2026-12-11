"""Agent 门面：组装依赖、驱动状态机、汇总响应、落会话。

替代旧版 ``agent/core.py`` 的 Planner/Executor/Synthesizer 三段式；
主链路改为 Graph 状态机，工具实现可被 HTTP / MCP 复用。
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from src.agent.graph import AgentGraph, GraphDeps, build_default_deps
from src.agent.llm import LLMClient, get_llm_client
from src.agent.memory import ConversationMemory
from src.agent.state import GraphState
from src.config import Settings, get_settings
from src.data.session_store import SessionStore, get_session_store
from src.engines.registry import get_engine
from src.retrieval.schema_catalog import SchemaCatalog

logger = logging.getLogger(__name__)


class AnalysisAgent:
    """对话式只读数据分析 Agent（NL2SQL）。"""

    def __init__(
        self,
        settings: Settings | None = None,
        llm: LLMClient | None = None,
        store: SessionStore | None = None,
        catalog: SchemaCatalog | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm if llm is not None else get_llm_client(self.settings)
        self.store = store or get_session_store(self.settings.resolved_database_url)
        self.catalog = catalog
        self._catalog_cache: dict[str, SchemaCatalog] = {}

    # ------------------------------------------------------------------
    def _get_catalog(self, engine_name: str, tenant: str) -> SchemaCatalog:
        key = f"{engine_name}|{tenant}"
        if key not in self._catalog_cache:
            catalog = SchemaCatalog(self.settings.catalog_dir)
            self._catalog_cache[key] = catalog
        return self._catalog_cache[key]

    # ------------------------------------------------------------------
    def chat(
        self,
        message: str,
        *,
        session_id: str | None = None,
        tenant: str | None = None,
        engine: str | None = None,
        dsn: str = "",
        persist: bool = True,
    ) -> dict[str, Any]:
        message = (message or "").strip()
        session_id = session_id or uuid.uuid4().hex[:12]
        tenant = tenant or self.settings.default_tenant

        if not message:
            return self._response(
                GraphState(question="", session_id=session_id, tenant=tenant),
                answer="请先描述你想分析的问题，例如「各品牌净收入排名前五」。",
                error="empty_message",
            )

        # 记忆加载
        history: list[dict[str, Any]] = []
        memory = ConversationMemory(session_id=session_id)
        try:
            if persist:
                history = self.store.get_history(session_id, limit=20)
            memory.load(history)
        except Exception as exc:  # noqa: BLE001
            logger.warning("记忆加载失败：%s", exc)

        if persist:
            self._safe_persist(session_id, "user", message, tenant)

        # 引擎与目录（按租户隔离）
        adapter = get_engine(engine=engine, dsn=dsn, tenant=tenant)
        catalog = self._get_catalog(adapter.engine_name, tenant)
        try:
            catalog.build_index(adapter, sample_rows=self.settings.profile_sample_rows)
        except Exception as exc:  # noqa: BLE001
            logger.warning("目录构建失败：%s", exc)

        state = GraphState(
            question=message,
            session_id=session_id,
            tenant=tenant,
            engine=adapter.engine_name,
            dsn=dsn,
            history=memory.render(),
        )
        deps = GraphDeps(
            engine=adapter,
            llm=self.llm,
            catalog=catalog,
            settings=self.settings,
        )
        AgentGraph(deps).run(state)

        memory.append("user", message)
        memory.append("assistant", state.answer)
        memory.maybe_summarize(self.llm)

        if persist:
            self._safe_persist(
                session_id,
                "assistant",
                state.answer,
                tenant,
                payload={
                    "intent": state.intent,
                    "engine": state.engine,
                    "sql": state.sql,
                    "degraded": state.degraded,
                    "errors": state.errors,
                },
            )

        return self._response(state)

    # ------------------------------------------------------------------
    def _safe_persist(
        self,
        session_id: str,
        role: str,
        content: str,
        tenant: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        try:
            self.store.append_message(session_id, role, content, tenant=tenant, payload=payload)
        except Exception as exc:  # noqa: BLE001
            logger.warning("会话落库失败：%s", exc)

    @staticmethod
    def _response(state: GraphState, answer: str | None = None, error: str = "") -> dict[str, Any]:
        return {
            "ok": not state.errors or state.intent == "knowledge",
            "session_id": state.session_id,
            "tenant": state.tenant,
            "answer": answer if answer is not None else state.answer,
            "intent": state.intent,
            "plan": {"intent": state.intent, "reason": state.intent_reason, "tables": [t.name for t in state.tables]},
            "tools_used": [o.tool for o in state.outcomes],
            "outcomes": [o.to_dict() for o in state.outcomes],
            "figures": state.figures,
            "degraded": state.degraded,
            "elapsed": state.elapsed(),
            "errors": state.errors,
            "result": state.result.to_dict() if state.result else None,
            "sql": state.sql,
            "crossvalidation": state.crossvalidation.to_dict() if state.crossvalidation else None,
            "error": error or (state.errors[-1] if state.errors else ""),
        }

    # ------------------------------------------------------------------
    def health(self) -> dict[str, Any]:
        return {
            "llm": self.llm.health(),
            "agent_mode": self.settings.agent_mode,
            "default_engine": self.settings.default_engine,
        }


_agent: AnalysisAgent | None = None


def get_agent(reload: bool = False) -> AnalysisAgent:
    global _agent
    if _agent is None or reload:
        _agent = AnalysisAgent()
    return _agent


def reset_agent() -> None:
    global _agent
    _agent = None
