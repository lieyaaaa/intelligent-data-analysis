"""自研轻量状态机（Graph）。

节点与边显式注册，所有读写走 ``GraphState``；可预测、可单测、无重运行时依赖。
编排链路（planned 确定性模式）：

    intake → route → retrieve → profile → generate → guard → probes
          → execute →(失败) repair → crossvalidate → synthesize

条件跳过：
- knowledge 意图：跳过 profile/generate/guard/probes/execute/repair/crossvalidate；
- 守卫不通过 / 执行失败：进入 repair 有界修复；
- 交叉验证可由配置关闭；
- 任一步失败都落 ``state.errors`` 并走降级，不中断整条链。

预留：``LangGraphAdapter`` 占位，后续可把同一 state schema 映射到 LangGraph。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

from src.agent.llm import LLMClient
from src.agent.state import GraphState
from src.config import Settings, get_settings
from src.engines.base import EngineAdapter
from src.profiling.profile import profile_tables, render_schema_block
from src.retrieval.schema_catalog import SchemaCatalog
from src.sql.ast_guard import guard_sql
from src.sql.crossvalidate import crossvalidate_sql
from src.sql.probes import run_prechecks, summarize_probes
from src.sql.repair import repair_sql
from src.tools.base import ToolOutcome
from src.tools.nl2sql import generate_sql, plan_intent, result_to_markdown, synthesize

logger = logging.getLogger(__name__)

NodeFunc = Callable[[GraphState, dict[str, Any]], None]


@dataclass
class GraphDeps:
    """节点依赖注入容器。"""

    engine: EngineAdapter
    llm: LLMClient | None
    catalog: SchemaCatalog
    settings: Settings
    knowledge_text: str = ""


class AgentGraph:
    """确定性状态机。"""

    def __init__(self, deps: GraphDeps) -> None:
        self.deps = deps
        self.nodes: list[tuple[str, NodeFunc]] = []
        self._register_default()

    # ------------------------------------------------------------------
    def add_node(self, name: str, func: NodeFunc) -> None:
        self.nodes.append((name, func))

    def _register_default(self) -> None:
        self.add_node("intake", self._intake)
        self.add_node("route", self._route)
        self.add_node("retrieve", self._retrieve)
        self.add_node("profile", self._profile)
        self.add_node("generate", self._generate)
        self.add_node("guard", self._guard)
        self.add_node("probes", self._probes)
        self.add_node("execute", self._execute)
        self.add_node("repair", self._repair)
        self.add_node("crossvalidate", self._crossvalidate)
        self.add_node("synthesize", self._synthesize)

    # ------------------------------------------------------------------
    def run(self, state: GraphState) -> GraphState:
        for name, func in self.nodes:
            if self._should_skip(name, state):
                logger.debug("节点 %s 跳过", name)
                continue
            try:
                func(state, self.deps)
            except Exception as exc:  # noqa: BLE001 - 单节点异常不炸链
                logger.warning("节点 %s 异常：%s", name, exc)
                state.add_error(f"{name}: {type(exc).__name__}: {exc}")
        return state

    def _should_skip(self, node: str, state: GraphState) -> bool:
        if not state.question:
            return node not in ("intake", "synthesize")
        if state.intent == "knowledge":
            return node in ("profile", "generate", "guard", "probes", "execute", "repair", "crossvalidate")
        if node == "repair" and state.result is not None and state.result.ok:
            return True
        if node == "crossvalidate" and not self.deps.settings.enable_crossvalidate:
            return True
        if node == "crossvalidate" and (state.result is None or not state.result.ok):
            return True
        return False

    # ------------------------------------------------------------------
    @staticmethod
    def _intake(state: GraphState, deps: GraphDeps) -> None:
        state.question = (state.question or "").strip()
        state.tenant = state.tenant or deps.settings.default_tenant
        if not state.question:
            state.add_error("empty_message")

    def _route(self, state: GraphState, deps: GraphDeps) -> None:
        plan = plan_intent(deps.llm, state.question)
        state.intent = plan["intent"]
        state.intent_reason = plan.get("reason", "")
        state.target_tables = plan.get("target_tables", [])
        state.target_columns = plan.get("target_columns", [])

    def _retrieve(self, state: GraphState, deps: GraphDeps) -> None:
        top_k = deps.settings.rag_top_k
        threshold = deps.settings.rag_threshold
        docs = deps.catalog.retrieve(
            state.question,
            k=top_k,
            threshold=threshold,
            tables=state.target_tables or None,
            mmr_lambda=deps.settings.mmr_lambda,
        )
        state.retrieved = docs
        state.knowledge_text = "\n".join(
            f"[{i + 1}] {d.title}：{d.content[:300]}" for i, d in enumerate(docs)
        ) or deps.knowledge_text

    def _profile(self, state: GraphState, deps: GraphDeps) -> None:
        tables = state.target_tables or [d.metadata["tables"][0] for d in state.retrieved if d.metadata.get("tables")]
        tables = list(dict.fromkeys(tables))
        state.tables = profile_tables(deps.engine, tables, sample_rows=deps.settings.profile_sample_rows)
        state.schema_block = render_schema_block(state.tables)

    def _generate(self, state: GraphState, deps: GraphDeps) -> None:
        state.sql = generate_sql(
            deps.llm,
            state.question,
            state.schema_block,
            state.knowledge_text,
            history="",
            dialect=deps.engine.dialect,
            row_limit=deps.settings.sql_row_limit,
        )

    def _guard(self, state: GraphState, deps: GraphDeps) -> None:
        if not state.sql:
            state.add_error("empty_sql")
            return
        allowed = {t.name for t in deps.engine.list_tables()}
        guard = guard_sql(
            state.sql,
            dialect=deps.engine.dialect,
            row_limit=deps.settings.sql_row_limit,
            allowed_tables=allowed or None,
        )
        state.guard = guard
        if not guard.ok:
            state.add_error("guard: " + "; ".join(guard.errors))
        else:
            state.sql = guard.cleaned_sql

    def _probes(self, state: GraphState, deps: GraphDeps) -> None:
        if not deps.settings.enable_probes or not state.guard:
            return
        columns_by_table: dict[str, list[str]] = {}
        for table in state.guard.tables:
            meta = deps.engine.describe_table(table)
            if meta:
                columns_by_table[table] = meta.column_names()
        state.probes = run_prechecks(deps.engine, state.guard.tables, columns_by_table)
        state.probes_summary = summarize_probes(state.probes)

    def _execute(self, state: GraphState, deps: GraphDeps) -> None:
        if not state.sql:
            return
        state.result = deps.engine.execute(state.sql, limit=deps.settings.sql_row_limit)
        state.attempts += 1
        if not state.result.ok:
            state.add_error("execute: " + state.result.error)

    def _repair(self, state: GraphState, deps: GraphDeps) -> None:
        error = state.result.error if state.result else "SQL 未生成"
        report = repair_sql(
            deps.engine,
            deps.llm,
            state.question,
            state.schema_block,
            state.sql,
            error,
            state.probes_summary,
            dialect=deps.engine.dialect,
            max_rounds=deps.settings.sql_repair_max_rounds,
            row_limit=deps.settings.sql_row_limit,
            allowed_tables={t.name for t in deps.engine.list_tables()} or None,
        )
        state.repair = report
        if report.success:
            state.result = deps.engine.execute(report.final_sql, limit=deps.settings.sql_row_limit)
            state.sql = report.final_sql
            state.attempts += len(report.attempts)
        else:
            state.add_error("repair: " + "; ".join(a.execute_error for a in report.attempts if a.execute_error))

    def _crossvalidate(self, state: GraphState, deps: GraphDeps) -> None:
        state.crossvalidation = crossvalidate_sql(
            state.sql,
            state.result,
            deps.settings.database_dir,
            ordered=False,
            dialect=deps.engine.dialect,
        )

    def _synthesize(self, state: GraphState, deps: GraphDeps) -> None:
        answer, degraded = synthesize(
            deps.llm,
            state.question,
            state.intent,
            state.sql,
            state.result,
            state.knowledge_text,
        )
        state.answer = answer
        state.degraded = degraded or not deps.llm.available

        outcome = ToolOutcome(
            ok=state.result.ok if state.result else state.intent == "knowledge",
            tool="nl2sql",
            summary=state.intent_reason or state.intent,
            markdown=result_to_markdown(state.result) if state.result else state.knowledge_text,
            code=state.sql,
            attempts=state.attempts,
            degraded=state.degraded,
            meta={
                "intent": state.intent,
                "tables": [t.name for t in state.tables],
                "probes": state.probes_summary,
                "crossvalidation": state.crossvalidation.to_dict() if state.crossvalidation else None,
                "repair": state.repair.to_dict() if state.repair else None,
            },
        )
        state.outcomes.append(outcome)


def build_default_deps(
    engine: EngineAdapter,
    llm: LLMClient | None = None,
    catalog: SchemaCatalog | None = None,
    settings: Settings | None = None,
) -> GraphDeps:
    settings = settings or get_settings()
    catalog = catalog or SchemaCatalog(settings.catalog_dir)
    return GraphDeps(engine=engine, llm=llm, catalog=catalog, settings=settings)


# 预留：LangGraph 适配占位（本轮不引入 langgraph 依赖）
class LangGraphAdapter:  # pragma: no cover - 预留扩展点
    """后续把 GraphState 节点映射到 LangGraph StateGraph 的适配位。"""

    def __init__(self, graph: AgentGraph) -> None:
        self.graph = graph

    def to_langgraph(self) -> Any:
        raise NotImplementedError("LangGraph 适配为预留扩展点，本轮使用自研状态机")
