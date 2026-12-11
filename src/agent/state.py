"""Agent 状态机的共享状态（GraphState）。

自研轻量状态机：所有节点读写同一个 ``GraphState``，字段显式可审计、可单测。
后续若接 LangGraph，字段可直接映射为其 state schema（适配层预留）。
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from typing import TYPE_CHECKING

from src.engines.base import TableMeta
from src.retrieval.hybrid import RetrievalDoc
from src.tools.base import ToolOutcome

if TYPE_CHECKING:  # 仅类型标注，避免与 sql/agent 子包循环导入
    from src.engines.base import QueryResult
    from src.sql.ast_guard import GuardResult
    from src.sql.crossvalidate import CrossValidateReport
    from src.sql.probes import ProbeResult
    from src.sql.repair import RepairReport


@dataclass
class GraphState:
    # ---- 入参 ----
    question: str = ""
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    tenant: str = "default"
    engine: str | None = None
    dsn: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)

    # ---- 路由 ----
    intent: str = "query"
    intent_reason: str = ""
    target_tables: list[str] = field(default_factory=list)
    target_columns: list[str] = field(default_factory=list)

    # ---- 检索 / 剖析 ----
    retrieved: list[RetrievalDoc] = field(default_factory=list)
    knowledge_text: str = ""
    schema_block: str = ""
    tables: list[TableMeta] = field(default_factory=list)

    # ---- SQL 链路 ----
    sql: str = ""
    guard: GuardResult | None = None
    probes: list[ProbeResult] = field(default_factory=list)
    probes_summary: dict[str, Any] = field(default_factory=dict)
    result: QueryResult | None = None
    repair: RepairReport | None = None
    crossvalidation: CrossValidateReport | None = None

    # ---- 产出 ----
    outcomes: list[ToolOutcome] = field(default_factory=list)
    figures: list[str] = field(default_factory=list)
    answer: str = ""
    degraded: bool = False
    errors: list[str] = field(default_factory=list)
    attempts: int = 0
    started: float = field(default_factory=time.perf_counter)

    # ------------------------------------------------------------------
    def elapsed(self) -> float:
        return round(time.perf_counter() - self.started, 3)

    def add_error(self, message: str) -> None:
        self.errors.append(message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "session_id": self.session_id,
            "tenant": self.tenant,
            "intent": self.intent,
            "intent_reason": self.intent_reason,
            "target_tables": self.target_tables,
            "target_columns": self.target_columns,
            "knowledge_text": self.knowledge_text[:1000],
            "sql": self.sql,
            "guard": self.guard.to_dict() if self.guard else None,
            "probes": [p.to_dict() for p in self.probes],
            "probes_summary": self.probes_summary,
            "result": self.result.to_dict() if self.result else None,
            "repair": self.repair.to_dict() if self.repair else None,
            "crossvalidation": self.crossvalidation.to_dict() if self.crossvalidation else None,
            "outcomes": [o.to_dict() for o in self.outcomes],
            "figures": self.figures,
            "answer": self.answer,
            "degraded": self.degraded,
            "errors": self.errors,
            "attempts": self.attempts,
            "elapsed": self.elapsed(),
        }
