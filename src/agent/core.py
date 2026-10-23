"""LangChain Agent 编排层 —— 对话式数据分析的大脑。

## 架构（两条可切换的执行链）

### A. planned 模式（默认，确定性）
    提问
      → Planner：用 INTENT_PROMPT 让 LLM 产出 {intent, need_knowledge, need_chart}
        （LLM 不可用时用 `_rule_based_plan` 关键词兜底）
      → Executor：按 Plan 依次调用 LangChain Tool
          knowledge → query_knowledge
          anomaly   → detect_anomaly
          query/trend/compare → query_data [+ visualize_data]
      → Synthesizer：CONCLUSION_PROMPT 生成「现状 / 原因 / 建议」三段式结论
      → Persist：写入 SessionStore，并更新多轮记忆摘要

选择 planned 作为默认，是因为它：可预测、可单测、token 消耗低、
且每一步失败都有明确降级动作，符合"工程要求（至关重要）"里的兜底约束。

### B. autonomous 模式（可选，自由）
    ``build_agent_executor()`` 用 LangChain ``create_tool_calling_agent`` +
    ``AgentExecutor``，让模型自己决定调用哪些工具、调用几轮。
    通过环境变量 ``AGENT_MODE=autonomous`` 或构造参数开启。
    该模式下仍复用同一套工具与同一套兜底逻辑（工具内部自带 try-except）。
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.agent.llm import LLMClient, LLMError, Message, get_llm_client, parse_json_block
from src.agent.memory import ConversationMemory
from src.agent.prompts import (
    CONCLUSION_PROMPT,
    FALLBACK_CONCLUSION,
    INTENT_PROMPT,
    SYSTEM_PROMPT,
)
from src.data.loader import Dataset, DatasetRegistry, get_registry
from src.data.session_store import ChatMessage, SessionStore, get_session_store
from src.tools.base import ToolOutcome
from src.tools.detect_anomaly import detect_anomaly_impl, make_detect_anomaly_tool
from src.tools.query_data import make_query_data_tool, query_data_impl
from src.tools.query_knowledge import make_query_knowledge_tool, query_knowledge_impl
from src.tools.visualize_data import make_visualize_data_tool, visualize_data_impl

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# 意图与关键词（无 LLM 时的规则兜底）
# ----------------------------------------------------------------------
INTENTS = ("query", "trend", "anomaly", "compare", "knowledge")

KEYWORDS: dict[str, tuple[str, ...]] = {
    "knowledge": (
        "口径", "怎么算", "如何计算", "定义", "规则", "制度", "表结构", "字段含义",
        "说明书", "流程", "规范", "指标是什么",
    ),
    "anomaly": (
        "异常", "离群", "outlier", "突增", "突降", "不正常", "波动大", "偏离",
        "可疑", "暴涨", "暴跌", "问题数据",
    ),
    "compare": (
        "对比", "比较", "排名", "top", "排名前", "环比", "同比", "贡献", "vs",
        "相比", "谁更高", "哪个更好", "占比如", "份额",
    ),
    "trend": ("趋势", "走势", "变化", "增长", "下降", "月度", "每日", "时间轴", "曲线", "下滑", "上升"),
}

CHART_KEYWORDS = ("画", "图", "chart", "可视化", "趋势图", "柱状", "折线", "饼图", "散点", "箱线", "热力")


@dataclass
class Plan:
    intent: str = "query"
    tools: list[str] = field(default_factory=list)
    need_knowledge: bool = False
    need_chart: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "tools": self.tools,
            "need_knowledge": self.need_knowledge,
            "need_chart": self.need_chart,
            "reason": self.reason,
        }


@dataclass
class AgentResponse:
    answer: str
    intent: str
    plan: dict[str, Any]
    tools_used: list[str]
    outcomes: list[dict[str, Any]]
    figures: list[str] = field(default_factory=list)
    degraded: bool = False
    elapsed: float = 0.0
    memory: str = ""
    session_id: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "intent": self.intent,
            "plan": self.plan,
            "tools_used": self.tools_used,
            "outcomes": self.outcomes,
            "figures": self.figures,
            "degraded": self.degraded,
            "elapsed": round(self.elapsed, 3),
            "memory": self.memory,
            "session_id": self.session_id,
            "error": self.error,
        }


# ----------------------------------------------------------------------
# 规则式规划器（无 LLM 兜底）
# ----------------------------------------------------------------------
def rule_based_plan(message: str) -> Plan:
    text = (message or "").lower()
    intent = "query"

    # 优先级：knowledge > anomaly > compare > trend > query
    for candidate in ("knowledge", "anomaly", "compare", "trend"):
        if any(kw in text for kw in KEYWORDS[candidate]):
            intent = candidate
            break

    need_chart = any(kw in text for kw in CHART_KEYWORDS)
    need_knowledge = intent == "knowledge" or any(kw in text for kw in KEYWORDS["knowledge"])

    tools: list[str] = []
    if intent == "knowledge":
        tools.append("query_knowledge")
    elif intent == "anomaly":
        tools.append("detect_anomaly")
        if need_chart:
            tools.append("visualize_data")
    else:
        tools.append("query_data")
        if need_chart or intent in ("trend", "compare"):
            tools.append("visualize_data")

    return Plan(
        intent=intent,
        tools=tools,
        need_knowledge=need_knowledge,
        need_chart=need_chart,
        reason="规则匹配（LLM 不可用或规划失败时的兜底）",
    )


# ----------------------------------------------------------------------
# Agent
# ----------------------------------------------------------------------
class DataAnalysisAgent:
    """对话式数据分析 Agent。"""

    def __init__(
        self,
        llm: LLMClient | None = None,
        settings: Any = None,
        registry: DatasetRegistry | None = None,
        session_store: SessionStore | None = None,
        knowledge_base: Any = None,
        mode: str | None = None,
    ) -> None:
        from src.config import get_settings

        self.settings = settings or get_settings()
        self.llm = llm if llm is not None else get_llm_client(self.settings)
        self.registry = registry or get_registry()
        self.store = session_store or get_session_store()
        self.knowledge_base = knowledge_base
        self.mode = (mode or getattr(self.settings, "agent_mode", "planned")).lower()

    # ------------------------------------------------------------------
    # 数据集
    # ------------------------------------------------------------------
    def register_dataset(self, df: pd.DataFrame, filename: str, raw: bytes | None = None) -> Dataset:
        """上传并登记数据集（内存 + 磁盘 + 元数据落库）。"""
        dataset = self.registry.register(df, filename, raw)
        try:
            self.store.save_dataset(dataset.to_meta())
        except Exception as exc:  # noqa: BLE001 - 落库失败不影响分析
            logger.warning("数据集元数据落库失败：%s", exc)
        return dataset

    def get_dataset(self, dataset_id: str) -> Dataset | None:
        dataset = self.registry.get(dataset_id)
        if dataset is None:
            meta = self.store.get_dataset(dataset_id)
            if meta:
                logger.info("元数据存在但 DataFrame 不可恢复：%s", dataset_id)
        return dataset

    @property
    def llm_ready(self) -> bool:
        return bool(self.llm is not None and getattr(self.llm, "available", False))

    # ------------------------------------------------------------------
    # 规划
    # ------------------------------------------------------------------
    def plan(self, message: str) -> Plan:
        """产出执行计划。LLM 可用时走模型规划，任何异常都退回规则规划。"""
        fallback = rule_based_plan(message)
        if not self.llm_ready:
            return fallback
        try:
            raw = self.llm.invoke(
                [Message("system", SYSTEM_PROMPT), Message("user", INTENT_PROMPT.format(question=message))]
            )
            data = parse_json_block(raw)
            intent = str(data.get("intent", "query")).lower().strip()
            if intent not in INTENTS:
                intent = fallback.intent

            need_chart = fallback.need_chart or any(kw in message for kw in CHART_KEYWORDS)
            need_knowledge = intent == "knowledge" or fallback.need_knowledge

            tools = self._plan_tools(intent, need_chart)
            return Plan(
                intent=intent,
                tools=tools,
                need_knowledge=need_knowledge,
                need_chart=need_chart,
                reason=str(data.get("reason", ""))[:200],
            )
        except (LLMError, ValueError, TypeError, KeyError) as exc:
            logger.info("LLM 规划失败，退回规则规划：%s", exc)
            fallback.reason += f"（LLM 规划异常：{type(exc).__name__}）"
            return fallback
        except Exception as exc:  # noqa: BLE001 - 规划层绝不抛异常
            logger.warning("规划出现未预期异常：%s", exc)
            return fallback

    @staticmethod
    def _plan_tools(intent: str, need_chart: bool) -> list[str]:
        if intent == "knowledge":
            return ["query_knowledge"]
        if intent == "anomaly":
            return ["detect_anomaly"] + (["visualize_data"] if need_chart else [])
        tools = ["query_data"]
        if need_chart or intent in ("trend", "compare"):
            tools.append("visualize_data")
        return tools

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def chat(
        self,
        message: str,
        dataset: Dataset | None = None,
        session_id: str | None = None,
        history: list[Any] | None = None,
        persist: bool = True,
    ) -> AgentResponse:
        """处理一轮对话。**任何情况下都会返回一个可展示的 AgentResponse。**"""
        started = time.perf_counter()
        message = (message or "").strip()
        session_id = session_id or uuid.uuid4().hex[:12]

        if not message:
            return AgentResponse(
                answer="请先描述你想分析的问题，例如「各城市销售额排名」或「有没有异常值」。",
                intent="query",
                plan={},
                tools_used=[],
                outcomes=[],
                session_id=session_id,
                error="empty_message",
            )

        # ---- 载入记忆 ----
        try:
            if history is None and persist:
                history = self.store.get_history(session_id, limit=20)
            memory = ConversationMemory(session_id=session_id).load(history or [])
        except Exception as exc:  # noqa: BLE001 - 记忆加载失败也要能继续
            logger.warning("加载会话记忆失败：%s", exc)
            memory = ConversationMemory(session_id=session_id)

        # ---- 落库用户消息 ----
        if persist:
            self._safe_persist(session_id, "user", message)

        # ---- 规划 ----
        plan = self.plan(message)

        # ---- 无数据集的处理 ----
        if dataset is None and plan.intent != "knowledge":
            answer = (
                "我还拿不到数据。请先在左侧/上方上传 CSV 或 Excel 文件（单文件 < 50MB，"
                "行数 < 10 万），然后再问我问题。"
            )
            self._safe_persist(session_id, "assistant", answer, payload={"intent": plan.intent})
            return AgentResponse(
                answer=answer,
                intent=plan.intent,
                plan=plan.to_dict(),
                tools_used=[],
                outcomes=[],
                degraded=not self.llm_ready,
                elapsed=time.perf_counter() - started,
                memory=memory.render(),
                session_id=session_id,
                error="no_dataset",
            )

        # ---- 执行工具链 ----
        outcomes: list[ToolOutcome] = []
        tools_used: list[str] = []

        # 1) 知识库
        knowledge_text = ""
        if plan.need_knowledge or plan.intent == "knowledge":
            kb_outcome = query_knowledge_impl(
                message, k=getattr(self.settings, "rag_top_k", 3), knowledge_base=self.knowledge_base
            )
            outcomes.append(kb_outcome)
            tools_used.append("query_knowledge")
            if kb_outcome.ok:
                knowledge_text = kb_outcome.markdown

        # 2) 主分析工具
        if plan.intent == "knowledge":
            pass  # 知识类问题只走 RAG
        elif plan.intent == "anomaly":
            anomaly_outcome = detect_anomaly_impl(dataset=dataset, question=message, llm=self.llm)
            outcomes.append(anomaly_outcome)
            tools_used.append("detect_anomaly")
        else:
            query_outcome = query_data_impl(
                message,
                dataset,
                self.llm,
                history=memory.render(),
                knowledge=knowledge_text,
            )
            outcomes.append(query_outcome)
            tools_used.append("query_data")

            if "visualize_data" in plan.tools:
                viz_outcome = visualize_data_impl(
                    message, dataset, self.llm, history=memory.render()
                )
                outcomes.append(viz_outcome)
                tools_used.append("visualize_data")

        # ---- 收集图表 ----
        figures: list[str] = []
        for outcome in outcomes:
            figures.extend(outcome.figures or [])

        # ---- 合成结论 ----
        answer = self._synthesize(message, plan, outcomes, knowledge_text)
        degraded = any(o.degraded for o in outcomes) or not self.llm_ready

        # ---- 落库助手消息 + 更新记忆 ----
        if persist:
            self._safe_persist(
                session_id,
                "assistant",
                answer,
                tool_name=tools_used[-1] if tools_used else None,
                payload={
                    "intent": plan.intent,
                    "tools_used": tools_used,
                    "figures": figures,
                    "degraded": degraded,
                },
            )

        memory.append("user", message)
        memory.append("assistant", answer)
        memory.maybe_summarize(self.llm)

        return AgentResponse(
            answer=answer,
            intent=plan.intent,
            plan=plan.to_dict(),
            tools_used=tools_used,
            outcomes=[o.to_dict() for o in outcomes],
            figures=figures,
            degraded=degraded,
            elapsed=time.perf_counter() - started,
            memory=memory.render(),
            session_id=session_id,
        )

    # ------------------------------------------------------------------
    # 结论合成
    # ------------------------------------------------------------------
    def _synthesize(
        self,
        message: str,
        plan: Plan,
        outcomes: list[ToolOutcome],
        knowledge_text: str,
    ) -> str:
        """生成最终展示文本。永远返回非空字符串。"""
        try:
            # 知识类问题：直接给检索结果 + 一句话归纳
            if plan.intent == "knowledge":
                if not outcomes:
                    return "知识库没有返回内容，请检查 `src/rag_knowledge/docs/` 下是否有文档。"
                main = outcomes[0]
                if not self.llm_ready:
                    return main.markdown or main.summary or "知识库没有命中内容。"
                try:
                    prompt = (
                        "请根据以下公司知识库片段，简洁回答用户的问题（不超过 250 字），"
                        "并在末尾用「来源：」标注引用到的文档名。\n\n"
                        f"【用户问题】\n{message}\n\n【知识库片段】\n{knowledge_text[:4000]}"
                    )
                    return self.llm.invoke([Message("system", SYSTEM_PROMPT), Message("user", prompt)])
                except LLMError:
                    return main.markdown or main.summary

            if not outcomes:
                return "本次没有产出任何分析结果，请调整提问后重试。"

            primary = outcomes[-1] if plan.intent == "anomaly" else outcomes[0]
            # 若主结果为空且后面还有可视化结果，用可视化结果兜底
            if not (primary.markdown or primary.summary) and len(outcomes) > 1:
                primary = outcomes[0]

            if not self.llm_ready:
                return f"{primary.markdown or primary.summary}\n\n---\n\n{FALLBACK_CONCLUSION}"

            prompt = CONCLUSION_PROMPT.format(
                question=message,
                intent=plan.intent,
                code=(primary.code or "")[:2500] or "（本次未执行代码生成）",
                stdout=(primary.meta.get("stdout") or "")[:1000] or "（无 print 输出）",
                result=primary.markdown[:5000] or "（无结果）",
                knowledge=knowledge_text[:1500] or "（未使用知识库）",
            )
            conclusion = self.llm.invoke([Message("system", SYSTEM_PROMPT), Message("user", prompt)])
            if not conclusion or not conclusion.strip():
                raise LLMError("模型返回空结论")
            return conclusion
        except LLMError as exc:
            logger.info("结论合成失败：%s", exc)
            base = outcomes[0].markdown if outcomes else ""
            return f"{base}\n\n---\n\n> 结论生成失败（{exc}），以上为原始分析结果。\n\n{FALLBACK_CONCLUSION}"
        except Exception as exc:  # noqa: BLE001 - 合成层兜底
            logger.exception("结论合成出现未预期异常")
            base = outcomes[0].markdown if outcomes else ""
            return f"{base}\n\n---\n\n> 结论生成异常（{type(exc).__name__}），以上为原始分析结果。"

    # ------------------------------------------------------------------
    def _safe_persist(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_name: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        try:
            self.store.append_message(session_id, role, content, tool_name=tool_name, payload=payload)
        except Exception as exc:  # noqa: BLE001 - 存储失败不能阻断对话
            logger.warning("会话消息落库失败：%s", exc)

    # ------------------------------------------------------------------
    # 工具列表（供 LangChain 自由模式 / 调试使用）
    # ------------------------------------------------------------------
    def build_tools(self, dataset: Dataset | None = None) -> list[Any]:
        """构造绑定到数据集（或全局知识库）的工具列表。"""
        tools: list[Any] = [make_query_knowledge_tool(self.knowledge_base)]
        if dataset is not None:
            tools.append(make_query_data_tool(dataset, self.llm))
            tools.append(make_visualize_data_tool(dataset, self.llm))
            tools.append(make_detect_anomaly_tool(dataset, self.llm))
        return tools

    def build_agent_executor(self, dataset: Dataset | None = None, max_iterations: int = 6) -> Any:
        """自由模式：LangChain 原生 Tool Calling Agent（autonomous）。

        失败（未装 langchain / 模型不支持 tool calling）返回 ``None``，
        调用方应回退到 ``chat()`` 的 planned 流程。
        """
        if not self.llm_ready:
            return None
        # 自由模式要求底层是 langchain 客户端，HTTP/Fake 模式下直接放弃
        if getattr(self.llm, "mode", "") != "langchain":
            return None
        try:
            from langchain.agents import AgentExecutor, create_tool_calling_agent
            from langchain_core.prompts import ChatPromptTemplate

            tools = self.build_tools(dataset)
            prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", SYSTEM_PROMPT),
                    ("placeholder", "{chat_history}"),
                    ("human", "{input}"),
                    ("placeholder", "{agent_scratchpad}"),
                ]
            )
            agent = create_tool_calling_agent(self.llm._client, tools, prompt)  # noqa: SLF001
            return AgentExecutor(agent=agent, tools=tools, max_iterations=max_iterations, verbose=False)
        except Exception as exc:  # noqa: BLE001
            logger.info("构建 LangChain 自由模式 Agent 失败（将使用 planned 模式）：%s", exc)
            return None


# ----------------------------------------------------------------------
_agent: DataAnalysisAgent | None = None


def get_agent(reload: bool = False) -> DataAnalysisAgent:
    global _agent
    if _agent is None or reload:
        _agent = DataAnalysisAgent()
    return _agent
