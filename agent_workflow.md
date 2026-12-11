# Agent 架构与工作流程说明（v0.2.0）

> 旧版 NL2Pandas 的工作流文档已废弃。当前权威架构与数据流说明见：
> **`Acceptance/architecture.md`**（分层图、状态机流转、时序图、模块对照、预留扩展点）。

## 一句话链路

`intake → route → retrieve → profile → generate → guard → probes → execute →(失败) repair → crossvalidate → synthesize`

- 状态：`src/agent/state.py::GraphState`（显式、可审计、可单测）
- 编排：`src/agent/graph.py::AgentGraph`（自研轻量状态机，单节点异常落 `state.errors` 走降级）
- 门面：`src/agent/service.py::AnalysisAgent`

## 关键约束

- 主链路只生成/执行**只读 SELECT**；写操作/DDL/文件落地在 AST 守卫层拒绝。
- 数据不搬迁：经 `src/engines/` 适配器直连已有存储；本轮真实接通 DuckDB、SQLite，其余引擎为预留壳。
- 工具可插拔：`src/tools/registry.py` 统一登记，HTTP（`src/api/routes.py`）与 MCP（`src/mcp/server.py`）共用同一批 handler。
- 无大模型时降级为结构化表格 + 三段式兜底文案，不白屏、不 500。

## 二次开发入口

| 想改什么 | 看哪里 |
| --- | --- |
| 节点链路/跳转条件 | `src/agent/graph.py` |
| 新增工具 | `src/tools/base.py`、`src/tools/registry.py`、`src/tools/default_registry.py` |
| 接新引擎 | `src/engines/base.py` + 新适配器 + `src/engines/registry.py` |
| SQL 守卫规则 | `src/sql/ast_guard.py` |
| 检索策略 | `src/retrieval/hybrid.py` |
| Prompt | `src/agent/prompts.py` |
| 评测 | `src/eval/`、`scripts/run_eval.py` |
