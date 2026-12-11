# Smart Data Agent v0.2.0 — 只读 NL2SQL 数据分析 Agent

面向大数据存储客户的对话式取数与分析 Agent：**不搬迁客户数据**，通过引擎适配器直连已有数仓/文件，适配多引擎、多格式、多租户环境。优先级：**功能性 → 服务性优化 → UI**，本轮不含前端页面。

## 核心链路

`intake → route → retrieve → profile → generate → guard → probes → execute →(失败) repair → crossvalidate → synthesize`

- **混合检索**：关键词 + 中文 bi-gram TF-IDF + 元数据过滤 + MMR + 阈值截断（零权重本地实现）。
- **轻量剖析**：生成 SQL 前对候选表做行数/空值率/基数/类型/有界样本剖析。
- **SQL 守卫**：SQLGlot AST 只读白名单、表/列血缘、越权拦截、LIMIT 兜底。
- **诊断探针**：表/列存在性、行数、样本，全部 `LIMIT 1`。
- **失败修复**：报错分类 + 有界轮次回灌重写，每轮重过守卫。
- **交叉验证**：独立内存 DuckDB 复算关键 Query，比对列/行数/首屏行。
- **MCP 可插拔**：HTTP 路由与 MCP stdio 共用同一工具注册表。
- **本地模型**：OpenAI 兼容客户端对接本地 Qwen2.5；未配置时降级为结构化表格输出。

## 目录速览

```
src/
├── api/            HTTP 路由与 Pydantic 契约
├── mcp/            MCP stdio server
├── agent/          状态机、状态、LLM 客户端、记忆、prompt、门面
├── sql/            AST 守卫、探针、修复、交叉验证
├── retrieval/      混合检索、Schema 目录
├── profiling/      表剖析
├── engines/        引擎抽象 + DuckDB/SQLite + 预留壳 + 注册表
├── tools/          可插拔工具与注册表、EDA 子进程沙盒
├── data/           数据集装载、会话存储（租户隔离）
├── eval/           评测数据集适配器、指标、运行器
├── sft/            Tool-use SFT 数据格式与训练占位
└── rag_knowledge/  知识库切块与预热
scripts/            测试/评测/契约导出/自检脚本
tests/              pytest 单元、边界、异常用例
Acceptance/         验收交付物（报告、清单、契约、演示、环境说明）
```

## 快速开始

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env

$env:PYTHONPATH="."
python scripts/smoke_test.py          # 离线自检
python scripts/run_tests.py           # 测试 + 覆盖率
python scripts/run_eval.py --mode ground_truth --output Acceptance/eval_raw.json
uvicorn src.main:app --port 8000      # HTTP 服务，/docs 看接口
```

完整从零路径见 `Acceptance/RUNBOOK.md`。

## 主要配置

见 `.env.example`：本地 Qwen 端点、SQL 行上限、检索 top-k/阈值/MMR、剖析采样、探针/交叉验证开关、修复轮次、租户与 API Key、默认引擎、CORS 白名单。

## 验收材料

| 类别 | 位置 |
| --- | --- |
| 变更与影响面 | `Acceptance/CHANGELOG.md`、`Acceptance/diff-summary.md` |
| 测试与评测 | `Acceptance/test-report.md`、`Acceptance/eval-report.md`、`Acceptance/test_raw.txt`、`Acceptance/eval_raw.json`、`Acceptance/coverage.json` |
| 契约 | `Acceptance/openapi.json`、`Acceptance/mcp-tools.json`、`Acceptance/skill-metadata.yaml` |
| 架构与数据 | `Acceptance/architecture.md`、`Acceptance/dependencies.md` |
| 对账与风险 | `Acceptance/ACCEPTANCE_CHECKLIST.md`、`Acceptance/KNOWN_ISSUES.md`、`Acceptance/boundary-exception-checklist.md` |
| 演示 | `Acceptance/acceptance-demo/` |

## 当前边界

- 真实接通引擎：DuckDB、SQLite；MySQL/PG/Trino/Spark/ClickHouse 为预留壳。
- 本地 Qwen 模型需自行拉取；生成式 SQL 质量待 Agent 模式评测。
- 预留能力：LangGraph 适配、Embedding 通道、SFT 训练、其他评测集，详见 `Acceptance/KNOWN_ISSUES.md`。
