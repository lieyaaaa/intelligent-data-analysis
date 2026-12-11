# Smart Data Agent

> 面向大数据存储客户的**只读 NL2SQL 数据分析 Agent**：不搬迁客户数据，通过引擎适配器直连已有数仓/文件，适配多引擎、多格式、多租户环境。

- **版本**：v0.2.0
- **优先级**：功能性 → 服务性优化 → UI（本轮不含前端页面）
- **大模型**：本地部署 Qwen2.5（OpenAI 兼容端点），未配置时自动降级为结构化表格输出。

## Highlights

- **只读取数**：自然语言 → 只读 SELECT，AST 守卫拦截写操作 / DDL / 文件落地。
- **混合检索**：关键词 + 中文 bi-gram TF-IDF + 元数据过滤 + MMR 去重 + 阈值截断（零权重本地实现）。
- **前置剖析**：生成 SQL 前先对候选表做行数、空值率、基数、类型、样本值剖析。
- **探针 + 自愈**：推理时执行诊断探针；失败查询按报错分类，有界轮次回灌重写，每轮重过守卫。
- **旁路校验**：独立内存 DuckDB 复算关键 Query，比对列 / 行数 / 首屏行结果。
- **可插拔**：工具经注册表登记，HTTP 路由与 MCP stdio 共用同一批 handler。
- **多租户**：租户上下文贯穿检索、会话、引擎缓存与表归属校验。

## Architecture

```
用户问题
  │
  ▼
route(意图路由) → retrieve(混合检索) → profile(表剖析) → generate(生成 SQL)
  → guard(AST 只读守卫) → probes(诊断探针) → execute(引擎执行)
  →(失败) repair(分类修复) → crossvalidate(DuckDB 旁路校验) → synthesize(结论合成)
```

分层目录与数据流详见 `Acceptance/architecture.md`。

## Quick Start

```powershell
# 1. 建环境并安装依赖
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 2. 复制配置（按需填写本地 Qwen 端点）
Copy-Item .env.example .env

# 3. 离线自检（不依赖大模型）
$env:PYTHONPATH="."
python scripts/smoke_test.py

# 4. 启动服务
uvicorn src.main:app --port 8000
# 打开 http://127.0.0.1:8000/docs
```

测试与评测：

```powershell
$env:PYTHONPATH="."
python scripts/run_tests.py                                              # 单元测试 + 覆盖率
python scripts/run_eval.py --mode ground_truth --output Acceptance/eval_raw.json
```

## Project Layout

```
src/
├── agent/        状态机、状态、LLM 客户端、记忆、prompt、门面
├── engines/      引擎抽象 + DuckDB/SQLite + 预留壳 + 注册表
├── sql/          AST 守卫、探针、修复、交叉验证
├── retrieval/    混合检索、Schema 目录
├── profiling/    表剖析
├── tools/        可插拔工具与注册表、EDA 子进程沙盒
├── mcp/          MCP stdio 服务
├── api/          HTTP 路由与 Pydantic 契约
├── data/         数据集装载、会话存储（租户隔离）
├── eval/         评测适配器、指标、运行器
├── sft/          Tool-use SFT 数据格式与训练占位
└── rag_knowledge/  知识库切块与预热
scripts/          测试 / 评测 / 契约导出 / 自检
tests/            pytest 单元、边界、异常用例
```

## Configuration

关键环境变量见 `.env.example`，常用项：

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `LLM_PROVIDER` | `none` | `none / openai / deepseek / qwen_local` |
| `QWEN_BASE_URL` | `http://127.0.0.1:11434/v1` | 本地 Qwen 兼容端点 |
| `SQL_ROW_LIMIT` | `500` | 守卫自动注入的行数上限 |
| `RAG_TOP_K` / `RAG_THRESHOLD` | `5` / `0.08` | 召回数 / 相似度阈值 |
| `ENABLE_PROBES` / `ENABLE_CROSSVALIDATE` | `true` | 探针、旁路校验开关 |
| `DEFAULT_ENGINE` | `duckdb` | 默认引擎 |

## Evaluation

- 数据集：OCG-120（`ocg-text-to-sql/`）；其他评测集留适配器接口。
- 金标基线：执行率 100%，等价率 0.9917–1.0000（波动仅来自 1 道并列边界题）。
- 完整报告与原始输出：`Acceptance/eval-report.md`、`Acceptance/eval_raw.json`。

## Limits & Roadmap

- 已接通引擎：DuckDB、SQLite；MySQL / PG / Trino / Spark / ClickHouse 为预留壳。
- 预留扩展：LangGraph 适配、Embedding 通道、SFT 训练、其他评测集、细粒度权限与审计日志。
- 详见 `Acceptance/KNOWN_ISSUES.md` 与 `Acceptance/ACCEPTANCE_CHECKLIST.md`。

## License

MIT
