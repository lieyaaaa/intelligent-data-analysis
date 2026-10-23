# Smart Data Agent · 对话式数据分析 Agent

> 上传一份 CSV/Excel，用自然语言提问，自动完成**取数 → 分析 → 出图 → 归因 → 给建议**。
> 面向中小型结构化数据（单文件 < 50MB，行数 < 10 万行），输出统一为「**现状 / 原因 / 建议**」三段式结论。

---

## 一、核心能力

| 能力 | 说明 | 对应工具 |
| --- | --- | --- |
| 自然语言取数 | 分组、聚合、排序、筛选、TopN、占比，自动生成并执行 pandas 代码 | `query_data` |
| 趋势 / 对比分析 | 时间序列聚合、环比同比、多对象指标对比 | `query_data` + `visualize_data` |
| 异常识别 | IQR / Z-Score / 环比突变 三种策略，输出「位置 + 偏离幅度 + 判定策略」 | `detect_anomaly` |
| 可视化 | 折线 / 条形 / 直方 / 箱线 / 饼图 / 热力图，强制中文标题与轴标签 | `visualize_data` |
| 业务口径问答 | RAG 检索《业务规章制度》《数据库表结构说明书》，约束指标口径与字段别名 | `query_knowledge` |
| 多轮记忆 | 短期窗口（最近 6 轮原文）+ 长期摘要（LLM 压缩），支持"它 / 这个城市"等指代消解 | `ConversationMemory` |
| 全链路兜底 | 无 API Key、模型超时、代码执行失败 → 自动降级为**纯表格输出**或通用图表 | 全局 |

---

## 二、架构总览

```mermaid
flowchart TB
    subgraph FE["前端层（Streamlit :8501）"]
        UI["文件上传 · 对话气泡 · 图表展示 · 工具轨迹"]
    end

    subgraph BE["后端层（FastAPI :8000）"]
        R1["POST /upload"]
        R2["POST /chat"]
        R3["GET /health · /sessions · /knowledge"]
    end

    subgraph AGENT["Agent 层（LangChain）"]
        P["Planner<br/>意图识别（query/trend/anomaly/compare/knowledge）"]
        E["Executor<br/>按计划调用工具"]
        S["Synthesizer<br/>三段式结论合成"]
        M["ConversationMemory<br/>窗口 + 摘要"]
    end

    subgraph TOOLS["工具层（Tool Calling）"]
        T1["query_data"]
        T2["visualize_data"]
        T3["detect_anomaly"]
        T4["query_knowledge"]
    end

    subgraph DATA["数据与知识层"]
        SB["Sandbox 执行器<br/>AST 白名单 + 超时"]
        DF["Pandas DataFrame<br/>（内存 + 落盘）"]
        RAG["RAG 知识库<br/>TF-IDF / Embedding"]
        DB[("MySQL / PostgreSQL / SQLite<br/>会话历史 + 元数据")]
    end

    LLM["大模型<br/>OpenAI / DeepSeek"]

    UI -->|HTTP| R1
    UI -->|HTTP| R2
    UI -->|HTTP| R3
    R1 --> DF
    R2 --> P
    P -->|可用| LLM
    P --> E
    E --> T1 & T2 & T3 & T4
    T1 & T2 --> SB
    SB --> DF
    T3 --> DF
    T4 --> RAG
    E --> S
    S -->|可用| LLM
    S --> M
    M --> DB
    R2 --> DB
    T1 & T2 -.->|自纠错循环| LLM
```

**分层职责**

```
src/
├── main.py                  FastAPI 应用入口（日志、CORS、静态挂载、启动自检）
├── config.py                统一配置（.env → Settings 单例）
├── api/                     HTTP 接口层
│   ├── routes.py            /upload /chat /health /sessions /knowledge
│   └── schemas.py           请求/响应模型（Pydantic v2）
├── agent/                   Agent 编排层
│   ├── core.py              Planner + Executor + Synthesizer
│   ├── llm.py               LLM 客户端（重试 2 次 / HTTP 降级 / Fake 替身）
│   ├── memory.py            多轮上下文记忆
│   └── prompts.py           所有提示词集中管理
├── tools/                   工具层（每个工具都有 try-except）
│   ├── base.py              ToolOutcome 统一返回约定
│   ├── sandbox.py           安全代码执行器（AST 白名单 + 超时）
│   ├── query_data.py        自然语言取数
│   ├── visualize_data.py    自然语言绘图
│   ├── detect_anomaly.py    异常检测
│   └── query_knowledge.py   RAG 检索
├── data/                    数据层
│   ├── loader.py            文件加载 / Schema 推断 / 数据集注册表
│   └── session_store.py     会话历史与元数据（SQLAlchemy）
└── rag_knowledge/           知识库
    ├── loader.py            文档加载与 Markdown 切块
    ├── vectorstore.py       向量索引（TF-IDF 兜底 + Embedding 可选）
    └── docs/                业务规章制度.md · 数据库表结构说明书.md
frontend/app.py              Streamlit 前端
tests/                       pytest 用例（工具 / 沙箱 / Agent / API）
```

---

## 三、快速启动

### 方式 A：本地开发（推荐用 uv）

```bash
# 1) 准备环境
cp .env.example .env
vim .env                      # 至少填 LLM_PROVIDER + 对应 API Key

# 2) 安装依赖（二选一）
uv sync --extra dev           # 推荐：uv 管理与锁定
# 或者
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

# 3) 端到端自检（离线可跑，验证依赖/沙盒/RAG/工具/Agent 全链路）
python scripts/smoke_test.py

# 4) 启动后端（终端 1）
uv run uvicorn src.main:app --reload --port 8000
#   打开 http://127.0.0.1:8000/docs 查看 Swagger

# 5) 启动前端（终端 2）
uv run streamlit run frontend/app.py

# 6) 跑测试
uv run pytest -v
```

> 已有 `Makefile` 可省去记命令：`make install / make api / make web / make test / make smoke / make up`。
> 手边没有数据？用仓库自带的 `examples/sample_sales.csv`（12 个月 × 6 城市 × 含 1 个离群值）直接试。

### 方式 B：Docker Compose（一键起全套）

```bash
cp .env.example .env && vim .env
docker compose up -d --build

# 前端  http://localhost:8501
# 后端  http://localhost:8000/docs
# 数据库 PostgreSQL 容器内 db:5432
docker compose logs -f api
docker compose down -v          # 停止并清空数据卷
```

> **没有任何 API Key 也能跑。** 此时 Agent 进入**降级模式**：
> 跳过 LLM 代码生成，直接输出描述性统计 + 数据样本 + 通用 EDA 图表。

---

## 四、API 一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/health` | 健康检查：LLM / 数据库 / 知识库状态 |
| `POST` | `/upload` | 上传 CSV/Excel，返回 `dataset_id` 与推断出的 Schema |
| `POST` | `/chat` | **核心**：自然语言分析，返回结论 + 图表 + 工具轨迹 |
| `GET` | `/datasets` | 已登记数据集列表 |
| `GET` | `/sessions` | 会话列表 |
| `GET` | `/sessions/{id}/history` | 会话消息历史（多轮回放） |
| `POST` | `/sessions/{id}/clear` | 清空会话消息 |
| `DELETE` | `/sessions/{id}` | 删除会话 |
| `GET` | `/knowledge` | 知识库统计与文档清单 |
| `POST` | `/knowledge/reload` | 热重载知识库（新增文档后无需重启） |
| `GET` | `/tools` | 工具清单与描述 |
| `GET` | `/sample` | 示例问题（前端"猜你想问"） |
| `POST` | `/debug/plan` | 只跑规划器，用于调试意图识别 |

### `POST /chat` 请求 / 响应示例

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"各城市销售额排名前十，画个条形图","dataset_id":"a1b2c3d4e5f6","session_id":"s-001"}'
```

```jsonc
{
  "ok": true,
  "session_id": "s-001",
  "answer": "### 一、现状\n北京以 xxx 元居首……\n### 二、原因\n……\n### 三、建议\n- ……",
  "intent": "compare",
  "plan":  { "intent": "compare", "tools": ["query_data", "visualize_data"], "need_chart": true },
  "tools_used": ["query_data", "visualize_data"],
  "outcomes": [
    { "tool": "query_data", "ok": true, "code": "df.groupby('城市')['销售额'].sum().reset_index()", "markdown": "| 城市 | 销售额 | ..." },
    { "tool": "visualize_data", "ok": true, "figures": ["/app/data/charts/chart_xxx_1.png"] }
  ],
  "figures": ["/app/data/charts/chart_xxx_1.png"],
  "degraded": false,
  "elapsed": 4.317
}
```

---

## 五、工程约束与兜底策略

| 约束 | 实现位置 | 具体做法 |
| --- | --- | --- |
| LLM 调用失败重试 | `agent/llm.py` | `LLM_MAX_RETRIES=2`（首发 1 次 + 重试 2 次），指数退避，空响应也算失败 |
| 代码执行失败自纠错 | `tools/query_data.py` · `visualize_data.py` | 把 traceback 回传 LLM 重写代码，最多 `SELF_CORRECT_MAX_ROUNDS=2` 轮 |
| 全失败降级 | `tools/query_data.py` `build_degraded_table` | 输出 `describe()` + 类别分布 + 前 10 行样本，**永不白屏** |
| 每个工具 try-except | `tools/*.py` | 统一返回 `ToolOutcome(ok=False, error=...)`，不向上抛异常 |
| 路由层兜底 | `api/routes.py` | `/chat` 捕获所有异常，返回 `ok=False` 而非 HTTP 500 |
| 沙盒安全 | `tools/sandbox.py` | AST 节点白名单 + 危险名黑名单 + 受限 builtins + 超时保护 |
| 文件体积 / 行数 | `data/loader.py` | 超 50MB 或超 10 万行直接拒绝并给出友好提示 |

---

## 六、环境变量

见 `.env.example`（已附详细注释）。关键几项：

```ini
LLM_PROVIDER=deepseek              # openai | deepseek | none
DEEPSEEK_API_KEY=sk-xxx
DATABASE_URL=                      # 留空 → 自动用 SQLite，开箱即用
# MySQL:      mysql+pymysql://user:pass@127.0.0.1:3306/smart_agent?charset=utf8mb4
# PostgreSQL: postgresql+psycopg2://user:pass@127.0.0.1:5432/smart_agent
MAX_UPLOAD_MB=50
MAX_ROWS=100000
LLM_MAX_RETRIES=2
SELF_CORRECT_MAX_ROUNDS=2
RAG_RETRIEVER=auto                 # auto | embedding | tfidf
AGENT_MODE=planned                 # planned（默认）| autonomous
```

---

## 七、知识库（RAG）使用

1. 把业务文档（`.md` / `.txt`）放进 `src/rag_knowledge/docs/`。
2. 两种更新方式：
   - 调用 `POST /knowledge/reload`（**热重载，无需重启**）；
   - 或重启服务（启动时会自动预热索引）。
3. 检索策略：有 OpenAI Key 时尝试真实 Embedding，失败自动回退到**字符 n-gram TF-IDF**，
   保证离线、零额外依赖、可单测。

> 已内置两份示例文档：《业务规章制度.md》（指标口径、异常判定规则、汇报规范）与
> 《数据库表结构说明书.md》（表结构、字段别名映射），可直接替换成你的真实文档。

---

## 八、Git 提交规范

```
<type>(<scope>): <subject>

[body]

[footer]
```

| type | 含义 | 示例 |
| --- | --- | --- |
| `feat` | 新功能 | `feat(tools): 新增 detect_anomaly 环比突变策略` |
| `fix` | 修 Bug | `fix(sandbox): 修复超时后 matplotlib figure 未释放` |
| `docs` | 文档 | `docs(workflow): 补充 agent_workflow.md 的降级时序图` |
| `refactor` | 重构（不改行为） | `refactor(agent): 抽出 ToolOutcome 统一返回约定` |
| `test` | 测试 | `test(query_data): 补充自纠错循环用例` |
| `chore` | 构建/依赖/配置 | `chore(deps): 升级 langchain 到 0.2.x` |
| `perf` | 性能优化 | `perf(rag): 索引构建改为批量 Embedding` |

**scope 取值**：`agent` `tools` `api` `data` `rag` `frontend` `sandbox` `deps` `docs` `ci`

**提交示例**

```bash
git commit -m "feat(tools): query_data 支持知识库召回辅助生成代码"
git commit -m "fix(llm): 空响应未触发重试导致降级提前发生"
git commit -m "docs(readme): 补充 Docker 一键启动说明"
```

**分支建议**：`main`（可发布）· `dev`（集成）· `feat/xxx` · `fix/xxx`

---

## 九、部署速查

```bash
# 构建镜像
docker build -t smart-data-agent:0.1.0 .

# 只跑后端（SQLite 存储，最简单）
docker run -d --name sdagent -p 8000:8000 \
  -e LLM_PROVIDER=deepseek -e DEEPSEEK_API_KEY=sk-xxx \
  -v $(pwd)/data:/app/data smart-data-agent:0.1.0

# 只跑前端（指向已有后端）
docker run -d --name sdagent-web -p 8501:8501 \
  -e API_BASE_URL=http://host.docker.internal:8000 \
  smart-data-agent:0.1.0 \
  streamlit run frontend/app.py --server.port 8501 --server.address 0.0.0.0
```

---

## 十、常见问题（FAQ）

**Q1：没配 API Key 会怎样？**
A：进入降级模式。仍可上传文件、看到描述性统计与通用 EDA 图表，但不会生成三段式归因结论。前端侧边栏会明确提示。

**Q2：LLM 生成的代码出错了怎么办？**
A：自动把报错回传模型修复，默认重试 2 轮。仍失败则降级为纯表格输出，并在结果里附上最后的错误信息，方便排查。

**Q3：支持多大的文件？**
A：默认单文件 < 50MB、行数 < 10 万行。可通过 `MAX_UPLOAD_MB` / `MAX_ROWS` 调整。超限会被明确拒绝而不是拖垮服务。

**Q4：会话历史存在哪？**
A：`DATABASE_URL` 指定的 MySQL/PostgreSQL；未配置时自动落到 `data/agent_store.db`（SQLite）。

**Q5：生成的图表打不开？**
A：图表保存在 `CHART_DIR`（默认 `./data/charts`），后端通过 `/charts/{文件名}` 静态暴露。Docker 部署时该目录已挂载到宿主机 `./data/charts`。

---

## 十一、开发约定

- **所有提示词集中在 `agent/prompts.py`**，不要在业务代码里内联长 prompt。
- **所有工具必须返回 `ToolOutcome`**，且必须包 `try-except`。
- **新增工具三步**：`tools/xxx.py` 写 `xxx_impl` + `make_xxx_tool` → `tools/__init__.py` 导出 →
  `agent/core.py` 的 `_plan_tools` 与 `build_tools` 里注册。
- **新增工具必须补测试**：正常路径 + 异常路径各至少 1 个用例。
- 修改口径类逻辑时，同步更新 `src/rag_knowledge/docs/` 下的文档。

---

## 十二、License

MIT
