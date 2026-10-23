# Agent 架构与工作流程说明

> 本文档面向**架构评审 / 二次开发 / 日常维护**，说明 Smart Data Agent 的分层架构、
> 数据流转、工具契约、兜底策略与扩展方式。
> 阅读顺序建议：§1 总览 → §3 工作流程 → §4 工具契约 → §6 兜底设计 → §8 扩展指南。

---

## 1. 架构总览

### 1.1 分层

```
┌──────────────────────────────────────────────────────────────────────┐
│ 表现层  frontend/app.py（Streamlit :8501）                            │
│   上传 → 对话气泡 → 图表 → 工具调用轨迹（可展开审阅）                    │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ HTTP (JSON / multipart)
┌───────────────────────────────▼──────────────────────────────────────┐
│ 接口层  src/api/routes.py（FastAPI :8000）                            │
│   /upload  /chat  /health  /sessions  /knowledge  /tools             │
│   · 参数校验（Pydantic）  · 体积/行数校验  · 全局异常兜底（不 500）        │
└───────────────────────────────┬──────────────────────────────────────┘
┌───────────────────────────────▼──────────────────────────────────────┐
│ 编排层  src/agent/core.py  =  Planner + Executor + Synthesizer        │
│   src/agent/prompts.py   ·   src/agent/memory.py   ·   src/agent/llm.py │
└───────┬───────────────────────────────────────┬──────────────────────┘
        │ Tool Calling                          │ RAG 辅助
┌───────▼──────────────────────────┐   ┌────────▼──────────────────────┐
│ 工具层  src/tools/                │   │ 知识层  src/rag_knowledge/     │
│   query_data / visualize_data /   │   │   loader.py（切块）            │
│   detect_anomaly / query_knowledge│   │   vectorstore.py（检索）       │
│   sandbox.py（代码执行）           │   │   docs/*.md（业务文档）        │
└───────┬──────────────────────────┘   └───────────────────────────────┘
        │
┌───────▼──────────────────────────────────────────────────────────────┐
│ 数据层  src/data/loader.py（加载+Schema+注册表）                       │
│         src/data/session_store.py（MySQL/PG/SQLite：会话+元数据）       │
└──────────────────────────────────────────────────────────────────────┘
```

### 1.2 关键设计决策（Why）

| 决策 | 原因 |
| --- | --- |
| 前后端分离（Streamlit 只做展示） | 分析逻辑集中在一处，便于单测；后端可被其他前端（小程序/表格插件）复用 |
| 默认 **planned 模式** 而非自由 Agent | 可预测、可单测、token 省；每步失败都有明确降级动作。自由模式作为可选开关保留 |
| 工具实现与 LangChain 解耦（`*_impl` + `make_*_tool`） | 单元测试无需启动 LLM/Agent，CI 可跑纯逻辑 |
| 代码执行走自研 AST 沙盒 | LLM 生成代码必须执行，`exec` 裸跑风险过高；AST 白名单 + 受限 builtins + 超时三保险 |
| 知识库自研 TF-IDF 检索（Embedding 可选） | 知识库规模小，零额外依赖、离线可跑、可单测；有 Key 时自动升级为向量检索 |
| 存储自动降级 SQLite | `git clone` 后无需起数据库即可跑通，降低上手门槛 |

---

## 2. 数据模型

### 2.1 内存对象

```
Dataset                              ToolOutcome（工具统一返回）
├── dataset_id  : str (12位hex)       ├── ok        : bool
├── name        : str                ├── tool      : str
├── path        : str                ├── summary   : str       一句话结论
├── df          : DataFrame          ├── markdown  : str       可直接渲染的表格
├── schema      : list[dict]         ├── data      : Any       结构化数据
│    └─ name/dtype/kind/null_ratio/  ├── code      : str       实际执行代码
│       unique_count/sample_values/  ├── figures   : list[str] 图片路径
│       min/max/mean                 ├── error     : str
├── row_count / column_count         ├── degraded  : bool      是否降级
└── created_at                       ├── attempts  : int       执行尝试次数
                                     └── meta      : dict      附加信息
```

### 2.2 持久化表（SQLAlchemy）

| 表 | 主键 | 用途 |
| --- | --- | --- |
| `datasets` | `dataset_id` | 数据集元数据 + Schema 快照（JSON） |
| `sessions` | `session_id` | 会话（标题、绑定数据集、更新时间） |
| `messages` | `id` 自增 | 消息流水（`role` / `content` / `tool_name` / `payload_json`） |

> 未配置 `DATABASE_URL` 时落到 `data/agent_store.db`（SQLite）。
> 切 MySQL/PostgreSQL 只需改环境变量，代码零改动。

---

## 3. 工作流程

### 3.1 主流程（planned 模式）

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户
    participant FE as Streamlit
    participant API as FastAPI
    participant AG as DataAnalysisAgent
    participant LLM as 大模型
    participant RAG as 知识库
    participant T as 工具集
    participant SB as 沙盒
    participant DB as 会话库

    U->>FE: 上传 CSV/Excel
    FE->>API: POST /upload
    API->>API: 体积/行数校验 → 清洗列名 → 推断 Schema
    API->>DB: 写 datasets 元数据
    API-->>FE: dataset_id + schema + preview

    U->>FE: 自然语言提问
    FE->>API: POST /chat {message, dataset_id, session_id}
    API->>DB: 读会话历史（最近 20 条）
    API->>AG: chat(message, dataset, session_id)

    Note over AG: ① 载入记忆（窗口 + 摘要）
    AG->>DB: 落库 user 消息
    AG->>LLM: ② Planner：意图识别（INTENT_PROMPT）
    LLM-->>AG: {intent, reason, target_columns}

    alt intent = knowledge
        AG->>RAG: query_knowledge(message, k)
        RAG-->>AG: Top-K 片段 + 来源
    else intent = anomaly
        AG->>T: detect_anomaly(columns, method)
        T-->>AG: 异常明细 + 箱线图
    else intent = query / trend / compare
        AG->>RAG: 召回口径与字段别名（辅助 Text2Code）
        AG->>LLM: ③ 基于 Schema 生成 pandas 代码
        AG->>SB: ④ 执行（AST 白名单 + 超时）
        alt 执行失败且未超轮次
            SB-->>AG: traceback
            AG->>LLM: 回传报错，请求修复
            LLM-->>AG: 修正后的代码
            AG->>SB: 重新执行
        end
        opt need_chart
            AG->>T: visualize_data(question)
            T-->>AG: PNG 路径 + 作图底表
        end
    end

    AG->>LLM: ⑤ Synthesizer：生成「现状/原因/建议」
    LLM-->>AG: 三段式结论
    AG->>DB: 落库 assistant 消息 + 更新记忆摘要
    AG-->>API: AgentResponse
    API-->>FE: {answer, figures, outcomes, plan, degraded, elapsed}
    FE-->>U: 结论 + 图表 + 可展开的工具轨迹
```

### 3.2 阶段级说明

| 阶段 | 输入 | 输出 | 失败时的动作 |
| --- | --- | --- | --- |
| ① 载入记忆 | 会话历史 | 记忆文本 | 加载失败 → 用空记忆继续 |
| ② 规划 | 用户问题 | `Plan{intent, tools, need_chart, need_knowledge}` | LLM 失败/非法 JSON → 关键词规则规划 |
| ③ 代码生成 | Schema + 预览 + 历史 + 知识 | pandas 代码 | LLM 失败 → 降级为纯表格输出 |
| ④ 沙盒执行 | 代码 + DataFrame | `SandboxResult` | 失败 → 回传 LLM 自纠错，最多 2 轮；仍失败 → 降级 |
| ⑤ 结论合成 | 结果 + 代码 + 知识 | 三段式 Markdown | LLM 失败 → 拼接原始结果 + 降级说明 |
| ⑥ 落库 | 消息 | — | 落库失败 → 仅告警，不影响对话 |

### 3.3 意图路由表

| intent | 触发（含 LLM 不可用时的关键词） | 调用工具 |
| --- | --- | --- |
| `query` | 取数、求和、均值、计数、分组、排序、TopN | `query_data`（+ `visualize_data` 若提到图表） |
| `trend` | 趋势 / 走势 / 变化 / 增长 / 月度 / 曲线 | `query_data` + `visualize_data` |
| `compare` | 对比 / 比较 / 排名 / 环比 / 同比 / 贡献 / 占比 | `query_data` + `visualize_data` |
| `anomaly` | 异常 / 离群 / 突增 / 突降 / 波动大 | `detect_anomaly` |
| `knowledge` | 口径 / 怎么算 / 定义 / 规则 / 表结构 / 字段含义 | `query_knowledge` |

> 图表关键词（`画` `图` `可视化` `折线` `柱状` `饼图` `散点` `箱线` `热力`）
> 会把 `visualize_data` 追加到执行链。

---

## 4. 工具契约

所有工具遵循统一约定：**入参为简单类型，返回 `ToolOutcome`，内部 try-except，不向上抛异常。**

### 4.1 `query_data`

```python
query_data_impl(question: str,
                dataset: Dataset,
                llm: LLMClient | None = None,
                *,
                history: str = "",
                knowledge: str = "",
                max_rounds: int | None = None,
                timeout: int | None = None) -> ToolOutcome
```

- **职责**：自然语言 → pandas 代码 → 沙盒执行 → 结构化结果。
- **自纠错**：最多 `max_rounds`（默认取 `SELF_CORRECT_MAX_ROUNDS=2`）轮，把 traceback 回传 LLM。
- **降级**：无 LLM / 生成失败 / 执行全失败 → `build_degraded_table()`（`describe()` + 类别分布 + 前 10 行）。
- **返回**：`code` 为最终执行的代码，`attempts` 为总尝试次数，`data` 为序列化后的 DataFrame/Series/标量。

### 4.2 `visualize_data`

```python
visualize_data_impl(question: str, dataset: Dataset, llm: LLMClient | None = None, ...) -> ToolOutcome
```

- **职责**：绘图需求 → matplotlib/seaborn 代码 → 沙盒执行 → PNG 落盘。
- **提示词硬约束**：`figsize=(9,5)`、中文标题与轴标签、类别 > 12 取 Top12、禁止 `savefig`/`plt.show()`。
- **降级链**：定制绘图失败 → 通用 EDA 图表（数值列直方图 + 类别列 Top10 条形图 + 月度趋势）→ 纯表格。
- **返回**：`figures` 为 PNG 绝对路径列表（后端通过 `/charts/{name}` 暴露）。

### 4.3 `detect_anomaly`

```python
detect_anomaly_impl(dataset: Dataset,
                    question: str = "",
                    method: str = "auto",       # iqr | zscore | jump | auto
                    columns: str | list[str] | None = None,
                    llm: LLMClient | None = None,
                    iqr_factor: float = 1.5,
                    z_threshold: float = 3.0) -> ToolOutcome
```

- **纯统计实现，不依赖 LLM**；LLM 仅用于可选的「业务解读」。
- **三种策略**：
  - `iqr`：超出 `Q1-1.5·IQR` 或 `Q3+1.5·IQR`（默认，适合偏态分布）
  - `zscore`：`|z| > 3`（适合近似正态）
  - `jump`：相邻期环比波动 > 50% 且绝对变动 > 10000
- **业务规章约束**：样本量 < 8 的列不做统计判定，只标注「样本不足」；
  输出必须含「位置 + 偏离幅度 + 判定策略」三要素。
- **返回**：`data.anomalies`（明细，按偏离幅度降序，最多 50 条）+ `data.column_stats`（各列基线）+ 箱线图。

### 4.4 `query_knowledge`

```python
query_knowledge_impl(query: str, k: int = 3, knowledge_base: KnowledgeBase | None = None) -> ToolOutcome
```

- **职责**：RAG 检索业务规章制度 / 表结构说明书，返回带来源与相似度的片段。
- **检索链**：Embedding（有 Key 时）→ TF-IDF 字符 n-gram → 关键词重叠度。
- **永不抛异常**；知识库为空 / 目录不存在 → 返回 `ok=True` + 明确的操作提示。

### 4.5 `sandbox`（基础设施，非 Tool Calling 工具）

```python
run_pandas_code(code, df, *, timeout=15, chart_dir=None,
                save_figures=False, extra_namespace=None, extra_builtins=None) -> SandboxResult
```

**三层防护**

1. **AST 白名单**：只放行 `Assign/For/If/Call/Attribute/Subscript/推导式` 等安全节点；
   禁止 `Import / With / ClassDef / Lambda / Global / Nonlocal / Try`。
2. **名称黑名单**：`open / eval / exec / compile / __import__ / getattr / setattr / input / globals ...`；
   属性禁止 `__` 开头与 `to_csv / to_excel / to_pickle / system / popen`。
3. **受限 builtins + 超时**：只注入 30 个安全内置函数；工作线程 join 超时后判定失败。

---

## 5. 多轮上下文记忆

```
ConversationMemory
├── window_size = 6      最近 6 轮原文（保证指代消解："它""这个城市""刚才那个"）
├── max_chars   = 2000   渲染上限，防止 token 爆炸
├── summary              长期摘要（超出窗口的历史由 LLM 压缩）
└── render()             「【历史摘要】… 【最近对话】…」→ 注入 Planner / CodeGen 提示词
```

- **摘要降级**：LLM 不可用时退化为「截断拼接」，保证记忆不丢。
- **持久化**：由 `SessionStore` 负责（`messages` 表）；`ConversationMemory` 只做「读出来 → 组织成 prompt」。
- **前端回放**：`GET /sessions/{id}/history` 可取回完整多轮记录。

---

## 6. 兜底与降级设计（核心）

### 6.1 降级决策树

```
请求 /chat
├── 无数据集 & 非知识类问题 ─────────────► 引导文案（"请先上传文件"）
└── 有数据集
    ├── LLM 不可用 ─────────────────────► 规则规划 + 纯表格输出 + 通用图表
    │                                       answer 尾部追加 FALLBACK_CONCLUSION
    └── LLM 可用
        ├── Planner 失败 ───────────────► 关键词规则规划，继续正常流程
        ├── 代码生成失败 ───────────────► 纯表格输出（degraded=true）
        ├── 执行失败 ──► 自纠错 ≤2 轮 ──┬─ 成功 ──► 正常返回
        │                              └─ 失败 ──► 纯表格输出 + 附最后一次错误
        └── 结论合成失败 ───────────────► 拼接原始结果 + 降级说明
```

**任何分支都保证：`/chat` 返回 HTTP 200 + 非空 `answer`。** 前端永不白屏。

### 6.2 各层异常边界

| 层 | 异常处理 |
| --- | --- |
| 路由层 | `try/except Exception` → `ChatResponse(ok=False, answer="服务内部错误…")` |
| Agent 层 | 记忆加载、落库各自 try-except；规划异常退回规则；合成异常退回原始结果 |
| 工具层 | 每个 `*_impl` 顶层 try-except，返回 `ToolOutcome(ok=False, error=...)` |
| LLM 层 | 重试 2 次 + 指数退避；空响应也算失败；耗尽后抛 `LLMError` |
| 沙盒层 | 静态校验失败 / 运行时异常 / 超时 三类统一转 `SandboxResult(ok=False)` |
| 存储层 | 落库失败仅告警，不阻断主链路 |
| 知识库 | 目录缺失 / 编码异常 / 索引失败 全部降级为关键词检索或空结果 |

### 6.3 可观测性

- 结构化日志（`时间 | 级别 | 模块 | 消息`），启动时打印 LLM / 存储 / 知识库 / Agent 模式自检。
- `GET /health` 一次性暴露 LLM 可用性、DB 类型、知识库文档与片段数。
- `GET /tools` / `POST /debug/plan` 用于排查"为什么走了这个工具"。
- 每次响应携带 `plan`（规划理由）与 `outcomes`（每个工具的执行代码、错误、耗时），前端可展开审阅。

---

## 7. 提示词工程

所有提示词集中在 `src/agent/prompts.py`：

| 常量 | 用途 | 关键约束 |
| --- | --- | --- |
| `SYSTEM_PROMPT` | 全局人设 | 只用给定列名、禁止 import/IO、三段式结论 |
| `INTENT_PROMPT` | 意图识别 | 只输出 JSON，5 类意图单选 |
| `CODE_GEN_PROMPT` | 生成取数代码 | 最后一行是表达式、`.head(50)`、中文列名原样 |
| `CODE_REPAIR_PROMPT` | 修复报错代码 | 先归因再修复，同样约束 |
| `VISUALIZE_PROMPT` | 生成绘图代码 | `figsize=(9,5)`、中文标题轴标签、Top12 截断 |
| `VISUALIZE_REPAIR_PROMPT` | 修复绘图代码 | 同上 |
| `ANOMALY_PROMPT` | 异常业务解读 | ≤300 字、不编造数字、提示口径问题 |
| `CONCLUSION_PROMPT` | 三段式结论 | 必须引用具体数字、禁止输出代码 |
| `FALLBACK_CONCLUSION` | 降级说明 | 告知用户如何恢复（配置 Key） |

---

## 8. 扩展指南

### 8.1 新增一个工具（例如 `forecast_data` 时序预测）

1. 新建 `src/tools/forecast_data.py`：

```python
TOOL_NAME = "forecast_data"
TOOL_DESCRIPTION = "对时间序列做简单预测（移动平均 / 线性趋势）……"

def forecast_data_impl(dataset, periods: int = 6, llm=None, **kw) -> ToolOutcome:
    try:
        ...                                  # 业务逻辑
        return ToolOutcome(ok=True, tool=TOOL_NAME, summary=..., markdown=..., data=...)
    except Exception as exc:                  # 必须有兜底
        return ToolOutcome(ok=False, tool=TOOL_NAME, error=f"{type(exc).__name__}: {exc}")

def make_forecast_data_tool(dataset, llm=None, **kw):
    def _run(periods: int = 6) -> str:
        return forecast_data_impl(dataset, periods, llm, **kw).to_llm_text()
    return make_tool(TOOL_NAME, TOOL_DESCRIPTION, _run, {"periods": {"type": int, "default": 6}})

forecast_data = make_forecast_data_tool
```

2. `src/tools/__init__.py` 导出 `forecast_data_impl` / `make_forecast_data_tool`。
3. `src/agent/core.py`：在 `KEYWORDS` 加意图词、在 `_plan_tools` 与 `build_tools` 注册。
4. `tests/test_forecast_data.py` 补正常 + 异常用例。
5. `README.md` §1 能力表补一行。

### 8.2 接入新的 LLM 供应商（任意 OpenAI 兼容协议）

在 `.env` 中把 `LLM_PROVIDER` 指向新供应商并利用 `OPENAI_BASE_URL` 即可：
`ChatOpenAI(base_url=...)` 支持所有 OpenAI 兼容端点（DeepSeek / 通义 / Moonshot / vLLM / Ollama）。
若协议不兼容，则继承 `LLMClient` 并覆写 `_invoke_http`。

### 8.3 替换检索方案（换 FAISS / Chroma）

只改 `src/rag_knowledge/vectorstore.py` 的 `build_index` 与 `SimpleVectorIndex.search`，
保持 `search(query, k) -> list[(index, score)]` 契约即可，上层无需改动。

### 8.4 开启自由 Agent 模式

```ini
AGENT_MODE=autonomous
```

此时 `build_agent_executor()` 用 LangChain `create_tool_calling_agent` + `AgentExecutor`，
让模型自主决定工具调用轮次。**注意**：该模式仅在
（1）`LLM_PROVIDER` 可用、（2）底层为 langchain 客户端、（3）模型支持 tool calling 时生效，
否则自动回退到 planned 流程（不会报错）。

### 8.5 上线前检查清单

- [ ] `.env` 填好 `LLM_PROVIDER` 与 API Key，并确认 `/health` 中 `llm.available=true`
- [ ] `DATABASE_URL` 指向生产库（不要用 SQLite 承载多副本）
- [ ] `src/rag_knowledge/docs/` 换成真实业务文档，`POST /knowledge/reload` 验证命中
- [ ] 按实际数据规模调整 `MAX_UPLOAD_MB` / `MAX_ROWS` / `SANDBOX_TIMEOUT`
- [ ] `uv run pytest` 全绿
- [ ] 反向代理配置：`/charts` 与 `/uploads` 静态目录权限、`/chat` 超时 ≥ 180s
- [ ] 日志采集与告警（关注 `degraded=true` 的比例，它反映 LLM 稳定性）

---

## 9. 性能与容量

| 维度 | 现状 | 瓶颈与优化方向 |
| --- | --- | --- |
| 数据规模 | 单文件 < 50MB / < 10 万行，内存 DataFrame | 超限需引入 DuckDB / Polars 或分片 |
| 单次请求耗时 | 规划 + 生成 + 执行 + 结论 ≈ 3~8s（视模型） | 合并规划与生成为一次 LLM 调用；代码结果缓存 |
| 并发 | `uvicorn --workers 1`（内存数据集进程内共享） | 多 worker 需把 DataFrame 外置（Redis / 对象存储） |
| 沙盒超时 | `SANDBOX_TIMEOUT=15s` | 大计算量查询需预聚合或下调超时 |
| Token 消耗 | 只传 Schema + 前 5 行 + 最近 6 轮，不传全量数据 | 宽表（>50 列）可裁剪 Schema 只保留相关列 |

---

## 10. 术语表

| 术语 | 含义 |
| --- | --- |
| planned 模式 | 先规划意图、再按序调用工具的确定性执行链（默认） |
| autonomous 模式 | LangChain 原生自由工具调用，模型自主决定调用轮次 |
| Schema | 数据集的列级元信息（类型、空值率、唯一值、样本值、取值范围） |
| ToolOutcome | 所有工具的统一返回结构，Agent 与前端之间的契约 |
| 降级（degraded） | 因 LLM 不可用或执行失败而切换到表格/通用图表输出的状态 |
| 自纠错 | 把沙盒执行报错回传 LLM 请求修复代码的循环 |
| 三段式结论 | 「一、现状 / 二、原因 / 三、建议」的结构化输出格式 |
