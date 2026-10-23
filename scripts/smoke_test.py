"""端到端自检脚本（不依赖 HTTP 服务与真实大模型）。

用途：
1. 环境自检：确认依赖、配置、知识库、会话库、沙盒都能正常工作。
2. 冒烟测试：用一份内置样例数据跑完整链路（含降级模式）。

运行：
    uv run python scripts/smoke_test.py
    uv run python scripts/smoke_test.py --llm      # 若已配置 API Key，连真实大模型一起验
"""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PASS = "✅"
FAIL = "❌"
INFO = "ℹ️"


def build_sample(n_months: int = 12) -> pd.DataFrame:
    """构造一份带日期 / 类别 / 数值的样例销售数据，并注入 1 个离群值。"""
    dates = pd.date_range("2024-01-01", periods=n_months, freq="MS")
    cities = ["北京", "上海", "广州", "深圳", "杭州", "成都"]
    rows = []
    for i, date in enumerate(dates):
        for j, city in enumerate(cities):
            rows.append(
                {
                    "城市": city,
                    "渠道": "线上" if j % 2 == 0 else "线下",
                    "订单日期": date.strftime("%Y-%m-%d"),
                    "销售额": 1000 + (i % 12) * 120 + j * 250,
                    "订单量": 10 + (i % 7) + j,
                    "成本额": 600 + (i % 12) * 70 + j * 120,
                }
            )
    df = pd.DataFrame(rows)
    df.loc[0, "销售额"] = 99999.0
    return df


def step(name: str, ok: bool, detail: str = "") -> bool:
    mark = PASS if ok else FAIL
    print(f"{mark} {name}" + (f"  →  {detail}" if detail else ""))
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Smart Data Agent 端到端自检")
    parser.add_argument("--llm", action="store_true", help="额外验证真实大模型链路")
    parser.add_argument("--rows", type=int, default=72, help="样例数据行数（默认 12 个月 × 6 城市）")
    args = parser.parse_args()

    failures: list[str] = []
    print("=" * 68)
    print("Smart Data Agent · 端到端自检")
    print("=" * 68)

    # ---- 1. 依赖 ----
    print("\n[1/7] 依赖检查")
    for module in ("pandas", "numpy", "matplotlib", "sqlalchemy", "fastapi", "streamlit"):
        try:
            __import__(module)
            step(f"import {module}", True)
        except ImportError as exc:
            failures.append(f"依赖缺失：{module}（{exc}）")
            step(f"import {module}", False, str(exc))

    # ---- 2. 配置 ----
    print("\n[2/7] 配置检查")
    from src.config import get_settings

    settings = get_settings()
    step("配置文件加载", True, f"provider={settings.llm_provider} / 模式={settings.agent_mode}")
    step("上传目录可用", settings.upload_dir.exists(), str(settings.upload_dir))
    step("图表目录可用", settings.chart_dir.exists(), str(settings.chart_dir))
    llm_ready = settings.llm_enabled
    print(
        f"{INFO} 大模型：" + ("已配置，可走真实链路" if llm_ready else "未配置，将走降级模式（表格 + 通用图表）")
    )
    print(f"{INFO} 存储：" + settings.resolved_database_url.split("://")[0])

    # ---- 3. Schema 推断 ----
    print("\n[3/7] 数据加载与 Schema 推断")
    from src.data.loader import infer_schema, load_dataframe

    df_raw = build_sample(max(3, args.rows // 6))
    csv_bytes = df_raw.to_csv(index=False).encode("utf-8-sig")
    try:
        df = load_dataframe(csv_bytes, filename="sample_sales.csv", max_rows=100_000)
        schema = infer_schema(df)
        step("CSV 解析", len(df) == len(df_raw), f"{len(df)} 行 × {len(df.columns)} 列")
        step("Schema 推断", len(schema) == len(df.columns), f"{len(schema)} 个字段")
        kinds = {item["name"]: item["kind"] for item in schema}
        print(f"{INFO} 字段类型：{kinds}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"数据加载失败：{exc}")
        step("CSV 解析", False, str(exc))
        df = None

    # ---- 4. 沙盒 ----
    print("\n[4/7] 沙盒执行器")
    if df is not None:
        from src.tools.sandbox import is_safe, run_pandas_code

        ok_res = run_pandas_code("df.groupby('城市')['销售额'].sum().reset_index()", df)
        step("正常代码执行", ok_res.ok, f"结果 {getattr(ok_res.result, 'shape', None)}")
        if not ok_res.ok:
            failures.append(f"沙盒正常路径失败：{ok_res.error}")

        bad_res = run_pandas_code("import os\nos.system('echo hacked')", df)
        step("危险代码被拒", not bad_res.ok, (bad_res.error or "")[:60])
        if bad_res.ok:
            failures.append("沙盒未拦截 import os，存在安全风险！")

        step("白名单校验函数", is_safe("df.head()") and not is_safe("import os"))
    else:
        print(f"{INFO} 跳过（数据加载失败）")

    # ---- 5. 知识库 ----
    print("\n[5/7] 知识库（RAG）")
    from src.tools.query_knowledge import query_knowledge_impl, warm_up

    stats = warm_up()
    step("知识库加载", stats.get("documents", 0) > 0, f"{stats.get('documents')} 篇 / {stats.get('chunks')} 片段 / {stats.get('mode')}")
    if stats.get("documents", 0) == 0:
        failures.append("知识库为空，请检查 src/rag_knowledge/docs/")

    kb_outcome = query_knowledge_impl("客单价怎么计算", k=2)
    step("检索「客单价」", kb_outcome.ok and bool(kb_outcome.data.get("hits")), kb_outcome.summary[:70])

    # ---- 6. 工具 ----
    print("\n[6/7] 工具链")
    if df is not None:
        from src.data.loader import Dataset
        from src.tools.detect_anomaly import detect_anomaly_impl
        from src.tools.query_data import query_data_impl
        from src.tools.visualize_data import visualize_data_impl

        dataset = Dataset(
            dataset_id="smoke", name="sample_sales.csv", path="", df=df, schema=infer_schema(df)
        )

        q = query_data_impl("各城市销售额排名", dataset, llm=None)
        step("query_data 降级路径", q.ok and q.degraded, q.summary[:70])
        if not q.ok:
            failures.append(f"query_data 失败：{q.error}")

        a = detect_anomaly_impl(dataset=dataset, question="有没有异常")
        step(
            "detect_anomaly",
            a.ok and a.data.get("total", 0) >= 1,
            f"检出 {a.data.get('total')} 个异常点，图 {len(a.figures)} 张",
        )
        if not (a.ok and a.data.get("total", 0) >= 1):
            failures.append("detect_anomaly 未检出预期离群值")

        v = visualize_data_impl("画一下各城市销售额", dataset, llm=None)
        step("visualize_data 降级路径", v.ok and len(v.figures) >= 1, f"{len(v.figures)} 张图")
        if not (v.ok and v.figures):
            failures.append("visualize_data 未产出图表")

    # ---- 7. Agent 全链路 ----
    print("\n[7/7] Agent 全链路")
    if df is not None:
        from src.agent.core import DataAnalysisAgent
        from src.agent.llm import LLMClient

        agent = DataAnalysisAgent()
        if not args.llm:
            agent.llm = LLMClient(settings)          # 强制走降级，保证离线可复现
        dataset = agent.register_dataset(df, "sample_sales.csv")

        # 每次自检用独立会话，避免历史消息累积导致断言失真
        session_id = f"smoke-{uuid.uuid4().hex[:8]}"

        response = agent.chat("各城市销售额是多少", dataset=dataset, session_id=session_id)
        step(
            "对话（chat）",
            bool(response.answer),
            f"intent={response.intent} tools={response.tools_used} degraded={response.degraded} {response.elapsed:.2f}s",
        )
        if not response.answer:
            failures.append("chat 未返回内容")

        history = agent.store.get_history(session_id)
        step("多轮会话落库", len(history) == 2, f"{len(history)} 条消息")
        if len(history) != 2:
            failures.append(f"会话落库条数异常：期望 2，实际 {len(history)}")

        follow = agent.chat("那线上渠道呢", dataset=dataset, session_id=session_id)
        step("第二轮对话", bool(follow.answer), f"意图 {follow.intent}")

        after = agent.store.get_history(session_id)
        step("第二轮继续累加历史", len(after) == 4, f"{len(after)} 条消息")

        if args.llm:
            ak = agent.chat("帮我看看哪些数值列有异常值", dataset=dataset, session_id=session_id)
            step("真实大模型链路", not ak.degraded, f"degraded={ak.degraded} tools={ak.tools_used}")

    # ---- 汇总 ----
    print("\n" + "=" * 68)
    if failures:
        print(f"{FAIL} 自检未通过，共 {len(failures)} 项问题：")
        for item in failures:
            print(f"   - {item}")
        return 1
    print(f"{PASS} 全部自检通过。")
    print(f"{INFO} 图表输出目录：{settings.chart_dir}")
    print(f"{INFO} 下一步：uv run uvicorn src.main:app --reload --port 8000  →  http://127.0.0.1:8000/docs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
