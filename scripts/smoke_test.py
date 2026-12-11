"""端到端离线自检（不依赖真实大模型与 HTTP 服务）。

运行：
    python scripts/smoke_test.py
    python scripts/smoke_test.py --llm   # 已配置本地 Qwen 时，额外验证真实链路
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PASS, FAIL, INFO = "✅", "❌", "ℹ️"


def step(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{PASS if ok else FAIL} {name}" + (f"  →  {detail}" if detail else ""))
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Smart Data Agent 离线自检")
    parser.add_argument("--llm", action="store_true", help="验证真实大模型链路")
    args = parser.parse_args()

    failures: list[str] = []
    print("=" * 68)
    print("Smart Data Agent · 离线自检")
    print("=" * 68)

    # 1. 依赖
    print("\n[1/6] 依赖检查")
    for module in ("pandas", "numpy", "sqlglot", "duckdb", "fastapi", "sqlalchemy", "pydantic", "yaml", "matplotlib"):
        try:
            __import__(module)
            step(f"import {module}", True)
        except ImportError as exc:
            failures.append(f"依赖缺失：{module}（{exc}）")
            step(f"import {module}", False, str(exc))

    # 2. 配置
    print("\n[2/6] 配置检查")
    from src.config import get_settings

    settings = get_settings()
    step("配置加载", True, f"provider={settings.llm_provider} engine={settings.default_engine}")
    llm_ready = settings.llm_enabled
    print(f"{INFO} 大模型：" + ("已配置" if llm_ready else "未配置，走降级模式"))

    # 3. 引擎 + 守卫 + 探针
    print("\n[3/6] 引擎 / SQL 守卫 / 探针")
    from src.engines.registry import get_engine
    from src.sql.ast_guard import guard_sql
    from src.sql.probes import run_prechecks

    engine = get_engine(engine="duckdb", tenant="smoke")
    tables = [t.name for t in engine.list_tables()]
    step("DuckDB 挂载表", bool(tables), f"{len(tables)} 张表")

    if tables:
        sample = tables[0]
        guard = guard_sql(f'SELECT * FROM "{sample}"', row_limit=settings.sql_row_limit)
        step("只读 SELECT 守卫通过", guard.ok, guard.cleaned_sql[:60])
        probes = run_prechecks(engine, [sample])
        step("表存在性/行数/样本探针", all(p.ok for p in probes), f"{len(probes)} 项探针")
    else:
        failures.append("未挂载到任何 CSV 表")

    # 4. 工具注册表
    print("\n[4/6] 可插拔工具注册表")
    from src.tools.default_registry import build_default_registry

    registry = build_default_registry()
    names = [t["name"] for t in registry.list_tools()]
    step("默认工具登记", len(names) >= 4, ", ".join(names))
    outcome = registry.call("validate_sql", {"sql": "SELECT 1"}, {"engine": engine})
    step("validate_sql 调用", outcome.ok)

    # 5. 知识库
    print("\n[5/6] 知识库预热")
    from src.rag_knowledge.loader import warm_up

    stats = warm_up()
    step("知识库加载", True, f"{stats.get('documents', 0)} 篇 / {stats.get('chunks', 0)} 片段")

    # 6. Agent 全链路（离线降级）
    print("\n[6/6] Agent 对话链路")
    from src.agent.service import AnalysisAgent

    agent = AnalysisAgent(settings=settings)
    response = agent.chat("介绍一下可分析的数据表", persist=False)
    step("chat 返回结果", bool(response["answer"]), f"intent={response['intent']} degraded={response['degraded']}")
    if not response["answer"]:
        failures.append("chat 未返回内容")

    if args.llm and llm_ready:
        real = agent.chat("各分类的汇总情况", persist=False)
        step("真实大模型链路", not real["degraded"], f"degraded={real['degraded']}")

    print("\n" + "=" * 68)
    if failures:
        print(f"{FAIL} 自检未通过，共 {len(failures)} 项：")
        for item in failures:
            print(f"   - {item}")
        return 1
    print(f"{PASS} 全部自检通过。")
    print(f"{INFO} 启动服务：uvicorn src.main:app --port 8000  →  http://127.0.0.1:8000/docs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
