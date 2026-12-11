"""导出接口契约：OpenAPI JSON、MCP 工具 schema、Skill 元数据。

输出到 Acceptance/：
- openapi.json        FastAPI OpenAPI 规范
- mcp-tools.json      MCP 可调用工具清单与入参 schema
- skill-metadata.yaml Skill 描述元数据（名称/能力/入参/产物/依赖）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.main import app  # noqa: E402
from src.mcp.server import build_tool_schemas  # noqa: E402
from src.tools.default_registry import build_default_registry  # noqa: E402

OUT = ROOT / "Acceptance"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> int:
    # 1) OpenAPI
    openapi = app.openapi()
    (OUT / "openapi.json").write_text(json.dumps(openapi, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2) MCP 工具 schema
    registry = build_default_registry()
    tools = build_tool_schemas(registry)
    (OUT / "mcp-tools.json").write_text(json.dumps({"tools": tools}, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3) Skill 元数据
    skill = {
        "name": "smart-data-agent",
        "version": "0.2.0",
        "description": "面向大数据存储客户的只读 NL2SQL 数据分析 Agent：不搬迁数据，适配多引擎/多格式/多租户。",
        "capabilities": [
            "自然语言转只读 SELECT（意图路由 + Schema 检索 + 剖析 + AST 守卫 + 探针 + 修复 + 交叉验证）",
            "多引擎适配：DuckDB / SQLite 真实接通，MySQL/PG/Trino/Spark/ClickHouse 预留壳",
            "多租户上下文与 API Key 鉴权、表归属校验",
            "混合检索（关键词 + bi-gram TF-IDF + 元数据过滤 + MMR）",
            "MCP 可插拔工具暴露，HTTP 与 MCP 共用同一工具实现",
        ],
        "inputs": {
            "chat": {"message": "自然语言问题", "session_id": "可选", "tenant": "可选", "engine": "可选", "dsn": "可选"},
        },
        "outputs": {
            "answer": "三段式结论（现状/原因/建议），无 LLM 时降级为结构化表格",
            "sql": "最终执行的只读 SQL",
            "result": "结果集 columns/rows/row_count",
            "outcomes": "各工具调用结果",
            "crossvalidation": "DuckDB 旁路交叉验证报告",
        },
        "tools": [t["name"] for t in tools],
        "engines": ["duckdb", "sqlite", "mysql(预留)", "postgres(预留)", "trino(预留)", "spark(预留)", "clickhouse(预留)"],
        "entrypoints": {
            "http": "/api/chat",
            "mcp": "python -m src.mcp.server",
        },
    }
    (OUT / "skill-metadata.yaml").write_text(yaml.safe_dump(skill, allow_unicode=True, sort_keys=False), encoding="utf-8")

    print(f"已导出：{OUT / 'openapi.json'}")
    print(f"已导出：{OUT / 'mcp-tools.json'}（{len(tools)} 个工具）")
    print(f"已导出：{OUT / 'skill-metadata.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
