"""OCG-120 评测跑批。

两种模式：
- ``ground_truth``（默认，离线可跑）：直接执行金标 SQL，验证数据集可执行性与结果基线；
- ``agent``：让 Agent（接本地 Qwen 或降级链路）生成 SQL，再与金标结果比对等价性。

记录每题：实际/金标是否执行成功、结果集比对、修复次数、错误与耗时。
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable

from src.agent.llm import LLMClient
from src.config import get_settings
from src.engines.duckdb_adapter import DuckDBAdapter
from src.eval.metrics import aggregate, compare_results
from src.eval.ocg_dataset import OCGDataset, default_ocg_paths
from src.sql.ast_guard import guard_sql
from src.sql.repair import repair_sql

logger = logging.getLogger(__name__)

SQLProvider = Callable[[str, str], str]  # (qid, question) -> candidate SQL


def _ground_truth_provider(dataset: OCGDataset) -> SQLProvider:
    lookup = {q.qid: (q.expected_sql[0] if q.expected_sql else "") for q in dataset.questions}

    def _provider(qid: str, _question: str) -> str:
        return lookup.get(qid, "")

    return _provider


def run_ocg(
    base_dir: str | Path,
    *,
    mode: str = "ground_truth",
    provider: SQLProvider | None = None,
    llm: LLMClient | None = None,
    limit: int | None = None,
    repair: bool = True,
) -> dict[str, Any]:
    base = Path(base_dir)
    benchmark, database = default_ocg_paths(base)
    dataset = OCGDataset(benchmark, database)
    settings = get_settings()

    if provider is None:
        provider = _ground_truth_provider(dataset)

    adapter = DuckDBAdapter(data_dir=database)
    records: list[dict[str, Any]] = []
    questions = dataset.questions[:limit] if limit else dataset.questions

    for question in questions:
        started = time.perf_counter()
        record: dict[str, Any] = {
            "qid": question.qid,
            "difficulty": question.difficulty,
            "question": question.question,
            "expected_sql": question.expected_sql,
            "ordered": question.ordered,
            "actual_sql": "",
            "actual_ok": False,
            "expected_ok": False,
            "comparison": {},
            "repaired": False,
            "error": "",
            "elapsed": 0.0,
        }

        # 金标基线
        expected_result = None
        if question.expected_sql:
            expected_result = adapter.execute(question.expected_sql[0])
            record["expected_ok"] = expected_result.ok
            if not expected_result.ok:
                record["error"] = f"金标执行失败：{expected_result.error}"

        # 被测 SQL
        candidate = provider(question.qid, question.question) if mode != "ground_truth" else (question.expected_sql[0] if question.expected_sql else "")
        record["actual_sql"] = candidate

        if candidate:
            guard = guard_sql(candidate, dialect="duckdb", row_limit=settings.sql_row_limit)
            actual_result = adapter.execute(guard.cleaned_sql if guard.ok else candidate)
            record["actual_ok"] = actual_result.ok
            record["guard_errors"] = guard.errors

            if not actual_result.ok and repair and llm is not None:
                report = repair_sql(
                    adapter, llm, question.question, "", candidate, actual_result.error,
                    dialect="duckdb", max_rounds=settings.sql_repair_max_rounds,
                    row_limit=settings.sql_row_limit,
                )
                record["repaired"] = report.success
                if report.success:
                    actual_result = adapter.execute(report.final_sql)
                    record["actual_sql"] = report.final_sql
                    record["actual_ok"] = actual_result.ok

            if expected_result is not None:
                record["comparison"] = compare_results(actual_result, expected_result, ordered=question.ordered)
        else:
            record["error"] = "未生成候选 SQL"

        record["elapsed"] = round(time.perf_counter() - started, 3)
        records.append(record)

    adapter.close()
    summary = aggregate(records)
    return {"mode": mode, "total": len(records), "summary": summary, "records": records}
