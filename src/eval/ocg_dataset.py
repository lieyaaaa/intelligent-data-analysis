"""OCG-120（ocg-text-to-sql）评测集加载器。

只读取 YAML 题目与本地 CSV，不搬迁数据；金标 SQL 用 DuckDB 适配器在旁路执行比对。
其他数据集（BIRD-Ent / Spider-Ent / CORGI / evalpacks）走 ``DatasetAdapter`` 预留接口。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


@dataclass
class EvalQuestion:
    qid: str
    difficulty: str
    question: str
    expected_sql: list[str] = field(default_factory=list)
    ordered: bool = False
    min_schema_size: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


class OCGDataset:
    """解析 ``ocg120_benchmark.yaml``。"""

    def __init__(self, benchmark_path: str | Path, database_dir: str | Path | None = None) -> None:
        self.benchmark_path = Path(benchmark_path)
        self.database_dir = Path(database_dir) if database_dir else self.benchmark_path.parent / "database"
        self.questions: list[EvalQuestion] = []
        self._load()

    def _load(self) -> None:
        if not self.benchmark_path.exists():
            logger.warning("评测集不存在：%s", self.benchmark_path)
            return
        data = yaml.safe_load(self.benchmark_path.read_text(encoding="utf-8")) or {}
        for item in data.get("questions", []):
            sql = item.get("expected_sql") or item.get("sql") or []
            if isinstance(sql, str):
                sql = [sql]
            self.questions.append(
                EvalQuestion(
                    qid=str(item.get("id", "")),
                    difficulty=str(item.get("difficulty", "")),
                    question=str(item.get("question", "")),
                    expected_sql=[str(s) for s in sql if s],
                    ordered=bool(item.get("ordered", False)),
                    min_schema_size=int(item.get("min_schema_size", 0) or 0),
                    raw=item,
                )
            )

    def __len__(self) -> int:
        return len(self.questions)

    def by_difficulty(self) -> dict[str, list[EvalQuestion]]:
        grouped: dict[str, list[EvalQuestion]] = {}
        for q in self.questions:
            grouped.setdefault(q.difficulty, []).append(q)
        return grouped


# 预留：其他数据集适配器统一接口
class DatasetAdapter:  # pragma: no cover - 扩展点
    name = "base"

    def load(self) -> list[EvalQuestion]:
        raise NotImplementedError


def default_ocg_paths(base_dir: str | Path) -> tuple[Path, Path]:
    base = Path(base_dir)
    benchmark = base / "ocg-text-to-sql" / "config" / "ocg120_benchmark.yaml"
    database = base / "ocg-text-to-sql" / "database"
    return benchmark, database
