"""Schema 目录：合并 YAML 表/字段/关系说明书 与 引擎内省结果，供混合检索。

数据来源（不搬迁客户数据，只读元数据）：
- ``table_descriptions.yaml``：表描述 + 列描述；
- ``relationships.yaml``：主键/外键/Join 关系；
- 引擎内省：真实列名、类型、样本值（来自剖析层）。

检索文档粒度：一张表一条文档（含列描述与关系），元数据里挂表名/列名，
便于按表收敛候选，也便于 SQL 生成时回查字段口径。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from src.engines.base import EngineAdapter, TableMeta
from src.profiling.profile import profile_table
from src.retrieval.hybrid import HybridIndex, RetrievalDoc

logger = logging.getLogger(__name__)


class SchemaCatalog:
    """表/字段/关系目录 + 混合检索索引。"""

    def __init__(self, catalog_dir: str | Path | None = None) -> None:
        self.catalog_dir = Path(catalog_dir) if catalog_dir else None
        self.table_desc: dict[str, dict[str, Any]] = {}
        self.relationships: dict[str, dict[str, Any]] = {}
        self.docs: list[RetrievalDoc] = []
        self._index: HybridIndex | None = None
        self._loaded = False

    # ------------------------------------------------------------------
    def load_yaml(self) -> None:
        """读取说明书 YAML；文件缺失时静默降级为仅靠引擎内省。"""
        self.table_desc, self.relationships = {}, {}
        if self.catalog_dir and self.catalog_dir.exists():
            desc_file = self.catalog_dir / "table_descriptions.yaml"
            rel_file = self.catalog_dir / "relationships.yaml"
            if desc_file.exists():
                self.table_desc = _safe_yaml(desc_file)
            if rel_file.exists():
                self.relationships = _safe_yaml(rel_file)
        self._loaded = True

    # ------------------------------------------------------------------
    def build_index(self, engine: EngineAdapter, sample_rows: int = 200) -> HybridIndex:
        """剖析可见表并构建检索文档与索引。"""
        if not self._loaded:
            self.load_yaml()
        self.docs = []
        metas = engine.list_tables()
        for meta in metas:
            profiled = profile_table(engine, meta.name, sample_rows=sample_rows) or meta
            desc = self.table_desc.get(profiled.name, {})
            col_desc_map = desc.get("columns", {}) if isinstance(desc, dict) else {}
            relationship = self.relationships.get(profiled.name, {})

            # 用 YAML 描述补全列说明
            for col in profiled.columns:
                if not col.description and col_desc_map.get(col.name):
                    col.description = str(col_desc_map[col.name])

            content = self._compose_content(profiled, desc, col_desc_map, relationship)
            self.docs.append(
                RetrievalDoc(
                    doc_id=profiled.name,
                    title=profiled.name,
                    content=content,
                    source="schema_catalog",
                    heading=desc.get("description", "") if isinstance(desc, dict) else "",
                    metadata={
                        "tables": [profiled.name],
                        "columns": profiled.column_names(),
                    },
                )
            )
        self._index = HybridIndex().fit(self.docs)
        return self._index

    @staticmethod
    def _compose_content(
        meta: TableMeta,
        desc: dict[str, Any],
        col_desc_map: dict[str, Any],
        relationship: dict[str, Any],
    ) -> str:
        parts: list[str] = []
        if isinstance(desc, dict) and desc.get("description"):
            parts.append(str(desc["description"]))
        col_lines = []
        for col in meta.columns:
            d = col_desc_map.get(col.name, "")
            col_lines.append(f"{col.name}（{col.kind}）{d}".strip())
        if col_lines:
            parts.append("字段：" + "；".join(col_lines))
        if relationship:
            if relationship.get("grain"):
                parts.append(f"粒度：{relationship['grain']}")
            fk = relationship.get("foreign_keys", {})
            if fk:
                parts.append("外键：" + "；".join(f"{k} -> {v}" for k, v in fk.items()))
            rels = relationship.get("relationships", [])
            for rel in rels[:5]:
                if isinstance(rel, dict) and rel.get("target"):
                    join = rel.get("join", {})
                    on = join.get("on", join) if isinstance(join, dict) else join
                    parts.append(f"关联 {rel['target']}：{on}")
        return "\n".join(parts)

    # ------------------------------------------------------------------
    def retrieve(
        self,
        query: str,
        k: int = 5,
        threshold: float = 0.08,
        tables: list[str] | None = None,
        mmr_lambda: float = 0.7,
    ) -> list[RetrievalDoc]:
        if self._index is None:
            return []
        metadata_filter = {"tables": tables[0]} if tables else None
        return self._index.search(query, k=k, threshold=threshold, metadata_filter=metadata_filter, mmr_lambda=mmr_lambda)

    def describe_table(self, table: str) -> dict[str, Any]:
        """回查表/列说明书（供 prompt 与调试）。"""
        return self.table_desc.get(table, {})

    def stats(self) -> dict[str, Any]:
        return {
            "tables_indexed": len(self.docs),
            "catalog_tables": len(self.table_desc),
            "relationships": len(self.relationships),
        }


def _safe_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("YAML 读取失败 %s：%s", path.name, exc)
        return {}
