"""数据加载与 Schema 推断（可选文件 EDA 路径）。

主链路是只读 SQL 直连客户数仓；本模块仍支持上传 CSV/Excel 做旁路 EDA。
修复旧版缺陷：
- D-05 静默解析错误：分隔符自动探测、多 Sheet 给出明确告警；
- D-10 全空 CSV / 表头-only 判定；
- D-11 ``.xls`` 给出可读提示而非底层异常；
- D-04 注册表 LRU + TTL 淘汰，避免 DataFrame 常驻内存单调增长。
"""

from __future__ import annotations

import io
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_MAX_MB = 50
DEFAULT_MAX_ROWS = 100_000
DEFAULT_MAX_DATASETS = 32
DEFAULT_TTL_SECONDS = 1800


class DataLoadError(Exception):
    """数据加载/校验失败。对外接口捕获后转友好提示。"""


# ----------------------------------------------------------------------
# 类型识别
# ----------------------------------------------------------------------
def is_text_series(series: pd.Series) -> bool:
    dtype = series.dtype
    return bool(pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype))


def classify_series(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "bool"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    non_null = series.dropna()
    if non_null.empty:
        return "categorical"
    nunique = non_null.nunique()
    total = len(non_null)
    if total > 0 and nunique / total <= 0.5 and nunique <= 50:
        return "categorical"
    return "text"


def _sample_values(series: pd.Series, k: int = 5) -> list[Any]:
    values: list[Any] = []
    for value in series.dropna().unique()[:k]:
        if isinstance(value, np.integer):
            values.append(int(value))
        elif isinstance(value, np.floating):
            values.append(round(float(value), 4))
        elif isinstance(value, np.bool_):
            values.append(bool(value))
        elif isinstance(value, (pd.Timestamp, datetime)):
            values.append(str(value))
        else:
            text = str(value)
            values.append(text if len(text) <= 40 else text[:37] + "...")
    return values


def infer_schema(df: pd.DataFrame, sample_rows: int = 5) -> list[dict[str, Any]]:
    if df is None or not isinstance(df, pd.DataFrame):
        raise DataLoadError("infer_schema 需要传入 pandas.DataFrame")
    if df.empty and len(df.columns) == 0:
        raise DataLoadError("数据为空：没有任何列")

    schema: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        kind = classify_series(series)
        item: dict[str, Any] = {
            "name": str(col),
            "dtype": str(series.dtype),
            "kind": kind,
            "null_count": int(series.isna().sum()),
            "null_ratio": round(float(series.isna().mean()), 4) if len(series) else 0.0,
            "unique_count": int(series.nunique(dropna=True)),
            "sample_values": _sample_values(series, sample_rows),
        }
        if kind == "numeric" and series.notna().any():
            item["min"] = round(float(series.min()), 4)
            item["max"] = round(float(series.max()), 4)
            item["mean"] = round(float(series.mean()), 4)
        elif kind == "datetime" and series.notna().any():
            item["min"] = str(series.min())
            item["max"] = str(series.max())
        schema.append(item)
    return schema


def schema_to_prompt(schema: list[dict[str, Any]], df_shape: tuple[int, int] | None = None) -> str:
    lines: list[str] = []
    if df_shape is not None:
        lines.append(f"数据规模：{df_shape[0]} 行 × {df_shape[1]} 列")
    lines.append("")
    lines.append("| 列名 | pandas类型 | 业务类型 | 空值率 | 唯一值 | 样本值 |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for item in schema:
        rng = "-"
        if item.get("min") is not None:
            rng = f"{item['min']} ~ {item['max']}"
        samples = ", ".join(str(s) for s in item.get("sample_values", [])[:3]) or "-"
        lines.append(
            f"| {item['name']} | {item['dtype']} | {item['kind']} | "
            f"{item.get('null_ratio', 0):.0%} | {item.get('unique_count', 0)} | {samples} |"
        )
    return "\n".join(lines)


# ----------------------------------------------------------------------
# 读取与清洗
# ----------------------------------------------------------------------
def _detect_encoding(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            raw.decode(enc)
            return enc
        except (UnicodeDecodeError, LookupError):
            continue
    return "utf-8"


def _detect_delimiter(text: str) -> str:
    """从首行候选分隔符计数，选出现次数最多的；默认逗号。"""
    first_line = text.splitlines()[0] if text.splitlines() else ""
    candidates = {"\t": first_line.count("\t"), ";": first_line.count(";"), ",": first_line.count(","), "|": first_line.count("|")}
    best = max(candidates, key=lambda k: candidates[k])
    return best if candidates[best] > 0 else ","


def _is_blank_frame(df: pd.DataFrame) -> bool:
    """全空 / 表头-only / 列名全为 Unnamed 的判定。"""
    if df.shape[1] == 0:
        return True
    unnamed = all(str(c).startswith("Unnamed:") for c in df.columns)
    if unnamed and df.dropna(how="all").empty:
        return True
    return df.dropna(how="all").empty


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    cleaned: list[str] = []
    seen: dict[str, int] = {}
    for idx, col in enumerate(df.columns):
        name = str(col).strip().replace("\n", " ") or f"col_{idx}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        cleaned.append(name)
    df = df.copy()
    df.columns = cleaned

    for col in df.columns:
        if is_text_series(df[col]):
            non_null = df[col].dropna()
            if non_null.empty or len(non_null) > 5000:
                continue
            sample = non_null.head(50).astype(str)
            if not sample.str.match(r"^\d{4}[-/]\d{1,2}([-/]\d{1,2})?").any():
                continue
            try:
                converted = pd.to_datetime(df[col], errors="raise", format="mixed")
                if converted.notna().any():
                    df[col] = converted
            except (ValueError, TypeError):
                continue
    return df


def load_dataframe(
    source: str | Path | bytes | io.IOBase,
    filename: str = "",
    max_mb: int = DEFAULT_MAX_MB,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> tuple[pd.DataFrame, list[str]]:
    """加载 CSV/Excel。返回 ``(df, warnings)``。

    :raises DataLoadError: 过大 / 超限 / 格式不支持 / 解析失败 / 空表
    """
    warnings: list[str] = []
    name = filename or (str(source) if isinstance(source, (str, Path)) else "")
    suffix = Path(name).suffix.lower()

    if isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
    elif isinstance(source, io.IOBase):
        raw = source.read()
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
    else:
        path = Path(source)
        if not path.exists():
            raise DataLoadError(f"文件不存在：{path}")
        raw = path.read_bytes()
        suffix = suffix or path.suffix.lower()

    size_mb = len(raw) / (1024 * 1024)
    if size_mb > max_mb:
        raise DataLoadError(f"文件体积 {size_mb:.1f}MB 超过上限 {max_mb}MB，请先抽样或分片")

    if suffix == ".xls":
        raise DataLoadError("旧版 .xls 缺少解析引擎，请另存为 .xlsx 或 .csv 后再上传")

    try:
        if suffix in (".xlsx", ".xlsm"):
            excel = pd.ExcelFile(io.BytesIO(raw))
            if len(excel.sheet_names) > 1:
                warnings.append(f"检测到 {len(excel.sheet_names)} 个工作表，默认只解析首页「{excel.sheet_names[0]}」")
            df = pd.read_excel(io.BytesIO(raw), sheet_name=0)
        elif suffix in (".csv", ".txt", ".tsv", ""):
            encoding = _detect_encoding(raw)
            preview = raw[:4096].decode(encoding, errors="replace")
            sep = "\t" if suffix == ".tsv" else _detect_delimiter(preview)
            if sep == ";":
                warnings.append("分隔符识别为分号（;）")
            df = pd.read_csv(io.BytesIO(raw), encoding=encoding, sep=sep, low_memory=False)
        else:
            raise DataLoadError(f"暂不支持的文件格式：{suffix or '未知'}，请上传 .csv/.xlsx/.tsv")
    except DataLoadError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise DataLoadError(f"文件解析失败：{exc}") from exc

    # 纯空白字符串视同缺失，避免空格行骗过空表判定
    df = df.replace(r"^\s+$", np.nan, regex=True)
    if _is_blank_frame(df):
        raise DataLoadError("文件内容为空：没有有效数据行（可能全空、仅表头或分隔符不匹配）")

    if len(df) > max_rows:
        raise DataLoadError(f"数据 {len(df)} 行超过上限 {max_rows} 行，请先聚合或抽样")

    df = normalize_dataframe(df)
    return df, warnings


# ----------------------------------------------------------------------
# 数据集注册表（LRU + TTL）
# ----------------------------------------------------------------------
@dataclass
class Dataset:
    dataset_id: str
    name: str
    path: str
    df: pd.DataFrame
    schema: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    last_used: float = field(default_factory=time.time)
    tenant: str = "default"

    @property
    def row_count(self) -> int:
        return int(len(self.df))

    @property
    def column_count(self) -> int:
        return int(len(self.df.columns))

    def schema_text(self) -> str:
        return schema_to_prompt(self.schema, self.df.shape)

    def preview(self, n: int = 5) -> str:
        try:
            return self.df.head(n).to_markdown(index=False)
        except Exception:  # noqa: BLE001
            return self.df.head(n).to_string(index=False)

    def to_meta(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "name": self.name,
            "path": self.path,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "created_at": self.created_at,
            "tenant_id": self.tenant,
            "schema": self.schema,
        }


class DatasetRegistry:
    """进程内数据集注册表：LRU + TTL 淘汰，控制内存占用（修 D-04）。"""

    def __init__(
        self,
        upload_dir: Path | str = "./data/uploads",
        max_datasets: int = DEFAULT_MAX_DATASETS,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
    ) -> None:
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.max_datasets = max_datasets
        self.ttl_seconds = ttl_seconds
        self._store: dict[str, Dataset] = {}

    # ------------------------------------------------------------------
    def _evict(self) -> None:
        now = time.time()
        # 先按 TTL 清过期
        expired = [k for k, d in self._store.items() if now - d.last_used > self.ttl_seconds]
        for key in expired:
            self._store.pop(key, None)
        # 再按 LRU 裁剪到上限
        while len(self._store) > self.max_datasets:
            oldest = min(self._store, key=lambda k: self._store[k].last_used)
            self._store.pop(oldest, None)

    def register(self, df: pd.DataFrame, filename: str, raw: bytes | None = None, tenant: str = "default") -> Dataset:
        self._evict()
        dataset_id = uuid.uuid4().hex[:12]
        safe_name = Path(filename or "dataset.csv").name
        target = self.upload_dir / f"{dataset_id}_{safe_name}"
        try:
            if raw is not None:
                target.write_bytes(raw)
            else:
                df.to_csv(target, index=False, encoding="utf-8-sig")
        except OSError:
            target = Path("")

        dataset = Dataset(
            dataset_id=dataset_id,
            name=safe_name,
            path=str(target),
            df=df,
            schema=infer_schema(df),
            tenant=tenant,
        )
        self._store[dataset_id] = dataset
        self._evict()
        self._write_sidecar(dataset)
        return dataset

    def _write_sidecar(self, dataset: Dataset) -> None:
        try:
            sidecar = Path(dataset.path).with_suffix(".meta.json") if dataset.path else None
            if sidecar:
                sidecar.write_text(json.dumps(dataset.to_meta(), ensure_ascii=False, indent=2), encoding="utf-8")
        except (OSError, TypeError, ValueError):
            pass

    def get(self, dataset_id: str, tenant: str = "default") -> Dataset | None:
        if dataset_id in self._store:
            dataset = self._store[dataset_id]
            if dataset.tenant == tenant:
                dataset.last_used = time.time()
                return dataset
        return None

    def list_datasets(self, tenant: str | None = None) -> list[dict[str, Any]]:
        items = self._store.values()
        if tenant:
            items = [d for d in items if d.tenant == tenant]
        return [d.to_meta() for d in items]

    def clear(self) -> None:
        self._store.clear()


_registry: DatasetRegistry | None = None


def get_registry(upload_dir: str | Path | None = None) -> DatasetRegistry:
    global _registry
    if _registry is None:
        from src.config import get_settings

        target = upload_dir or get_settings().upload_dir
        _registry = DatasetRegistry(target)
    return _registry
