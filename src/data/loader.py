"""数据加载与 Schema 推断。

职责：
1. 读取用户上传的 CSV / Excel，做体积与行数校验（单文件 < 50MB，行数 < 10 万）。
2. 清洗列名、自动识别日期列。
3. 推断 Schema（列名 + dtype + 业务类型 + 空值率 + 唯一值 + 样本值），
   并渲染成一段供 LLM 阅读的 Schema 文本（Text2Code / Text2SQL 的输入）。
4. 提供内存级数据集注册表 `DatasetRegistry`，让 Agent 在多轮对话里复用同一个 DataFrame。
"""

from __future__ import annotations

import io
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# 单个文件默认上限
DEFAULT_MAX_MB = 50
DEFAULT_MAX_ROWS = 100_000


class DataLoadError(Exception):
    """数据加载/校验失败。所有对外接口都应捕获它并转成友好提示。"""


# ----------------------------------------------------------------------
# 业务类型识别
# ----------------------------------------------------------------------
def is_text_series(series: pd.Series) -> bool:
    """判断是否「文本类」列。

    为什么要专门封装：**pandas 3.0 起字符串列的默认 dtype 从 ``object`` 变成了 ``str``**，
    直接写 ``series.dtype == object`` 在新版本上会漏判所有文本列。
    这里同时兼容 pandas 2.x（object）与 3.x（str / StringDtype）。
    """
    dtype = series.dtype
    return bool(pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype))


def classify_series(series: pd.Series) -> str:
    """把 pandas dtype 归类为面向业务的 5 种类型：numeric/datetime/bool/categorical/text。

    判定顺序很关键：bool 必须排在 numeric 前面（pandas 认为 bool 也是 numeric）。
    """
    if pd.api.types.is_bool_dtype(series):
        return "bool"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    # 其余（文本 / 类别 / 混合）一律按文本处理，再区分 categorical 与 text
    non_null = series.dropna()
    if non_null.empty:
        return "categorical"

    nunique = non_null.nunique()
    total = len(non_null)
    if total > 0 and nunique / total <= 0.5 and nunique <= 50:
        return "categorical"
    return "text"


def _sample_values(series: pd.Series, k: int = 5) -> list[Any]:
    """取前 k 个非空去重样本，统一转成 JSON 友好类型。"""
    values: list[Any] = []
    for value in series.dropna().unique()[:k]:
        if isinstance(value, (np.integer,)):
            values.append(int(value))
        elif isinstance(value, (np.floating,)):
            values.append(round(float(value), 4))
        elif isinstance(value, (np.bool_,)):
            values.append(bool(value))
        elif isinstance(value, (pd.Timestamp, datetime)):
            values.append(str(value))
        else:
            text = str(value)
            values.append(text if len(text) <= 40 else text[:37] + "...")
    return values


def infer_schema(df: pd.DataFrame, sample_rows: int = 5) -> list[dict[str, Any]]:
    """推断 DataFrame 的 Schema。

    返回列级元信息列表，每项包含：
    name / dtype / kind / null_count / null_ratio / unique_count /
    sample_values / min / max / mean
    """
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
    """把 Schema 渲染成 Markdown 表格文本，供 LLM 阅读。"""
    lines: list[str] = []
    if df_shape is not None:
        lines.append(f"数据规模：{df_shape[0]} 行 × {df_shape[1]} 列")
    lines.append("")
    lines.append("| 列名 | pandas类型 | 业务类型 | 空值率 | 唯一值 | 样本值 | 取值范围 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for item in schema:
        rng = "-"
        if item.get("min") is not None:
            rng = f"{item['min']} ~ {item['max']}"
        samples = ", ".join(str(s) for s in item.get("sample_values", [])[:3]) or "-"
        lines.append(
            f"| {item['name']} | {item['dtype']} | {item['kind']} | "
            f"{item.get('null_ratio', 0):.0%} | {item.get('unique_count', 0)} | "
            f"{samples} | {rng} |"
        )
    return "\n".join(lines)


# ----------------------------------------------------------------------
# 读取与清洗
# ----------------------------------------------------------------------
def _detect_encoding(raw: bytes) -> str:
    """尝试 utf-8(-sig)，失败则回退 gb18030（国内 Excel 导出常见）。"""
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            raw.decode(enc)
            return enc
        except (UnicodeDecodeError, LookupError):
            continue
    return "utf-8"


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """列名去空白、去重，object 列尝试转日期。"""
    # 1) 列名清洗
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

    # 2) 尝试把形如日期的文本列转为 datetime（失败保持原样）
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
                # 只有转换后不是全 NaT 才采纳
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
) -> pd.DataFrame:
    """加载 CSV/Excel 并做大小、行数、空表校验。

    :raises DataLoadError: 文件过大 / 行数超限 / 格式不支持 / 解析失败 / 空表
    """
    name = filename or (str(source) if isinstance(source, (str, Path)) else "")
    suffix = Path(name).suffix.lower()

    # ---- 读取原始字节 ----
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

    # ---- 体积校验 ----
    size_mb = len(raw) / (1024 * 1024)
    if size_mb > max_mb:
        raise DataLoadError(f"文件体积 {size_mb:.1f}MB 超过上限 {max_mb}MB，请先抽样或分片")

    # ---- 解析 ----
    try:
        if suffix in (".xlsx", ".xls", ".xlsm"):
            df = pd.read_excel(io.BytesIO(raw))
        elif suffix in (".csv", ".txt", ".tsv", ""):
            sep = "\t" if suffix == ".tsv" else ","
            df = pd.read_csv(io.BytesIO(raw), encoding=_detect_encoding(raw), sep=sep, low_memory=False)
        else:
            raise DataLoadError(f"暂不支持的文件格式：{suffix or '未知'}，请上传 .csv/.xlsx/.tsv")
    except DataLoadError:
        raise
    except Exception as exc:  # noqa: BLE001 - 统一转成业务异常
        raise DataLoadError(f"文件解析失败：{exc}") from exc

    if df is None or df.empty:
        raise DataLoadError("文件内容是空的，没有可分析的数据行")

    # ---- 行数校验 ----
    if len(df) > max_rows:
        raise DataLoadError(f"数据 {len(df)} 行超过上限 {max_rows} 行，请先聚合或抽样")

    return normalize_dataframe(df)


# ----------------------------------------------------------------------
# 数据集注册表
# ----------------------------------------------------------------------
@dataclass
class Dataset:
    """一次上传形成的数据集（元数据 + DataFrame）。"""

    dataset_id: str
    name: str
    path: str
    df: pd.DataFrame
    schema: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    @property
    def row_count(self) -> int:
        return int(len(self.df))

    @property
    def column_count(self) -> int:
        return int(len(self.df.columns))

    def schema_text(self) -> str:
        return schema_to_prompt(self.schema, self.df.shape)

    def preview(self, n: int = 5) -> str:
        """给 LLM / 前端看的前 n 行预览。"""
        try:
            return self.df.head(n).to_markdown(index=False)
        except Exception:  # noqa: BLE001 - tabulate 缺失时降级
            return self.df.head(n).to_string(index=False)

    def to_meta(self) -> dict[str, Any]:
        """不含 DataFrame 的元数据，用于落库或 API 返回。"""
        return {
            "dataset_id": self.dataset_id,
            "name": self.name,
            "path": self.path,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "created_at": self.created_at,
            "schema": self.schema,
        }


class DatasetRegistry:
    """进程内数据集注册表（内存缓存 + 磁盘持久化双写）。

    - 内存：多轮对话零 IO 复用 DataFrame
    - 磁盘：进程重启后仍可通过 dataset_id 恢复（CSV 落盘）
    """

    def __init__(self, upload_dir: Path | str = "./data/uploads") -> None:
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self._store: dict[str, Dataset] = {}

    # ------------------------------------------------------------------
    def register(self, df: pd.DataFrame, filename: str, raw: bytes | None = None) -> Dataset:
        dataset_id = uuid.uuid4().hex[:12]
        safe_name = Path(filename or "dataset.csv").name
        target = self.upload_dir / f"{dataset_id}_{safe_name}"

        try:
            if raw is not None:
                target.write_bytes(raw)
            else:
                df.to_csv(target, index=False, encoding="utf-8-sig")
        except OSError:
            # 落盘失败不影响内存分析，仅记录路径为空
            target = Path("")

        dataset = Dataset(
            dataset_id=dataset_id,
            name=safe_name,
            path=str(target),
            df=df,
            schema=infer_schema(df),
        )
        self._store[dataset_id] = dataset
        self._write_sidecar(dataset)
        return dataset

    def _write_sidecar(self, dataset: Dataset) -> None:
        """把 Schema/元数据写成 json 旁路文件，便于人工排查。"""
        try:
            sidecar = Path(dataset.path).with_suffix(".meta.json") if dataset.path else None
            if sidecar:
                sidecar.write_text(
                    json.dumps(dataset.to_meta(), ensure_ascii=False, indent=2), encoding="utf-8"
                )
        except (OSError, TypeError, ValueError):
            pass

    def get(self, dataset_id: str) -> Dataset | None:
        if dataset_id in self._store:
            return self._store[dataset_id]
        return self._load_from_disk(dataset_id)

    def _load_from_disk(self, dataset_id: str) -> Dataset | None:
        if not dataset_id:
            return None
        matches = list(self.upload_dir.glob(f"{dataset_id}_*"))
        data_files = [p for p in matches if p.suffix.lower() in (".csv", ".tsv", ".xlsx")]
        if not data_files:
            return None
        path = data_files[0]
        try:
            df = load_dataframe(path, filename=path.name)
        except DataLoadError:
            return None
        dataset = Dataset(
            dataset_id=dataset_id,
            name=path.name.split("_", 1)[-1],
            path=str(path),
            df=df,
            schema=infer_schema(df),
        )
        self._store[dataset_id] = dataset
        return dataset

    def list_datasets(self) -> list[dict[str, Any]]:
        return [d.to_meta() for d in self._store.values()]

    def clear(self) -> None:
        """仅清空内存缓存（测试用）。"""
        self._store.clear()


# 全局单例（FastAPI 与 Streamlit 复用）
_registry: DatasetRegistry | None = None


def get_registry(upload_dir: str | Path | None = None) -> DatasetRegistry:
    global _registry
    if _registry is None:
        from src.config import get_settings

        target = upload_dir or get_settings().upload_dir
        _registry = DatasetRegistry(target)
    return _registry
