"""数据加载、Schema 推断与数据集注册表的单元测试。"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.data.loader import (
    DataLoadError,
    DatasetRegistry,
    classify_series,
    infer_schema,
    is_text_series,
    load_dataframe,
    normalize_dataframe,
    schema_to_prompt,
)

CSV = "城市,销售额,订单日期\n北京,1000,2024-01-01\n上海,1500,2024-02-01\n广州,1200,2024-03-01\n"


# ----------------------------------------------------------------------
# load_dataframe 正常路径
# ----------------------------------------------------------------------
def test_load_csv_字节流(tmp_path):
    df = load_dataframe(CSV.encode("utf-8"), filename="sales.csv")
    assert len(df) == 3
    assert list(df.columns) == ["城市", "销售额", "订单日期"]


def test_load_csv_文件路径(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text(CSV, encoding="utf-8")
    df = load_dataframe(path, filename="a.csv")
    assert len(df) == 3


def test_load_csv_带BOM(tmp_path):
    df = load_dataframe(CSV.encode("utf-8-sig"), filename="a.csv")
    assert df.columns[0] == "城市"  # BOM 被正确剥离


def test_load_csv_gb18030编码():
    raw = CSV.encode("gb18030")
    df = load_dataframe(raw, filename="a.csv")
    assert "城市" in df.columns


def test_load_tsv():
    df = load_dataframe("城市\t金额\n北京\t100\n".encode("utf-8"), filename="a.tsv")
    assert list(df.columns) == ["城市", "金额"]


def test_load_空文件内容报错():
    with pytest.raises(DataLoadError):
        load_dataframe(b"", filename="a.csv")


def test_load_只有表头报错():
    with pytest.raises(DataLoadError, match="空的"):
        load_dataframe(b"a,b\n", filename="a.csv")


def test_load_文件不存在():
    with pytest.raises(DataLoadError, match="不存在"):
        load_dataframe("C:/definitely/not/here.csv")


def test_load_不支持的格式():
    with pytest.raises(DataLoadError, match="暂不支持"):
        load_dataframe(CSV.encode(), filename="a.pdf")


def test_load_超出体积上限():
    big = b"a,b\n" + b"1,2\n" * 400_000
    with pytest.raises(DataLoadError, match="超过上限"):
        load_dataframe(big, filename="big.csv", max_mb=1)


def test_load_超出行数上限():
    rows = "\n".join(f"{i},x" for i in range(20))
    with pytest.raises(DataLoadError, match="超过上限"):
        load_dataframe(f"a,b\n{rows}\n".encode(), filename="a.csv", max_rows=10)


def test_load_解析失败给友好信息():
    with pytest.raises(DataLoadError, match="解析失败"):
        load_dataframe(b"\x00\x01\x02broken", filename="a.xlsx")


# ----------------------------------------------------------------------
# normalize_dataframe
# ----------------------------------------------------------------------
def test_normalize_列名去空格与去重():
    df = pd.DataFrame([[1, 2, 3]], columns=[" 城市 ", "城市", "销售额"])
    out = normalize_dataframe(df)
    assert list(out.columns) == ["城市", "城市_1", "销售额"]


def test_normalize_空列名补默认名():
    df = pd.DataFrame([[1, 2]], columns=["", "b"])
    out = normalize_dataframe(df)
    assert out.columns[0] == "col_0"


def test_normalize_自动识别日期列():
    df = pd.DataFrame({"日期": ["2024-01-01", "2024-02-01"], "值": [1, 2]})
    out = normalize_dataframe(df)
    assert pd.api.types.is_datetime64_any_dtype(out["日期"])


def test_normalize_非日期文本保持原样():
    df = pd.DataFrame({"备注": ["订单-2024-A", "订单-2024-B"], "值": [1, 2]})
    out = normalize_dataframe(df)
    # pandas 3.0 起文本列的 dtype 是 str（不再是 object），因此用 is_text_series 判断
    assert is_text_series(out["备注"])
    assert not pd.api.types.is_datetime64_any_dtype(out["备注"])


def test_normalize_不修改原表():
    df = pd.DataFrame([[1]], columns=[" A "])
    normalize_dataframe(df)
    assert list(df.columns) == [" A "]


# ----------------------------------------------------------------------
# classify_series / infer_schema
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "series, expected",
    [
        (pd.Series([1, 2, 3]), "numeric"),
        (pd.Series([1.5, 2.5]), "numeric"),
        (pd.Series([True, False]), "bool"),
        (pd.Series(pd.to_datetime(["2024-01-01", "2024-02-01"])), "datetime"),
        (pd.Series(["甲", "乙", "甲", "乙"]), "categorical"),
        (pd.Series([f"唯一{i}" for i in range(50)]), "text"),
    ],
)
def test_classify_series(series, expected):
    assert classify_series(series) == expected


def test_infer_schema_字段完整(sample_df):
    schema = infer_schema(sample_df)
    assert len(schema) == len(sample_df.columns)
    numeric = next(item for item in schema if item["name"] == "销售额")
    assert numeric["kind"] == "numeric"
    assert numeric["min"] <= numeric["mean"] <= numeric["max"]
    assert numeric["null_count"] == 0
    assert numeric["sample_values"]


def test_infer_schema_空列判定():
    df = pd.DataFrame({"a": [None, None, None]})
    schema = infer_schema(df)
    assert schema[0]["null_ratio"] == 1.0
    assert schema[0]["kind"] == "categorical"


def test_infer_schema_非法入参():
    with pytest.raises(DataLoadError):
        infer_schema("我不是DataFrame")  # type: ignore[arg-type]


def test_infer_schema_无列():
    with pytest.raises(DataLoadError):
        infer_schema(pd.DataFrame())


def test_schema_to_prompt_含列名与规模(sample_df):
    text = schema_to_prompt(infer_schema(sample_df), sample_df.shape)
    assert "销售额" in text
    assert "城市" in text
    assert "行 ×" in text
    assert "| 列名 |" in text


# ----------------------------------------------------------------------
# Dataset / DatasetRegistry
# ----------------------------------------------------------------------
def test_dataset_属性与预览(settings_env, sample_df):
    from src.data.loader import Dataset

    ds = Dataset(
        dataset_id="x1",
        name="sales.csv",
        path="",
        df=sample_df,
        schema=infer_schema(sample_df),
    )
    assert ds.row_count == len(sample_df)
    assert ds.column_count == len(sample_df.columns)
    assert "城市" in ds.preview(3)
    assert "销售额" in ds.schema_text()
    meta = ds.to_meta()
    assert "df" not in meta
    assert meta["dataset_id"] == "x1"


def test_registry_注册与读取(tmp_path, sample_df):
    registry = DatasetRegistry(tmp_path / "uploads")
    ds = registry.register(sample_df, "sales.csv")
    assert ds.dataset_id
    assert registry.get(ds.dataset_id) is not None
    assert registry.list_datasets()[0]["row_count"] == len(sample_df)


def test_registry_落盘文件与元数据(tmp_path, sample_df):
    registry = DatasetRegistry(tmp_path / "uploads")
    ds = registry.register(sample_df, "sales.csv")
    from pathlib import Path

    assert Path(ds.path).exists()
    sidecar = Path(ds.path).with_suffix(".meta.json")
    assert sidecar.exists()
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    assert meta["name"] == "sales.csv"
    assert len(meta["schema"]) == len(sample_df.columns)


def test_registry_内存清空后可从磁盘恢复(tmp_path, sample_df):
    registry = DatasetRegistry(tmp_path / "uploads")
    ds = registry.register(sample_df, "sales.csv")
    registry.clear()
    recovered = registry.get(ds.dataset_id)
    assert recovered is not None
    assert recovered.row_count == len(sample_df)


def test_registry_读取不存在的id(tmp_path):
    registry = DatasetRegistry(tmp_path / "uploads")
    assert registry.get("nope") is None
    assert registry.get("") is None


def test_registry_落盘失败不影响内存(tmp_path, sample_df, monkeypatch):
    registry = DatasetRegistry(tmp_path / "uploads")

    def boom(*args, **kwargs):
        raise OSError("磁盘满了")

    monkeypatch.setattr(pd.DataFrame, "to_csv", boom)
    ds = registry.register(sample_df, "sales.csv")
    assert registry.get(ds.dataset_id) is not None
