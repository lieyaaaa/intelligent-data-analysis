"""数据加载与注册表测试：分隔符、空表、.xls、多 Sheet、LRU 淘汰。"""

import pandas as pd

from src.data.loader import DataLoadError, DatasetRegistry, load_dataframe


def test_loads_comma_csv():
    raw = b"a,b\n1,2\n3,4\n"
    df, warnings = load_dataframe(raw, "x.csv")
    assert list(df.columns) == ["a", "b"]
    assert len(df) == 2


def test_detects_semicolon_delimiter():
    raw = "a;b\n1;2\n3;4\n".encode("utf-8")
    df, warnings = load_dataframe(raw, "x.csv")
    assert list(df.columns) == ["a", "b"]
    assert warnings  # 给出分号识别告警


def test_blank_csv_rejected():
    raw = b" , \n , \n"
    try:
        load_dataframe(raw, "blank.csv")
        assert False, "应当抛 DataLoadError"
    except DataLoadError as exc:
        assert "空" in str(exc)


def test_xls_friendly_error():
    try:
        load_dataframe(b"fake", "legacy.xls")
        assert False
    except DataLoadError as exc:
        assert ".xls" in str(exc)


def test_multi_sheet_warning(tmp_path):
    path = tmp_path / "multi.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"a": [1]}).to_excel(writer, sheet_name="S1", index=False)
        pd.DataFrame({"b": [2]}).to_excel(writer, sheet_name="S2", index=False)
    df, warnings = load_dataframe(path.read_bytes(), "multi.xlsx")
    assert warnings
    assert "工作表" in warnings[0]


def test_registry_lru_eviction(tmp_path):
    registry = DatasetRegistry(upload_dir=tmp_path, max_datasets=2, ttl_seconds=3600)
    for i in range(3):
        registry.register(pd.DataFrame({"v": [i]}), f"d{i}.csv")
    assert len(registry.list_datasets()) == 2
