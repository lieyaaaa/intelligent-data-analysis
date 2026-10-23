"""detect_anomaly 工具的单元测试：三种统计策略 + 边界 + 降级。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.loader import Dataset, infer_schema
from src.tools.detect_anomaly import (
    MIN_SAMPLE_SIZE,
    detect_anomaly_impl,
    detect_iqr,
    detect_jump,
    detect_zscore,
    make_detect_anomaly_tool,
)


def _ds(df: pd.DataFrame, name: str = "t.csv") -> Dataset:
    return Dataset(dataset_id="d", name=name, path="", df=df, schema=infer_schema(df))


# ----------------------------------------------------------------------
# 策略级单测
# ----------------------------------------------------------------------
def test_detect_iqr_能抓到离群值():
    series = pd.Series([10, 11, 12, 13, 11, 10, 12, 11, 13, 12, 1000])
    mask, info = detect_iqr(series)
    assert mask.sum() == 1
    assert mask.iloc[-1]
    assert info["upper"] < 1000
    assert info["iqr"] > 0


def test_detect_iqr_无离群值():
    series = pd.Series([10, 11, 12, 13, 11, 10, 12, 11, 13, 12])
    mask, _ = detect_iqr(series)
    assert mask.sum() == 0


def test_detect_zscore_正常数据不报异常():
    series = pd.Series([10, 11, 9, 10, 12, 10, 11, 9, 10, 10, 11, 10])
    mask, info = detect_zscore(series, threshold=3.0)
    assert mask.sum() == 0
    assert info["std"] > 0


def test_detect_zscore_抓极端值():
    series = pd.Series([10] * 20 + [500])
    mask, _ = detect_zscore(series, threshold=3.0)
    assert mask.sum() >= 1


def test_detect_zscore_标准差为零不报异常():
    series = pd.Series([5.0] * 10)
    mask, info = detect_zscore(series)
    assert mask.sum() == 0
    assert info["std"] == 0.0


def test_detect_jump_抓到突增():
    series = pd.Series([1000, 1100, 1200, 90000, 95000])
    mask, info = detect_jump(series)
    assert mask.iloc[3]
    assert info["threshold"] == 0.5


def test_detect_jump_小波动不报():
    series = pd.Series([100000, 105000, 102000, 108000])
    mask, _ = detect_jump(series)
    assert mask.sum() == 0


def test_detect_jump_首行不算异常():
    series = pd.Series([1000, 1200])
    mask, _ = detect_jump(series)
    assert not mask.iloc[0]


# ----------------------------------------------------------------------
# 主流程：正常路径
# ----------------------------------------------------------------------
def test_detect_anomaly_默认策略抓到注入的离群值(settings_env, dataset):
    outcome = detect_anomaly_impl(dataset=dataset, question="有没有异常值")
    assert outcome.ok
    assert outcome.data["total"] >= 1
    assert any(item["列名"] == "销售额" for item in outcome.data["anomalies"])
    assert outcome.data["method"] == "auto"
    assert "异常明细" in outcome.markdown
    assert outcome.attempts == 1


def test_detect_anomaly_输出包含位置与策略(settings_env, dataset):
    outcome = detect_anomaly_impl(dataset=dataset)
    first = outcome.data["anomalies"][0]
    assert {"列名", "行号", "异常值", "判定策略", "位置/偏离"} <= set(first.keys())


def test_detect_anomaly_绘制箱线图(settings_env, dataset):
    outcome = detect_anomaly_impl(dataset=dataset)
    assert len(outcome.figures) >= 1
    from pathlib import Path

    assert Path(outcome.figures[0]).exists()


def test_detect_anomaly_指定zscore策略(settings_env, dataset):
    outcome = detect_anomaly_impl(dataset=dataset, method="zscore")
    assert outcome.ok
    assert outcome.data["method"] == "zscore"
    assert all(item["判定策略"] == "zscore" for item in outcome.data["anomalies"])


def test_detect_anomaly_指定列(settings_env, dataset):
    outcome = detect_anomaly_impl(dataset=dataset, columns="销售额")
    assert outcome.ok
    assert {item["列名"] for item in outcome.data["anomalies"]} <= {"销售额"}


def test_detect_anomaly_列参数支持列表(settings_env, dataset):
    outcome = detect_anomaly_impl(dataset=dataset, columns=["销售额", "订单量"])
    assert outcome.ok


def test_detect_anomaly_无异常时正常返回(settings_env, numeric_df):
    outcome = detect_anomaly_impl(dataset=_ds(numeric_df), method="zscore")
    assert outcome.ok
    assert outcome.data["total"] == 0
    assert "未检测到异常" in outcome.markdown
    assert "未检测到异常" in outcome.summary


def test_detect_anomaly_jump策略配合日期列(settings_env):
    df = pd.DataFrame(
        {
            "日期": pd.date_range("2024-01-01", periods=12, freq="MS"),
            "销售额": [1000, 1100, 1050, 1200, 1150, 80000, 82000, 81000, 79000, 83000, 80000, 81000],
        }
    )
    outcome = detect_anomaly_impl(dataset=_ds(df), method="jump")
    assert outcome.ok
    assert outcome.data["total"] >= 1
    assert any(item["判定策略"] == "jump" for item in outcome.data["anomalies"])


def test_detect_anomaly_auto在有日期列时叠加jump(settings_env):
    df = pd.DataFrame(
        {
            "日期": pd.date_range("2024-01-01", periods=12, freq="MS"),
            "销售额": [1000, 1100, 1050, 1200, 1150, 80000, 82000, 81000, 79000, 83000, 80000, 81000],
        }
    )
    outcome = detect_anomaly_impl(dataset=_ds(df), method="auto")
    assert outcome.ok
    assert outcome.data["date_column"] == "日期"
    strategies = {item["判定策略"] for item in outcome.data["anomalies"]}
    assert "jump" in strategies


def test_detect_anomaly_LLM归因写入结果(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory(["这批异常主要来自大促期间的销量突增，建议核对是否含测试订单。"])
    outcome = detect_anomaly_impl(dataset=dataset, llm=llm)
    assert outcome.ok
    assert "业务解读" in outcome.markdown
    assert "大促" in outcome.markdown
    assert outcome.data["interpretation"]


# ----------------------------------------------------------------------
# 主流程：异常路径
# ----------------------------------------------------------------------
def test_detect_anomaly_样本不足被跳过(settings_env):
    df = pd.DataFrame({"值": [1, 2, 3, 4, 5]})
    outcome = detect_anomaly_impl(dataset=_ds(df))
    assert outcome.ok
    assert outcome.data["total"] == 0
    assert f"样本量 5 < {MIN_SAMPLE_SIZE}" in outcome.markdown


def test_detect_anomaly_没有数值列(settings_env):
    df = pd.DataFrame({"名称": ["a", "b", "c"], "备注": ["x", "y", "z"]})
    outcome = detect_anomaly_impl(dataset=_ds(df))
    assert outcome.ok is False
    assert "没有可检测的数值列" in outcome.error


def test_detect_anomaly_指定列全无效(settings_env, dataset):
    outcome = detect_anomaly_impl(dataset=dataset, columns="不存在的列")
    assert outcome.ok is False
    assert "没有可检测的数值列" in outcome.error
    assert "不存在的列" in outcome.error


def test_detect_anomaly_非法方法名回退auto(settings_env, dataset):
    outcome = detect_anomaly_impl(dataset=dataset, method="乱写的策略")
    assert outcome.ok
    assert outcome.data["method"] == "auto"


def test_detect_anomaly_数据集缺失(settings_env):
    outcome = detect_anomaly_impl(dataset=None)
    assert outcome.ok is False
    assert "数据集" in outcome.error


def test_detect_anomaly_空数据(settings_env):
    df = pd.DataFrame({"a": pd.Series(dtype="float64"), "b": pd.Series(dtype="object")})
    outcome = detect_anomaly_impl(dataset=_ds(df))
    assert outcome.ok is False
    assert "为空" in outcome.error or "没有" in outcome.error


def test_detect_anomaly_含NaN不崩(settings_env):
    df = pd.DataFrame({"值": [10, 11, np.nan, 12, 13, 10, 11, 12, 13, np.nan, 500]})
    outcome = detect_anomaly_impl(dataset=_ds(df))
    assert outcome.ok


def test_make_detect_anomaly_tool_可构造且可调用(settings_env, dataset):
    tool = make_detect_anomaly_tool(dataset, None)
    assert tool.name == "detect_anomaly"
    text = tool.invoke({"columns": "销售额", "method": "iqr", "question": "有异常吗"})
    assert "detect_anomaly" in text


@pytest.mark.parametrize("method", ["iqr", "zscore", "jump", "auto"])
def test_detect_anomaly_所有策略均可运行(settings_env, dataset, method):
    outcome = detect_anomaly_impl(dataset=dataset, method=method)
    assert outcome.ok
