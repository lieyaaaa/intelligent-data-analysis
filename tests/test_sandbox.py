"""沙盒执行器的单元测试（正常路径 + 异常路径 + 安全边界）。"""

from __future__ import annotations

import pandas as pd
import pytest

from src.tools.sandbox import (
    SandboxError,
    is_safe,
    run_pandas_code,
    validate_code,
)


# ----------------------------------------------------------------------
# validate_code：静态安全校验
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "code",
    [
        "df['a'].sum()",
        "agg = df.groupby('b')['a'].sum().reset_index()\nagg",
        "df[df['a'] > 1].head(10)",
        "[x * 2 for x in df['a'].tolist()]",
        "df.assign(c = df['a'] + 1).head(3)",
    ],
)
def test_validate_code_正常代码通过(code: str):
    assert is_safe(code)


@pytest.mark.parametrize(
    "code, keyword",
    [
        ("import os", "不允许"),
        ("from os import path", "不允许"),
        ("open('/etc/passwd')", "不允许"),
        ("eval('1+1')", "不允许"),
        ("exec('x=1')", "不允许"),
        ("__import__('os')", "不允许"),
        ("df.__class__", "不允许"),
        ("getattr(df, 'to_csv')", "不允许"),
        ("df.to_csv('/tmp/x.csv')", "不允许"),
        ("lambda x: x", "不允许"),
        ("class A: pass", "不允许"),
        ("with open('x') as f: pass", "不允许"),
    ],
)
def test_validate_code_危险代码被拒(code: str, keyword: str):
    with pytest.raises(SandboxError) as exc:
        validate_code(code)
    assert keyword in str(exc.value)
    assert not is_safe(code)


def test_validate_code_空代码报错():
    with pytest.raises(SandboxError, match="代码为空"):
        validate_code("   ")


def test_validate_code_语法错误():
    with pytest.raises(SandboxError, match="语法错误"):
        validate_code("df['a'.")


# ----------------------------------------------------------------------
# run_pandas_code：正常路径
# ----------------------------------------------------------------------
def test_run_简单表达式(sample_df):
    result = run_pandas_code("df['销售额'].sum()", sample_df)
    assert result.ok
    assert abs(result.result - sample_df["销售额"].sum()) < 1e-6
    assert result.executed_code


def test_run_分组聚合返回DataFrame(sample_df):
    code = "df.groupby('城市')['销售额'].sum().reset_index()"
    result = run_pandas_code(code, sample_df)
    assert result.ok
    assert isinstance(result.result, pd.DataFrame)
    assert set(result.result.columns) == {"城市", "销售额"}
    assert len(result.result) == 6


def test_run_结果可JSON序列化(sample_df):
    result = run_pandas_code("df.groupby('城市')['销售额'].sum().reset_index()", sample_df)
    payload = result.to_dict()["result"]
    assert payload["__type__"] == "DataFrame"
    assert payload["shape"][1] == 2
    assert len(payload["records"]) == 6


def test_run_stdout被捕获(sample_df):
    result = run_pandas_code("print('hello 沙盒')\ndf.shape[0]", sample_df)
    assert result.ok
    assert "hello 沙盒" in result.stdout
    assert result.result == len(sample_df)


def test_run_没有最后表达式时取result变量(sample_df):
    result = run_pandas_code("result = df['订单量'].mean()", sample_df)
    assert result.ok
    assert abs(result.result - sample_df["订单量"].mean()) < 1e-6


def test_run_无返回值不报错(sample_df):
    result = run_pandas_code("x = 1", sample_df)
    assert result.ok
    assert result.result is None


def test_run_禁用builtins白名单之外(sample_df):
    # __import__ 被静态拦截，连沙盒都进不去
    result = run_pandas_code("__import__('os').getcwd()", sample_df)
    assert not result.ok
    assert "不允许" in result.error


# ----------------------------------------------------------------------
# run_pandas_code：异常路径
# ----------------------------------------------------------------------
def test_run_运行时异常被捕获(sample_df):
    result = run_pandas_code("df['不存在的列'].sum()", sample_df)
    assert not result.ok
    assert "KeyError" in result.error
    assert "Traceback" in result.error or "Error" in result.error


def test_run_除零异常(sample_df):
    result = run_pandas_code("1 / 0", sample_df)
    assert not result.ok
    assert "ZeroDivisionError" in result.error


def test_run_超时保护(settings_env):
    """用一个「有界但远超超时阈值」的循环验证超时分支，避免留下死循环线程。"""
    df = pd.DataFrame({"a": [1, 2, 3]})
    code = "s = 0\nfor i in range(10 ** 7):\n    s += i * i\ns"
    result = run_pandas_code(code, df, timeout=0.2)
    assert not result.ok
    assert "超时" in result.error


def test_run_入参不是DataFrame():
    result = run_pandas_code("1 + 1", "我不是DataFrame")  # type: ignore[arg-type]
    assert not result.ok
    assert "DataFrame" in result.error


def test_run_静态校验失败直接返回(sample_df):
    result = run_pandas_code("import os", sample_df)
    assert not result.ok
    assert "不允许" in result.error


# ----------------------------------------------------------------------
# 图表落盘
# ----------------------------------------------------------------------
def test_run_保存图表(settings_env, sample_df, tmp_path):
    code = (
        "fig, ax = plt.subplots()\n"
        "ax.plot([1, 2, 3], [1, 4, 9])\n"
        "ax.set_title('测试图')\n"
        "df.shape[0]"
    )
    result = run_pandas_code(
        code, sample_df, chart_dir=str(tmp_path / "charts"), save_figures=True
    )
    assert result.ok
    assert len(result.figures) == 1
    from pathlib import Path

    assert Path(result.figures[0]).exists()
    assert Path(result.figures[0]).stat().st_size > 0


def test_run_保存图表但未创建figure(settings_env, sample_df, tmp_path):
    result = run_pandas_code(
        "df.shape[0]", sample_df, chart_dir=str(tmp_path / "charts"), save_figures=True
    )
    assert result.ok
    assert result.figures == []


def test_run_额外命名空间注入(sample_df):
    result = run_pandas_code("double(21)", sample_df, extra_namespace={"double": lambda x: x * 2})
    assert result.ok
    assert result.result == 42


def test_run_额外命名空间不能覆盖df(sample_df):
    result = run_pandas_code("df.shape[0]", sample_df, extra_namespace={"df": None})
    assert result.ok
    assert result.result == len(sample_df)


def test_run_额外builtins(sample_df):
    result = run_pandas_code("my_len([1,2,3])", sample_df, extra_builtins={"my_len": len})
    assert result.ok
    assert result.result == 3
