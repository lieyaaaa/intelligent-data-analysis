"""子进程 EDA 沙盒测试：白名单放行、禁用语法拦截。"""

import pandas as pd

from src.tools.eda_sandbox import is_safe, run_pandas_code


def test_safe_code_runs_in_subprocess():
    df = pd.DataFrame({"v": [1, 2, 3, 100]})
    result = run_pandas_code("result = df['v'].mean()", df, timeout=10)
    assert result.ok, result.error
    assert result.result == 26.5


def test_forbidden_open_rejected_before_spawn():
    assert not is_safe("result = open('/etc/passwd').read()")
    result = run_pandas_code("result = open('/etc/passwd').read()", pd.DataFrame({"v": [1]}))
    assert not result.ok
    assert "不允许" in result.error


def test_forbidden_io_method_rejected():
    assert not is_safe("df.to_csv('/tmp/x.csv')")


def test_syntax_error_rejected():
    result = run_pandas_code("result = ==", pd.DataFrame({"v": [1]}))
    assert not result.ok
