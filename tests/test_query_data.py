"""query_data 工具的单元测试：正常路径 / 自纠错 / 降级兜底 / 参数校验。"""

from __future__ import annotations

import pandas as pd
import pytest

from src.tools.query_data import (
    build_degraded_table,
    make_query_data_tool,
    query_data_impl,
    render_result,
)


def _code(body: str) -> str:
    return f"```python\n{body}\n```"


# ----------------------------------------------------------------------
# 正常路径
# ----------------------------------------------------------------------
def test_query_data_正常生成并执行代码(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory([_code("df.groupby('城市')['销售额'].sum().reset_index()")])
    outcome = query_data_impl("各城市销售额是多少", dataset, llm)

    assert outcome.ok
    assert not outcome.degraded
    assert outcome.tool == "query_data"
    assert outcome.attempts == 1
    assert outcome.data["__type__"] == "DataFrame"
    assert outcome.data["shape"][0] == 6
    assert "城市" in outcome.markdown
    assert "销售额" in outcome.code


def test_query_data_标量结果(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory([_code("df['销售额'].sum()")])
    outcome = query_data_impl("总销售额", dataset, llm)

    assert outcome.ok
    # 不强制 float（pandas 可能返回 numpy 标量），只校验数值正确
    assert float(outcome.data) == pytest.approx(float(dataset.df["销售额"].sum()))


def test_query_data_代码块无围栏也能解析(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory(["df['订单量'].mean()"])
    outcome = query_data_impl("平均订单量", dataset, llm)
    assert outcome.ok
    assert abs(outcome.data - dataset.df["订单量"].mean()) < 1e-6


def test_query_data_注入知识库文本到提示词(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory([_code("df['销售额'].sum()")])
    outcome = query_data_impl("总销售额", dataset, llm, knowledge="口径：销售额已扣退款")
    assert outcome.ok
    # 校验知识库内容确实进了 prompt
    prompt_text = "".join(m["content"] for m in llm.calls[0])
    assert "已扣退款" in prompt_text


def test_query_data_历史对话进入提示词(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory([_code("df.shape[0]")])
    outcome = query_data_impl("一共有多少行", dataset, llm, history="用户：先看销售额")
    assert outcome.ok
    assert "先看销售额" in "".join(m["content"] for m in llm.calls[0])


# ----------------------------------------------------------------------
# 自纠错循环
# ----------------------------------------------------------------------
def test_query_data_执行失败后自纠错成功(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory(
        [
            _code("df['根本不存在的列'].sum()"),   # 第 1 次：报错
            _code("df['销售额'].sum()"),           # 第 2 次：修复成功
        ]
    )
    outcome = query_data_impl("总销售额", dataset, llm)

    assert outcome.ok
    assert outcome.attempts == 2
    assert not outcome.degraded
    assert len(llm.calls) == 2
    # 第二次的 prompt 必须携带报错信息
    repair_prompt = "".join(m["content"] for m in llm.calls[1])
    assert "KeyError" in repair_prompt


def test_query_data_全部失败降级为纯表格(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory([_code("df['错误列'].sum()")] * 3)
    outcome = query_data_impl("总销售额", dataset, llm)

    assert outcome.ok is True          # 降级也算成功返回
    assert outcome.degraded is True
    assert outcome.attempts == 3       # 1 次首发 + 2 次自纠错
    assert "降级" in outcome.markdown
    assert "描述性统计" in outcome.markdown
    assert outcome.meta["reason"] == "execution_failed"
    assert "KeyError" in outcome.error


def test_query_data_自纠错轮数为零(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory([_code("df['错误列'].sum()")])
    outcome = query_data_impl("总销售额", dataset, llm, max_rounds=0)
    assert outcome.attempts == 1
    assert outcome.degraded is True


# ----------------------------------------------------------------------
# 降级路径
# ----------------------------------------------------------------------
def test_query_data_无LLM直接降级(settings_env, dataset):
    outcome = query_data_impl("各城市销售额", dataset, llm=None)
    assert outcome.ok
    assert outcome.degraded is True
    assert outcome.meta["reason"] == "llm_unavailable"
    assert outcome.attempts == 0
    assert "描述性统计" in outcome.markdown


def test_query_data_LLM不可用属性为False(dataset, settings_env):
    from src.agent.llm import LLMClient

    client = LLMClient(settings_env)
    assert client.available is False
    outcome = query_data_impl("各城市销售额", dataset, client)
    assert outcome.degraded is True


def test_query_data_模型未返回代码块(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory(["   "])
    outcome = query_data_impl("各城市销售额", dataset, llm)
    assert outcome.ok
    assert outcome.degraded is True
    assert outcome.meta["reason"] == "codegen_failed"


def test_query_data_沙盒拒绝危险代码后降级(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory([_code("import os\nos.system('rm -rf /')")] * 3)
    outcome = query_data_impl("随便看看", dataset, llm)
    assert outcome.ok
    assert outcome.degraded is True
    assert "不允许" in outcome.error


# ----------------------------------------------------------------------
# 参数校验 / 异常路径
# ----------------------------------------------------------------------
def test_query_data_问题为空(settings_env, dataset, fake_llm_factory):
    outcome = query_data_impl("   ", dataset, fake_llm_factory([_code("1")]))
    assert outcome.ok is False
    assert "问题为空" in outcome.error


def test_query_data_数据集为空(settings_env, fake_llm_factory):
    outcome = query_data_impl("销售额", None, fake_llm_factory([_code("1")]))
    assert outcome.ok is False
    assert "数据集" in outcome.error


def test_query_data_数据集df类型错误(settings_env, fake_llm_factory):
    class Fake:
        df = "not a dataframe"

    outcome = query_data_impl("销售额", Fake(), fake_llm_factory([_code("1")]))
    assert outcome.ok is False


def test_query_data_空数据的降级表格(settings_env, fake_llm_factory):
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    from src.data.loader import Dataset, infer_schema

    ds = Dataset(dataset_id="d", name="t.csv", path="", df=df, schema=infer_schema(df))
    outcome = query_data_impl("看看", ds, None)
    assert outcome.ok
    assert outcome.degraded


# ----------------------------------------------------------------------
# 渲染辅助函数
# ----------------------------------------------------------------------
def test_render_result_各种类型():
    assert render_result(None)[0].startswith("（本次执行没有返回值")
    md, payload = render_result({"a": 1, "b": 2})
    assert "键" in md and payload == {"a": 1, "b": 2}
    md, payload = render_result([1, 2, 3])
    assert "0" in md and payload == [1, 2, 3]
    md, payload = render_result(3.14)
    assert md == "3.14"
    md, _ = render_result(pd.Series([1, 2, 3], name="v"))
    assert "v" in md
    md, payload = render_result(pd.DataFrame({"x": range(60)}))
    assert payload["shape"][0] == 60
    assert "仅展示前" in md


def test_build_degraded_table_内容完整(sample_df):
    markdown, payload = build_degraded_table(sample_df, "测试问题", reason="单元测试")
    assert "数值列描述性统计" in markdown
    assert "数据样本" in markdown
    assert "测试问题" in markdown
    assert "单元测试" in markdown
    assert payload["__type__"] == "degraded_table"
    assert "describe" in payload


def test_make_query_data_tool_可构造且可调用(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory([_code("df.shape[0]")])
    tool = make_query_data_tool(dataset, llm)
    assert tool.name == "query_data"
    text = tool.invoke({"question": "多少行"})
    assert "query_data" in text
