"""visualize_data 工具的单元测试。"""

from __future__ import annotations

from pathlib import Path

from src.tools.visualize_data import (
    build_fallback_charts,
    make_visualize_data_tool,
    visualize_data_impl,
)


def _code(body: str) -> str:
    return f"```python\n{body}\n```"


CHART_CODE = """
fig, ax = plt.subplots(figsize=(9, 5))
agg = df.groupby('城市')['销售额'].sum().reset_index()
ax.bar(agg['城市'], agg['销售额'], color='#4C78A8')
ax.set_title('各城市销售额')
ax.set_xlabel('城市')
ax.set_ylabel('销售额')
agg
"""


# ----------------------------------------------------------------------
# 正常路径
# ----------------------------------------------------------------------
def test_visualize_按需求生成图表(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory([_code(CHART_CODE)])
    outcome = visualize_data_impl("画一下各城市销售额", dataset, llm)

    assert outcome.ok
    assert not outcome.degraded
    assert len(outcome.figures) == 1
    assert Path(outcome.figures[0]).exists()
    assert Path(outcome.figures[0]).stat().st_size > 1000
    assert outcome.attempts == 1
    assert "已生成 1 张图表" in outcome.markdown
    assert outcome.attempts == 1


def test_visualize_图表目录在配置目录下(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory([_code(CHART_CODE)])
    outcome = visualize_data_impl("画图", dataset, llm)
    assert str(settings_env.chart_dir) in outcome.figures[0]


def test_visualize_多个figure分别落盘(settings_env, dataset, fake_llm_factory):
    code = """
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(df['订单量'])
ax.set_title('订单量')

fig2, ax2 = plt.subplots(figsize=(6, 4))
ax2.hist(df['销售额'])
ax2.set_title('销售额分布')
df.shape[0]
"""
    llm = fake_llm_factory([_code(code)])
    outcome = visualize_data_impl("画两个图", dataset, llm)
    assert outcome.ok
    assert len(outcome.figures) == 2


def test_visualize_单figure多子图(settings_env, dataset, fake_llm_factory):
    code = """
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(df['订单量'])
axes[0].set_title('订单量')
axes[1].hist(df['销售额'])
axes[1].set_title('销售额分布')
df.shape[0]
"""
    llm = fake_llm_factory([_code(code)])
    outcome = visualize_data_impl("画两个子图", dataset, llm)
    assert outcome.ok
    assert len(outcome.figures) == 1  # 同一个 figure 的两个子图只产出一张图


# ----------------------------------------------------------------------
# 自纠错
# ----------------------------------------------------------------------
def test_visualize_执行失败后自纠错(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory([_code("df['不存在的列'].plot()"), _code(CHART_CODE)])
    outcome = visualize_data_impl("画图", dataset, llm)

    assert outcome.ok
    assert outcome.attempts == 2
    assert not outcome.degraded
    assert len(outcome.figures) == 1


def test_visualize_代码没产出图形会重试(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory([_code("df['销售额'].sum()"), _code(CHART_CODE)])
    outcome = visualize_data_impl("画图", dataset, llm)

    assert outcome.ok
    assert outcome.attempts == 2
    assert not outcome.degraded
    assert len(outcome.figures) == 1


# ----------------------------------------------------------------------
# 降级路径
# ----------------------------------------------------------------------
def test_visualize_无LLM走通用图表(settings_env, dataset):
    outcome = visualize_data_impl("画个趋势图", dataset, llm=None)

    assert outcome.ok
    assert outcome.degraded is True
    assert len(outcome.figures) >= 1
    for path in outcome.figures:
        assert Path(path).exists()
    assert "降级模式" in outcome.summary


def test_visualize_全部失败后降级通用图表(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory([_code("df['错'].plot()")] * 3)
    outcome = visualize_data_impl("画图", dataset, llm)

    assert outcome.ok
    assert outcome.degraded is True
    assert outcome.attempts == 3
    assert len(outcome.figures) >= 1
    assert "通用概览图" in outcome.markdown


def test_visualize_没有可绘制的列降级为表格(settings_env, large_sample_df, fake_llm_factory):
    from src.data.loader import Dataset, infer_schema

    ds = Dataset(dataset_id="d", name="ids.csv", path="", df=large_sample_df, schema=infer_schema(large_sample_df))
    outcome = visualize_data_impl("画个图", ds, llm=None)

    assert outcome.ok
    assert outcome.degraded is True
    assert outcome.figures == []
    assert outcome.meta["reason"] == "no_plottable_columns"
    assert "降级" in outcome.markdown


def test_visualize_通用图表函数对空数值列返回空(settings_env, large_sample_df):
    assert build_fallback_charts(large_sample_df, "画图") == []


# ----------------------------------------------------------------------
# 异常路径
# ----------------------------------------------------------------------
def test_visualize_问题为空(settings_env, dataset, fake_llm_factory):
    outcome = visualize_data_impl("  ", dataset, fake_llm_factory([_code(CHART_CODE)]))
    assert outcome.ok is False
    assert "绘图需求为空" in outcome.error


def test_visualize_数据集缺失(settings_env, fake_llm_factory):
    outcome = visualize_data_impl("画图", None, fake_llm_factory([_code(CHART_CODE)]))
    assert outcome.ok is False
    assert "数据集" in outcome.error


def test_visualize_危险代码被拒后降级(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory([_code("import os\nplt.plot([1,2])")] * 3)
    outcome = visualize_data_impl("画图", dataset, llm)
    assert outcome.ok
    assert outcome.degraded is True
    assert len(outcome.figures) >= 1


def test_make_visualize_data_tool_可构造(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory([_code(CHART_CODE)])
    tool = make_visualize_data_tool(dataset, llm)
    assert tool.name == "visualize_data"
    text = tool.invoke({"question": "画图"})
    assert "visualize_data" in text
