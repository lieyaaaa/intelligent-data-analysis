"""Agent 编排层的单元测试：规划、路由、结论合成、记忆与降级。"""

from __future__ import annotations

import json

import pytest

from src.agent.core import DataAnalysisAgent, rule_based_plan
from src.agent.memory import ConversationMemory

PLAN_QUERY = json.dumps({"intent": "query", "reason": "取数", "target_columns": ["城市"]})
PLAN_TREND = json.dumps({"intent": "trend", "reason": "看趋势", "target_columns": ["订单日期"]})
PLAN_ANOMALY = json.dumps({"intent": "anomaly", "reason": "找异常", "target_columns": ["销售额"]})
PLAN_KNOWLEDGE = json.dumps({"intent": "knowledge", "reason": "问口径", "target_columns": []})

CODE_QUERY = "```python\ndf.groupby('城市')['销售额'].sum().reset_index()\n```"
CODE_SCALAR = "```python\ndf['销售额'].sum()\n```"
CODE_CHART = """```python
fig, ax = plt.subplots(figsize=(9, 5))
agg = df.groupby('城市')['销售额'].sum().reset_index()
ax.bar(agg['城市'], agg['销售额'])
ax.set_title('各城市销售额')
ax.set_xlabel('城市')
ax.set_ylabel('销售额')
agg
```"""
CONCLUSION = "### 一、现状\n北京销售额最高。\n\n### 二、原因\n渠道结构差异。\n\n### 三、建议\n- 加大上海投放"


# ----------------------------------------------------------------------
# 规则规划器
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "question, expected_intent",
    [
        ("各城市销售额是多少", "query"),
        ("最近 12 个月的销售趋势如何", "trend"),
        ("有没有异常值", "anomaly"),
        ("线上和线下的客单价对比一下", "compare"),
        ("客单价的口径是怎么定义的", "knowledge"),
        ("随便问一句", "query"),
    ],
)
def test_规则规划器(question, expected_intent):
    plan = rule_based_plan(question)
    assert plan.intent == expected_intent
    assert plan.tools


@pytest.mark.parametrize(
    "question, need_chart",
    [("画一个趋势图", True), ("各城市销售额排名", False), ("帮我可视化一下", True)],
)
def test_规则规划器识别图表意图(question, need_chart):
    assert rule_based_plan(question).need_chart is need_chart


def test_规则规划器_知识类问题走知识库():
    plan = rule_based_plan("客单价怎么算")
    assert plan.tools == ["query_knowledge"]
    assert plan.need_knowledge is True


def test_规则规划器_异常问题带图():
    plan = rule_based_plan("找出异常值并画图")
    assert plan.intent == "anomaly"
    assert plan.tools == ["detect_anomaly", "visualize_data"]


def test_规则规划器_趋势自动补图():
    assert rule_based_plan("销售走势怎么样").tools == ["query_data", "visualize_data"]


# ----------------------------------------------------------------------
# 完整对话链路
# ----------------------------------------------------------------------
@pytest.fixture
def agent(settings_env, fake_llm_factory):
    llm = fake_llm_factory([PLAN_QUERY, CODE_QUERY, CONCLUSION])
    return DataAnalysisAgent(llm=llm)


def test_chat_标准取数流程(agent, dataset, fake_llm_factory):
    response = agent.chat("各城市销售额是多少", dataset=dataset, session_id="s1")

    assert response.intent == "query"
    assert response.tools_used == ["query_data"]
    assert "现状" in response.answer
    assert response.degraded is False
    assert response.outcomes[0]["ok"] is True
    assert response.elapsed >= 0
    assert len(agent.llm.calls) == 3  # 规划 + 生成代码 + 生成结论


def test_chat_带图表需求(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory([PLAN_TREND, CODE_QUERY, CODE_CHART, CONCLUSION])
    agent = DataAnalysisAgent(llm=llm)
    response = agent.chat("画一下各城市的销售额折线图", dataset=dataset, session_id="s1")

    assert response.tools_used == ["query_data", "visualize_data"]
    assert len(response.figures) == 1
    assert response.degraded is False


def test_chat_异常检测流程(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory([PLAN_ANOMALY, "异常解读：疑似大促期间的数据突增。", CONCLUSION])
    agent = DataAnalysisAgent(llm=llm)
    response = agent.chat("销售额有没有异常值", dataset=dataset, session_id="s1")

    assert response.intent == "anomaly"
    assert response.tools_used == ["detect_anomaly"]
    assert response.outcomes[0]["ok"] is True
    assert response.outcomes[0]["data"]["total"] >= 1


def test_chat_知识库流程(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory([PLAN_KNOWLEDGE, "客单价 = 销售额 / 订单量。\n\n来源：《业务规章制度》"])
    agent = DataAnalysisAgent(llm=llm)
    response = agent.chat("客单价的口径是什么", dataset=dataset, session_id="s1")

    assert response.intent == "knowledge"
    assert response.tools_used == ["query_knowledge"]
    assert "客单价" in response.answer


def test_chat_无数据集时给出引导(settings_env, fake_llm_factory):
    llm = fake_llm_factory([PLAN_QUERY])
    agent = DataAnalysisAgent(llm=llm)
    response = agent.chat("各城市销售额", dataset=None, session_id="s1")

    assert response.error == "no_dataset"
    assert "上传" in response.answer
    assert response.tools_used == []


def test_chat_无数据集但问知识库仍可答(settings_env, fake_llm_factory):
    llm = fake_llm_factory([PLAN_KNOWLEDGE, "依据《业务规章制度》，异常用 IQR 判定。"])
    agent = DataAnalysisAgent(llm=llm)
    response = agent.chat("异常怎么判定", dataset=None, session_id="s1")

    assert response.error == ""
    assert response.tools_used == ["query_knowledge"]


def test_chat_空问题(settings_env, fake_llm_factory):
    agent = DataAnalysisAgent(llm=fake_llm_factory([]))
    response = agent.chat("   ", dataset=None, session_id="s1")
    assert response.error == "empty_message"
    assert "描述" in response.answer


def test_chat_落库并可回放(agent, dataset):
    agent.chat("各城市销售额是多少", dataset=dataset, session_id="s-mem")
    history = agent.store.get_history("s-mem")
    assert len(history) == 2
    assert history[0].role == "user"
    assert history[1].role == "assistant"
    assert history[1].payload["intent"] == "query"


def test_chat_第二轮带上历史(agent, dataset):
    agent.chat("各城市销售额是多少", dataset=dataset, session_id="s-mem")
    agent.llm.push(PLAN_QUERY, CODE_SCALAR, CONCLUSION)
    agent.chat("那总销售额呢", dataset=dataset, session_id="s-mem")

    # 第二轮的提示词里应包含第一轮的用户问题（多轮上下文记忆生效）
    prompts = ["".join(m["content"] for m in c) for c in agent.llm.calls[3:]]
    assert any("各城市销售额是多少" in p for p in prompts)


# ----------------------------------------------------------------------
# 降级链路
# ----------------------------------------------------------------------
def test_chat_无LLM时降级但仍有回答(settings_env, dataset):
    agent = DataAnalysisAgent(llm=None, settings=settings_env)
    # llm 为 None 时内部会走 get_llm_client()，把单例指成不可用的客户端
    from src.agent.llm import LLMClient

    agent.llm = LLMClient(settings_env)
    assert agent.llm_ready is False

    response = agent.chat("各城市销售额是多少", dataset=dataset, session_id="s1")

    assert response.answer
    assert response.degraded is True
    assert "降级" in response.answer
    assert response.outcomes[0]["degraded"] is True


def test_chat_规划失败退回规则(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory(["这不是 JSON", CODE_QUERY, CONCLUSION])
    agent = DataAnalysisAgent(llm=llm)
    response = agent.chat("各城市销售额是多少", dataset=dataset, session_id="s1")

    assert response.intent == "query"           # 规则兜底识别为 query
    assert "LLM 规划异常" in response.plan["reason"]
    assert response.tools_used == ["query_data"]


def test_chat_结论生成失败仍返回原始结果(settings_env, dataset, fake_llm_factory):
    llm = fake_llm_factory([PLAN_QUERY, CODE_QUERY])  # 第三次调用会因无预设而抛错
    agent = DataAnalysisAgent(llm=llm)
    response = agent.chat("各城市销售额是多少", dataset=dataset, session_id="s1")

    assert response.answer
    assert "现状" in response.answer or "结论生成失败" in response.answer
    assert response.outcomes[0]["ok"] is True


def test_register_dataset_写库(settings_env, sample_df):
    agent = DataAnalysisAgent()
    ds = agent.register_dataset(sample_df, "sales.csv")
    meta = agent.store.get_dataset(ds.dataset_id)
    assert meta is not None
    assert meta["row_count"] == len(sample_df)
    assert agent.get_dataset(ds.dataset_id) is not None


def test_get_dataset_不存在的id(settings_env):
    agent = DataAnalysisAgent()
    assert agent.get_dataset("nope") is None


# ----------------------------------------------------------------------
# 记忆
# ----------------------------------------------------------------------
def test_memory_渲染历史():
    memory = ConversationMemory(session_id="s")
    memory.append("user", "各城市销售额")
    memory.append("assistant", "北京最高")
    text = memory.render()
    assert "用户：各城市销售额" in text
    assert "助手：北京最高" in text


def test_memory_空历史():
    assert ConversationMemory().render() == "（无历史对话）"


def test_memory_超窗口触发摘要_无LLM时截断兜底():
    memory = ConversationMemory(window_size=2, max_chars=200)
    for i in range(10):
        memory.append("user", f"第{i}轮问题内容")
        memory.append("assistant", f"第{i}轮回答内容")
    memory.maybe_summarize(None)
    assert memory.summary
    assert len(memory.summary) <= 200
    assert len(memory.recent()) == 2


def test_memory_未超窗口不摘要():
    memory = ConversationMemory(window_size=6)
    memory.append("user", "q")
    memory.maybe_summarize(None)
    assert memory.summary == ""


def test_memory_LLM摘要(fake_llm_factory):
    memory = ConversationMemory(window_size=1, max_chars=500)
    for i in range(5):
        memory.append("user", f"问题{i}")
        memory.append("assistant", f"回答{i}")
    fake = fake_llm_factory(["用户关注销售额趋势，已得出北京最高。"])
    memory.maybe_summarize(fake)
    assert "北京最高" in memory.summary


def test_memory_设置摘要后进入提示词():
    memory = ConversationMemory(summary="历史要点：只看线上渠道")
    memory.append("user", "再看看上海")
    assert "历史摘要" in memory.to_prompt()
    assert "只看线上渠道" in memory.to_prompt()


# ----------------------------------------------------------------------
# 工具装配
# ----------------------------------------------------------------------
def test_build_tools_数量与名称(settings_env, dataset):
    agent = DataAnalysisAgent()
    tools = agent.build_tools(dataset)
    names = {t.name for t in tools}
    assert names == {"query_knowledge", "query_data", "visualize_data", "detect_anomaly"}


def test_build_tools_无数据集只有知识库(settings_env):
    agent = DataAnalysisAgent()
    tools = agent.build_tools(None)
    assert [t.name for t in tools] == ["query_knowledge"]


def test_build_agent_executor_无LLM返回None(settings_env):
    from src.agent.llm import LLMClient

    agent = DataAnalysisAgent()
    agent.llm = LLMClient(settings_env)
    assert agent.build_agent_executor(None) is None
