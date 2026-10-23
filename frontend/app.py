"""Streamlit 前端：文件上传 + 对话界面 + 图表展示。

启动：
    uv run streamlit run frontend/app.py
（需先启动后端 API：uv run uvicorn src.main:app --port 8000）

设计说明
--------
- 前端只负责「上传、提问、展示」，**不承载任何分析逻辑**，全部通过 HTTP 调后端，
  这样前后端可以独立部署、独立扩容，也方便用 Swagger 单独调试后端。
- 由于是单页应用，这里用 ``st.session_state`` 维护会话 ID、数据集、消息列表。
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

import requests
import streamlit as st

st.set_page_config(
    page_title="智能数据分析 Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_API = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
REQUEST_TIMEOUT = int(os.getenv("FRONTEND_TIMEOUT", "180"))

SAMPLE_QUESTIONS = [
    "各城市的销售额排名前十是哪些？",
    "最近 12 个月的销售额趋势如何？画个折线图",
    "帮我看看哪些数值列存在异常值",
    "线上和线下渠道的客单价对比一下",
    "公司对客单价和异常值的口径是怎么定义的？",
]


# ----------------------------------------------------------------------
# 工具函数
# ----------------------------------------------------------------------
def api_get(base: str, path: str, **params: Any) -> tuple[bool, Any]:
    try:
        resp = requests.get(f"{base}{path}", params=params or None, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        return True, resp.json()
    except requests.exceptions.ConnectionError:
        return False, "无法连接后端服务，请确认已启动：`uv run uvicorn src.main:app --port 8000`"
    except requests.exceptions.Timeout:
        return False, "后端响应超时，请稍后重试"
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def api_post(base: str, path: str, json_body: dict | None = None, files: dict | None = None) -> tuple[bool, Any]:
    try:
        resp = requests.post(
            f"{base}{path}", json=json_body, files=files, timeout=REQUEST_TIMEOUT
        )
        resp.raise_for_status()
        return True, resp.json()
    except requests.exceptions.ConnectionError:
        return False, "无法连接后端服务，请确认已启动：`uv run uvicorn src.main:app --port 8000`"
    except requests.exceptions.Timeout:
        return False, "分析超时（可能是大模型响应慢），请稍后重试或简化问题"
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def render_figures(base: str, figures: list[str]) -> None:
    """把后端返回的图表路径渲染成图片。"""
    if not figures:
        return
    cols = st.columns(min(2, len(figures)))
    for idx, path in enumerate(figures):
        name = Path(path).name
        url = f"{base}/charts/{name}"
        with cols[idx % len(cols)]:
            try:
                resp = requests.get(url, timeout=30)
                if resp.status_code == 200:
                    st.image(resp.content, caption=name, use_container_width=True)
                else:
                    st.warning(f"图表加载失败：{name}（HTTP {resp.status_code}）")
            except Exception as exc:  # noqa: BLE001
                st.warning(f"图表加载失败：{name}（{exc}）")


def render_trace(outcomes: list[dict], plan: dict, elapsed: float, degraded: bool) -> None:
    """折叠展示工具调用轨迹，便于审阅与排障。"""
    with st.expander("🔍 分析过程（工具调用轨迹）", expanded=False):
        col1, col2, col3 = st.columns(3)
        col1.metric("分析意图", plan.get("intent", "-"))
        col2.metric("调用工具", " → ".join(o.get("tool", "") for o in outcomes) or "-")
        col3.metric("耗时", f"{elapsed:.2f}s")
        if degraded:
            st.info("本次结果包含**降级输出**（未接入大模型或模型调用失败），已自动切换为结构化表格/通用图表。")

        if plan.get("reason"):
            st.caption(f"规划理由：{plan['reason']}")

        for idx, outcome in enumerate(outcomes, 1):
            tool = outcome.get("tool", f"tool_{idx}")
            ok = outcome.get("ok")
            status = "✅ 成功" if ok else "❌ 失败"
            if outcome.get("degraded"):
                status += "（降级）"
            st.markdown(f"**{idx}. `{tool}`** — {status}")
            if outcome.get("summary"):
                st.caption(outcome["summary"])
            if outcome.get("error"):
                st.code(str(outcome["error"])[:1500], language="text")
            if outcome.get("code"):
                st.code(outcome["code"], language="python")
            if outcome.get("markdown"):
                with st.expander(f"{tool} 原始输出", expanded=False):
                    st.markdown(outcome["markdown"][:8000])


# ----------------------------------------------------------------------
# 侧边栏
# ----------------------------------------------------------------------
def render_sidebar(base: str) -> None:
    with st.sidebar:
        st.title("📊 智能数据分析 Agent")
        st.caption("上传数据 → 自然语言提问 → 三段式结论 + 图表")

        st.divider()
        ok, health = api_get(base, "/health")
        if ok and isinstance(health, dict):
            llm = health.get("llm", {})
            if llm.get("available"):
                st.success(f"大模型：{llm.get('provider')} / {llm.get('model')}")
            else:
                st.warning("大模型未配置 → 降级模式（仅表格 + 通用图表）")
            kb = health.get("knowledge", {})
            st.caption(
                f"知识库：{kb.get('documents', 0)} 篇 / {kb.get('chunks', 0)} 片段"
                f"（{kb.get('mode', '-')}）"
            )
            st.caption(f"存储：{health.get('database', '-')} ｜ Agent 模式：{health.get('agent_mode', '-')}")
        else:
            st.error(health if isinstance(health, str) else "健康检查失败")

        st.divider()
        st.subheader("1️⃣ 上传数据")
        uploaded = st.file_uploader(
            "选择 CSV / Excel 文件", type=["csv", "tsv", "xlsx", "xls"], accept_multiple_files=False
        )
        if uploaded is not None:
            if st.button("📥 上传并解析", use_container_width=True, type="primary"):
                with st.spinner("正在解析文件并推断 Schema..."):
                    ok, data = api_post(
                        base, "/upload", files={"file": (uploaded.name, uploaded.getvalue())}
                    )
                if ok and data.get("ok"):
                    st.session_state["dataset"] = data.get("dataset")
                    st.session_state["schema_text"] = data.get("schema_text", "")
                    st.session_state["preview"] = data.get("preview", "")
                    st.session_state["messages"] = []
                    st.session_state["session_id"] = uuid.uuid4().hex[:12]
                    st.success(data.get("message", "上传成功"))
                else:
                    st.error(data.get("message") or data.get("error") or "上传失败")

        dataset = st.session_state.get("dataset")
        if dataset:
            st.info(
                f"当前数据集：**{dataset.get('name')}**\n\n"
                f"{dataset.get('row_count')} 行 × {dataset.get('column_count')} 列"
            )
            with st.expander("📋 字段 Schema", expanded=False):
                st.markdown(st.session_state.get("schema_text", "") or "（无）")

        st.divider()
        st.subheader("2️⃣ 会话控制")
        session_id = st.session_state.get("session_id")
        st.caption(f"会话 ID：`{session_id or '未创建'}`")
        col_a, col_b = st.columns(2)
        if col_a.button("🧹 清空对话", use_container_width=True):
            st.session_state["messages"] = []
            if session_id:
                api_post(base, f"/sessions/{session_id}/clear")
            st.rerun()
        if col_b.button("🆕 新建会话", use_container_width=True):
            st.session_state["session_id"] = uuid.uuid4().hex[:12]
            st.session_state["messages"] = []
            st.rerun()

        with st.expander("⚙️ 高级", expanded=False):
            if st.button("♻️ 重载知识库", use_container_width=True):
                ok, data = api_post(base, "/knowledge/reload")
                st.success(data.get("message", "已重载")) if ok else st.error(data)
            ok, tools = api_get(base, "/tools")
            if ok and isinstance(tools, dict):
                for item in tools.get("data", []):
                    st.markdown(f"**`{item['name']}`**")
                    st.caption(item["description"][:160] + "...")


# ----------------------------------------------------------------------
# 主区域
# ----------------------------------------------------------------------
def render_chat(base: str) -> None:
    st.title("对话式数据分析")
    dataset = st.session_state.get("dataset")
    if not dataset:
        st.info("👈 请先在左侧上传一份 CSV / Excel 文件（单文件 < 50MB，行数 < 10 万行）。")
    else:
        st.caption(
            f"当前分析对象：**{dataset.get('name')}**（{dataset.get('row_count')} 行 × "
            f"{dataset.get('column_count')} 列）"
        )

    st.markdown("**试试这些问题：**")
    cols = st.columns(len(SAMPLE_QUESTIONS))
    for col, question in zip(cols, SAMPLE_QUESTIONS):
        if col.button(question[:14] + "…", key=f"sample_{question}", use_container_width=True):
            st.session_state["pending_question"] = question

    messages = st.session_state.get("messages")
    if messages is None:
        messages = []
        st.session_state["messages"] = messages
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("figures"):
                render_figures(base, msg["figures"])
            if msg.get("trace"):
                trace = msg["trace"]
                render_trace(
                    trace.get("outcomes", []),
                    trace.get("plan", {}),
                    trace.get("elapsed", 0.0),
                    trace.get("degraded", False),
                )

    pending = st.session_state.get("pending_question")
    if pending:
        del st.session_state["pending_question"]
    question = st.chat_input("用自然语言描述你的分析需求，例如：各城市销售额排名前十") or pending
    if not question:
        return

    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("正在规划分析路径、生成并执行代码..."):
            payload = {"message": question, "session_id": st.session_state.get("session_id")}
            if dataset:
                payload["dataset_id"] = dataset.get("dataset_id")
            ok, data = api_post(base, "/chat", json_body=payload)

        if not ok:
            st.error(data)
            messages.append({"role": "assistant", "content": f"❌ {data}"})
            return

        if not data.get("ok"):
            answer = data.get("answer") or data.get("error") or "分析失败"
            st.error(answer)
            messages.append({"role": "assistant", "content": f"❌ {answer}"})
            return

        st.session_state["session_id"] = data.get("session_id") or st.session_state.get("session_id")
        st.markdown(data.get("answer", ""))
        render_figures(base, data.get("figures", []))
        render_trace(
            data.get("outcomes", []),
            data.get("plan", {}),
            data.get("elapsed", 0.0),
            data.get("degraded", False),
        )

    messages.append(
        {
            "role": "assistant",
            "content": data.get("answer", ""),
            "figures": data.get("figures", []),
            "trace": {
                "outcomes": data.get("outcomes", []),
                "plan": data.get("plan", {}),
                "elapsed": data.get("elapsed", 0.0),
                "degraded": data.get("degraded", False),
            },
        }
    )


def main() -> None:
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = uuid.uuid4().hex[:12]
    if "api_base" not in st.session_state:
        st.session_state["api_base"] = DEFAULT_API

    with st.sidebar:
        base = st.text_input("后端地址", key="api_base")
    base = (base or DEFAULT_API).rstrip("/")

    render_sidebar(base)
    render_chat(base)


if __name__ == "__main__":
    main()
