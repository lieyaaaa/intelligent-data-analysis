"""工具：query_data —— 自然语言取数与聚合。

完整链路（对应需求第 3 节工作流程）：

    用户问题
      -> [可选] 检索知识库，拿到指标口径 + 业务别名映射
      -> LLM 基于 Schema 生成 pandas 代码
      -> 沙盒执行
      -> 失败？把报错回传 LLM 修正，最多 SELF_CORRECT_MAX_ROUNDS 轮
      -> 仍失败 / 无 LLM？降级为「纯表格输出」（describe + 样本 + 类别分布）

所有环节都有 try-except，函数永不抛异常给上层，统一返回 ``ToolOutcome``。
"""

from __future__ import annotations

import json
import logging
from typing import Any

import pandas as pd

from src.agent.llm import LLMClient, LLMError, Message, extract_code_block
from src.agent.prompts import CODE_GEN_PROMPT, CODE_REPAIR_PROMPT, SYSTEM_PROMPT, render_history
from src.data.loader import Dataset, is_text_series
from src.tools.base import ToolOutcome, make_tool
from src.tools.sandbox import run_pandas_code

logger = logging.getLogger(__name__)

TOOL_NAME = "query_data"
TOOL_DESCRIPTION = (
    "对已上传的数据集执行自然语言取数与聚合分析（求和、均值、计数、分组、排序、筛选、"
    "TopN、去重、占比等）。参数 question 是用户的分析问题原文，例如"
    "「各城市的销售额排名前十」。返回结构化结果与可复现的 pandas 代码。"
)

MAX_PREVIEW_ROWS = 5
MAX_RENDER_ROWS = 50


# ----------------------------------------------------------------------
# 结果渲染
# ----------------------------------------------------------------------
def render_result(result: Any, max_rows: int = MAX_RENDER_ROWS) -> tuple[str, Any]:
    """把沙盒返回值渲染成 (markdown, 可序列化数据)。"""
    if result is None:
        return "（本次执行没有返回值，请检查代码最后一行是否为表达式）", None

    if isinstance(result, pd.DataFrame):
        head = result.head(max_rows)
        try:
            markdown = head.to_markdown(index=False)
        except Exception:  # noqa: BLE001 - tabulate 缺失
            markdown = head.to_string(index=False)
        if len(result) > max_rows:
            markdown += f"\n\n> 结果共 {len(result)} 行，此处仅展示前 {max_rows} 行。"
        payload = {
            "__type__": "DataFrame",
            "shape": [int(result.shape[0]), int(result.shape[1])],
            "columns": [str(c) for c in result.columns],
            "records": head.where(pd.notna(head), None).to_dict(orient="records"),
        }
        return markdown, payload

    if isinstance(result, pd.Series):
        head = result.head(max_rows)
        frame = head.reset_index()
        frame.columns = [str(c) for c in frame.columns]
        try:
            markdown = frame.to_markdown(index=False)
        except Exception:  # noqa: BLE001
            markdown = frame.to_string(index=False)
        payload = {
            "__type__": "Series",
            "name": str(result.name),
            "length": int(len(result)),
            "records": head.where(pd.notna(head), None).to_dict(),
        }
        return markdown, payload

    if isinstance(result, dict):
        try:
            frame = pd.DataFrame(list(result.items()), columns=["键", "值"])
            markdown = frame.head(max_rows).to_markdown(index=False)
        except Exception:  # noqa: BLE001
            markdown = "```json\n" + json.dumps(result, ensure_ascii=False, default=str)[:3000] + "\n```"
        return markdown, result

    if isinstance(result, (list, tuple)):
        try:
            frame = pd.DataFrame(result)
            markdown = frame.head(max_rows).to_markdown(index=False)
        except Exception:  # noqa: BLE001
            markdown = "```json\n" + json.dumps(list(result), ensure_ascii=False, default=str)[:3000] + "\n```"
        return markdown, list(result)

    return str(result), result


def build_degraded_table(df: pd.DataFrame, question: str = "", reason: str = "") -> tuple[str, dict[str, Any]]:
    """降级输出：纯表格（不依赖 LLM）。

    内容 = 数据概览 + 数值列描述性统计 + 类别列 Top5 分布 + 前 10 行样本。
    """
    parts: list[str] = []
    if reason:
        parts.append(f"> ⚠️ 已进入降级模式：{reason}\n")
    parts.append(f"**数据概览**：{len(df)} 行 × {len(df.columns)} 列")
    if question:
        parts.append(f"**你的问题**：{question}")

    payload: dict[str, Any] = {"__type__": "degraded_table"}

    numeric = df.select_dtypes(include="number")
    if not numeric.empty:
        try:
            desc = numeric.describe().T.reset_index().rename(columns={"index": "列名"})
            parts.append("\n**数值列描述性统计**\n\n" + desc.to_markdown(index=False))
            payload["describe"] = desc.where(pd.notna(desc), None).to_dict(orient="records")
        except Exception as exc:  # noqa: BLE001
            parts.append(f"\n（生成描述统计失败：{exc}）")

    categoricals = [
        c for c in df.columns if is_text_series(df[c]) and df[c].nunique(dropna=True) <= 50
    ]
    for col in categoricals[:3]:
        try:
            counts = df[col].value_counts(dropna=True).head(5)
            frame = counts.reset_index()
            frame.columns = [str(col), "出现次数"]
            parts.append(f"\n**`{col}` 分布 Top5**\n\n" + frame.to_markdown(index=False))
            payload[f"value_counts_{col}"] = counts.to_dict()
        except Exception:  # noqa: BLE001
            continue

    try:
        head = df.head(10)
        parts.append("\n**数据样本（前 10 行）**\n\n" + head.to_markdown(index=False))
        payload["head"] = head.where(pd.notna(head), None).to_dict(orient="records")
    except Exception as exc:  # noqa: BLE001
        parts.append(f"\n（生成样本失败：{exc}）")

    return "\n".join(parts), payload


# ----------------------------------------------------------------------
# 代码生成 / 修复
# ----------------------------------------------------------------------
def generate_code(
    question: str,
    dataset: Dataset,
    llm: LLMClient,
    history: str = "",
    knowledge: str = "",
    extra_requirement: str = "",
) -> str:
    """调用 LLM 生成 pandas 代码。失败抛 ``LLMError``。"""
    hint = extra_requirement or "常规取数即可"
    if knowledge and knowledge not in ("（知识库未命中相关内容）", ""):
        hint += (
            "\n   以下是从公司知识库召回的口径与字段说明，请优先遵循（尤其是指标定义与别名映射）：\n"
            + knowledge[:1500]
        )

    prompt = CODE_GEN_PROMPT.format(
        schema=dataset.schema_text(),
        preview_rows=MAX_PREVIEW_ROWS,
        preview=dataset.preview(MAX_PREVIEW_ROWS),
        history=history or "（无）",
        question=question,
        extra_requirement=hint,
    )
    text = llm.invoke([Message("system", SYSTEM_PROMPT), Message("user", prompt)])
    code = extract_code_block(text)
    if not code:
        raise LLMError("模型未返回可执行的代码块")
    return code


def repair_code(
    question: str,
    dataset: Dataset,
    code: str,
    error: str,
    llm: LLMClient,
) -> str:
    """把执行报错回传 LLM 请求修复。失败抛 ``LLMError``。"""
    prompt = CODE_REPAIR_PROMPT.format(
        schema=dataset.schema_text(),
        question=question,
        code=code,
        error=error[:2000],
    )
    text = llm.invoke([Message("system", SYSTEM_PROMPT), Message("user", prompt)])
    fixed = extract_code_block(text)
    if not fixed:
        raise LLMError("模型未返回修复后的代码块")
    return fixed


# ----------------------------------------------------------------------
# 主实现
# ----------------------------------------------------------------------
def query_data_impl(
    question: str,
    dataset: Dataset | None,
    llm: LLMClient | None = None,
    *,
    history: str = "",
    history_items: list[dict[str, Any]] | None = None,
    knowledge: str = "",
    max_rounds: int | None = None,
    timeout: int | None = None,
) -> ToolOutcome:
    """自然语言取数主流程。

    :param question: 用户问题原文
    :param dataset: 数据集（含 df 与 schema）
    :param llm: LLM 客户端；为 None 或不可用时走降级
    :param history: 已渲染的历史对话文本
    :param knowledge: 知识库召回文本
    :param max_rounds: 自纠错最大轮数，默认取配置
    """
    # ---- 0. 入参校验 ----
    if dataset is None or not isinstance(getattr(dataset, "df", None), pd.DataFrame):
        return ToolOutcome(ok=False, tool=TOOL_NAME, error="没有可用的数据集，请先上传文件")
    if not question or not str(question).strip():
        return ToolOutcome(ok=False, tool=TOOL_NAME, error="问题为空，请描述你想查询什么")

    df: pd.DataFrame = dataset.df
    question = str(question).strip()

    # ---- 1. 无 LLM：直接降级 ----
    if llm is None or not getattr(llm, "available", False):
        markdown, payload = build_degraded_table(df, question, reason="未配置可用的大模型 API Key")
        return ToolOutcome(
            ok=True,
            tool=TOOL_NAME,
            summary="降级模式：已输出数据的描述性统计与样本",
            markdown=markdown,
            data=payload,
            degraded=True,
            meta={"reason": "llm_unavailable"},
        )

    # ---- 2. 参数准备 ----
    rounds = max_rounds if max_rounds is not None else 2
    from src.config import get_settings

    settings = get_settings()
    timeout = timeout or settings.sandbox_timeout
    history_text = history or render_history(history_items)

    # ---- 3. 生成代码 ----
    try:
        code = generate_code(question, dataset, llm, history=history_text, knowledge=knowledge)
    except LLMError as exc:
        markdown, payload = build_degraded_table(df, question, reason=f"大模型生成代码失败（{exc}）")
        return ToolOutcome(
            ok=True,
            tool=TOOL_NAME,
            summary="大模型生成代码失败，已降级为纯表格输出",
            markdown=markdown,
            data=payload,
            degraded=True,
            error=str(exc),
            meta={"reason": "codegen_failed"},
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("代码生成阶段出现未预期异常")
        markdown, payload = build_degraded_table(df, question, reason=f"代码生成异常（{exc}）")
        return ToolOutcome(
            ok=True,
            tool=TOOL_NAME,
            summary="代码生成异常，已降级为纯表格输出",
            markdown=markdown,
            data=payload,
            degraded=True,
            error=f"{type(exc).__name__}: {exc}",
            meta={"reason": "codegen_error"},
        )

    # ---- 4. 执行 + 自纠错循环 ----
    attempts = 0
    last_error = ""
    executed_code = code

    for round_index in range(rounds + 1):
        attempts += 1
        sandbox_result = run_pandas_code(executed_code, df, timeout=timeout)

        if sandbox_result.ok:
            markdown, payload = render_result(sandbox_result.result)
            stdout = (sandbox_result.stdout or "").strip()
            if stdout and len(stdout) < 2000:
                markdown = f"{markdown}\n\n<details><summary>print 输出</summary>\n\n```\n{stdout}\n```\n\n</details>"

            if sandbox_result.result is None and not stdout:
                markdown = (
                    "代码执行成功，但没有任何返回值。请让最后一行是一个表达式"
                    "（例如 `df.groupby('城市')['销售额'].sum().reset_index()`）。\n\n" + markdown
                )

            return ToolOutcome(
                ok=True,
                tool=TOOL_NAME,
                summary=_summarize(question, payload, markdown),
                markdown=markdown,
                data=payload,
                code=executed_code,
                figures=sandbox_result.figures,
                attempts=attempts,
                meta={"rounds_used": round_index, "stdout": stdout[:500]},
            )

        last_error = sandbox_result.error
        logger.info("第 %d 次执行失败：%s", attempts, last_error.splitlines()[0] if last_error else "")

        if round_index >= rounds:
            break

        # 自纠错：把报错回传 LLM
        try:
            executed_code = repair_code(question, dataset, executed_code, last_error, llm)
        except LLMError as exc:
            last_error = f"{last_error}\n[自纠错失败] {exc}"
            break
        except Exception as exc:  # noqa: BLE001
            last_error = f"{last_error}\n[自纠错异常] {type(exc).__name__}: {exc}"
            break

    # ---- 5. 全失败：降级 ----
    markdown, payload = build_degraded_table(
        df, question, reason=f"代码执行 {attempts} 次仍失败，已降级为纯表格输出"
    )
    markdown += f"\n\n**最后一次的错误**\n\n```\n{last_error[:1200]}\n```"
    return ToolOutcome(
        ok=True,
        tool=TOOL_NAME,
        summary="代码执行全部失败，已降级为纯表格输出",
        markdown=markdown,
        data=payload,
        code=executed_code,
        error=last_error,
        degraded=True,
        attempts=attempts,
        meta={"reason": "execution_failed"},
    )


def _summarize(question: str, payload: Any, markdown: str) -> str:
    """生成一句话摘要（不调用 LLM，用结果结构推断）。"""
    if isinstance(payload, dict) and payload.get("__type__") == "DataFrame":
        shape = payload.get("shape", [0, 0])
        cols = payload.get("columns", [])
        return f"查询「{question}」完成：返回 {shape[0]} 行 × {shape[1]} 列（{', '.join(cols[:5])}）"
    first_line = next((ln for ln in markdown.splitlines() if ln.strip()), "")
    return f"查询「{question}」完成：{first_line[:120]}"


def make_query_data_tool(dataset: Dataset, llm: LLMClient | None = None, **kwargs: Any) -> Any:
    """构造绑定到某个数据集的 query_data 工具。"""

    def _run(question: str) -> str:
        outcome = query_data_impl(question, dataset, llm, **kwargs)
        return outcome.to_llm_text()

    return make_tool(
        name=TOOL_NAME,
        description=TOOL_DESCRIPTION,
        func=_run,
        args_schema={"question": {"type": str, "default": "", "desc": "用户的分析问题原文"}},
    )


query_data = make_query_data_tool
