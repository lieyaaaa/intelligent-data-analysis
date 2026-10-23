"""FastAPI 路由。

接口一览
--------
=========  ==================================  ==============================
方法/路径   作用                                 备注
=========  ==================================  ==============================
GET  /health         服务与依赖健康检查            含 LLM/DB/知识库状态
POST /upload         上传 CSV/Excel 并登记数据集     校验体积与行数
GET  /datasets       已登记数据集列表               内存注册表快照
POST /chat           自然语言数据分析（核心）        返回结论+图表+工具轨迹
GET  /sessions       会话列表
GET  /sessions/{id}/history  会话消息历史
DELETE /sessions/{id}        删除会话
POST /sessions/{id}/clear    清空会话消息
GET  /knowledge      知识库统计与文档清单
POST /knowledge/reload       热重载知识库（改完文档不用重启）
GET  /charts/{name}  访问生成的图表（静态文件）
=========  ==================================  ==============================
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from src.agent.core import get_agent
from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    DatasetInfo,
    HealthResponse,
    MessageInfo,
    SessionInfo,
    SimpleResponse,
    UploadResponse,
)
from src.config import get_settings
from src.data.loader import DataLoadError, load_dataframe
from src.tools.query_knowledge import warm_up

logger = logging.getLogger(__name__)
router = APIRouter()


# ----------------------------------------------------------------------
@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """健康检查：把 LLM / 数据库 / 知识库状态一次暴露，方便排障。"""
    settings = get_settings()
    agent = get_agent()
    try:
        from src import __version__

        version = __version__
    except Exception:  # noqa: BLE001
        version = "unknown"

    llm_info = agent.llm.health() if agent.llm is not None else {"available": False, "mode": "disabled"}

    knowledge_info: dict = {}
    try:
        if agent.knowledge_base is not None:
            knowledge_info = agent.knowledge_base.stats()
        else:
            from src.rag_knowledge.loader import get_knowledge_base

            knowledge_info = get_knowledge_base().stats()
    except Exception as exc:  # noqa: BLE001
        knowledge_info = {"error": str(exc)}

    return HealthResponse(
        status="ok",
        version=version,
        llm=llm_info,
        database=settings.resolved_database_url.split("://")[0],
        knowledge=knowledge_info,
        datasets=len(agent.registry.list_datasets()),
        agent_mode=agent.mode,
    )


# ----------------------------------------------------------------------
@router.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)) -> UploadResponse:
    """上传 CSV / Excel，返回数据集 ID 与推断出的 Schema。"""
    settings = get_settings()
    filename = file.filename or "dataset.csv"
    try:
        raw = await file.read()
    except Exception as exc:  # noqa: BLE001
        return UploadResponse(ok=False, message="文件读取失败", error=str(exc))

    if not raw:
        return UploadResponse(ok=False, message="上传的文件是空的", error="empty_file")

    try:
        df = load_dataframe(
            raw,
            filename=filename,
            max_mb=settings.max_upload_mb,
            max_rows=settings.max_rows,
        )
    except DataLoadError as exc:
        logger.info("上传被拒绝：%s", exc)
        return UploadResponse(ok=False, message=str(exc), error="invalid_file")

    try:
        agent = get_agent()
        dataset = agent.register_dataset(df, filename, raw=raw)
    except Exception as exc:  # noqa: BLE001
        logger.exception("数据集登记失败")
        return UploadResponse(ok=False, message=f"数据集登记失败：{exc}", error="register_failed")

    return UploadResponse(
        ok=True,
        message=f"上传成功：{dataset.row_count} 行 × {dataset.column_count} 列",
        dataset=DatasetInfo(**{k: v for k, v in dataset.to_meta().items() if k != "path"}),
        schema_text=dataset.schema_text(),
        preview=dataset.preview(5),
    )


# ----------------------------------------------------------------------
@router.get("/datasets", response_model=SimpleResponse)
def list_datasets() -> SimpleResponse:
    agent = get_agent()
    return SimpleResponse(ok=True, message="", data=agent.registry.list_datasets())


# ----------------------------------------------------------------------
@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    """核心接口：自然语言 → 结论 + 图表 + 工具轨迹。

    注意：本接口**不会**因为业务异常返回 5xx，异常会被折叠成 ``ok=False`` 的正常响应，
    便于前端统一展示。
    """
    agent = get_agent()
    session_id = payload.session_id
    dataset = None

    try:
        if payload.dataset_id:
            dataset = agent.get_dataset(payload.dataset_id)
            if dataset is None:
                return ChatResponse(
                    ok=False,
                    session_id=session_id or "",
                    answer=f"找不到数据集 `{payload.dataset_id}`，可能已过期，请重新上传文件。",
                    error="dataset_not_found",
                )
        elif session_id:
            summary = agent.store.get_session(session_id)
            if summary and summary.dataset_id:
                dataset = agent.get_dataset(summary.dataset_id)

        response = agent.chat(payload.message, dataset=dataset, session_id=session_id)

        # 把数据集绑定到会话，后续对话无需再传 dataset_id
        if dataset is not None and response.session_id:
            try:
                agent.store.bind_dataset(response.session_id, dataset.dataset_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("绑定数据集到会话失败：%s", exc)

        return ChatResponse(ok=True, **response.to_dict())
    except Exception as exc:  # noqa: BLE001 - 路由层兜底，绝不 500
        logger.exception("chat 处理失败")
        return ChatResponse(
            ok=False,
            session_id=session_id or "",
            answer=f"服务内部错误：{type(exc).__name__}: {exc}\n\n请重试，或检查后端日志。",
            error=str(exc),
        )


# ----------------------------------------------------------------------
@router.get("/sessions", response_model=SimpleResponse)
def list_sessions(limit: int = 50) -> SimpleResponse:
    agent = get_agent()
    try:
        sessions = [SessionInfo(**s.to_dict()).model_dump() for s in agent.store.list_sessions(limit)]
        return SimpleResponse(ok=True, data=sessions)
    except Exception as exc:  # noqa: BLE001
        return SimpleResponse(ok=False, message=f"会话列表读取失败：{exc}")


@router.get("/sessions/{session_id}/history", response_model=SimpleResponse)
def session_history(session_id: str, limit: int = 50) -> SimpleResponse:
    agent = get_agent()
    try:
        messages = [
            MessageInfo(**m.to_dict()).model_dump() for m in agent.store.get_history(session_id, limit)
        ]
        return SimpleResponse(ok=True, data=messages)
    except Exception as exc:  # noqa: BLE001
        return SimpleResponse(ok=False, message=f"历史读取失败：{exc}")


@router.delete("/sessions/{session_id}", response_model=SimpleResponse)
def delete_session(session_id: str) -> SimpleResponse:
    agent = get_agent()
    try:
        deleted = agent.store.delete_session(session_id)
        return SimpleResponse(ok=deleted, message="已删除" if deleted else "会话不存在")
    except Exception as exc:  # noqa: BLE001
        return SimpleResponse(ok=False, message=f"删除失败：{exc}")


@router.post("/sessions/{session_id}/clear", response_model=SimpleResponse)
def clear_session(session_id: str) -> SimpleResponse:
    agent = get_agent()
    try:
        count = agent.store.clear_history(session_id)
        return SimpleResponse(ok=True, message=f"已清空 {count} 条消息")
    except Exception as exc:  # noqa: BLE001
        return SimpleResponse(ok=False, message=f"清空失败：{exc}")


# ----------------------------------------------------------------------
@router.get("/knowledge", response_model=SimpleResponse)
def knowledge_info() -> SimpleResponse:
    agent = get_agent()
    try:
        kb = agent.knowledge_base
        if kb is None:
            from src.rag_knowledge.loader import get_knowledge_base

            kb = get_knowledge_base()
        return SimpleResponse(ok=True, data={"stats": kb.stats(), "documents": kb.list_documents()})
    except Exception as exc:  # noqa: BLE001
        return SimpleResponse(ok=False, message=f"知识库信息读取失败：{exc}")


@router.post("/knowledge/reload", response_model=SimpleResponse)
def knowledge_reload() -> SimpleResponse:
    """热重载知识库：往 docs/ 里加了文档后调用即可，无需重启服务。"""
    try:
        stats = warm_up()
        return SimpleResponse(ok=not stats.get("error"), message="知识库已重载", data=stats)
    except Exception as exc:  # noqa: BLE001
        return SimpleResponse(ok=False, message=f"重载失败：{exc}")


# ----------------------------------------------------------------------
@router.get("/tools", response_model=SimpleResponse)
def list_tools() -> SimpleResponse:
    """列出当前注册的工具及其描述（便于前端/调试展示 Agent 能力）。"""
    from src.tools.detect_anomaly import TOOL_DESCRIPTION as ANOMALY_DESC
    from src.tools.query_data import TOOL_DESCRIPTION as QUERY_DESC
    from src.tools.query_knowledge import TOOL_DESCRIPTION as KNOWLEDGE_DESC
    from src.tools.visualize_data import TOOL_DESCRIPTION as VIZ_DESC

    return SimpleResponse(
        ok=True,
        data=[
            {"name": "query_data", "description": QUERY_DESC},
            {"name": "visualize_data", "description": VIZ_DESC},
            {"name": "detect_anomaly", "description": ANOMALY_DESC},
            {"name": "query_knowledge", "description": KNOWLEDGE_DESC},
        ],
    )


@router.get("/sample", response_model=SimpleResponse)
def sample_question() -> SimpleResponse:
    """返回示例问题，前端可做"猜你想问"快捷按钮。"""
    return SimpleResponse(
        ok=True,
        data=[
            "各城市的销售额排名前十是哪些？",
            "最近 12 个月的销售额趋势如何？画个折线图",
            "帮我看看哪些数值列存在异常值",
            "线上和线下渠道的客单价对比一下",
            "我们公司对客单价和异常值的口径是怎么定义的？",
        ],
    )


def _not_found(name: str) -> HTTPException:
    return HTTPException(status_code=404, detail=f"未找到：{name}")


@router.post("/debug/plan", response_model=SimpleResponse)
def debug_plan(payload: ChatRequest) -> SimpleResponse:
    """只跑规划器不回传分析结果，用于调试意图识别。"""
    try:
        agent = get_agent()
        plan = agent.plan(payload.message)
        return SimpleResponse(ok=True, data=plan.to_dict())
    except Exception as exc:  # noqa: BLE001
        return SimpleResponse(ok=False, message=f"规划失败：{exc}")


# ----------------------------------------------------------------------
# 兼容：部分前端习惯用 POST /upload 传 JSON(base64)，这里不额外提供，
# 统一走 multipart，减少攻击面。
# ----------------------------------------------------------------------
__all__ = ["router", "Form"]
