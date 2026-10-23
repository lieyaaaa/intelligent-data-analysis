"""FastAPI 应用入口。

启动：
    uv run uvicorn src.main:app --reload --port 8000
    uv run python -m src.main          # 等价入口（读 .env 里的 API_HOST/PORT）
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.api.routes import router
from src.config import get_settings
from src.tools.query_knowledge import warm_up

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format=LOG_FORMAT, stream=sys.stdout, force=True)
    # 第三方库降噪
    for noisy in ("httpx", "httpcore", "urllib3", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def warm_up_resources() -> None:
    """启动自检：知识库预热 + 依赖状态打印。

    单独抽成函数，既供 lifespan 调用，也可被测试/脚本直接调用。
    """
    logger = logging.getLogger("src.main")
    logger.info("Smart Data Agent 启动中...")

    stats = warm_up()
    logger.info("知识库：文档 %s 篇 / 片段 %s 个", stats.get("documents"), stats.get("chunks"))
    if stats.get("error"):
        logger.warning("知识库告警：%s", stats["error"])

    try:
        from src.agent.core import get_agent

        agent = get_agent()
        health = agent.llm.health() if agent.llm else {}
        if health.get("available"):
            logger.info(
                "大模型：%s / %s（模式 %s）",
                health.get("provider"),
                health.get("model"),
                health.get("mode"),
            )
        else:
            logger.warning(
                "未检测到可用大模型 API Key，Agent 将以「降级模式」运行（仅输出结构化表格与通用图表）"
            )
        logger.info("存储后端：%s", agent.settings.resolved_database_url.split("://")[0])
        logger.info("Agent 模式：%s", agent.mode)
        logger.info("API 就绪 → http://%s:%s/docs", agent.settings.api_host, agent.settings.api_port)
    except Exception as exc:  # noqa: BLE001 - 自检失败不阻断启动
        logger.warning("Agent 预检失败：%s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """应用生命周期（替代已弃用的 ``@app.on_event("startup")``）。"""
    warm_up_resources()
    try:
        yield
    finally:
        logging.getLogger("src.main").info("Smart Data Agent 已停止")


def create_app() -> FastAPI:
    configure_logging()
    settings = get_settings()

    app = FastAPI(
        title="Smart Data Agent API",
        description=(
            "轻量级对话式数据分析 Agent。上传 CSV/Excel，用自然语言提问，"
            "自动输出「现状 / 原因 / 建议」三段式结论与图表。"
        ),
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # 前端与后端分离部署时需要放开 CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)

    # 静态资源：图表与上传文件
    try:
        settings.chart_dir.mkdir(parents=True, exist_ok=True)
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        app.mount("/charts", StaticFiles(directory=str(settings.chart_dir)), name="charts")
        app.mount("/uploads", StaticFiles(directory=str(settings.upload_dir)), name="uploads")
    except Exception as exc:  # noqa: BLE001 - 静态目录挂载失败不影响核心 API
        logging.getLogger(__name__).warning("静态目录挂载失败：%s", exc)

    @app.get("/", include_in_schema=False)
    def index() -> dict:
        return {
            "name": "Smart Data Agent API",
            "docs": "/docs",
            "health": "/health",
            "chat": "POST /chat",
            "upload": "POST /upload",
        }

    return app


app = create_app()


def run() -> None:
    """`smart-data-agent` 命令行入口。"""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "src.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    run()
