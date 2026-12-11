"""FastAPI 应用入口。

修复旧版问题：
- D-01 不再挂载 ``/uploads`` 静态目录，避免宿主机文件被直接访问；
- D-17 CORS 收敛到配置白名单，不再默认 ``*``；
- 启动时预热知识库；MCP 清单经 ``/mcp/tools`` 暴露。
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.agent.service import reset_agent
from src.api.routes import router as api_router
from src.config import get_settings
from src.engines.registry import reset_registry
from src.rag_knowledge.loader import warm_up

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("smart-data-agent")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    try:
        stats = warm_up()
        logger.info("知识库预热完成：%s", stats)
    except Exception as exc:  # noqa: BLE001
        logger.warning("知识库预热跳过：%s", exc)
    yield
    reset_agent()
    reset_registry()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Smart Data Agent（NL2SQL · 多引擎只读分析）",
        version="0.2.0",
        description="面向大数据存储客户的只读数据分析 Agent：不搬迁数据，适配多引擎/多格式/多租户环境。",
        lifespan=lifespan,
    )

    origins = settings.cors_origin_list
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "X-API-Key", "X-Tenant-Id", "Content-Type"],
    )

    app.include_router(api_router, prefix="/api")

    @app.get("/")
    def root() -> dict[str, str]:
        return {"name": "smart-data-agent", "version": "0.2.0", "docs": "/docs"}

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    settings = get_settings()
    uvicorn.run("src.main:app", host=settings.api_host, port=settings.api_port, reload=False)
