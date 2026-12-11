# syntax=docker/dockerfile:1
# ============================================================
# Smart Data Agent —— 运行镜像（只读 NL2SQL，多引擎适配）
# 构建：docker build -t smart-data-agent:0.2.0 .
# ============================================================

FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    TZ=Asia/Shanghai

# 中文字体（图表中文不乱码）；不编译数据库驱动，预留引擎在适配层扩展
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 依赖层（源码变更可复用缓存）
COPY requirements.txt requirements-mcp.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

# 源码与评测配置（CSV 数据通过挂载或对象服务接入，默认不打进镜像）
COPY src/ ./src/
COPY tests/ ./tests/
COPY scripts/ ./scripts/
COPY pyproject.toml README.md .env.example ./

RUN mkdir -p /app/data/uploads /app/data/charts /app/data/catalog /app/data/database

RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
