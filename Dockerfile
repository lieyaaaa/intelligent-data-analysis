# syntax=docker/dockerfile:1
# ============================================================
# Smart Data Agent —— 生产镜像
# 使用 uv 管理依赖（与本地开发完全一致的解析结果）
# 构建：docker build -t smart-data-agent:0.1.0 .
# ============================================================

FROM python:3.12-slim AS runtime

# ---- 运行时基础环境 ----
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    MPLBACKEND=Agg \
    TZ=Asia/Shanghai

# 中文字体（图表里的中文标签不乱码）+ 编译 psycopg2 所需的头文件
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        fonts-noto-cjk \
        libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# ---- 安装 uv（官方静态二进制，比 pip 安装快得多）----
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /uvx /bin/

WORKDIR /app

# ---- 依赖层（先装依赖，源码变更可复用缓存）----
COPY requirements.txt ./
RUN uv venv /opt/venv --python 3.12 \
    && uv pip install --python /opt/venv --no-cache -r requirements.txt

ENV PATH="/opt/venv/bin:${PATH}"

# ---- 源码层 ----
COPY src/ ./src/
COPY frontend/ ./frontend/
COPY tests/ ./tests/
COPY pyproject.toml README.md agent_workflow.md ./
# 用户在宿主机上可能还没准备 .env，COPY 用通配符容错
COPY .env.example ./

# ---- 运行时目录 ----
RUN mkdir -p /app/data/uploads /app/data/charts /app/logs

# 非 root 运行
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

# 默认启动 API；前端由 docker-compose 用同一镜像换 command 启动
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
