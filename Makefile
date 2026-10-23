# ============================================================
# Smart Data Agent · 常用命令快捷方式
#   make install    安装依赖（含开发依赖）
#   make api        启动后端 API
#   make web        启动前端
#   make test       跑单元测试
#   make cov        跑测试并生成覆盖率报告
#   make smoke      端到端自检（不依赖大模型）
#   make lint       代码风格检查（需装 ruff）
#   make up / down  Docker Compose 起停
# ============================================================

PYTHON ?= python
PORT   ?= 8000
WEB_PORT ?= 8501

.PHONY: help install install-uv api web test cov smoke lint format up down logs clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## 安装依赖（pip 路线）
	$(PYTHON) -m pip install -r requirements.txt

install-uv: ## 安装依赖（uv 路线，推荐）
	uv sync --extra dev

api: ## 启动 FastAPI 后端
	uvicorn src.main:app --reload --host 0.0.0.0 --port $(PORT)

web: ## 启动 Streamlit 前端
	streamlit run frontend/app.py --server.port $(WEB_PORT)

test: ## 运行单元测试
	pytest -v

cov: ## 运行测试并生成覆盖率
	pytest --cov=src --cov-report=term-missing --cov-report=html

smoke: ## 端到端自检（离线，走降级模式）
	$(PYTHON) scripts/smoke_test.py

smoke-llm: ## 端到端自检（含真实大模型）
	$(PYTHON) scripts/smoke_test.py --llm

lint: ## ruff 静态检查
	ruff check src tests

format: ## ruff 自动修复
	ruff check --fix src tests && ruff format src tests

up: ## Docker Compose 启动
	docker compose up -d --build

down: ## Docker Compose 停止并清空数据卷
	docker compose down -v

logs: ## 查看后端日志
	docker compose logs -f api

clean: ## 清理缓存与运行产物
	rm -rf .pytest_cache .coverage htmlcov .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf data/uploads/* data/charts/* logs/*
	touch data/uploads/.gitkeep data/charts/.gitkeep logs/.gitkeep
