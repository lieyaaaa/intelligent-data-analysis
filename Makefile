# ============================================================
# Smart Data Agent v0.2.0 · 常用命令快捷方式
#   make install    安装依赖
#   make api        启动后端 API
#   make test       跑单元测试
#   make cov        跑测试并生成覆盖率
#   make smoke      端到端自检（不依赖大模型）
#   make eval       OCG-120 金标基线评测
#   make schemas    导出 OpenAPI / MCP / Skill 契约
#   make up / down  Docker Compose 起停
# ============================================================

PYTHON ?= python
PORT   ?= 8000
export PYTHONPATH := .

.PHONY: help install api test cov smoke eval schemas up down logs clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## 安装运行时依赖
	$(PYTHON) -m pip install -r requirements.txt

api: ## 启动 FastAPI 后端
	uvicorn src.main:app --reload --host 0.0.0.0 --port $(PORT)

test: ## 运行单元测试
	pytest -v

cov: ## 运行测试并生成覆盖率（JSON 落 Acceptance/）
	pytest --cov=src --cov-report=json:Acceptance/coverage.json --cov-report=term

smoke: ## 端到端自检（离线，走降级模式）
	$(PYTHON) scripts/smoke_test.py

eval: ## OCG-120 金标基线评测
	$(PYTHON) scripts/run_eval.py --mode ground_truth --output Acceptance/eval_raw.json

schemas: ## 导出接口契约到 Acceptance/
	$(PYTHON) scripts/export_schemas.py

up: ## Docker Compose 启动
	docker compose up -d --build

down: ## Docker Compose 停止
	docker compose down

logs: ## 查看后端日志
	docker compose logs -f api

clean: ## 清理缓存与运行产物
	rm -rf .pytest_cache .coverage htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf data/uploads/* data/charts/* logs/*
	touch data/uploads/.gitkeep data/charts/.gitkeep logs/.gitkeep
