"""FastAPI 接口的集成测试（TestClient，不联网）。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

CSV = (
    "城市,渠道,订单日期,销售额,订单量\n"
    "北京,线上,2024-01-01,1000,10\n"
    "上海,线下,2024-01-01,1500,12\n"
    "广州,线上,2024-02-01,1200,11\n"
    "深圳,线下,2024-02-01,1800,15\n"
    "杭州,线上,2024-03-01,900,8\n"
    "成都,线下,2024-03-01,1100,9\n"
    "北京,线上,2024-04-01,1300,10\n"
    "上海,线下,2024-04-01,1600,13\n"
    "广州,线上,2024-05-01,1400,12\n"
    "深圳,线下,2024-05-01,99999,99\n"
)


@pytest.fixture
def client(settings_env):
    """每次测试用全新的 app 实例，避免单例串数据。"""
    from src.main import create_app

    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def _upload(client) -> dict:
    resp = client.post("/upload", files={"file": ("sales.csv", CSV.encode("utf-8"), "text/csv")})
    assert resp.status_code == 200
    return resp.json()


# ----------------------------------------------------------------------
# 基础接口
# ----------------------------------------------------------------------
def test_根路径(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json()["name"]


def test_健康检查(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "llm" in body
    assert "knowledge" in body
    assert body["agent_mode"] in {"planned", "autonomous"}


def test_工具清单(client):
    resp = client.get("/tools")
    assert resp.status_code == 200
    names = {item["name"] for item in resp.json()["data"]}
    assert names == {"query_data", "visualize_data", "detect_anomaly", "query_knowledge"}


def test_示例问题(client):
    resp = client.get("/sample")
    assert resp.status_code == 200
    assert len(resp.json()["data"]) >= 3


def test_知识库统计(client):
    resp = client.get("/knowledge")
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["stats"]["documents"] >= 2
    assert data["documents"]


def test_知识库重载(client):
    resp = client.post("/knowledge/reload")
    assert resp.status_code == 200
    assert resp.json()["data"].get("documents", 0) >= 2


# ----------------------------------------------------------------------
# 上传
# ----------------------------------------------------------------------
def test_上传成功返回Schema(client):
    body = _upload(client)
    assert body["ok"] is True
    dataset = body["dataset"]
    assert dataset["row_count"] == 10
    assert dataset["column_count"] == 5
    assert "销售额" in body["schema_text"]
    assert "城市" in body["preview"]


def test_上传空文件被拒(client):
    resp = client.post("/upload", files={"file": ("empty.csv", b"", "text/csv")})
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is False


def test_上传不支持的格式被拒(client):
    resp = client.post("/upload", files={"file": ("a.pdf", b"whatever", "application/pdf")})
    assert resp.json()["ok"] is False


def test_数据集列表(client):
    _upload(client)
    resp = client.get("/datasets")
    assert resp.status_code == 200
    assert len(resp.json()["data"]) == 1


# ----------------------------------------------------------------------
# 对话
# ----------------------------------------------------------------------
def test_对话_降级模式仍返回结论(client):
    dataset_id = _upload(client)["dataset"]["dataset_id"]
    resp = client.post("/chat", json={"message": "各城市销售额是多少", "dataset_id": dataset_id})
    assert resp.status_code == 200

    body = resp.json()
    assert body["ok"] is True
    assert body["answer"]
    assert body["degraded"] is True          # 测试环境未配置大模型
    assert body["session_id"]
    assert body["outcomes"][0]["tool"] == "query_data"


def test_对话_知识库问题(client):
    resp = client.post("/chat", json={"message": "客单价的口径是怎么定义的"})
    body = resp.json()
    assert body["ok"] is True
    assert body["intent"] == "knowledge"
    assert "query_knowledge" in body["tools_used"]


def test_对话_异常检测(client):
    dataset_id = _upload(client)["dataset"]["dataset_id"]
    resp = client.post("/chat", json={"message": "销售额有没有异常值", "dataset_id": dataset_id})
    body = resp.json()
    assert body["ok"] is True
    assert body["intent"] == "anomaly"
    assert body["outcomes"][0]["data"]["total"] >= 1


def test_对话_数据集不存在(client):
    resp = client.post("/chat", json={"message": "看看", "dataset_id": "不存在的id"})
    body = resp.json()
    assert body["ok"] is False
    assert body["error"] == "dataset_not_found"


def test_对话_无数据集时给引导(client):
    resp = client.post("/chat", json={"message": "各城市销售额"})
    body = resp.json()
    assert body["ok"] is True
    assert "上传" in body["answer"]


def test_对话_同一会话第二轮复用数据集(client):
    dataset_id = _upload(client)["dataset"]["dataset_id"]
    first = client.post("/chat", json={"message": "各城市销售额", "dataset_id": dataset_id}).json()
    session_id = first["session_id"]

    # 第二轮不再传 dataset_id，应能从会话里取回
    second = client.post("/chat", json={"message": "再看看渠道分布", "session_id": session_id}).json()
    assert second["ok"] is True
    assert second["session_id"] == session_id


def test_对话_空消息(client):
    resp = client.post("/chat", json={"message": "   "})
    body = resp.json()
    assert body["ok"] is True
    assert "描述" in body["answer"]


def test_调试规划接口(client):
    resp = client.post("/debug/plan", json={"message": "最近趋势如何"})
    assert resp.status_code == 200
    assert resp.json()["data"]["intent"] in {"trend", "query"}


# ----------------------------------------------------------------------
# 会话管理
# ----------------------------------------------------------------------
def test_会话列表与历史(client):
    dataset_id = _upload(client)["dataset"]["dataset_id"]
    body = client.post("/chat", json={"message": "各城市销售额", "dataset_id": dataset_id}).json()
    session_id = body["session_id"]

    sessions = client.get("/sessions").json()
    assert sessions["ok"] is True
    assert any(s["session_id"] == session_id for s in sessions["data"])

    history = client.get(f"/sessions/{session_id}/history").json()
    assert history["ok"] is True
    assert len(history["data"]) == 2
    assert history["data"][0]["role"] == "user"


def test_清空会话(client):
    dataset_id = _upload(client)["dataset"]["dataset_id"]
    session_id = client.post(
        "/chat", json={"message": "各城市销售额", "dataset_id": dataset_id}
    ).json()["session_id"]

    resp = client.post(f"/sessions/{session_id}/clear")
    assert resp.json()["ok"] is True
    assert client.get(f"/sessions/{session_id}/history").json()["data"] == []


def test_删除会话(client):
    dataset_id = _upload(client)["dataset"]["dataset_id"]
    session_id = client.post(
        "/chat", json={"message": "各城市销售额", "dataset_id": dataset_id}
    ).json()["session_id"]

    assert client.delete(f"/sessions/{session_id}").json()["ok"] is True
    assert client.delete(f"/sessions/{session_id}").json()["ok"] is False


def test_不存在会话的历史为空(client):
    resp = client.get("/sessions/从未存在的会话/history")
    assert resp.json()["ok"] is True
    assert resp.json()["data"] == []


# ----------------------------------------------------------------------
# 图表的静态访问
# ----------------------------------------------------------------------
def test_图表可被静态访问(client, settings_env):
    chart = settings_env.chart_dir / "demo.png"
    chart.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 100)
    resp = client.get("/charts/demo.png")
    assert resp.status_code == 200
    assert resp.content.startswith(b"\x89PNG")


def test_访问不存在的图表404(client):
    assert client.get("/charts/不存在.png").status_code == 404
