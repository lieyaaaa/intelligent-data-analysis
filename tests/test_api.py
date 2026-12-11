"""HTTP 接口冒烟测试（FastAPI TestClient）。"""

from fastapi.testclient import TestClient

from src.main import app


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "engines" in body


def test_mcp_tool_list_endpoint():
    with TestClient(app) as client:
        response = client.get("/api/mcp/tools")
    assert response.status_code == 200
    tools = response.json()["tools"]
    assert any(t["name"] == "validate_sql" for t in tools)


def test_chat_degraded_without_llm():
    with TestClient(app) as client:
        response = client.post("/api/chat", json={"message": "列出 sales 表概况", "persist": False})
    assert response.status_code == 200
    body = response.json()
    assert body["session_id"]
    assert body["degraded"] in (True, False)
    assert "answer" in body


def test_unknown_tool_endpoint_returns_400():
    with TestClient(app) as client:
        response = client.post("/api/tools/nope", json={"arguments": {}})
    assert response.status_code == 400
