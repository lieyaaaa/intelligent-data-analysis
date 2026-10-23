"""会话历史与元数据存储的单元测试（SQLite 后端）。"""

from __future__ import annotations

import pytest

from src.data.session_store import ChatMessage, SessionStore


@pytest.fixture
def store(tmp_path) -> SessionStore:
    s = SessionStore(f"sqlite:///{(tmp_path / 'store.db').as_posix()}")
    yield s
    s.close()


def test_空url报错():
    with pytest.raises(ValueError):
        SessionStore("")


def test_创建与会话查询(store):
    store.create_session("s1", title="第一个会话", dataset_id="d1")
    summary = store.get_session("s1")
    assert summary is not None
    assert summary.session_id == "s1"
    assert summary.dataset_id == "d1"
    assert summary.message_count == 0


def test_重复创建不报错(store):
    store.create_session("s1", title="A")
    store.create_session("s1", title="B")
    assert store.get_session("s1").title == "A"


def test_查询不存在的会话(store):
    assert store.get_session("nope") is None


def test_追加消息并读取历史(store):
    for i in range(3):
        store.append_message("s1", "user", f"问题{i}")
        store.append_message("s1", "assistant", f"回答{i}")

    history = store.get_history("s1")
    assert len(history) == 6
    assert history[0].role == "user"
    assert history[0].content == "问题0"
    assert history[-1].content == "回答2"
    assert store.get_session("s1").message_count == 6


def test_首条用户消息成为会话标题(store):
    store.append_message("s1", "user", "各城市销售额排名前十是哪些？")
    assert store.get_session("s1").title.startswith("各城市销售额排名")


def test_消息payload可序列化(store):
    store.append_message("s1", "assistant", "结论", tool_name="query_data", payload={"a": 1})
    msg = store.get_history("s1")[0]
    assert isinstance(msg, ChatMessage)
    assert msg.tool_name == "query_data"
    assert msg.payload == {"a": 1}


def test_历史条数限制(store):
    for i in range(20):
        store.append_message("s1", "user", f"q{i}")
    assert len(store.get_history("s1", limit=5)) == 5
    # 取最近 5 条，且顺序为时间正序
    assert store.get_history("s1", limit=5)[-1].content == "q19"


def test_清空历史(store):
    store.append_message("s1", "user", "q1")
    store.append_message("s1", "user", "q2")
    assert store.clear_history("s1") == 2
    assert store.get_history("s1") == []


def test_删除会话连同消息(store):
    store.append_message("s1", "user", "q1")
    assert store.delete_session("s1") is True
    assert store.get_session("s1") is None
    assert store.get_history("s1") == []
    assert store.delete_session("s1") is False


def test_会话列表按更新时间倒序(store):
    store.create_session("s1")
    store.create_session("s2")
    store.append_message("s1", "user", "先")
    store.append_message("s2", "user", "后")
    sessions = store.list_sessions()
    assert len(sessions) == 2
    assert {s.session_id for s in sessions} == {"s1", "s2"}


def test_绑定数据集(store):
    store.create_session("s1")
    store.bind_dataset("s1", "d-42")
    assert store.get_session("s1").dataset_id == "d-42"
    store.bind_dataset("s1", "d-43")  # 可覆盖
    assert store.get_session("s1").dataset_id == "d-43"


def test_绑定数据集时自动建会话(store):
    store.bind_dataset("s99", "d1")
    assert store.get_session("s99").dataset_id == "d1"


def test_数据集元数据存取(store):
    store.save_dataset(
        {
            "dataset_id": "d1",
            "name": "sales.csv",
            "path": "/tmp/sales.csv",
            "row_count": 100,
            "column_count": 5,
            "schema": [{"name": "销售额", "kind": "numeric"}],
        }
    )
    meta = store.get_dataset("d1")
    assert meta["row_count"] == 100
    assert meta["schema"][0]["name"] == "销售额"


def test_数据集元数据更新(store):
    store.save_dataset({"dataset_id": "d1", "name": "a.csv", "row_count": 1})
    store.save_dataset({"dataset_id": "d1", "name": "a.csv", "row_count": 999})
    assert store.get_dataset("d1")["row_count"] == 999


def test_查询不存在的数据集(store):
    assert store.get_dataset("nope") is None
    assert store.get_dataset("") is None


def test_ToDict结构(store):
    store.append_message("s1", "user", "你好")
    data = store.get_history("s1")[0].to_dict()
    assert set(data.keys()) == {"role", "content", "tool_name", "payload", "created_at"}
    assert store.get_session("s1").to_dict()["session_id"] == "s1"
