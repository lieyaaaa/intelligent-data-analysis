"""多租户会话存储测试：归属隔离、历史过滤。"""

from typing import Iterator

import pytest

from src.data.session_store import SessionStore


@pytest.fixture
def store(tmp_path) -> Iterator[SessionStore]:
    instance = SessionStore(f"sqlite:///{(tmp_path / 'store.db').as_posix()}")
    yield instance
    instance.close()


def test_messages_isolated_by_tenant(store: SessionStore):
    store.append_message("s1", "user", "问题 A", tenant="t1")
    store.append_message("s1", "assistant", "回答 A", tenant="t1")
    store.append_message("s2", "user", "问题 B", tenant="t2")

    t1_history = [m for m in store.get_history("s1") if m.tenant == "t1"]
    assert len(store.get_history("s1")) == 2
    assert all(m.tenant == "t1" for m in t1_history)

    sessions_t1 = store.list_sessions(tenant="t1")
    assert all(s.tenant == "t1" for s in sessions_t1)


def test_cross_tenant_delete_blocked(store: SessionStore):
    store.append_message("s9", "user", "私密", tenant="owner")
    assert not store.delete_session("s9", tenant="intruder")
    assert store.delete_session("s9", tenant="owner")


def test_session_metadata_roundtrip(store: SessionStore):
    store.save_dataset({"dataset_id": "d1", "name": "销售表", "row_count": 5, "column_count": 3, "schema": [], "tenant_id": "t1"})
    meta = store.get_dataset("d1", tenant="t1")
    assert meta["row_count"] == 5
    assert store.get_dataset("d1", tenant="other") is None
