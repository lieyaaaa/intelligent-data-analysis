"""记忆窗口口径测试：窗口按轮计。"""

from src.agent.memory import ConversationMemory


def test_window_counts_rounds_not_messages():
    memory = ConversationMemory(window_size=2)
    for i in range(4):
        memory.append("user", f"u{i}")
        memory.append("assistant", f"a{i}")
    recent = memory.recent()
    assert len(recent) == 4  # 2 轮 × 2 条


def test_render_includes_summary_and_recent():
    memory = ConversationMemory(window_size=1, summary="历史口径：净收入扣除退货")
    memory.append("user", "最新问题")
    text = memory.render()
    assert "历史口径" in text
    assert "最新问题" in text
