"""会话文件增量落盘测试（审查 R8-1）：clear 编辑记录 + 重放一致性。"""
from typing import TypedDict

import pytest

from svtagent import (
    Agent,
    FakeModel,
    Message,
    Session,
    text_response,
    tool_call_response,
)
from svtagent.compaction import clear_tool_results_with_edits
from svtagent.types import ImageBlock, ToolResultBlock, ToolUseBlock

BIG = "内容" * 3000   # ~12K 字符（UTF-8），超过 CLEAR_MIN_CHARS


class _Edit(TypedDict):
    mi: int
    bi: int
    content: str
    drop_images: bool


def test_edits_roundtrip():
    """clear 产生编辑记录；按记录重放能复现占位符与配图省略。"""
    msgs = [
        Message("user", [ToolResultBlock("c1", BIG, is_error=False),
                         ImageBlock("/tmp/c1.png")]),
        Message("assistant", [ToolUseBlock("t1", "bash", {"command": "x"})]),
        Message("user", [ToolResultBlock("c2", "短结果", is_error=False)]),
    ]
    cleared, freed, edits = clear_tool_results_with_edits(msgs, keep_from=3, spill_dir=None)
    assert cleared == 1 and freed > 0
    e = edits[0]
    assert e["mi"] == 0 and e["bi"] == 0 and e["drop_images"] is True
    assert e["content"].startswith("[工具结果已清除")
    # 应用编辑：替换 block 内容 + 删除紧邻配图（重放方逻辑）
    m = msgs[e["mi"]]
    m.content[e["bi"]].content = e["content"]
    if e["drop_images"] and e["bi"] + 1 < len(m.content) \
            and isinstance(m.content[e["bi"] + 1], ImageBlock):
        del m.content[e["bi"] + 1]
    assert m.content[0].content.startswith("[工具结果已清除")
    assert len(m.content) == 1                     # 配图已省略


def test_record_clear_replay(tmp_path):
    """挂 session 时 record_clear 增量落盘；load 重放后与内存历史一致。"""
    session = Session.create(tmp_path, "inc")
    agent = Agent(
        FakeModel([
            tool_call_response(("big", {})),
            text_response("完成"),
        ]),
        tools=[], workdir=tmp_path, session=session, permission_mode="allow_all")
    # 预置一条大号工具结果
    session.append(Message("user", [ToolResultBlock("c1", BIG, is_error=False),
                                    ImageBlock("/tmp/c1.png")]))
    agent.messages = list(session.load())

    cleared, freed, edits = clear_tool_results_with_edits(agent.messages, keep_from=1,
                                                          spill_dir=None)
    assert cleared == 1 and freed > 0
    session.record_clear(edits)

    # 重新 load：重放原始行 → clear 记录 → 与内存历史一致
    reloaded = Session.resume(session.path).load()
    def contents(msgs):
        return [
            [getattr(b, "content", getattr(b, "text", None)) for b in
             ([] if isinstance(m.content, str) else m.blocks)]
            for m in msgs
        ]
    assert contents(reloaded) == contents(agent.messages)


def test_multi_edit_same_message_replays_like_memory(tmp_path):
    """B-6：同一条消息里有两组「清除结果 + 删配图」时，重放与内存一致
    （降序应用；此前升序在删除块后 bi 偏移、占位被写到 ImageBlock 上）。"""
    from svtagent import Session
    from svtagent.types import ImageBlock, Message, ToolResultBlock

    wd = tmp_path / "wd"
    wd.mkdir()
    session = Session.create(wd / "sessions")
    img = ImageBlock(path=str(tmp_path / "x.png"))
    tool_res_msg = Message("user", [
        ToolResultBlock("call_1", "原始结果一"),
        img,
        ToolResultBlock("call_2", "原始结果二"),
    ])
    for m in (Message("user", "任务"), Message("assistant", "好"), tool_res_msg):
        session.append(m)

    # 与内存侧 clear_old_results 相同的两条编辑（mi=2：bi=0 带删配图、bi=2）
    edits: list[_Edit] = [
        {"mi": 2, "bi": 2, "content": "[已清除，节省 5 字符]", "drop_images": False},
        {"mi": 2, "bi": 0, "content": "[已清除，节省 5 字符]", "drop_images": True},
    ]
    session.record_clear([dict(edit) for edit in edits])

    # 内存端等价操作：按降序应用（clear_old_results 的顺序）
    blocks = tool_res_msg.content
    assert isinstance(blocks, list)
    for e in sorted(edits, key=lambda x: -x["bi"]):
        block = blocks[e["bi"]]
        assert isinstance(block, ToolResultBlock)
        block.content = e["content"]
        if e.get("drop_images"):
            del blocks[e["bi"] + 1]

    replayed = Session(session.path).load()
    replay_msg = [m for m in replayed if not isinstance(m.content, str)][-1]
    assert replay_msg.content == blocks, f"重放与内存分叉:\n内存={blocks}\n重放={replay_msg.content}"
    assert len(replay_msg.content) == 2   # 两个占位；配图随 bi=0 的 drop_images 删除

    # 守卫：bi 指向 ImageBlock 时不写占位（此前占位被写到 .content 属性上）
    session.record_clear([{"mi": 2, "bi": 1, "content": "不该出现在配图上", "drop_images": False}])
    replay2 = Session(session.path).load()
    msg2 = [m for m in replay2 if not isinstance(m.content, str)][-1]
    imgs = [b for b in msg2.content if hasattr(b, "path")]
    assert imgs == []   # 配图在上一步已删，这条编辑因越界/类型不符被跳过


def test_backend_without_record_clear_raises(tmp_path, monkeypatch):
    """NV-4 K4 反向锁定：会话后端缺 record_clear 不再静默回退——AttributeError。"""
    backend = Session.create(tmp_path)
    backend.append(Message("user", [ToolResultBlock("c1", BIG)]))
    backend.append(Message.assistant("完成"))
    backend.append(Message.user("新任务"))
    # 在实际后端上模拟旧接口，验证 Agent 本身没有吞掉缺少方法的错误。
    monkeypatch.delattr(Session, "record_clear")
    agent = Agent(FakeModel([]), tools=[], workdir=tmp_path, session=backend, keep_recent=1)
    cleared, _, _ = clear_tool_results_with_edits(backend.load(), keep_from=1)
    assert cleared >= 1
    with pytest.raises(AttributeError, match="record_clear"):
        agent.clear_old_results()


@pytest.mark.parametrize("compact", [False, True])
def test_clear_drops_all_adjacent_images_and_preserves_other_groups(tmp_path, compact):
    from svtagent.types import TextBlock

    session = Session.create(tmp_path)
    history = [Message.user("go"), Message("user", [
        ToolResultBlock("a", BIG, execution="executed", marker_span=(40, 90)),
        ImageBlock("a1"), ImageBlock("a2"),
        ToolResultBlock("b", "short"), ImageBlock("b1"), ImageBlock("b2"),
        ToolResultBlock("c", BIG, is_error=True), ImageBlock("error"),
        ToolResultBlock("d", BIG), ImageBlock("d1"), ImageBlock("d2"), ImageBlock("d3"),
        TextBlock("keep"), ImageBlock("user"),
    ])]
    if compact:
        session.record_compact(history)
    else:
        for msg in history:
            session.append(msg)
    count, _, edits = clear_tool_results_with_edits(history, keep_from=2)
    assert count == 2
    session.record_clear(edits)
    for _ in range(2):
        restored = Session.resume(session.path).load()
        assert restored == history
        assert [b.path for b in restored[-1].blocks if isinstance(b, ImageBlock)] == [
            "b1", "b2", "error", "user"]
        assert clear_tool_results_with_edits(restored, keep_from=2)[0] == 0
