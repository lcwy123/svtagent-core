"""会话持久化测试：JSONL 往返、resume 续跑、latest 定位。"""
import asyncio
import json
import os

import pytest

from svtagent import (
    Agent,
    FakeModel,
    Message,
    Session,
    TextBlock,
    ToolResult,
    ToolUseBlock,
    text_response,
)
from svtagent.tools.builtin import default_tools
from svtagent.types import RawBlock, ToolResultBlock, message_from_dict, message_to_dict


def test_message_roundtrip_all_block_types():
    m = Message("assistant", [
        TextBlock("你好"),
        ToolUseBlock("c1", "read_file", {"path": "x"}),
        RawBlock({"type": "thinking", "thinking": "思考", "signature": "sig"}),
    ])
    restored = message_from_dict(message_to_dict(m))
    assert restored.text == "你好"
    call, raw = restored.blocks[1:]
    assert isinstance(call, ToolUseBlock) and call.name == "read_file"
    assert isinstance(raw, RawBlock) and raw.data["signature"] == "sig"

    m2 = Message.tool_results([ToolResult("c1", "内容", is_error=True)])
    r2 = message_from_dict(message_to_dict(m2))
    result = r2.blocks[0]
    assert isinstance(result, ToolResultBlock) and result.call_id == "c1" and result.is_error


def test_session_roundtrip(tmp_path):
    s = Session.create(tmp_path, "s1")
    s.append(Message.user("hello"))
    s.append(Message.assistant("hi there"))
    s.append(Message.tool_results([ToolResult("c1", "结果", is_error=True)]))
    s.append(Message("assistant", [RawBlock({"type": "thinking", "signature": "sig"})]))

    loaded = Session.resume(s.path).load()
    assert len(loaded) == 4
    assert loaded[0].text == "hello"
    result, raw = loaded[2].blocks[0], loaded[3].blocks[0]
    assert isinstance(result, ToolResultBlock) and result.is_error
    assert isinstance(raw, RawBlock) and raw.data["signature"] == "sig"


def test_only_replay_adjacent_marked_retry_once(tmp_path):
    session = Session.create(tmp_path)
    for text, retry in [("a", False), ("a", False), ("a", True), ("b", True), ("b", True)]:
        session.append(Message.user(text), retry_input=retry)
    assert len(session.path.read_text().splitlines()) == 5
    assert [m.text for m in session.load()] == ["a", "a", "b"]


def test_session_resume_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        Session.resume(tmp_path / "nope.jsonl")


def test_agent_resume_continues_history(tmp_path):
    s = Session.create(tmp_path, "r1")
    s.append(Message.user("早上的任务"))
    s.append(Message.assistant("已完成"))

    model = FakeModel([text_response("继续完成")])
    agent = Agent(
        model,
        default_tools(workdir=tmp_path),
        session=Session.resume(s.path),
        permission_mode="allow_all",
    )
    asyncio.run(agent.run("接着来"))

    assert model.calls[0]["messages"][0].text == "早上的任务"  # 历史进入下一轮请求
    assert len(agent.messages) == 4  # 2 条旧 + 新 user + 新 assistant
    assert Session.resume(s.path).load()[-1].text == "继续完成"  # 新消息落盘


def test_latest_session(tmp_path):
    a = Session.create(tmp_path, "aaa")
    a.append(Message.user("x"))
    os.utime(a.path, (1, 1))  # 人为变旧
    b = Session.create(tmp_path, "bbb")
    b.append(Message.user("y"))
    latest = Session.latest(tmp_path)
    assert latest is not None and latest.id == "bbb"


def test_load_tolerates_truncated_tail_line(tmp_path):
    """崩溃可能把最后一行写了一半：丢尾行保整个会话，中段损坏照常抛出。"""
    s = Session.create(tmp_path, "t1")
    s.append(Message.user("完好的第一条"))
    s.append(Message.assistant("完好的第二条"))
    with s.path.open("a", encoding="utf-8") as f:
        f.write('{"role": "assistant", "content": [{"type": "text", "te')  # 截断尾行

    with pytest.warns(UserWarning, match="末行损坏"):
        loaded = Session.resume(s.path).load()
    assert [m.text for m in loaded] == ["完好的第一条", "完好的第二条"]


def test_load_still_raises_on_midfile_corruption(tmp_path):
    s = Session.create(tmp_path, "t2")
    s.append(Message.user("好行"))
    with s.path.open("a", encoding="utf-8") as f:
        f.write("{这不是JSON}\n")
    s.append(Message.assistant("尾行完好"))

    with pytest.raises(json.JSONDecodeError):
        Session.resume(s.path).load()


@pytest.mark.parametrize("repair", [False, True])
def test_compact_does_not_mask_bad_earlier_lines(tmp_path, repair):
    session = Session.create(tmp_path)
    session.append(Message.user("old"))
    with session.path.open("ab") as f:
        f.write(b'{"bad":\n  \n')
    session.record_compact([Message.user("latest")])
    original = session.path.read_bytes()
    with pytest.raises(json.JSONDecodeError):
        session.load(repair_tail=repair)
    assert session.path.read_bytes() == original


def test_compact_replay_skips_materializing_old_history(tmp_path, monkeypatch):
    import svtagent.session as storage

    session = Session.create(tmp_path)
    session.append(Message.user("old"))
    session.record_compact([Message.user("earlier")])
    session.append(Message.user("intermediate"))
    session.record_compact([Message.user("latest")])
    session.append(Message.assistant("reply"))
    expected = [Message.user("latest"), Message.assistant("reply")]
    seen = []

    def track(row):
        msg = message_from_dict(row)
        seen.append(msg)
        return msg

    monkeypatch.setattr(storage, "message_from_dict", track)
    assert session.load() == expected
    assert seen == expected


# ---------------------------------------------------------------- B-4：半行截断

def test_torn_tail_is_truncated_on_load(tmp_path):
    """崩溃留下的半行：load 时丢掉并把文件截到最后一个完整行（B-4）。"""
    import warnings as _w

    from svtagent import Session

    p = tmp_path / "s.jsonl"
    good = '{"role": "user", "content": "完好的第一条"}\n'
    torn = '{"role": "user", "content": "半'    # 截断的半行（无换行）
    p.write_text(good + torn, encoding="utf-8")
    s = Session(p)
    with _w.catch_warnings(record=True):
        msgs = s.load()
    assert [m.content for m in msgs] == ["完好的第一条"]
    assert p.read_text(encoding="utf-8") == good, "文件未被截断，残尾仍在"


def test_append_after_torn_tail_keeps_file_loadable(tmp_path):
    """半行之后照常追加：第二次 load 仍能完整读出（B-4 核心回归——
    此前半行与新记录粘行，load#2 即 JSONDecodeError）。"""
    import warnings as _w

    from svtagent import Session
    from svtagent.types import Message

    p = tmp_path / "s.jsonl"
    p.write_text('{"role": "user", "content": "第一条"}\n{"role": "use', encoding="utf-8")
    s = Session(p)
    with _w.catch_warnings(record=True):
        s.load()
    s.append(Message.user("继续"))
    s.append(Message.assistant("重启后的回复"))
    msgs = Session(p).load()      # 第二次加载（旧实现此处炸）
    assert [m.content for m in msgs] == ["第一条", "继续", "重启后的回复"]


def test_readonly_history_keeps_unfinished_tail(tmp_path):
    session = Session.create(tmp_path)
    session.append(Message.user("已保存"))
    with session.path.open("ab") as f:
        f.write(b'{"role":"user", "content":')
    before = session.path.read_bytes()
    assert session.load(repair_tail=False) == [Message.user("已保存")]
    assert session.path.read_bytes() == before


def test_record_boundaries_are_jsonl_newlines_only(tmp_path):
    session = Session.create(tmp_path)
    text = "第一段\u2028换行\u2029下一段\x85末尾"
    session.append(Message.user(text))
    session.record_compact([Message.assistant(text)])
    session.append(Message.tool_results([ToolResult("c1", text)]))
    messages = session.load()
    assert messages[0].text == text
    result = messages[1].blocks[0]
    assert isinstance(result, ToolResultBlock) and result.content == text


def test_valid_unterminated_record_survives_repeated_load_and_append(tmp_path):
    session = Session.create(tmp_path)
    session.append(Message.user("最后一条"))
    session.path.write_bytes(session.path.read_bytes().rstrip(b"\n"))
    for repair in (False, True, True):
        assert session.load(repair_tail=repair) == [Message.user("最后一条")]
    session.append(Message.assistant("收到"))
    assert [m.text for m in session.load()] == ["最后一条", "收到"]


@pytest.mark.parametrize("tail", [b'{"role": "us', b'{"content": "\xe4\xb8', b'{"role":\n\n'])
def test_bad_tail_repaired_once_without_rewriting_good_history(tmp_path, tail):
    session = Session.create(tmp_path)
    session.append(Message.user("保留"))
    good = session.path.read_bytes()
    session.path.write_bytes(good + tail)
    with pytest.warns(UserWarning, match="末行损坏"):
        assert session.load() == [Message.user("保留")]
    assert session.path.read_bytes() == good
    session.append(Message.assistant("继续"))
    assert [m.text for m in session.load()] == ["保留", "继续"]


def test_append_to_interrupted_file_without_loading(tmp_path):
    session = Session.create(tmp_path)
    session.append(Message.user("保留"))
    with session.path.open("ab") as stream:
        stream.write(b'{"content": "')
    with pytest.warns(UserWarning, match="末行损坏"):
        Session.resume(session.path).append(Message.assistant("恢复"))
    assert [m.text for m in session.load()] == ["保留", "恢复"]


def test_auto_session_concurrent_creation(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    def write(i):
        session = Session.create(tmp_path)
        session.append(Message.user(str(i)))
        return session

    with ThreadPoolExecutor(max_workers=8) as pool:
        sessions = list(pool.map(write, range(200)))
    assert len({s.id for s in sessions}) == 200
    for i, s in enumerate(sessions):
        assert Session.resume(s.path).load() == [Message.user(str(i))]


def test_auto_session_reserves_filename_and_retries_collision(tmp_path, monkeypatch):
    import svtagent.session as storage

    first = Session.create(tmp_path, "old")
    first.append(Message.user("keep"))
    names = iter(["old", "new", "new", "next"])
    monkeypatch.setattr(storage, "_new_id", lambda: next(names))
    second = Session.create(tmp_path)
    third = Session.create(tmp_path)
    assert (second.id, third.id) == ("new", "next")
    latest = Session.latest(tmp_path)
    assert latest is not None and latest.id == "old"
    assert first.load() == [Message.user("keep")]


def _create_sessions_in_process(directory):
    return [Session.create(directory).id for _ in range(30)]


def test_auto_session_processes_do_not_share_files(tmp_path):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as pool:
        batches = pool.map(_create_sessions_in_process, [tmp_path] * 3)
        ids = [name for batch in batches for name in batch]
    assert len(set(ids)) == len(list(tmp_path.glob("*.jsonl"))) == 90
    assert Session.latest(tmp_path) is None


def test_checkpoint_order_images_and_completed_batch(tmp_path):
    session = Session.create(tmp_path)
    session.append(Message("assistant", [ToolUseBlock("a", "first", {}),
                                         ToolUseBlock("b", "second", {})]))
    first = ToolResult("a", "saved", images=["one.png", "two.png"])
    second = ToolResult("b", "failed", is_error=True)
    session.record_tool_progress(1, Message.tool_results([second]))
    session.record_tool_progress(0, Message.tool_results([first]))
    expected = Message.tool_results([first, second])
    assert session.load()[1:] == [expected]
    with session.path.open("ab") as f:
        f.write(b'{"role":"user","content":')
    assert session.load(repair_tail=False)[1:] == [expected]
    with pytest.warns(UserWarning, match="末行损坏"):
        session.append(expected)
    assert session.load()[1:] == [expected]
