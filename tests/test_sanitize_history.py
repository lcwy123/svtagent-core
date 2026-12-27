"""历史消毒测试（审查 R3-1）：悬空 tool_use 的修复。

崩溃/中断留下的「assistant 带 tool_use、tool_result 没写」半截历史，
发给 provider 会因配对不完整直接 400——run 入口自动修复任何位置的悬空调用。
"""
import asyncio

from svtagent import (
    Agent,
    FakeModel,
    Message,
    Session,
    text_response,
    tool_call_response,
)
from svtagent.permissions import Allow, Suspend
from svtagent.types import Block, ImageBlock, ToolResultBlock, ToolUseBlock


def _result(block: Block) -> ToolResultBlock:
    assert isinstance(block, ToolResultBlock)
    return block


def _result_blocks(agent):
    return {
        b.call_id: b
        for m in agent.messages
        if m.role == "user" and not isinstance(m.content, str)
        for b in m.blocks
        if isinstance(b, ToolResultBlock)
    }


def test_end_dangling_repaired_before_run(tmp_path):
    """历史末条 assistant 带悬空 tool_use：run 前补合成结果，模型看到配对历史。"""
    model = FakeModel([text_response("续上了")])
    agent = Agent(model, tools=[], workdir=tmp_path, permission_mode="allow_all")
    agent.messages = [
        Message.user("跑个长命令"),
        Message("assistant", [ToolUseBlock("call_1", "bash", {"command": "sleep 999"})]),
    ]
    result = asyncio.run(agent.run("继续"))

    assert result.stop_reason == "end_turn"
    results = _result_blocks(agent)
    assert "call_1" in results and results["call_1"].is_error
    assert "执行结果未知" in results["call_1"].content
    assert "未执行" not in results["call_1"].content
    # 模型第一轮请求看到 4 条消息：user / assistant(tool_use) / 修复结果 / 新任务
    sent = model.calls[0]["messages"]
    assert len(sent) == 4
    repaired = [b for b in sent[2].blocks if isinstance(b, ToolResultBlock)]
    assert repaired and repaired[0].call_id == "call_1" and repaired[0].is_error


def test_mid_history_dangling_repaired(tmp_path):
    """中段悬空（后面还有多轮）：补配结果插进紧随的 user 消息块首。"""
    agent = Agent(FakeModel([]), tools=[], workdir=tmp_path, permission_mode="allow_all")
    agent.messages = [
        Message.user("任务"),
        Message("assistant", [ToolUseBlock("call_1", "bash", {"command": "x"})]),
        Message.user("中途说了句话"),
        Message.user("再补一句"),
    ]
    assert agent.sanitize_history("测试中断") == 1
    mid = agent.messages[2]
    first_block = mid.blocks[0]
    assert isinstance(first_block, ToolResultBlock) and first_block.call_id == "call_1"
    assert "中途说了句话" in mid.text  # 原文本保留在补配块之后


def test_no_dangling_no_snapshot_write(tmp_path):
    """无悬空：返回 0，不写 compact 重建记录（会话文件只增常规消息行）。"""
    session = Session.create(tmp_path, "s1")
    agent = Agent(FakeModel([text_response("好")]), tools=[], workdir=tmp_path,
                  session=session, permission_mode="allow_all")
    agent.messages = [
        Message.user("任务"),
        Message.assistant("已完成"),
    ]
    assert agent.sanitize_history("测试") == 0
    assert asyncio.run(agent.run("再跑")).stop_reason == "end_turn"
    content = session.path.read_text(encoding="utf-8")
    assert '"type": "compact"' not in content


def test_sanitized_history_persisted(tmp_path):
    """有悬空且挂了 session：修复后的全量历史以 compact 记录落盘，重放一致。"""
    session = Session.create(tmp_path, "s2")
    agent = Agent(FakeModel([text_response("续上了")]), tools=[], workdir=tmp_path,
                  session=session, permission_mode="allow_all")
    agent.messages = [
        Message.user("跑个长命令"),
        Message("assistant", [ToolUseBlock("call_1", "bash", {"command": "sleep"})]),
    ]
    assert agent.sanitize_history("崩溃") == 1
    content = session.path.read_text(encoding="utf-8")
    assert '"type": "compact"' in content
    reloaded = Session.resume(session.path).load()
    assert [m.text for m in reloaded] == [m.text for m in agent.messages]


def test_resume_does_not_sanitize_pending_call(tmp_path):
    """挂起现场的待审批调用不被当成悬空：resume 正常回喂（回归守卫）。"""
    from svtagent import tool

    @tool(name="deploy", risk="dangerous")
    async def deploy(target: str) -> str:
        """部署。

        Args:
            target: 目标。
        """
        return "已部署"

    agent = Agent(
        FakeModel([
            tool_call_response(("deploy", {"target": "prod"})),
            text_response("审批后完成"),
        ]),
        tools=[deploy], workdir=tmp_path,
        permission_hook=lambda t, a: Suspend(reason="审批"),
    )
    suspended = asyncio.run(agent.run("部署"))
    assert suspended.stop_reason == "suspended"
    final = asyncio.run(agent.resume(Allow()))
    assert final.stop_reason == "end_turn"
    results = _result_blocks(agent)
    ok = [r for r in results.values() if r.is_error is False and "已部署" in r.content]
    assert ok, f"真实执行的部署结果缺失: {list(results.values())}"


def test_interrupt_retains_completed_results_and_marks_unknown(tmp_path):
    import pytest

    from svtagent import tool

    async def scenario(parallel):
        started = asyncio.Event()
        finished = asyncio.Event()

        @tool(parallel_safe=parallel, risk="read_only")
        async def done():
            finished.set()
            return "saved"

        @tool
        async def slow():
            await finished.wait()
            started.set()
            await asyncio.Event().wait()

        session = Session.create(tmp_path)
        calls: list[tuple[str, dict]] = [("done", {}), ("slow", {}), ("done", {})]
        if parallel:
            calls = [("slow", {}), ("done", {})]
        agent = Agent(FakeModel([tool_call_response(*calls), text_response("ok")]),
                      [done, slow], session=session, workdir=tmp_path, permission_mode="allow_all")
        task = asyncio.create_task(agent.run("test"))
        await asyncio.wait_for(started.wait(), 2)
        # 保留整批尚未返回时的真实落盘状态，模拟进程退出。
        snapshot = session.path.read_bytes()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert (await agent.run("continue")).text == "ok"
        assert session.load() == agent.messages
        blocks = [_result(block) for block in agent.messages[2].blocks]
        ids = []
        for call in agent.messages[1].blocks:
            assert isinstance(call, ToolUseBlock)
            ids.append(call.id)
        assert [b.call_id for b in blocks] == ids
        assert blocks[int(parallel)].content == "saved"
        assert "未知" in blocks[int(not parallel)].content
        if not parallel:
            assert "未执行" in blocks[2].content
        restored = Session.create(tmp_path)
        restored.path.write_bytes(snapshot)
        other = Agent(FakeModel([text_response("ok")]), [], session=restored, workdir=tmp_path)
        await other.run("continue")
        outcomes = _result_blocks(other)
        assert list(outcomes) == [b.call_id for b in blocks]
        assert outcomes[blocks[int(parallel)].call_id].content == "saved"
        assert "未知" in outcomes[blocks[int(not parallel)].call_id].content
        assert restored.load() == other.messages

    for parallel in (False, True):
        asyncio.run(scenario(parallel))


def test_repair_keeps_images_with_their_result(tmp_path):
    from svtagent.types import ToolResult

    agent = Agent(FakeModel([]), [], workdir=tmp_path)
    agent.messages = [
        Message("assistant", [ToolUseBlock(i, "sample", {}) for i in "abcde"]),
        Message.tool_results([ToolResult("b", "ok", images=["1.png", "2.png"]),
                              ToolResult("d", "ok")]),
    ]
    assert agent.sanitize_history("中断") == 3
    blocks = agent.messages[1].blocks
    assert [b.call_id for b in blocks if isinstance(b, ToolResultBlock)] == list("abcde")
    assert blocks[2:4] == [ImageBlock("1.png"), ImageBlock("2.png")]


def test_storage_error_during_interruption_preserves_cancellation(tmp_path):
    import pytest

    from svtagent import tool

    class Store(Session):
        def append(self, msg: Message, *, retry_input: bool = False) -> None:
            if any(isinstance(block, ToolResultBlock) for block in msg.blocks):
                raise OSError("disk full")
            super().append(msg, retry_input=retry_input)

    @tool
    async def done():
        return "saved"

    @tool
    async def stop():
        raise asyncio.CancelledError()

    session = Store.create(tmp_path)
    agent = Agent(FakeModel([tool_call_response(("done", {}), ("stop", {}))]),
                  [done, stop], workdir=tmp_path, session=session, permission_mode="allow_all")
    with pytest.raises(asyncio.CancelledError) as caught:
        asyncio.run(agent.run("test"))
    assert "disk full" in str(caught.value.__notes__)
    assert _result(agent.messages[2].blocks[0]).content == "saved"
    assert _result(session.load()[2].blocks[0]).content == "saved"


def test_repair_inserts_before_another_assistant(tmp_path):
    from svtagent.types import ToolResult

    for following in ([Message.assistant("keep")],
                      [Message("assistant", [ToolUseBlock("b", "next", {})]),
                       Message.tool_results([ToolResult("b", "ok")])]):
        s = Session.create(tmp_path)
        for msg in [Message.user("go"), Message("assistant", [ToolUseBlock("a", "first", {})]),
                    *following]:
            s.append(msg)
        agent = Agent(FakeModel([]), [], session=s, workdir=tmp_path)
        assert agent.sanitize_history("crash") == 1
        assert agent.sanitize_history("again") == 0
        assert s.load()[3:] == following
        assert s.load() == agent.messages
        assert _result(s.load()[2].blocks[0]).call_id == "a"


def test_crash_recovers_dispatched_and_unstarted_separately(tmp_path):
    import subprocess
    import sys
    code = """
import asyncio, os, sys
from svtagent import Agent, Session, FakeModel, tool_call_response, tool
from svtagent.types import ToolResult
@tool
def done():
    return ToolResult("", "saved", images=["a", "b"])
@tool
def stop():
    os._exit(17)
@tool
def later():
    os._exit(18)
s = Session.create(sys.argv[1], "batch")
model = FakeModel([tool_call_response(("done", {}), ("stop", {}), ("later", {}))])
a = Agent(model, [done, stop, later], session=s, workdir=sys.argv[1], permission_mode="allow_all")
asyncio.run(a.run("go"))
"""
    child = subprocess.run([sys.executable, "-B", "-c", code, str(tmp_path)], check=False, timeout=15)
    assert child.returncode == 17
    s = Session.resume(tmp_path / "batch.jsonl")
    a = Agent(FakeModel([text_response("done")]), [], session=s, workdir=tmp_path)
    asyncio.run(a.run("next"))
    blocks = s.load()[2].blocks
    first, second = blocks[1:3]
    assert isinstance(first, ImageBlock) and isinstance(second, ImageBlock)
    assert [_result(blocks[0]).content, first.path, second.path] == ["saved", "a", "b"]
    assert "未知" in _result(blocks[3]).content and "未执行" in _result(blocks[4]).content
    assert s.load() == a.messages


def test_cancel_pending_permission_does_not_mark_started(tmp_path):
    import pytest

    from svtagent import tool

    @tool
    def sample():
        raise AssertionError("never")

    async def hook(*args):
        raise asyncio.CancelledError()

    a = Agent(FakeModel([tool_call_response(("sample", {}), ("sample", {}))]),
              [sample], permission_hook=hook, workdir=tmp_path)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(a.run("go"))
    assert all("未执行" in _result(result).content for result in a.messages[2].blocks)


def test_crash_before_any_dispatch_persists_repair_on_second_reload(tmp_path):
    s = Session.create(tmp_path)
    s.append(Message.user("go"))
    s.append(Message("assistant", [ToolUseBlock("a", "one", {}), ToolUseBlock("b", "two", {})]))
    s.record_tool_state(None)
    a = Agent(FakeModel([text_response("ok")]), [], session=s, workdir=tmp_path)
    asyncio.run(a.run("next"))
    results = s.load()[2].blocks
    assert [_result(r).execution for r in results] == ["not_started", "not_started"]
    assert s.load() == a.messages
