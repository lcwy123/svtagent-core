"""权限钩子等调用方代码抛意外异常时的收敛守卫（审查 R3-3）。

「一切错误收敛为 is_error 回喂、永不打断循环」此前有一个漏出口：工具执行
管线之外的调用方代码（permission_hook / ask_handler）抛异常会直接炸掉
run() 并留下悬空 tool_use。现在统一收敛。
"""
import asyncio

from svtagent import Agent, FakeModel, text_response, tool_call_response
from svtagent.types import ToolResult, ToolResultBlock


def test_permission_hook_crash_converges_to_error_result(tmp_path):
    def broken_hook(tool, args):
        raise RuntimeError("权限钩子实现有 bug")

    model = FakeModel([
        tool_call_response(("read_file", {"path": "a.txt"})),
        text_response("钩子炸了，我不继续了"),
    ])
    agent = Agent(model, tools=None, workdir=tmp_path, permission_hook=broken_hook)
    result = asyncio.run(agent.run("读个文件"))

    assert result.stop_reason == "end_turn"  # 循环没被打断
    results = [b for m in agent.messages if m.role == "user" and not isinstance(m.content, str)
               for b in m.blocks if isinstance(b, ToolResultBlock)]
    assert len(results) == 1 and results[0].is_error
    assert "工具执行异常" in results[0].content and "权限钩子实现有 bug" in results[0].content
    # 历史无悬空：assistant 的 tool_use 有配对结果
    tool_uses = [b for m in agent.messages if m.role == "assistant"
                 for b in m.blocks if hasattr(b, "id") and hasattr(b, "name")]
    assert tool_uses and tool_uses[0].id           # 有 id 即可（FakeModel 全局唯一，D-6）


def test_timed_out_write_is_unknown_and_not_replayed(tmp_path, monkeypatch):
    """write_file 的协程超时后，已在写入的线程不受取消信号控制。"""
    import threading

    from svtagent import Session
    from svtagent.evals import from_session
    from svtagent.tools.builtin import fs

    started, release = threading.Event(), threading.Event()
    write = fs.atomic_write_confined
    commits = []

    def delayed_write(*args, **kwargs):
        started.set()
        assert release.wait(5)
        write(*args, **kwargs)
        commits.append(True)

    monkeypatch.setattr(fs, "atomic_write_confined", delayed_write)
    writer = fs.write_file_tool(tmp_path)
    writer.timeout = 0.2
    session = Session.create(tmp_path)
    model = FakeModel([
        tool_call_response(("write_file", {"path": "out.txt", "content": "ok"})),
        text_response("stop"),
    ])
    agent = Agent(model, [writer], workdir=tmp_path, session=session, permission_mode="allow_all")
    results = []
    agent.on("tool_result", lambda event: results.append(event.data["result"]))

    async def run():
        try:
            await agent.run("write")
            assert started.is_set() and not (tmp_path / "out.txt").exists()
            emitted = results[0]
            sent = model.calls[1]["messages"][2].blocks[0]
            stored = session.load()[2].blocks[0]
            assert isinstance(emitted, ToolResult)
            assert isinstance(sent, ToolResultBlock) and isinstance(stored, ToolResultBlock)
            for block in (emitted, sent, stored):
                assert block.is_error and block.execution == "unknown"
                assert "先核实" in block.content and "已中止" not in block.content
        finally:
            release.set()

    asyncio.run(run())  # 关闭事件循环时等待写线程结束。
    assert (tmp_path / "out.txt").read_text() == "ok"
    case = from_session(session.path, grade=lambda ctx: True, replay_mode="verified")
    replay = Agent(case.model_factory(), [writer], workdir=tmp_path, permission_mode="allow_all")
    asyncio.run(replay.run(case.task))
    recorded = replay.messages[2].blocks[0]
    assert isinstance(recorded, ToolResultBlock) and recorded.execution == "recorded"
    assert commits == [True]


def test_cancellable_read_timeout_confirms_cleanup(tmp_path):
    from svtagent import tool

    stopped = []

    @tool(risk="read_only", cancel_safe=True, timeout=0.02)
    async def read() -> str:
        try:
            await asyncio.Event().wait()
            return "finished"
        finally:
            stopped.append(True)

    model = FakeModel([tool_call_response(("read", {})), text_response("done")])
    agent = Agent(model, [read], workdir=tmp_path)
    asyncio.run(agent.run("read"))
    result = agent.messages[2].blocks[0]
    assert isinstance(result, ToolResultBlock)
    assert stopped == [True] and result.is_error and result.execution == "executed"
    assert "已中止" in result.content


def test_hook_crash_keeps_sibling_results(tmp_path):
    """同批多调用、钩子只对其中一个炸：该调用收敛为错误，兄弟调用的结果保留。"""
    calls = {"n": 0}

    def flaky_hook(tool, args):
        calls["n"] += 1
        if calls["n"] == 2:
            raise ValueError("第二个调用的钩子炸了")
        from svtagent.permissions import Allow

        return Allow()

    (tmp_path / "a.txt").write_text("AAA", encoding="utf-8")
    (tmp_path / "b.txt").write_text("BBB", encoding="utf-8")
    model = FakeModel([
        tool_call_response(("read_file", {"path": "a.txt"}),
                           ("read_file", {"path": "b.txt"})),
        text_response("完成"),
    ])
    agent = Agent(model, tools=None, workdir=tmp_path, permission_hook=flaky_hook)
    asyncio.run(agent.run("读两个文件"))

    blocks = [b for m in agent.messages if m.role == "user" and not isinstance(m.content, str)
              for b in m.blocks if isinstance(b, ToolResultBlock)]
    assert len(blocks) == 2
    by_order = blocks if blocks[0].is_error is False else blocks[::-1]
    assert not by_order[0].is_error               # 第一个调用正常
    assert by_order[1].is_error and "ValueError" in by_order[1].content


# ---------------------------------------------------------------- B-3：权限三处

def _agent_with_hook(tmp_path, hook):
    from svtagent import Agent, FakeModel, text_response, tool_call_response
    from svtagent.tools.base import tool as _tool

    @_tool(name="deploy", risk="dangerous")
    async def deploy(target: str) -> str:
        """危险操作。"""
        return f"deployed to {target}"

    model = FakeModel([tool_call_response(("deploy", {"target": "prod"})),
                       text_response("done")])
    return Agent(model, tools=[deploy], workdir=str(tmp_path), permission_hook=hook)


def test_hook_invalid_verdicts_never_execute(tmp_path):
    """钩子返回非裁决值一律拒绝（D3/B-3）：此前 None/类对象/False/"deny"
    全部落到执行——分支漏写 return 即静默放行 dangerous 工具。"""
    import asyncio

    from svtagent import Allow
    from svtagent.permissions import Deny

    for label, verdict in [
        ("None", None),
        ("class Suspend", type("S", (), {})()),
        ("False", False),
        ("str deny", "deny"),
        ("Deny class (not instance)", Deny),
    ]:
        def hook(t, a, _v=verdict):
            return _v

        agent = _agent_with_hook(tmp_path, hook)
        r = asyncio.run(agent.run("部署"))
        assert r.stop_reason == "end_turn"
        blocks = [b for m in agent.messages if getattr(m, "role", "") == "user"
                  for b in getattr(m, "blocks", [])
                  if getattr(b, "call_id", None)]
        assert blocks and blocks[0].is_error, f"{label} 放行了危险工具: {blocks}"
        assert "权限钩子返回值非法" in blocks[0].content or "拒绝" in blocks[0].content
        assert agent.messages[-1].role == "assistant"

    # 正常裁决不受影响：工具真实执行（结果非错误、含实际输出）
    agent = _agent_with_hook(tmp_path, lambda t, a: Allow())
    r = asyncio.run(agent.run("部署"))
    assert r.stop_reason == "end_turn"
    blocks = [b for m in agent.messages if getattr(m, "role", "") == "user"
              for b in getattr(m, "blocks", [])
              if getattr(b, "call_id", None)]
    assert blocks and not blocks[0].is_error
    assert "deployed to prod" in blocks[0].content


def test_permission_mode_typo_rejected(tmp_path):
    """permission_mode 拼写错误构造即报错（B-3）：此前 readonly 静默按
    default 处理、写工具照常放行。"""
    import pytest as _pytest

    from svtagent import Agent, FakeModel, text_response

    for bad in ("readonly", "read-only", "READ_ONLY", ""):
        with _pytest.raises(ValueError, match="permission_mode 非法"):
            Agent(FakeModel([text_response("x")]), tools=[], workdir=str(tmp_path),
                  permission_mode=bad)


def test_structured_output_rejects_final_answer_clash(tmp_path):
    """注册表已有 final_answer 工具时启用结构化输出：构造报错，不再劫持。"""
    import pytest as _pytest
    from pydantic import BaseModel

    from svtagent import Agent, FakeModel, text_response
    from svtagent.tools.base import tool as _tool

    @_tool(name="final_answer")
    async def final_answer(x: str) -> str:
        """用户自己的同名工具。"""
        return x

    class Out(BaseModel):
        x: str

    agent = Agent(FakeModel([text_response("x")]), tools=[final_answer],
                  workdir=str(tmp_path), permission_mode="allow_all")
    with _pytest.raises(ValueError, match="final_answer"):
        asyncio.run(agent.run("x", output_schema=Out))
