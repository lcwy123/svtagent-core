"""结构化输出 × 权限挂起（审查 R3-2）：同批 final_answer 与危险调用相遇。

此前 RunSuspended 从结构化拦截分支逃出 run()：挂起现场丢失、历史留悬空
tool_use、会话报废。现在 final_answer 补合成错误结果保持配对，续跑后
模型重新提交。
"""
import asyncio

from pydantic import BaseModel

from svtagent import Agent, FakeModel, tool, tool_call_response
from svtagent.permissions import Allow, Suspend
from svtagent.types import Message, ToolResultBlock


class Answer(BaseModel):
    ok: bool


def _danger_tool():
    @tool(name="danger", risk="dangerous")
    async def danger(cmd: str) -> str:
        """危险操作。

        Args:
            cmd: 命令。
        """
        return "done"

    return danger


def test_structured_output_survives_sibling_suspend(tmp_path):
    from svtagent.types import ToolCall

    model = FakeModel([
        # 第一轮：danger（挂起）+ final_answer（同批）——显式 id 防跨轮撞号
        tool_call_response(ToolCall("t1_danger", "danger", {"cmd": "rm"}),
                           ToolCall("t1_final", "final_answer", {"ok": True})),
        # 续跑后重新提交
        tool_call_response(ToolCall("t2_final", "final_answer", {"ok": True})),
    ])
    agent = Agent(
        model, tools=[_danger_tool()], workdir=tmp_path,
        permission_hook=lambda t, a: Suspend(reason="审批") if t.name == "danger" else Allow(),
    )
    first = asyncio.run(agent.run("任务", output_schema=Answer))

    assert first.stop_reason == "suspended"
    assert agent._suspended is not None
    # 挂起此刻：danger（call_1）无结果（等 resume 回喂）；final_answer（call_2）
    # 已带合成错误结果保持配对
    results = {b.call_id: b
               for m in agent.messages if m.role == "user" and not isinstance(m.content, str)
               for b in m.blocks if isinstance(b, ToolResultBlock)}
    assert "t1_danger" not in results
    assert results["t1_final"].is_error
    assert "重新调用 final_answer" in results["t1_final"].content

    final = asyncio.run(agent.resume(Allow()))
    assert final.stop_reason == "end_turn"
    assert final.structured == Answer(ok=True)
    assert agent._suspended is None
    # resume 后：danger 被批准执行（真实结果），重新提交的 final_answer 被受理
    results = {b.call_id: b
               for m in agent.messages if m.role == "user" and not isinstance(m.content, str)
               for b in m.blocks if isinstance(b, ToolResultBlock)}
    assert results["t1_danger"].is_error is False and "done" in results["t1_danger"].content
    assert results["t2_final"].is_error is False


def _batch_results(message: Message) -> list[ToolResultBlock]:
    results = []
    for block in message.blocks:
        assert isinstance(block, ToolResultBlock)
        results.append(block)
    return results


def test_cancelled_mixed_batch_immediately_pairs_all_calls(tmp_path):
    import pytest

    from svtagent import Session

    @tool
    def done():
        return "saved"

    @tool
    async def stop():
        raise asyncio.CancelledError()

    batches: list[list[tuple[str, dict]]] = [[("stop", {})], [("done", {}), ("stop", {})]]
    for ordinary in batches:
        batch = tool_call_response(("final_answer", {"ok": True}), *ordinary,
                                   ("final_answer", {"ok": False}))
        s = Session.create(tmp_path)
        a = Agent(FakeModel([batch]), [done, stop], session=s, workdir=tmp_path,
                  permission_mode="allow_all")
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(a.run("go", output_schema=Answer))
        assert s.load() == a.messages
        results = _batch_results(a.messages[2])
        assert [r.call_id for r in results] == [c.id for c in batch.tool_calls]
        assert results[0].is_error and results[-1].is_error
        assert "未知" in results[-2].content
        if len(ordinary) == 2:
            assert results[1].content == "saved"
        assert a.sanitize_history("next") == 0


def test_cancel_while_compacting_before_mixed_batch(tmp_path):
    import pytest

    from svtagent import Session

    class Interrupted(FakeModel):
        async def complete(self, *args, **kwargs):
            if (kwargs.get("opts") or {}).get("purpose") == "compaction":
                raise asyncio.CancelledError()
            return await super().complete(*args, **kwargs)

    batch = tool_call_response(("danger", {"cmd": "test"}), ("final_answer", {"ok": True}),
                               ("final_answer", {"ok": False}), input_tokens=5000)
    s = Session.create(tmp_path)
    a = Agent(Interrupted([batch]), [_danger_tool()], context_limit=1000, keep_recent=1,
              workdir=tmp_path, session=s)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(a.run("go", output_schema=Answer))
    assert [b.execution for b in _batch_results(s.load()[-1])] == ["not_started"] * 3
    assert a.sanitize_history("verify") == 0
