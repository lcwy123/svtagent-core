"""UC 验收：运行中插话（queue_input / run_input / pending_inputs）与 run_resume 事件。

不打断执行中的工具，挂起队列随快照恢复，已送达的消息不可撤回。
"""
import asyncio

import pytest

from svtagent import Agent, AgentBusyError, FakeModel, text_response, tool_call_response
from svtagent.permissions import Allow, Deny, Suspend
from svtagent.tools.base import ToolResult, tool
from svtagent.types import ImageBlock, TextBlock, ToolResultBlock


def make_agent(responses, workdir=None, max_turns=50, hook=None):
    return Agent(
        FakeModel(responses), tools=[], workdir=workdir,
        permission_mode="allow_all", permission_hook=hook,
        max_turns=max_turns,
    )


def suspend_deploy_hook(t, args):
    return Suspend(reason="平台审批")


def slow_tool_agent(agent, gate, got, text="插一句"):
    @tool(description="慢工具", risk="read_only")
    async def slow_tool() -> ToolResult:
        got["queued"] = agent.queue_input(text)
        await gate.wait()
        return ToolResult("", "done")

    agent.registry.add(slow_tool)


def events_of(agent):
    seen = []
    from svtagent.events import ensure_jsonable

    def _rec(ev):
        ensure_jsonable(dict(ev.data))   # C-1/C-2：新事件 payload 过 JSON 安全契约
        seen.append((ev.type, dict(ev.data)))

    agent.on("*", _rec)
    return seen


def last_user_text(agent):
    for m in reversed(agent.messages):
        if m.role == "user":
            c = m.content
            if isinstance(c, str):
                return c
            return "".join(b.text for b in m.blocks if isinstance(b, TextBlock))
    return ""


def find_tool_use_call_id(agent):
    from svtagent.types import ToolUseBlock
    for m in agent.messages:
        if m.role == "assistant":
            for b in m.blocks:
                if isinstance(b, ToolUseBlock):
                    return b.id
    return None


def test_queue_input_delivered_before_next_model_request(tmp_path):
    """规则 1：工具执行期间的插话在下一次模型请求前送达（历史里排在工具结果之后）。"""
    async def main():
        gate = asyncio.Event()
        got: dict[str, bool] = {}
        agent = make_agent([
            tool_call_response(("slow_tool", {})),
            text_response("收到，先不删。"),
        ], workdir=tmp_path)
        slow_tool_agent(agent, gate, got, "先别删文件")
        seen = events_of(agent)

        task = asyncio.create_task(agent.run("做任务"))
        while "queued" not in got and not task.done():
            await asyncio.sleep(0.01)
        assert got["queued"] is True
        gate.set()
        await task

        assert [t for t, _ in seen].count("run_input") == 1
        assert "先别删文件" in last_user_text(agent)
        # 第二次模型请求的历史里有插话（排在工具结果之后）
        final_msgs = agent.model.calls[-1]["messages"]
        idx_tool = idx_steer = -1
        for i, m in enumerate(final_msgs):
            if any(isinstance(b, ToolResultBlock) for b in getattr(m, "blocks", []) if hasattr(m, "blocks")):
                idx_tool = i
            if isinstance(m.content, str) and "先别删文件" in m.content:
                idx_steer = i
        assert idx_steer > idx_tool >= 0
        result = final_msgs[idx_tool].blocks[0]
        assert isinstance(result, ToolResultBlock) and not result.is_error
        assert result.content == "done"

    asyncio.run(main())


def test_queue_input_without_run_returns_false_and_leaves_nothing(tmp_path):
    """规则 6：没有运行中的 run → False，不留存；后续 run 不带这条。"""
    async def main():
        agent = make_agent([text_response("好")], workdir=tmp_path)
        assert agent.queue_input("没人的话") is False
        assert agent.pending_inputs == ()
        await agent.run("正式任务")
        assert all("没人的话" not in str(m.content) for m in agent.messages)
        assert agent.pending_inputs == ()

    asyncio.run(main())


def test_natural_end_with_queued_input_continues(tmp_path):
    """规则 2：模型给出最终回答但队列非空 → turn_end 继续下一轮，结果取后一轮。

    插话入队时机 = 第二次（首次）模型请求返回前——模拟用户在模型响应期间介入。"""
    async def main():
        class SteerMidRequest(FakeModel):
            def __init__(self, responses, agent_box, steer_text):
                super().__init__(responses)
                self._box, self._steer = agent_box, steer_text

            async def complete(self, messages, tools, **kw):
                resp = await super().complete(messages, tools, **kw)
                if len(self.calls) == 1 and self._box["agent"] is not None:
                    assert self._box["agent"].queue_input(self._steer) is True
                return resp

        box = {"agent": None}
        model = SteerMidRequest([
            text_response("本来要说完了"),
            text_response("按插话调整后的结论"),
        ], box, "补充一点")
        agent = make_agent([], workdir=tmp_path)
        agent.model = model
        box["agent"] = agent
        seen = events_of(agent)

        result = await agent.run("做任务")

        assert result.text == "按插话调整后的结论"
        assert [t for t, _ in seen].count("turn_end") == 1
        assert [t for t, _ in seen].count("run_input") == 1
        assert "补充一点" in last_user_text(agent)

    asyncio.run(main())


def test_suspended_queue_delivered_first_turn_after_resume(tmp_path):
    """规则 4：挂起期间入队的插话，resume 后第一轮送达（模型第一轮就看到）。"""
    async def main():
        agent = make_agent([
            tool_call_response(("deploy", {})),
            text_response("已按插话处理"),
        ], workdir=tmp_path, hook=suspend_deploy_hook)

        @tool(description="部署", risk="write")
        async def deploy() -> ToolResult:
            return ToolResult("", "done")

        agent.registry.add(deploy)

        result = await agent.run("做任务")
        assert result.stop_reason == "suspended"
        assert agent.is_suspended
        assert agent.queue_input("改用方案 B") is True   # 挂起期间内核保留队列能力
        assert agent.pending_inputs == ("改用方案 B",)

        await agent.resume(Allow())
        assert agent.pending_inputs == ()   # 已送达
        final_msgs = agent.model.calls[-1]["messages"]
        assert any(isinstance(m.content, str) and "改用方案 B" in m.content for m in final_msgs)

    asyncio.run(main())


def test_cancel_keeps_queue_next_run_clears_it(tmp_path):
    """规则 5：取消时未送达的插话保留；下一次 run() 开始时清空。"""
    async def main():
        gate = asyncio.Event()
        got: dict[str, bool] = {}
        agent = make_agent([
            tool_call_response(("slow_tool", {})),
            text_response("后来的任务"),
        ], workdir=tmp_path)
        slow_tool_agent(agent, gate, got, "未送达的话")

        task = asyncio.create_task(agent.run("做任务"))
        while "queued" not in got and not task.done():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert agent.pending_inputs == ("未送达的话",)   # 保留，由平台处置

        await agent.run("后来的任务")   # 新 run 不继承
        assert agent.pending_inputs == ()
        assert all("未送达的话" not in str(m.content) for m in agent.messages)

    asyncio.run(main())


def test_max_turns_stop_keeps_undelivered_queue(tmp_path):
    """规则 5（提前停止）：轮数耗尽时未送达的插话保留、run_input 未发。"""
    async def main():
        gate = asyncio.Event()
        got: dict[str, bool] = {}
        agent = make_agent([
            tool_call_response(("slow_tool", {})),
        ], workdir=tmp_path, max_turns=1)
        slow_tool_agent(agent, gate, got, "没来得及说的话")
        seen = events_of(agent)

        task = asyncio.create_task(agent.run("做任务"))
        while "queued" not in got and not task.done():
            await asyncio.sleep(0.01)
        gate.set()
        result = await task

        assert result.stop_reason == "max_turns"
        assert agent.pending_inputs == ("没来得及说的话",)
        assert [t for t, _ in seen].count("run_input") == 0

    asyncio.run(main())


def test_queue_input_with_images_becomes_text_plus_image_block(tmp_path):
    """场景 7：带图片的插话 → 历史里是文本块 + 图片块。"""
    async def main():
        gate = asyncio.Event()
        got: dict[str, bool] = {}
        agent = make_agent([
            tool_call_response(("slow_tool", {})),
            text_response("看到图了"),
        ], workdir=tmp_path)

        async def slow_tool() -> ToolResult:
            got["queued"] = agent.queue_input("看这张图", images=["/tmp/x.png"])
            await gate.wait()
            return ToolResult("", "done")

        from svtagent.tools.base import tool as _tool
        agent.registry.add(_tool(description="慢工具", risk="read_only")(slow_tool))

        task = asyncio.create_task(agent.run("做任务"))
        while "queued" not in got and not task.done():
            await asyncio.sleep(0.01)
        gate.set()
        await task

        img_msg = None
        for m in agent.messages:
            if (m.role == "user" and not isinstance(m.content, str)
                    and any(isinstance(b, ImageBlock) for b in m.blocks)):
                img_msg = m
        assert img_msg is not None
        assert any(isinstance(b, TextBlock) and b.text == "看这张图" for b in img_msg.blocks)

    asyncio.run(main())


def test_run_resume_event_pairs_with_end(tmp_path):
    """C-1：resume 发 run_resume（decision/call_id/tool），不重发 run_start，随后 run_end 收口。"""
    async def main():
        agent = make_agent([
            tool_call_response(("deploy", {})),
            text_response("续跑完成"),
        ], workdir=tmp_path, hook=suspend_deploy_hook)

        @tool(description="部署", risk="write")
        async def deploy() -> ToolResult:
            return ToolResult("", "done")

        agent.registry.add(deploy)
        seen = events_of(agent)

        await agent.run("做任务")
        call_id = find_tool_use_call_id(agent)
        await agent.resume(Allow())

        types = [t for t, _ in seen]
        assert types.count("run_start") == 1        # 不重发 run_start
        rr = [d for t, d in seen if t == "run_resume"]
        assert len(rr) == 1
        assert rr[0]["decision"] == "allow"
        assert rr[0]["call_id"] == call_id
        assert rr[0]["tool"] == "deploy"
        assert types.index("run_resume") < len(types) - 1   # 之后有收口
        assert "run_end" in types[types.index("run_resume"):]

    asyncio.run(main())


def test_run_resume_not_emitted_on_guard_failures(tmp_path):
    """C-1：无挂起 / 非法 decision 不发 run_resume。"""
    async def main():
        agent = make_agent([text_response("好")], workdir=tmp_path)
        seen = events_of(agent)

        with pytest.raises(RuntimeError):
            await agent.resume(Allow())   # 无挂起：RuntimeError（非并发守卫）
        await agent.run("任务")
        assert "run_resume" not in [t for t, _ in seen]

    asyncio.run(main())


def test_deny_resume_emits_run_resume_deny(tmp_path):
    async def main():
        agent = make_agent([
            tool_call_response(("deploy", {})),
            text_response("好的，换路"),
        ], workdir=tmp_path, hook=suspend_deploy_hook)

        @tool(description="部署", risk="write")
        async def deploy() -> ToolResult:
            return ToolResult("", "done")

        agent.registry.add(deploy)
        seen = events_of(agent)

        await agent.run("做任务")
        await agent.resume(Deny(reason="窗口期"))
        rr = [d for t, d in seen if t == "run_resume"]
        assert rr and rr[0]["decision"] == "deny"

    asyncio.run(main())


def test_busy_guard_unchanged_concurrent_run_still_raises(tmp_path):
    """并发守卫不变：run 进行中再 run 仍抛 AgentBusyError；queue_input 正常工作。"""
    async def main():
        gate = asyncio.Event()
        got: dict[str, bool] = {}
        agent = make_agent([
            tool_call_response(("slow_tool", {})),
            text_response("完成"),
        ], workdir=tmp_path)
        slow_tool_agent(agent, gate, got)

        task = asyncio.create_task(agent.run("做任务"))
        while "queued" not in got and not task.done():
            await asyncio.sleep(0.01)
        with pytest.raises(AgentBusyError):
            await agent.run("并发任务")
        gate.set()
        await task

    asyncio.run(main())


def test_input_identity_survives_snapshot_and_withdrawal(tmp_path):
    async def main():
        agent = make_agent([tool_call_response(("deploy", {}))], workdir=tmp_path,
                           hook=suspend_deploy_hook)

        @tool(description="部署", risk="write")
        async def deploy() -> ToolResult:
            return ToolResult("", "done")

        agent.registry.add(deploy)
        assert (await agent.run("执行")).stop_reason == "suspended"
        assert agent.queue_input("同文", input_id="a", owner="sender")
        assert agent.queue_input("同文", input_id="b", owner="sender")
        assert not agent.queue_input("同文", input_id="b", owner="sender")
        restored = make_agent([text_response("已修改")], workdir=tmp_path)
        restored.restore_from_snapshot(agent.suspend_snapshot())
        assert not restored.withdraw_input("a", owner="other")
        assert restored.withdraw_input("a", owner="sender")
        assert agent.pending_inputs == ("同文", "同文")
        events = []
        restored.on("run_input", lambda event: events.append(event.data))
        await restored.resume(Deny(reason="修改计划"))
        assert events == [{"input_id": "b", "text": "同文"}]
        assert not restored.withdraw_input("b", owner="sender")
    asyncio.run(main())


def test_adjust_generation_interrupts_without_ending_run(tmp_path):
    async def main():
        entered = asyncio.Event()

        class Model(FakeModel):
            async def complete(self, messages, tools, **kw):
                if not entered.is_set():
                    kw["on_delta"]("旧的半截输出")
                    entered.set()
                    await asyncio.Event().wait()
                return await super().complete(messages, tools, **kw)

        agent = Agent(Model([text_response("已调整")]), [], workdir=tmp_path)
        seen = events_of(agent)
        run = asyncio.create_task(agent.run("开始"))
        await entered.wait()
        assert agent.queue_input("补充")
        assert agent.queue_input("换方向", input_id="i", interrupt=True)
        assert not agent.withdraw_input("i")
        result = await asyncio.wait_for(run, 2)
        assert result.text == "已调整" and result.turns == 2
        assert [m.content for m in agent.messages] == ["开始", "补充", "换方向", "已调整"]
        assert [d for t, d in seen if t == "text_end"] == [{"interrupted": True}]
        assert [d["text"] for t, d in seen if t == "run_input"] == ["补充", "换方向"]
        assert sum(t == "run_end" for t, _ in seen) == 1

    asyncio.run(main())


def test_adjust_waits_for_write_cancels_safe_read_and_skips_remaining(tmp_path):
    async def main():
        reading, writing, cleaned, finish = (asyncio.Event() for _ in range(4))
        writes = []

        @tool(description="查询", risk="read_only", parallel_safe=True, cancel_safe=True)
        async def read():
            reading.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaned.set()

        @tool(description="写入", risk="dangerous")
        async def write():
            writes.append(1)
            writing.set()
            await finish.wait()
            return "已写入"

        batch = tool_call_response(("read", {}), ("write", {}), ("write", {}))
        agent = Agent(FakeModel([batch, text_response("调整后")]), [read, write],
                      workdir=tmp_path, permission_mode="allow_all")
        run = asyncio.create_task(agent.run("开始"))
        await asyncio.gather(reading.wait(), writing.wait())
        assert agent.queue_input("停止追加", interrupt=True)
        await asyncio.wait_for(cleaned.wait(), 1)
        assert not run.done()
        finish.set()
        assert (await asyncio.wait_for(run, 2)).text == "调整后"
        assert writes == [1]
        blocks: list[ToolResultBlock] = []
        for block in agent.messages[2].blocks:
            assert isinstance(block, ToolResultBlock)
            blocks.append(block)
        assert [b.call_id for b in blocks] == [c.id for c in batch.tool_calls]
        assert [b.is_error for b in blocks] == [True, False, True]
        assert "未执行" in blocks[2].content and blocks[1].content == "已写入"

    asyncio.run(asyncio.wait_for(main(), 4))


def test_adjust_does_not_bypass_turn_limit_or_stop(tmp_path):
    async def main(stop):
        started = asyncio.Event()

        class Model(FakeModel):
            async def complete(self, messages, tools, **kw):
                started.set()
                await asyncio.Event().wait()

        agent = Agent(Model([]), [], workdir=tmp_path, max_turns=1)
        run = asyncio.create_task(agent.run("开始"))
        await started.wait()
        assert agent.queue_input("调整", interrupt=True)
        if stop:
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run
        else:
            assert (await run).stop_reason == "max_turns"
        assert agent.pending_inputs == ("调整",)

    for stop in (True, False):
        asyncio.run(asyncio.wait_for(main(stop), 2))


@pytest.mark.parametrize("translate", [False, True])
def test_external_cancellation_wins_over_late_model_response(tmp_path, translate):
    async def main():
        entered = asyncio.Event()

        class LateModel(FakeModel):
            async def complete(self, messages, tools, **kw):
                if not entered.is_set():
                    entered.set()
                    kw["on_delta"]("partial")
                    try:
                        await asyncio.Event().wait()
                    except asyncio.CancelledError:
                        if translate:
                            raise ConnectionError("interrupted") from None
                        return tool_call_response(("stale", {}), input_tokens=11)
                return await super().complete(messages, tools, **kw)

        agent = Agent(LateModel([text_response("late")]), [], workdir=tmp_path, retry_base_delay=0)
        seen = events_of(agent)
        task = asyncio.create_task(agent.run("start"))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not any(t in ("tool_call", "model_retry") for t, _ in seen)
        assert ("text_end", {"interrupted": True}) in seen
        (result,) = [data["result"] for name, data in seen if name == "run_end"]
        assert result.stop_reason == "cancelled"
        assert result.usage.input_tokens == (0 if translate else 11)

    asyncio.run(asyncio.wait_for(main(), 3))


def test_adjust_discards_late_tool_plan_but_counts_usage(tmp_path):
    async def main():
        entered = asyncio.Event()

        class LateModel(FakeModel):
            async def complete(self, messages, tools, **kw):
                if not entered.is_set():
                    kw["on_delta"]("旧输出")
                    entered.set()
                    try:
                        await asyncio.Event().wait()
                    except asyncio.CancelledError:
                        return tool_call_response(("stale", {}), input_tokens=11)
                return await super().complete(messages, tools, **kw)

        agent = Agent(LateModel([text_response("已调整", input_tokens=7)]), [], workdir=tmp_path)
        seen = events_of(agent)
        task = asyncio.create_task(agent.run("开始"))
        await entered.wait()
        agent.queue_input("调整", interrupt=True)
        result = await task
        assert result.text == "已调整" and result.usage.input_tokens == 18
        assert not any(t == "tool_call" for t, _ in seen)
        assert ("text_end", {"interrupted": True}) in seen

    asyncio.run(asyncio.wait_for(main(), 3))


def test_adjust_grep_reaps_worker(tmp_path, monkeypatch):
    import os
    import sys

    from svtagent.tools.builtin.grep import grep_tool

    if os.name == "nt":
        pytest.skip("Windows 不启动搜索子进程")

    async def main():
        created = asyncio.Event()
        spawn = asyncio.create_subprocess_exec
        children = []

        async def slow_worker(*args, **kwargs):
            proc = await spawn(sys.executable, "-c", "import time; time.sleep(15)", **kwargs)
            children.append(proc)
            created.set()
            return proc

        monkeypatch.setattr(asyncio, "create_subprocess_exec", slow_worker)
        agent = Agent(FakeModel([tool_call_response(("grep", {"pattern": "a"})),
                                 text_response("改用新要求")]), [grep_tool(tmp_path)],
                      permission_mode="allow_all", workdir=tmp_path)
        task = asyncio.create_task(agent.run("开始"))
        await created.wait()
        agent.queue_input("停止查询", interrupt=True)
        assert (await task).text == "改用新要求"
        assert children[0].returncode is not None
        failed = agent.messages[2].blocks[0]
        assert isinstance(failed, ToolResultBlock) and failed.is_error

    asyncio.run(asyncio.wait_for(main(), 5))


def test_adjust_during_permission_check_prevents_dispatch(tmp_path):
    async def main():
        checking, release = asyncio.Event(), asyncio.Event()
        calls = []

        @tool(description="部署", risk="dangerous")
        async def deploy():
            calls.append("部署")

        async def hook(t, args):
            checking.set()
            await release.wait()
            return Allow()

        agent = make_agent([tool_call_response(("deploy", {})), text_response("未部署")],
                           workdir=tmp_path, hook=hook)
        agent.registry.add(deploy)
        run = asyncio.create_task(agent.run("部署"))
        await checking.wait()
        assert agent.queue_input("先审查", interrupt=True)
        release.set()
        assert (await run).text == "未部署"
        assert calls == []
        failed = agent.messages[2].blocks[0]
        assert isinstance(failed, ToolResultBlock) and failed.is_error

    asyncio.run(asyncio.wait_for(main(), 3))


def test_regular_tool_timeout_is_not_an_adjustment(tmp_path):
    @tool(description="查询", risk="read_only", cancel_safe=True, timeout=0.01)
    async def lookup():
        await asyncio.Event().wait()

    agent = make_agent([tool_call_response(("lookup", {})), text_response("查询超时")], workdir=tmp_path)
    agent.registry.add(lookup)
    asyncio.run(agent.run("查询"))
    assert "超时" in agent.messages[2].blocks[0].content
