"""并行子代理测试：fan-out 隔离、事件转发、深度护栏、run 级限额覆盖。"""
import asyncio

from svtagent import Agent, Deny, FakeModel, Suspend, text_response, tool_call_response
from svtagent.model.base import Model
from svtagent.tools.base import tool


class SlowModel(Model):
    """带并发追踪的假模型：complete 期间计数，用于断言并行度。"""

    name = "slow"

    def __init__(self, delay: float, tracker: dict) -> None:
        self.delay = delay
        self.tracker = tracker

    async def complete(self, messages, tools, *, system=None, on_delta=None,
                       on_thinking=None, opts=None, dynamic_system=None):
        self.tracker["cur"] = self.tracker.get("cur", 0) + 1
        self.tracker["peak"] = max(self.tracker.get("peak", 0), self.tracker["cur"])
        await asyncio.sleep(self.delay)
        self.tracker["cur"] -= 1
        return text_response("sub done")


def _echo_tool():
    @tool(name="echo", description="回声", risk="read_only")
    def echo(x: str) -> str:
        """原样返回。

        Args:
            x: 文本。
        """
        return f"echo:{x}"

    return echo


def _agent(model, tmp_path, tools=None, **kw):
    kw.setdefault("permission_mode", "allow_all")
    return Agent(model, tools, workdir=tmp_path, **kw)


# ---------------------------------------------------------------- fan-out 并行


def test_parallel_fanout_spawns_isolated_instances(tmp_path):
    tracker: dict[str, int] = {}
    sub = _agent(SlowModel(0.2, tracker), tmp_path)
    task_tool = sub.as_tool(parallel_safe=True)
    parent = _agent(
        FakeModel([
            tool_call_response(("task", {"prompt": "alpha"}), ("task", {"prompt": "beta"})),
            text_response("done"),
        ]),
        tmp_path,
        tools=[task_tool],
    )
    events = []
    parent.on("subagent_event", lambda e: events.append(e.data["name"]))
    result = asyncio.run(parent.run("调研"))

    assert result.text == "done"
    assert tracker["peak"] == 2          # 两个 task 真并发
    assert len(sub.messages) == 0        # 原实例未跑：每次调用都是 spawn 的隔离实例
    assert events.count("task") >= 2     # spawn 实例的事件经 _parent_bus 转发到父


def test_serial_default_runs_on_instance(tmp_path):
    tracker: dict[str, int] = {}
    sub = _agent(SlowModel(0.05, tracker), tmp_path)
    task_tool = sub.as_tool()  # 默认 parallel_safe=False
    parent = _agent(
        FakeModel([
            tool_call_response(("task", {"prompt": "alpha"}), ("task", {"prompt": "beta"})),
            text_response("done"),
        ]),
        tmp_path,
        tools=[task_tool],
    )
    asyncio.run(parent.run("调研"))

    assert tracker["peak"] == 1          # 串行
    assert len(sub.messages) > 0         # 实例绑定：历史在子代理实例上延续


# ---------------------------------------------------------------- 深度护栏


def _plain(text):
    return FakeModel([text_response(text)])


def test_delegate_depth_three_levels_allowed(tmp_path):
    grandchild = _agent(_plain("gc done"), tmp_path)
    child = _agent(
        FakeModel([tool_call_response(("task", {"prompt": "x"})), text_response("child done")]),
        tmp_path, tools=[grandchild.as_tool()],
    )
    parent = _agent(
        FakeModel([tool_call_response(("task", {"prompt": "x"})), text_response("parent done")]),
        tmp_path, tools=[child.as_tool()],
    )
    result = asyncio.run(parent.run("y"))
    assert result.text == "parent done"
    assert grandchild.messages[-1].text == "gc done"  # 三层贯通（默认上限 2）


def _four_level_chain(tmp_path, c2_limit=2, c3_limit=2):
    """parent(0) -> c1(1) -> c2(2) -> c3(3) -> great(4) 的委派链。"""
    great = _agent(_plain("great done"), tmp_path)
    c3 = _agent(
        FakeModel([tool_call_response(("task", {"prompt": "x"})), text_response("c3 done")]),
        tmp_path, tools=[great.as_tool()], max_delegate_depth=c3_limit,
    )
    c2 = _agent(
        FakeModel([tool_call_response(("task", {"prompt": "x"})), text_response("c2 done")]),
        tmp_path, tools=[c3.as_tool()], max_delegate_depth=c2_limit,
    )
    c1 = _agent(
        FakeModel([tool_call_response(("task", {"prompt": "x"})), text_response("c1 done")]),
        tmp_path, tools=[c2.as_tool()],
    )
    parent = _agent(
        FakeModel([tool_call_response(("task", {"prompt": "x"})), text_response("p done")]),
        tmp_path, tools=[c1.as_tool()],
    )
    return parent, c2, c3


def test_delegate_depth_four_levels_denied(tmp_path):
    parent, c2, c3 = _four_level_chain(tmp_path)
    result = asyncio.run(parent.run("y"))
    assert result.text == "p done"  # 熔断不炸循环，父照常收尾
    # 默认上限 2：c2(深度2) 委派 c3 被拒，c3/great 从未运行
    denied = [
        b for m in c2.messages if m.role == "user" and not isinstance(m.content, str)
        for b in m.blocks
        if getattr(b, "is_error", False)
    ]
    assert any("委派深度超限" in b.content for b in denied)
    assert c3.messages == [] and "c3 done" not in c2.messages[-1].text


def test_delegate_depth_limit_raised(tmp_path):
    parent, _, c3 = _four_level_chain(tmp_path, c2_limit=3, c3_limit=4)
    result = asyncio.run(parent.run("y"))
    assert result.text == "p done"
    assert c3.messages[-1].text == "c3 done"  # c2→c3 放行
    # c3→great 也贯通：great 真实运行，结论经 task 工具结果回传到 c3 的历史
    great_agent = c3.registry.get("task")._sub_agent
    assert great_agent.messages[-1].text == "great done"
    results_in_c3 = [
        b.content for m in c3.messages if m.role == "user" and not isinstance(m.content, str)
        for b in m.blocks if hasattr(b, "content")
    ]
    assert any("great done" in c for c in results_in_c3)


# ---------------------------------------------------------------- run 级限额


def test_run_level_budget_override(tmp_path):
    model = FakeModel([
        tool_call_response(("echo", {"x": "1"}), input_tokens=600),
        tool_call_response(("echo", {"x": "2"}), input_tokens=600),
        text_response("never"),
    ])
    agent = _agent(model, tmp_path, tools=[_echo_tool()])
    result = asyncio.run(agent.run("任务", max_budget_tokens=1000))
    assert result.stop_reason == "budget_exceeded"  # 覆盖生效（Agent 默认无预算）


def test_run_level_max_turns_override(tmp_path):
    model = FakeModel([
        tool_call_response(("echo", {"x": "1"})),
        text_response("never"),
    ])
    agent = _agent(model, tmp_path, tools=[_echo_tool()])
    result = asyncio.run(agent.run("任务", max_turns=1))
    assert result.stop_reason == "max_turns"


def test_task_tool_max_turns_override(tmp_path):
    sub = _agent(
        FakeModel([tool_call_response(("echo", {"x": str(i)})) for i in range(5)]),
        tmp_path, tools=[_echo_tool()],
    )
    task_tool = sub.as_tool(max_turns=2)
    parent = _agent(
        FakeModel([tool_call_response(("task", {"prompt": "x"})), text_response("done")]),
        tmp_path, tools=[task_tool],
    )
    result = asyncio.run(parent.run("y"))
    assert result.text == "done"
    partial = [
        b.content for m in parent.messages if m.role == "user" and not isinstance(m.content, str)
        for b in m.blocks if "轮数上限" in getattr(b, "content", "")
    ]
    assert partial  # 子代理被 max_turns=2 掐断并如实标注部分结果


# ---------------------------------------------------------------- 挂起现场携带覆盖值


def test_suspend_snapshot_carries_run_overrides(tmp_path):
    def hook(t, args):
        return Suspend("需要审批")

    model = FakeModel([
        tool_call_response(("echo", {"x": "1"})),
        text_response("resumed done"),
    ])
    agent = Agent(model, [_echo_tool()], workdir=tmp_path, permission_hook=hook)
    result = asyncio.run(agent.run("任务", max_turns=7, max_budget_tokens=99_999))
    assert result.stop_reason == "suspended"

    snapshot = agent.suspend_snapshot()
    assert snapshot["max_turns"] == 7
    assert snapshot["max_budget_tokens"] == 99_999

    fresh = Agent(model, [_echo_tool()], workdir=tmp_path, permission_mode="allow_all")
    fresh.restore_from_snapshot(snapshot)
    resumed = asyncio.run(fresh.resume(Deny("不给")))
    assert resumed.stop_reason == "end_turn"
    assert resumed.text == "resumed done"


def test_cancel_revokes_parallel_background_tasks(tmp_path):
    """B-2：run 被取消时并行后台任务同样被取消并收割——不再留下继续调
    模型、继续发事件的孤儿（此前只有 RunSuspended 分支会取消）。"""
    import asyncio

    from svtagent import Agent, FakeModel, text_response, tool_call_response
    from svtagent.tools.base import tool

    finished: list[str] = []

    @tool(name="slow_read", risk="read_only", parallel_safe=True)
    async def slow_read(path: str) -> str:
        """慢只读。"""
        await asyncio.sleep(1.2)
        finished.append(path)
        return "done"

    model = FakeModel([
        tool_call_response(("slow_read", {"path": "a"}), ("slow_read", {"path": "b"})),
        text_response("unused"),
    ])
    agent = Agent(model, tools=[slow_read], workdir=str(tmp_path),
                  permission_mode="allow_all")
    late_events: list[str] = []
    agent.on("tool_result", lambda ev: late_events.append("x"))

    async def go():
        t = asyncio.ensure_future(agent.run("并行慢读"))
        await asyncio.sleep(0.15)      # 并行任务已在跑
        t.cancel()
        try:
            await t
        except asyncio.CancelledError:
            pass
        await asyncio.sleep(0.2)
        return agent

    agent = asyncio.run(go())
    assert finished == [], "取消后并行任务仍跑到了自然结束"
    assert late_events == [], "取消后仍发出新的 tool_result 事件"
    assert agent._running is False
