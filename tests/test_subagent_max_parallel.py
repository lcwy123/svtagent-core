"""max_parallel 并发护栏测试：fan-out 限流排队、满载全收割、构造校验、默认不限流锁定。"""
import asyncio

import pytest

from svtagent import Agent, FakeModel, text_response, tool_call_response
from svtagent.model.base import Model


class EchoSlowModel(Model):
    """带并发追踪的假模型：complete 期间计数，并按任务文本回声作答。

    与 tests/test_subagent_parallel.py 的 SlowModel 同思路，但回声带任务名，
    便于断言「排队的每个调用都跑完并收割」。
    """

    name = "echo-slow"

    def __init__(self, delay: float, tracker: dict) -> None:
        self.delay = delay
        self.tracker = tracker

    async def complete(self, messages, tools, *, system=None, on_delta=None,
                       on_thinking=None, opts=None, dynamic_system=None):
        self.tracker["cur"] = self.tracker.get("cur", 0) + 1
        self.tracker["peak"] = max(self.tracker.get("peak", 0), self.tracker["cur"])
        await asyncio.sleep(self.delay)
        self.tracker["cur"] -= 1
        return text_response(f"done:{messages[-1].text}")


def _fanout_parent(sub, tmp_path, prompts, **kw):
    """构造父 agent：一轮批量发出 len(prompts) 个 task 调用。"""
    task_tool = sub.as_tool(parallel_safe=True, **kw)
    return Agent(
        FakeModel([
            tool_call_response(*[("task", {"prompt": p}) for p in prompts]),
            text_response("done"),
        ]),
        [task_tool],
        workdir=tmp_path,
        permission_mode="allow_all",
    )


def _sub(tmp_path, tracker):
    return Agent(
        EchoSlowModel(0.05, tracker), None,
        workdir=tmp_path, permission_mode="allow_all",
    )


def _task_results(parent):
    """父历史里所有工具结果文本（user 消息的 blocks）。"""
    return [
        b.content for m in parent.messages
        if m.role == "user" and not isinstance(m.content, str)
        for b in m.blocks if hasattr(b, "content")
    ]


# ---------------------------------------------------------------- 排队限流


def test_max_parallel_caps_concurrency(tmp_path):
    tracker: dict[str, int] = {}
    sub = _sub(tmp_path, tracker)
    prompts = [f"p{i}" for i in range(6)]
    parent = _fanout_parent(sub, tmp_path, prompts, max_parallel=2)
    result = asyncio.run(parent.run("调研"))

    assert result.text == "done"
    assert tracker["peak"] == 2  # 同批 6 个调用，同时在跑的恒为 2（结构性上限，非时序巧合）
    results = _task_results(parent)
    for p in prompts:  # 排队的调用最终全部完成并收割（排队语义，非拒绝）
        assert any(f"done:{p}" in c for c in results), f"{p} 的结果未回到父历史"


def test_queue_does_not_keep_closed_event_loops_alive(tmp_path):
    import gc
    import weakref

    child = Agent(EchoSlowModel(0, {}), [], workdir=tmp_path)
    task = child.as_tool(parallel_safe=True, max_parallel=1)

    async def queued():
        loop = weakref.ref(asyncio.get_running_loop())
        replies = await asyncio.gather(task.run({"prompt": "a"}), task.run({"prompt": "b"}))
        assert [r.content for r in replies] == ["done:a", "done:b"]
        return loop

    loops = [asyncio.run(queued()) for _ in range(3)]
    gc.collect()
    assert all(ref() is None for ref in loops)


def test_shared_parallel_tool_forwards_summary_only_to_calling_parent(tmp_path):
    response = text_response("child")
    response.display_summary = "progress"
    child = Agent(FakeModel([response]), [], workdir=tmp_path, summary_filter=str.upper)
    shared = child.as_tool(parallel_safe=True)

    def make_parent():
        script = [tool_call_response(("task", {"prompt": "go"})), text_response("done")]
        parent = Agent(FakeModel(script), [shared], workdir=tmp_path, permission_mode="allow_all")
        events = []
        parent.on("subagent_event", lambda event: events.append(event.data["event"]))
        return parent, events

    first, own = make_parent()
    _, other = make_parent()
    assert asyncio.run(first.run("delegate")).text == "done"
    assert not other
    assert [event.data["text"] for event in own if event.type == "process_summary"] == ["PROGRESS"]


def test_queued_children_borrow_model_until_parent_close(tmp_path):
    class CountedModel(FakeModel):
        close_count = 0

        async def aclose(self) -> None:
            self.close_count += 1
            await super().aclose()

    model = CountedModel([text_response("A"), text_response("B")], closable=True)
    sub = Agent(model, tools=[], workdir=tmp_path)
    parent = _fanout_parent(sub, tmp_path, ["a", "b"], max_parallel=1)

    async def main():
        try:
            await parent.run("委派")
            # 父模型能在工具失败后正常收尾，必须核对子任务结果。
            assert _task_results(parent) == ["A", "B"]
            assert len(model.calls) == 2
            assert model.close_count == 0
        finally:
            await parent.close()
        assert model.close_count == 1
        assert model.closed

    asyncio.run(main())


def test_max_parallel_none_is_unlimited(tmp_path):
    tracker: dict[str, int] = {}
    sub = _sub(tmp_path, tracker)
    prompts = [f"p{i}" for i in range(4)]
    parent = _fanout_parent(sub, tmp_path, prompts)  # 默认 None：0.4.x 行为不变
    asyncio.run(parent.run("调研"))

    assert tracker["peak"] == 4  # 不限流：4 个真并发


# ---------------------------------------------------------------- 构造校验


def test_max_parallel_zero_raises(tmp_path):
    sub = _sub(tmp_path, {})
    with pytest.raises(ValueError, match="max_parallel"):
        sub.as_tool(parallel_safe=True, max_parallel=0)


def test_max_parallel_requires_parallel_safe(tmp_path):
    sub = _sub(tmp_path, {})
    with pytest.raises(ValueError, match="parallel_safe"):
        sub.as_tool(max_parallel=2)  # 默认 parallel_safe=False，实例绑定天然串行


def test_max_parallel_queue_time_shares_timeout_budget(tmp_path):
    """排队时间必须计入 task 超时预算：两个调用都被 0.2s 预算掐断
    （先到者超时于执行段 0.25s，后到者超时于纯排队段）。"""
    sub = Agent(
        EchoSlowModel(0.25, {}), None,
        workdir=tmp_path, permission_mode="allow_all",
    )
    task_tool = sub.as_tool(parallel_safe=True, max_parallel=1)
    task_tool.timeout = 0.2
    parent = Agent(
        FakeModel([
            tool_call_response(("task", {"prompt": "a"}), ("task", {"prompt": "b"})),
            text_response("done"),
        ]),
        [task_tool],
        workdir=tmp_path,
        permission_mode="allow_all",
    )
    result = asyncio.run(parent.run("调研"))

    assert result.text == "done"
    results = _task_results(parent)
    assert sum("超时" in c for c in results) == 2  # 执行段与排队段都落在 wait_for 预算内


def test_queue_timeout_releases_nested_forwarders_and_slot(tmp_path):
    class PausedModel(Model):
        paused = True

        async def complete(self, *args, **kwargs):
            if self.paused:
                await asyncio.Event().wait()
            return text_response("ready")

    leaf = Agent(FakeModel([]), [], workdir=tmp_path)
    model = PausedModel()
    child = Agent(model, [leaf.as_tool()], workdir=tmp_path)
    parent = _fanout_parent(child, tmp_path, [str(i) for i in range(5)], max_parallel=1)
    task = parent.registry.get("task")
    task.timeout = 0.05

    async def scenario():
        try:
            assert len(leaf.events._handlers["*"]) == 1
            await parent.run("start")
            assert len(leaf.events._handlers["*"]) == 1
            model.paused = False
            result = await asyncio.wait_for(task.run({"prompt": "next"}), 1)
            assert result.content == "ready"
            assert len(leaf.events._handlers["*"]) == 1
        finally:
            await parent.close()
        assert not leaf.events._handlers["*"]

    asyncio.run(scenario())


def test_spawn_failure_releases_parallel_slot(tmp_path, monkeypatch):
    child = Agent(FakeModel([text_response("ok")]), [], workdir=tmp_path)
    task = child.as_tool(parallel_safe=True, max_parallel=1)
    spawn = child._spawn

    def fail():
        raise RuntimeError("spawn failed")

    async def scenario():
        monkeypatch.setattr(child, "_spawn", fail)
        failed = await task.run({"prompt": "first"})
        assert failed.is_error and "spawn failed" in failed.content
        monkeypatch.setattr(child, "_spawn", spawn)
        result = await asyncio.wait_for(task.run({"prompt": "second"}), 1)
        assert result.content == "ok"
        await child.close()

    asyncio.run(scenario())
