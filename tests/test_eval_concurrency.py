"""EvalRunner 并发用例的结构化生命周期：取消/异常必须回收全部子任务与资源。"""
import asyncio
from typing import TypedDict

import pytest

from svtagent import FakeModel, text_response, tool_call_response
from svtagent.evals import EvalCase, EvalRunner
from svtagent.tools.base import tool


def _current_task() -> asyncio.Task:
    task = asyncio.current_task()
    assert task is not None
    return task


def _case(cid, factory, grade=None, **kw):
    return EvalCase(id=cid, task="任务", model_factory=factory,
                    grade=grade or (lambda ctx: True), **kw)


async def _wait_until(predicate, timeout=3.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError("等待条件超时")
        await asyncio.sleep(0)


def test_single_child_cancel_cancels_sibling_and_close(tmp_path):
    """同批两题仅取消其一：另一题必须被取消并等待清理，不得迟到返回。"""
    gate = asyncio.Event()
    entered, exited, closed, late = [], [], [], []

    class Local(FakeModel):
        def __init__(self, idx):
            super().__init__([])
            self.idx = idx

        async def complete(self, *args, **kwargs):
            entered.append((self.idx, _current_task()))
            try:
                await gate.wait()
                late.append(self.idx)
                return text_response("正确")
            finally:
                exited.append(self.idx)

        async def aclose(self):
            closed.append(self.idx)

    async def go():
        loop = asyncio.get_running_loop()
        errors = []
        loop.set_exception_handler(lambda _l, ctx: errors.append(ctx))
        runner = EvalRunner(out_dir=tmp_path / "evals")
        task = asyncio.create_task(runner.run(
            [_case(f"c{i}", lambda i=i: Local(i)) for i in range(2)],
            workdir_prefix=tmp_path / "run", max_concurrency=2))
        try:
            await _wait_until(lambda: len(entered) == 2)
            target = next(t for i, t in entered if i == 0)
            assert target.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert sorted(closed) == [0, 1]
            assert sorted(exited) == [0, 1]
            assert all(t.done() for _, t in entered)
            gate.set()
            await asyncio.sleep(0)
            assert late == []
            await asyncio.sleep(0)
            assert not errors
        finally:
            gate.set()
            for _, t in entered:
                if not t.done():
                    t.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(go())


def test_concurrent_ordinary_failure_stays_per_case_and_order(tmp_path):
    """单题普通模型异常保持逐题失败语义，其余用例完成且顺序不变。"""
    both = asyncio.Event()
    started, closed = [], []

    class Local(FakeModel):
        def __init__(self, idx):
            super().__init__([])
            self.idx = idx

        async def complete(self, *args, **kwargs):
            started.append(self.idx)
            if len(started) == 3:
                both.set()
            await both.wait()
            if self.idx == 1:
                raise RuntimeError("模型故障")
            return text_response("正确")

        async def aclose(self):
            closed.append(self.idx)

    async def go():
        runner = EvalRunner(out_dir=tmp_path / "evals")
        report = await runner.run(
            [_case(f"c{i}", lambda i=i: Local(i)) for i in range(3)],
            workdir_prefix=tmp_path / "run", max_concurrency=3)
        assert [c.id for c in report.cases] == ["c0", "c1", "c2"]
        assert [c.passed for c in report.cases] == [True, False, True]
        assert "模型故障" in report.cases[1].detail
        assert sorted(started) == [0, 1, 2]
        assert sorted(closed) == [0, 1, 2]

    asyncio.run(go())


def test_parent_cancel_cancels_all_children_and_waits_cleanup(tmp_path):
    gate = asyncio.Event()
    entered, exited, closed, late = [], [], [], []

    class Local(FakeModel):
        def __init__(self, idx):
            super().__init__([])
            self.idx = idx

        async def complete(self, *args, **kwargs):
            entered.append((self.idx, _current_task()))
            try:
                await gate.wait()
                late.append(self.idx)
                return text_response("正确")
            finally:
                exited.append(self.idx)

        async def aclose(self):
            await asyncio.sleep(0)
            closed.append(self.idx)

    async def go():
        runner = EvalRunner(out_dir=tmp_path / "evals")
        task = asyncio.create_task(runner.run(
            [_case(f"c{i}", lambda i=i: Local(i)) for i in range(2)],
            workdir_prefix=tmp_path / "run", max_concurrency=2))
        try:
            await _wait_until(lambda: len(entered) == 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert sorted(closed) == [0, 1]
            assert sorted(exited) == [0, 1]
            assert all(t.done() for _, t in entered)
            gate.set()
            await asyncio.sleep(0)
            assert late == []
        finally:
            gate.set()
            for _, t in entered:
                if not t.done():
                    t.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(go())


def test_repeated_cancel_during_agent_close_completes_cleanup(tmp_path):
    """清理（Agent.close）期间再次取消不得截断资源释放。"""
    model_gate = asyncio.Event()
    cleanup_release = asyncio.Event()
    cleanup_entered = asyncio.Event()
    entered, closed, late = [], [], []

    class Local(FakeModel):
        def __init__(self, idx):
            super().__init__([])
            self.idx = idx

        async def complete(self, *args, **kwargs):
            entered.append((self.idx, _current_task()))
            await model_gate.wait()
            late.append(self.idx)
            return text_response("正确")

        async def aclose(self):
            cleanup_entered.set()
            await cleanup_release.wait()
            closed.append(self.idx)

    async def go():
        runner = EvalRunner(out_dir=tmp_path / "evals")
        task = asyncio.create_task(runner.run(
            [_case(f"c{i}", lambda i=i: Local(i)) for i in range(2)],
            workdir_prefix=tmp_path / "run", max_concurrency=2))
        try:
            await _wait_until(lambda: len(entered) == 2)
            target = next(t for i, t in entered if i == 0)
            assert target.cancel()
            await asyncio.wait_for(cleanup_entered.wait(), 2)
            target.cancel()
            target.cancel()
            await asyncio.sleep(0)
            assert not target.done()
            cleanup_release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert sorted(closed) == [0, 1]
            assert all(t.done() for _, t in entered)
            assert late == []
        finally:
            cleanup_release.set()
            model_gate.set()
            for _, t in entered:
                if not t.done():
                    t.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(go())


def test_cancel_during_tool_execution_stops_sibling(tmp_path):
    tool_started = asyncio.Event()
    tool_release = asyncio.Event()
    model_gate = asyncio.Event()
    class ToolState(TypedDict):
        task: asyncio.Task | None
        finished: bool
        completed: bool

    state: ToolState = {"task": None, "finished": False, "completed": False}
    entered, closed, late = [], [], []

    @tool(name="slow_tool", description="慢工具", risk="read_only")
    async def slow_tool() -> str:
        state["task"] = _current_task()
        tool_started.set()
        try:
            await tool_release.wait()
            state["completed"] = True
            return "done"
        finally:
            state["finished"] = True

    class Local(FakeModel):
        def __init__(self, idx):
            super().__init__([tool_call_response(("slow_tool", {})),
                              text_response("正确")])
            self.idx = idx

        async def complete(self, *args, **kwargs):
            if self.idx == 0:
                return await super().complete(*args, **kwargs)
            entered.append((self.idx, _current_task()))
            await model_gate.wait()
            late.append(self.idx)
            return text_response("正确")

        async def aclose(self):
            closed.append(self.idx)

    async def go():
        runner = EvalRunner(out_dir=tmp_path / "evals")
        cases = [
            _case("tool_case", lambda: Local(0), tools=[slow_tool]),
            _case("model_case", lambda: Local(1)),
        ]
        task = asyncio.create_task(runner.run(
            cases, workdir_prefix=tmp_path / "run", max_concurrency=2))
        try:
            await asyncio.wait_for(tool_started.wait(), 2)
            await _wait_until(lambda: len(entered) == 1)
            assert state["task"] is not None
            assert state["task"].cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert state["finished"] and not state["completed"]
            assert sorted(closed) == [0, 1]
            assert all(
                t.done() for _, t in
                [(0, state["task"]), entered[0]])
            model_gate.set()
            await asyncio.sleep(0)
            assert late == []
        finally:
            tool_release.set()
            model_gate.set()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(go())


def test_cancel_during_grader_cancels_sibling(tmp_path):
    grade_gate = asyncio.Event()
    entered, closed, late, finished = [], [], [], []

    class Local(FakeModel):
        def __init__(self, idx):
            super().__init__([])
            self.idx = idx

        async def complete(self, *args, **kwargs):
            return text_response("正确")

        async def aclose(self):
            closed.append(self.idx)

    def make_grade(idx):
        async def grade(ctx):
            entered.append((idx, _current_task()))
            try:
                await grade_gate.wait()
                late.append(idx)
                return True
            finally:
                finished.append(idx)
        return grade

    async def go():
        runner = EvalRunner(out_dir=tmp_path / "evals")
        task = asyncio.create_task(runner.run(
            [_case(f"c{i}", lambda i=i: Local(i), grade=make_grade(i))
             for i in range(2)],
            workdir_prefix=tmp_path / "run", max_concurrency=2))
        try:
            await _wait_until(lambda: len(entered) == 2)
            target = next(t for i, t in entered if i == 0)
            assert target.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert sorted(finished) == [0, 1]
            assert sorted(closed) == [0, 1]
            assert all(t.done() for _, t in entered)
            grade_gate.set()
            await asyncio.sleep(0)
            assert late == []
        finally:
            grade_gate.set()
            for _, t in entered:
                if not t.done():
                    t.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(go())


def test_run_timeout_cancels_all_children_and_closes(tmp_path):
    gate = asyncio.Event()
    entered, closed, late = [], [], []

    class Local(FakeModel):
        def __init__(self, idx):
            super().__init__([])
            self.idx = idx

        async def complete(self, *args, **kwargs):
            entered.append((self.idx, _current_task()))
            await gate.wait()
            late.append(self.idx)
            return text_response("正确")

        async def aclose(self):
            closed.append(self.idx)

    async def go():
        runner = EvalRunner(out_dir=tmp_path / "evals")
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                await runner.run(
                    [_case(f"c{i}", lambda i=i: Local(i)) for i in range(2)],
                    workdir_prefix=tmp_path / "run", max_concurrency=2)
        assert sorted(closed) == [0, 1]
        assert all(t.done() for _, t in entered)
        gate.set()
        await asyncio.sleep(0)
        assert late == []

    asyncio.run(go())


def test_task_creation_failure_leaves_no_orphan(tmp_path, monkeypatch):
    gate = asyncio.Event()
    created_tasks = []
    late = []
    calls = {"n": 0}

    class Local(FakeModel):
        def __init__(self, idx):
            super().__init__([])
            self.idx = idx

        async def complete(self, *args, **kwargs):
            await gate.wait()
            late.append(self.idx)
            return text_response("正确")

        async def aclose(self):
            return None

    async def go():
        loop = asyncio.get_running_loop()
        real_create_task = loop.create_task

        def flaky(coro, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                coro.close()
                raise RuntimeError("任务创建失败")
            task = real_create_task(coro, *args, **kwargs)
            if calls["n"] == 1:
                created_tasks.append(task)
            return task

        runner = EvalRunner(out_dir=tmp_path / "evals")
        monkeypatch.setattr(loop, "create_task", flaky)
        try:
            with pytest.raises(RuntimeError, match="任务创建失败"):
                await runner.run(
                    [_case(f"c{i}", lambda i=i: Local(i)) for i in range(2)],
                    workdir_prefix=tmp_path / "run", max_concurrency=2)
        finally:
            monkeypatch.setattr(loop, "create_task", real_create_task)
        assert all(t.done() for t in created_tasks)
        gate.set()
        await asyncio.sleep(0)
        assert late == []

    asyncio.run(go())


def test_multi_case_concurrency_preserves_order_and_identity(tmp_path):
    gates = [asyncio.Event() for _ in range(4)]
    started, closed = [], []

    class Local(FakeModel):
        def __init__(self, idx):
            super().__init__([])
            self.idx = idx

        async def complete(self, *args, **kwargs):
            started.append(self.idx)
            await gates[self.idx].wait()
            return text_response(f"答案{self.idx}")

        async def aclose(self):
            closed.append(self.idx)

    async def go():
        runner = EvalRunner(out_dir=tmp_path / "evals")
        task = asyncio.create_task(runner.run(
            [_case(f"c{i}", lambda i=i: Local(i),
                   grade=lambda ctx, i=i: ctx.result.text == f"答案{i}")
             for i in range(4)],
            workdir_prefix=tmp_path / "run", max_concurrency=3))
        await _wait_until(lambda: len(started) == 3)
        assert set(started) == {0, 1, 2}
        gates[2].set()
        await _wait_until(lambda: 3 in started)
        gates[1].set()
        gates[3].set()
        gates[0].set()
        report = await task
        assert [c.id for c in report.cases] == ["c0", "c1", "c2", "c3"]
        assert all(c.passed for c in report.cases)
        assert sorted(closed) == [0, 1, 2, 3]

    asyncio.run(go())


def test_repeated_cancel_during_parallel_tool_cleanup(tmp_path):
    """并行工具清理期间再次取消：不得把仍在清理的工具任务丢在后台。"""
    cleanup_release = asyncio.Event()
    cleanup_entered = asyncio.Event()
    tool_started = asyncio.Event()
    state = {"closed": False, "completed": False}
    entered = []

    @tool(name="slow_parallel", description="并行慢工具",
          parallel_safe=True, risk="read_only")
    async def slow_parallel() -> str:
        tool_started.set()
        try:
            await asyncio.Event().wait()
            state["completed"] = True
            return "done"
        finally:
            cleanup_entered.set()
            await cleanup_release.wait()
            state["closed"] = True

    class Local(FakeModel):
        def __init__(self):
            super().__init__([tool_call_response(("slow_parallel", {}))])

        async def complete(self, *args, **kwargs):
            entered.append(_current_task())
            return await super().complete(*args, **kwargs)

    async def go():
        runner = EvalRunner(out_dir=tmp_path / "evals")
        task = asyncio.create_task(runner.run(
            [_case("parallel", lambda: Local(), tools=[slow_parallel])],
            workdir_prefix=tmp_path / "run", max_concurrency=1))
        try:
            await asyncio.wait_for(tool_started.wait(), 2)
            target = entered[0]
            target.cancel()
            await asyncio.wait_for(cleanup_entered.wait(), 2)
            target.cancel()
            await asyncio.sleep(0)
            assert not target.done()
            cleanup_release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert state["closed"] and not state["completed"]
            assert target.done()
        finally:
            cleanup_release.set()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(go())
