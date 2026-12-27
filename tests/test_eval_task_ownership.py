"""F03-D：并发评测与并行工具任务的结构化所有权故障矩阵。"""
from __future__ import annotations

import asyncio
import gc
import warnings
from collections.abc import Coroutine
from typing import TypedDict

import pytest

from svtagent import Agent, FakeModel, text_response, tool_call_response
from svtagent.evals import EvalCase, EvalRunner
from svtagent.lifecycle import TaskScope
from svtagent.tools.base import tool


def _current_task() -> asyncio.Task:
    task = asyncio.current_task()
    assert task is not None
    return task


def _case(cid, factory, grade=None, **kw):
    return EvalCase(id=cid, task="任务", model_factory=factory,
                    grade=grade or (lambda ctx: True), **kw)


class FactoryState(TypedDict):
    n: int
    children: list[asyncio.Task]
    failed_coro: Coroutine | None
    failures: list[str]


def _install_factory(loop, *, fail_at: int | None = None,
                     close_on_fail: bool = False, immediate_cancel: bool = False):
    """任务工厂故障注入：只统计 EvalRunner 并发用例任务与取消监听任务。"""
    original = loop.get_task_factory()
    state: FactoryState = {"n": 0, "children": [], "failed_coro": None, "failures": []}

    def factory(loop, coro, **kw):
        qual = getattr(coro, "__qualname__", "")
        is_case = qual.endswith("EvalRunner.run.<locals>._bounded")
        is_signal = qual == "Event.wait"
        if is_case or is_signal:
            state["n"] += 1
            if fail_at is not None and state["n"] == fail_at and not state["failures"]:
                state["failures"].append(qual)
                state["failed_coro"] = coro
                if close_on_fail:
                    coro.close()
                raise RuntimeError("task factory rejection")
        if original is not None:
            task = original(loop, coro, **kw)
        else:
            task = asyncio.Task(coro, loop=loop, **kw)
        if is_case:
            state["children"].append(task)
            if immediate_cancel:
                task.cancel()
        return task

    loop.set_task_factory(factory)
    return original, state


@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("close_on_fail", [False, True])
def test_task_creation_failure_matrix(tmp_path, width, close_on_fail):
    """任一创建位置失败（首/中/末用例、取消监听任务）均不留下孤儿任务。"""
    entered: list = []
    late: list = []

    class Local(FakeModel):
        async def complete(self, *args, **kwargs):
            entered.append(_current_task())
            await asyncio.Event().wait()
            late.append("late")
            return text_response("正确")

    async def main():
        loop = asyncio.get_running_loop()
        errors: list = []
        loop.set_exception_handler(lambda _l, ctx: errors.append(ctx))
        baseline = set(asyncio.all_tasks())
        for fail_at in range(1, width + 2):
            entered.clear()
            late.clear()
            original, state = _install_factory(
                loop, fail_at=fail_at, close_on_fail=close_on_fail)
            try:
                with pytest.raises(RuntimeError, match="task factory rejection"):
                    await EvalRunner(out_dir=tmp_path / f"out-{fail_at}").run(
                        [_case(f"c{i}", lambda: Local([])) for i in range(width)],
                        workdir_prefix=tmp_path / f"run-{fail_at}",
                        max_concurrency=2)
            finally:
                loop.set_task_factory(original)
            assert state["failures"], fail_at
            expected_children = fail_at - 1 if fail_at <= width else width
            assert len(state["children"]) == expected_children, fail_at
            assert all(t.done() for t in state["children"]), fail_at
            if state["failed_coro"] is not None:
                assert state["failed_coro"].cr_frame is None, fail_at
            assert not entered, fail_at
            assert not late, fail_at
            assert set(asyncio.all_tasks()) == baseline, fail_at
        await asyncio.sleep(0)
        assert not errors

    asyncio.run(main())


def test_waiting_management_failure_drains_created_tasks(tmp_path, monkeypatch):
    """等待管理自身抛普通异常时同样取消并排空已创建任务。"""
    entered: list = []

    class Local(FakeModel):
        async def complete(self, *args, **kwargs):
            entered.append("enter")
            await asyncio.Event().wait()
            return text_response("正确")

    async def main():
        loop = asyncio.get_running_loop()
        errors: list = []
        loop.set_exception_handler(lambda _l, ctx: errors.append(ctx))
        baseline = set(asyncio.all_tasks())
        original = loop.get_task_factory()
        _, state = _install_factory(loop, fail_at=None)
        real_wait = asyncio.wait
        calls = {"n": 0}

        async def failing_wait(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("等待管理失败")
            return await real_wait(*args, **kwargs)

        monkeypatch.setattr(asyncio, "wait", failing_wait)
        try:
            with pytest.raises(RuntimeError, match="等待管理失败"):
                await EvalRunner(out_dir=tmp_path / "out").run(
                    [_case(f"c{i}", lambda: Local([])) for i in range(3)],
                    workdir_prefix=tmp_path / "run", max_concurrency=2)
        finally:
            loop.set_task_factory(original)
            monkeypatch.setattr(asyncio, "wait", real_wait)
        assert len(state["children"]) == 3
        assert all(t.done() for t in state["children"])
        assert not entered
        assert set(asyncio.all_tasks()) == baseline
        await asyncio.sleep(0)
        assert not errors
        # 故障解除后新运行恢复正常
        report = await EvalRunner(out_dir=tmp_path / "out2").run(
            [_case("ok", lambda: FakeModel([text_response("正确")]))],
            workdir_prefix=tmp_path / "run2", max_concurrency=2)
        assert report.cases[0].passed

    asyncio.run(main())


def test_child_cancelled_before_first_schedule_cleans_up(tmp_path):
    """任务创建成功但尚未首次调度即被取消：父任务正确回收且无未处理异常。"""
    async def main():
        loop = asyncio.get_running_loop()
        errors: list = []
        loop.set_exception_handler(lambda _l, ctx: errors.append(ctx))
        baseline = set(asyncio.all_tasks())
        entered: list = []

        class Local(FakeModel):
            async def complete(self, *args, **kwargs):
                entered.append("enter")
                return text_response("正确")

        original = loop.get_task_factory()
        _, state = _install_factory(loop, fail_at=None, immediate_cancel=True)
        try:
            with pytest.raises(asyncio.CancelledError):
                await EvalRunner(out_dir=tmp_path / "out").run(
                    [_case(f"c{i}", lambda: Local([])) for i in range(2)],
                    workdir_prefix=tmp_path / "run", max_concurrency=2)
        finally:
            loop.set_task_factory(original)
        assert len(state["children"]) == 2
        assert all(t.done() and t.cancelled() for t in state["children"])
        assert not entered
        assert set(asyncio.all_tasks()) == baseline
        await asyncio.sleep(0)
        assert not errors

    asyncio.run(main())


def test_parent_and_child_cancelled_together_drains_all(tmp_path):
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
        runner = EvalRunner(out_dir=tmp_path / "evals")
        parent = asyncio.create_task(runner.run(
            [_case(f"c{i}", lambda i=i: Local(i)) for i in range(2)],
            workdir_prefix=tmp_path / "run", max_concurrency=2))
        try:
            deadline = asyncio.get_running_loop().time() + 3
            while len(entered) < 2:
                assert asyncio.get_running_loop().time() < deadline
                await asyncio.sleep(0)
            target = next(t for i, t in entered if i == 0)
            target.cancel()
            parent.cancel()
            with pytest.raises(asyncio.CancelledError):
                await parent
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
            await asyncio.gather(parent, return_exceptions=True)

    asyncio.run(go())


def test_repeated_parent_cancel_during_cleanup_drains(tmp_path):
    """清理阶段收到重复取消不得跳过剩余子任务回收。"""
    entered = []
    cleanup_entered = []
    all_entered, all_cleanup = asyncio.Event(), asyncio.Event()
    cleanup_release = asyncio.Event()
    closed, exited, late = [], [], []

    class Local(FakeModel):
        def __init__(self, idx):
            super().__init__([])
            self.idx = idx

        async def complete(self, *args, **kwargs):
            entered.append((self.idx, _current_task()))
            if len(entered) == 2:
                all_entered.set()
            try:
                await asyncio.Event().wait()
                late.append(self.idx)
                return text_response("正确")
            finally:
                exited.append(self.idx)

        async def aclose(self):
            cleanup_entered.append(self.idx)
            if len(cleanup_entered) == 2:
                all_cleanup.set()
            await cleanup_release.wait()
            closed.append(self.idx)

    async def go():
        runner = EvalRunner(out_dir=tmp_path / "evals")
        parent = asyncio.create_task(runner.run(
            [_case("c0", lambda: Local(0)), _case("c1", lambda: Local(1))],
            workdir_prefix=tmp_path / "run", max_concurrency=2))
        try:
            await asyncio.wait_for(all_entered.wait(), 2)
            target = next(t for i, t in entered if i == 0)
            assert target.cancel()          # 进入同批清理
            await asyncio.wait_for(all_cleanup.wait(), 2)
            parent.cancel()
            parent.cancel()
            await asyncio.sleep(0)
            assert not parent.done()
            cleanup_release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(parent, 2)
            assert sorted(closed) == [0, 1]
            assert sorted(exited) == [0, 1]
            assert late == []
        finally:
            cleanup_release.set()
            await asyncio.gather(parent, return_exceptions=True)

    asyncio.run(go())

def test_independent_runner_cancel_isolation(tmp_path):
    gates = [asyncio.Event(), asyncio.Event(), asyncio.Event()]
    entered, closed, late = [], [], []

    class Local(FakeModel):
        def __init__(self, idx):
            super().__init__([])
            self.idx = idx

        async def complete(self, *args, **kwargs):
            entered.append((self.idx, _current_task()))
            await gates[self.idx].wait()
            if self.idx != 0:
                late.append(self.idx)
            return text_response("正确")

        async def aclose(self):
            closed.append(self.idx)

    async def go():
        runner = EvalRunner(out_dir=tmp_path / "evals")
        first = asyncio.create_task(runner.run(
            [_case("a0", lambda: Local(0)), _case("a1", lambda: Local(1))],
            workdir_prefix=tmp_path / "first", max_concurrency=2))
        second = asyncio.create_task(runner.run(
            [_case("b2", lambda: Local(2))],
            workdir_prefix=tmp_path / "second", max_concurrency=2))
        try:
            deadline = asyncio.get_running_loop().time() + 3
            while not {0, 1} <= {i for i, _ in entered}:
                assert asyncio.get_running_loop().time() < deadline
                await asyncio.sleep(0)
            target = next(t for i, t in entered if i == 0)
            assert target.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            assert sorted(closed) == [0, 1]
            # 独立运行继续正常完成
            gates[2].set()
            report = await second
            assert [c.id for c in report.cases] == ["b2"]
            assert report.cases[0].passed
            assert 2 in late
            assert 1 not in late
            assert all(t.done() for _, t in entered)
        finally:
            for g in gates:
                g.set()
            await asyncio.gather(first, second, return_exceptions=True)

    asyncio.run(go())


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_concurrency_widths_preserve_order_and_identity(tmp_path, width):
    gates = [asyncio.Event() for _ in range(5)]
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
        runner = EvalRunner(out_dir=tmp_path / f"evals-{width}")
        task = asyncio.create_task(runner.run(
            [_case(f"c{i}", lambda i=i: Local(i),
                   grade=lambda ctx, i=i: ctx.result.text == f"答案{i}")
             for i in range(5)],
            workdir_prefix=tmp_path / f"run-{width}", max_concurrency=width))
        # 反序释放门，结果仍按输入顺序归位
        deadline = asyncio.get_running_loop().time() + 3
        while not task.done():
            assert asyncio.get_running_loop().time() < deadline
            for idx in reversed(range(5)):
                if idx in started and not gates[idx].is_set():
                    gates[idx].set()
            await asyncio.sleep(0)
        report = await task
        assert [c.id for c in report.cases] == [f"c{i}" for i in range(5)]
        assert all(c.passed for c in report.cases)
        assert sorted(closed) == [0, 1, 2, 3, 4]

    asyncio.run(go())


def test_scope_spawn_awaits_future_and_tracks_result():
    async def main():
        future = asyncio.get_running_loop().create_future()
        async with TaskScope() as scope:
            task = scope.spawn(future, name="future")
            assert scope.tasks == (task,)
            future.set_result(42)
            assert await task == 42

    asyncio.run(main())


def test_scope_spawn_create_failure_closes_unscheduled_coroutine(monkeypatch):
    async def main():
        loop = asyncio.get_running_loop()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)

            async def sample():
                return 1

            coro = sample()
            real_create = loop.create_task

            def reject(c, *args, **kwargs):
                raise RuntimeError("不能创建任务")

            monkeypatch.setattr(loop, "create_task", reject)
            scope = TaskScope()
            try:
                with pytest.raises(RuntimeError, match="不能创建任务"):
                    scope.spawn(coro)
            finally:
                monkeypatch.setattr(loop, "create_task", real_create)
            assert coro.cr_frame is None
            del coro
            gc.collect()
            await asyncio.sleep(0)
            assert not [w for w in caught if "never awaited" in str(w.message)]

    asyncio.run(main())


def test_scope_creation_failure_drains_already_created_tasks(monkeypatch):
    async def main():
        loop = asyncio.get_running_loop()
        gate = asyncio.Event()
        started, exited, created = [], [], []

        async def worker(idx):
            started.append(idx)
            try:
                await gate.wait()
            finally:
                exited.append(idx)

        real_create = loop.create_task
        calls = {"n": 0}

        def fail_second(coro, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("第二个任务创建失败")
            task = real_create(coro, *args, **kwargs)
            created.append(task)
            return task

        async def run_body():
            c1, c2, c3 = worker(1), worker(2), worker(3)
            async with TaskScope() as scope:
                scope.spawn(c1)
                try:
                    scope.spawn(c2)
                except BaseException:
                    c2.close()
                    c3.close()
                    raise
                scope.spawn(c3)

        monkeypatch.setattr(loop, "create_task", fail_second)
        try:
            with pytest.raises(RuntimeError, match="第二个任务创建失败"):
                await run_body()
        finally:
            monkeypatch.setattr(loop, "create_task", real_create)
        # 第一个已创建任务在离开作用域前被取消并等待结束
        assert len(created) == 1
        assert created[0].done()
        assert created[0].cancelled()
        assert not started
        gate.set()
        await asyncio.sleep(0)
        assert not exited

    asyncio.run(main())


def test_parallel_tool_task_creation_failure_no_orphans(tmp_path, monkeypatch):
    """并行工具任务创建中途失败：已创建任务被回收，无未调度协程/孤儿任务。"""
    @tool(name="slow_a", description="并行工具 A", parallel_safe=True, risk="read_only")
    async def slow_a() -> str:
        """A。

        Returns:
            结果。
        """
        await asyncio.Event().wait()
        return "a"

    @tool(name="slow_b", description="并行工具 B", parallel_safe=True, risk="read_only")
    async def slow_b() -> str:
        """B。

        Returns:
            结果。
        """
        await asyncio.Event().wait()
        return "b"

    model = FakeModel([
        tool_call_response(("slow_a", {}), ("slow_b", {})),
        text_response("完成"),
    ])
    agent = Agent(model, tools=[slow_a, slow_b], workdir=tmp_path,
                  permission_mode="allow_all")

    async def main():
        loop = asyncio.get_running_loop()
        errors: list = []
        loop.set_exception_handler(lambda _l, ctx: errors.append(ctx))
        baseline = set(asyncio.all_tasks())
        real_create = loop.create_task
        calls = {"n": 0}
        created, failed_coro = [], []

        def fail_at_second(coro, *args, **kwargs):
            if getattr(coro, "__qualname__", "").endswith("Agent._execute.<locals>.one"):
                calls["n"] += 1
                if calls["n"] == 2:
                    failed_coro.append(coro)
                    raise RuntimeError("并行工具任务创建失败")
            task = real_create(coro, *args, **kwargs)
            if getattr(coro, "__qualname__", "").endswith("Agent._execute.<locals>.one"):
                created.append(task)
            return task

        monkeypatch.setattr(loop, "create_task", fail_at_second)
        try:
            with pytest.raises(RuntimeError, match="并行工具任务创建失败"):
                await agent.run("并行任务")
        finally:
            monkeypatch.setattr(loop, "create_task", real_create)
        assert len(created) == 1 and created[0].done()
        assert failed_coro and failed_coro[0].cr_frame is None
        assert set(asyncio.all_tasks()) == baseline
        await asyncio.sleep(0)
        assert not errors

    asyncio.run(main())


def test_cancelled_signal_waiter_cleans_batch_without_orphan(tmp_path):
    """管理任务（取消监听）被取消时不能当成功结果忽略，需回收同批执行任务。"""
    entered = []
    gate = asyncio.Event()

    class Local(FakeModel):
        async def complete(self, *args, **kwargs):
            entered.append(_current_task())
            await gate.wait()
            return text_response("正确")

    async def main():
        loop = asyncio.get_running_loop()
        errors = []
        loop.set_exception_handler(lambda _l, ctx: errors.append(ctx))
        baseline = set(asyncio.all_tasks())
        original = loop.get_task_factory()
        children, waiter_cancelled = [], []

        def factory(loop, coro, **kw):
            qual = getattr(coro, "__qualname__", "")
            task = asyncio.Task(coro, loop=loop, **kw)
            if qual.endswith("EvalRunner.run.<locals>._bounded"):
                children.append(task)
            elif qual == "Event.wait":
                task.cancel()
                waiter_cancelled.append(task)
            return task

        loop.set_task_factory(factory)
        try:
            with pytest.raises(asyncio.CancelledError):
                await EvalRunner(out_dir=tmp_path / "out").run(
                    [_case(f"c{i}", lambda: Local([])) for i in range(2)],
                    workdir_prefix=tmp_path / "run", max_concurrency=2)
        finally:
            loop.set_task_factory(original)
            gate.set()
        assert waiter_cancelled
        assert all(t.done() for t in children)
        assert all(t.done() for t in entered)
        assert set(asyncio.all_tasks()) == baseline
        await asyncio.sleep(0)
        assert not errors

    asyncio.run(main())
