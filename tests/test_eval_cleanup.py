"""F03-C：资源清理的取消语义、进度与事件循环活性。

覆盖：
- aclose 等待已取消 Future / 自身抛 CancelledError / 普通异常 / 正常关闭；
- 清理期间父任务外部取消与重复取消；
- 已完成清理步骤不会因后续步骤被取消而重复执行；
- 多资源部分成功、部分失败仍继续清理剩余资源；
- MCP 类资源保持创建任务内关闭；
- 独立运行的调度不被单个运行的清理故障影响；
- 独立进程外部看门狗检测清理忙循环（同一事件循环内超时不可靠）。
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from svtagent import Agent, FakeModel, text_response
from svtagent.evals import EvalCase
from svtagent.tools.base import Tool


def _case(cid, factory, grade=None, **kw):
    return EvalCase(id=cid, task="任务", model_factory=factory,
                    grade=grade or (lambda ctx: True), **kw)


def _make_tool(name: str, aclose):
    return Tool(
        name=name,
        description=name,
        parameters={"type": "object", "properties": {}},
        func=lambda **kw: "ok",
        risk="read_only",
        parallel_safe=True,
        aclose=aclose,
    )


def _pkg_root() -> str:
    return str(Path(__file__).resolve().parents[1])


def _run_isolated(script: str, timeout: float = 8.0) -> dict:
    """在独立进程运行场景；忙循环会被外部超时直接终止并判失败。"""
    env = dict(os.environ)
    env["PYTHONPATH"] = _pkg_root() + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            check=False, capture_output=True, text=True, timeout=timeout, env=env,
        )
    except subprocess.TimeoutExpired:
        raise AssertionError(
            f"清理阻塞事件循环超过 {timeout}s（独立进程看门狗已终止）") from None
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    lines = [line for line in proc.stdout.strip().splitlines() if line.strip()]
    assert lines, f"无观测输出: stderr={proc.stderr}"
    return json.loads(lines[-1])


# ---------------------------------------------------------------- 直接清理语义


def test_logging_failure_cannot_abort_remaining_cleanup(monkeypatch, caplog):
    import logging

    from svtagent.lifecycle import run_cleanup_steps

    visits = []

    def fail():
        raise ValueError("application failure")

    class BrokenHandler(logging.Handler):
        def emit(self, record):
            visits.append("log")
            raise RuntimeError("log failure")

    logger = logging.getLogger("svtagent.lifecycle")
    monkeypatch.setattr(logger, "handlers", [BrokenHandler()])
    with caplog.at_level(logging.DEBUG, logger=logger.name):
        report = asyncio.run(run_cleanup_steps([("first", fail), ("last", lambda: visits.append("close"))]))
    assert visits == ["log", "close"]
    assert report.completed == ["last"]
    assert len(report.failures) == 1 and isinstance(report.failures[0].error, ValueError)


def test_close_aclose_awaiting_cancelled_future_called_once_and_others_closed(tmp_path, monkeypatch):
    """aclose 等待已取消 Future：自身取消记失败，不重试，不阻断其他资源。"""
    async def main():
        loop = asyncio.get_running_loop()
        errors: list = []
        loop.set_exception_handler(lambda _l, ctx: errors.append(ctx))
        done = loop.create_future()
        done.cancel()
        callbacks = []
        loop.call_soon(lambda: callbacks.append("ran"))
        model = FakeModel([text_response("正确")])
        close_calls = []

        async def aclose():
            close_calls.append(asyncio.current_task())
            await done

        monkeypatch.setattr(model, "aclose", aclose)
        tool_calls = []
        t1 = _make_tool("t1", lambda: tool_calls.append("t1"))
        t2 = _make_tool("t2", lambda: tool_calls.append("t2"))
        agent = Agent(model, tools=[t1, t2], workdir=tmp_path,
                      permission_mode="allow_all")
        reporter = asyncio.create_task(agent.close())
        report = await asyncio.wait_for(reporter, 2)
        assert close_calls == [reporter] or len(close_calls) == 1
        assert tool_calls == ["t1", "t2"]
        assert [f.resource for f in report.failures] == ["model"]
        assert isinstance(report.failures[0].error, asyncio.CancelledError)
        assert sorted(report.completed) == ["tool:t1", "tool:t2", "unbind"]
        assert report.cancel is None
        assert callbacks == ["ran"]
        assert not errors

    asyncio.run(main())


def test_close_aclose_raising_cancelled_error_is_resource_failure(tmp_path, monkeypatch):
    """aclose 自身抛 CancelledError 不得被当成运行取消或导致无界重试。"""
    async def main():
        model = FakeModel([text_response("正确")])
        calls = []

        async def aclose():
            calls.append("model")
            raise asyncio.CancelledError("资源自身取消")

        monkeypatch.setattr(model, "aclose", aclose)
        closed = []
        tool = _make_tool("after", lambda: closed.append("after"))
        agent = Agent(model, tools=[tool], workdir=tmp_path,
                      permission_mode="allow_all")
        report = await asyncio.wait_for(agent.close(), 2)
        assert calls == ["model"]
        assert closed == ["after"]
        assert [f.resource for f in report.failures] == ["model"]
        assert report.cancel is None
        assert "tool:after" in report.completed

    asyncio.run(main())


def test_close_ordinary_errors_continue_remaining_resources(tmp_path, monkeypatch):
    async def main():
        model = FakeModel([text_response("正确")])

        async def aclose():
            raise RuntimeError("模型关闭失败")

        monkeypatch.setattr(model, "aclose", aclose)
        calls = []

        def bad_tool():
            calls.append("bad")
            raise RuntimeError("工具关闭失败")

        def good_tool():
            calls.append("good")

        agent = Agent(model, tools=[_make_tool("bad", bad_tool),
                                    _make_tool("good", good_tool)],
                      workdir=tmp_path, permission_mode="allow_all")
        report = await asyncio.wait_for(agent.close(), 2)
        assert calls == ["bad", "good"]
        assert [f.resource for f in report.failures] == ["model", "tool:bad"]
        assert report.completed == ["unbind", "tool:good"] or (
            "tool:good" in report.completed)
        assert report.cancel is None

    asyncio.run(main())


def test_close_normal_and_repeated_explicit_calls(tmp_path, monkeypatch):
    async def main():
        model = FakeModel([text_response("正确")])
        calls = []

        async def aclose():
            calls.append("model")

        monkeypatch.setattr(model, "aclose", aclose)
        tool = _make_tool("one", lambda: calls.append("tool"))
        agent = Agent(model, tools=[tool], workdir=tmp_path,
                      permission_mode="allow_all")
        first = await agent.close()
        assert first.ok and calls == ["model", "tool"]
        # 显式重复 close 仍是新的一轮清理（保持既有的工具惰性重建契约）
        second = await agent.close()
        assert second.ok and calls == ["model", "tool", "model", "tool"]

    asyncio.run(main())


def test_close_external_cancel_during_cleanup_completes_then_reraises(tmp_path, monkeypatch):
    """清理期间收到外部取消：完成剩余清理后向上传播取消，不丢弃资源。"""
    async def main():
        entered = asyncio.Event()
        release = asyncio.Event()
        model = FakeModel([text_response("正确")])
        calls = []

        async def aclose():
            calls.append("model-enter")
            entered.set()
            await release.wait()
            calls.append("model-closed")

        monkeypatch.setattr(model, "aclose", aclose)
        closed_tool = []
        agent = Agent(model, tools=[_make_tool("after", lambda: closed_tool.append("after"))],
                      workdir=tmp_path, permission_mode="allow_all")
        task = asyncio.create_task(agent.close())
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        task.cancel()   # 重复取消
        await asyncio.sleep(0)
        release.set()
        try:
            await asyncio.wait_for(task, 2)
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("外部取消应在清理完成后继续传播")
        assert closed_tool == ["after"]
        assert calls.count("model-closed") == 1
        assert agent.last_cleanup_report is not None
        assert agent.last_cleanup_report.cancel is not None
        assert not agent.last_cleanup_report.failures

    asyncio.run(main())


def test_close_interrupted_step_does_not_rerun_completed_steps(tmp_path, monkeypatch):
    """前一步已完成，后续步骤被外部取消打断：只重试被中断步骤。"""
    async def main():
        entered = asyncio.Event()
        release = asyncio.Event()
        model_calls = []
        model = FakeModel([text_response("正确")])

        async def aclose():
            model_calls.append("model")

        monkeypatch.setattr(model, "aclose", aclose)
        tool1_calls = []

        async def tool1_close():
            tool1_calls.append("enter")
            entered.set()
            await release.wait()
            tool1_calls.append("closed")

        tool2_closed = []
        agent = Agent(
            model,
            tools=[_make_tool("t1", tool1_close),
                   _make_tool("t2", lambda: tool2_closed.append("t2"))],
            workdir=tmp_path, permission_mode="allow_all")
        task = asyncio.create_task(agent.close())
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        await asyncio.sleep(0)
        release.set()
        try:
            await asyncio.wait_for(task, 2)
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("应传播外部取消")
        assert model_calls == ["model"]          # 已完成步骤不重复
        assert tool1_calls == ["enter", "enter", "closed"] or (
            tool1_calls.count("closed") == 1 and tool1_calls.count("enter") == 2)
        assert tool2_closed == ["t2"]

    asyncio.run(main())


def test_close_partial_success_and_failure_report(tmp_path, monkeypatch):
    async def main():
        model = FakeModel([text_response("正确")])

        async def model_close():
            raise RuntimeError("模型失败")

        monkeypatch.setattr(model, "aclose", model_close)

        def self_cancel_tool():
            raise asyncio.CancelledError("工具自身取消")

        async def ok_tool():
            return None

        agent = Agent(model, tools=[_make_tool("bad_cancel", self_cancel_tool),
                                    _make_tool("ok", ok_tool)],
                      workdir=tmp_path, permission_mode="allow_all")
        report = await asyncio.wait_for(agent.close(), 2)
        assert {f.resource for f in report.failures} == {"model", "tool:bad_cancel"}
        assert "tool:ok" in report.completed
        assert report.cancel is None
        assert not report.ok

    asyncio.run(main())


def test_close_mcp_connection_in_creating_task_even_when_cancelled(tmp_path):
    """MCP 等作用域资源必须在创建它的任务内关闭，外部取消打断后同任务续清。"""
    async def main():
        me = asyncio.current_task()
        assert me is not None
        entered = asyncio.Event()
        release = asyncio.Event()
        close_calls = []
        closed = []

        class FakeConn:
            name = "fake"

            async def close(self):
                close_calls.append(asyncio.current_task())
                entered.set()
                await release.wait()
                closed.append("mcp")

        agent = Agent(FakeModel([text_response("正确")]), tools=[],
                      workdir=tmp_path, permission_mode="allow_all")
        agent._mcp.append(FakeConn())

        async def watcher():
            await entered.wait()
            me.cancel()
            await asyncio.sleep(0)
            release.set()

        watch = asyncio.create_task(watcher())
        try:
            await agent.close()
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("外部取消应传播")
        finally:
            release.set()
            await asyncio.gather(watch, return_exceptions=True)
        assert closed == ["mcp"]
        assert all(task is me for task in close_calls)
        assert len(close_calls) >= 1

    asyncio.run(main())


def test_independent_agents_remain_schedulable_when_one_cleanup_fails(tmp_path, monkeypatch):
    async def main():
        ticks = []

        async def heartbeat():
            for i in range(20):
                ticks.append(i)
                await asyncio.sleep(0)

        bad_model = FakeModel([text_response("正确")])
        done = asyncio.get_running_loop().create_future()
        done.cancel()

        async def bad_close():
            await done

        monkeypatch.setattr(bad_model, "aclose", bad_close)
        good = Agent(FakeModel([text_response("正确")]), tools=[],
                     workdir=tmp_path, permission_mode="allow_all")
        bad = Agent(bad_model, tools=[_make_tool("t", lambda: None)],
                    workdir=tmp_path, permission_mode="allow_all")
        hb = asyncio.create_task(heartbeat())
        good_report = asyncio.create_task(good.close())
        bad_report = asyncio.create_task(bad.close())
        reports = await asyncio.wait_for(
            asyncio.gather(good_report, bad_report), 2)
        await asyncio.wait_for(hb, 2)
        assert reports[0].ok
        assert [f.resource for f in reports[1].failures] == ["model"]
        assert len(ticks) == 20

    asyncio.run(main())


# ---------------------------------------------------------------- 独立进程看门狗


_ISOLATED_COMMON = r"""
import asyncio, json
from svtagent import FakeModel, text_response
from svtagent.evals import EvalCase, EvalRunner
from svtagent.tools.base import Tool

def make_tool(name, aclose):
    return Tool(name=name, description=name,
                parameters={"type": "object", "properties": {}},
                func=lambda **kw: "ok", risk="read_only",
                parallel_safe=True, aclose=aclose)
"""


def test_eval_runner_cancelled_future_cleanup_watchdog(tmp_path):
    """原始 F03-C 场景（独立进程看门狗）：aclose 等待已取消 Future 不得重试/饿死。"""
    script = _ISOLATED_COMMON + r"""
async def main():
    loop = asyncio.get_running_loop()
    errors = []
    loop.set_exception_handler(lambda _l, ctx: errors.append(str(ctx.get('message'))))
    tick = asyncio.Event()
    calls = 0
    class Model(FakeModel):
        def __init__(self):
            super().__init__([text_response('正确')])
            self.done = asyncio.get_running_loop().create_future()
            self.done.cancel()
        async def aclose(self):
            nonlocal calls
            calls += 1
            if calls == 1:
                asyncio.get_running_loop().call_soon(tick.set)
            await self.done
    tool_closed = []
    holder = {}
    def factory():
        m = Model()
        holder['m'] = m
        return m
    case = EvalCase(id='close', task='测试', model_factory=factory,
                    grade=lambda ctx: True,
                    tools=[make_tool('t', lambda: tool_closed.append('t'))])
    report = await EvalRunner(out_dir=__import__('pathlib').Path(__import__('tempfile').mkdtemp())).run(
        [case], workdir_prefix=__import__('pathlib').Path(__import__('tempfile').mkdtemp()))
    # 回调必须在前景任务返回前得到执行（不被忙循环饿死）
    print(json.dumps(dict(aclose_calls=calls, outcome='finished',
                          passed=report.cases[0].passed,
                          tool_closed=tool_closed, tick_ran=tick.is_set(),
                          outer_cancel=asyncio.current_task().cancelling(),
                          errors=errors)))
asyncio.run(main())
"""
    out = _run_isolated(script)
    assert out["aclose_calls"] == 1
    assert out["outcome"] == "finished" and out["passed"] is True
    assert out["tool_closed"] == ["t"]
    assert out["tick_ran"] is True
    assert out["outer_cancel"] == 0
    assert out["errors"] == []


def test_eval_runner_self_cancelled_aclose_does_not_cancel_run_watchdog(tmp_path):
    """aclose 自身抛 CancelledError 不是运行取消；独立进程防旧实现忙循环。"""
    script = _ISOLATED_COMMON + r"""
async def main():
    calls = 0
    class Model(FakeModel):
        def __init__(self):
            super().__init__([text_response('正确')])
        async def aclose(self):
            nonlocal calls
            calls += 1
            raise asyncio.CancelledError('资源自身取消')
    case = EvalCase(id='self-cancel', task='测试',
                    model_factory=lambda: Model(), grade=lambda ctx: True)
    report = await EvalRunner(out_dir=__import__('pathlib').Path(__import__('tempfile').mkdtemp())).run(
        [case], workdir_prefix=__import__('pathlib').Path(__import__('tempfile').mkdtemp()))
    print(json.dumps(dict(calls=calls, passed=report.cases[0].passed,
                          stop_reason=report.cases[0].stop_reason)))
asyncio.run(main())
"""
    out = _run_isolated(script)
    assert out["calls"] == 1
    assert out["passed"] is True and out["stop_reason"] == "end_turn"


def test_eval_runner_cleanup_failure_does_not_block_other_run_watchdog(tmp_path):
    """一个用例清理失败时，同批其他用例仍被调度并完成。"""
    script = _ISOLATED_COMMON + r"""
async def main():
    ticks = []
    class Bad(FakeModel):
        def __init__(self):
            super().__init__([text_response('正确')])
        async def aclose(self):
            fut = asyncio.get_running_loop().create_future()
            fut.cancel()
            await fut
    class Good(FakeModel):
        def __init__(self):
            super().__init__([text_response('正确')])
        async def aclose(self):
            ticks.append('closed')
    async def ticker():
        for _ in range(5):
            ticks.append('tick')
            await asyncio.sleep(0)
    hb = asyncio.create_task(ticker())
    cases = [
        EvalCase(id='bad', task='测试', model_factory=lambda: Bad(), grade=lambda ctx: True),
        EvalCase(id='good', task='测试', model_factory=lambda: Good(), grade=lambda ctx: True),
    ]
    report = await EvalRunner(out_dir=__import__('pathlib').Path(__import__('tempfile').mkdtemp())).run(
        cases, workdir_prefix=__import__('pathlib').Path(__import__('tempfile').mkdtemp()),
        max_concurrency=2)
    await hb
    print(json.dumps(dict(ids=[c.id for c in report.cases],
                          passed=[c.passed for c in report.cases],
                          ticks=ticks.count('tick'), closed=ticks.count('closed'))))
asyncio.run(main())
"""
    out = _run_isolated(script)
    assert out["ids"] == ["bad", "good"]
    assert out["passed"] == [True, True]
    assert out["ticks"] == 5
    assert out["closed"] == 1
