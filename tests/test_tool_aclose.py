"""工具生命周期钩子与 Agent.close(close_tools=)（审查 R4-1）。

Tool.aclose 是 Tool 协议的可选部分：持有常驻资源的工具（内置 bash 的常驻
shell）据此在 Agent.close() 时确定性释放。审批挂起只关 MCP、不结束常驻
shell——批准后还要接着用它的 cwd/环境变量。
"""
import asyncio
import os
import subprocess
from pathlib import Path

import pytest

from svtagent import Agent, FakeModel, text_response, tool, tool_call_response
from svtagent.permissions import Allow, Suspend
from svtagent.tools.builtin import default_tools


def test_parent_close_cascades_to_sub_agent(tmp_path):
    """父 agent close 时级联释放子代理资源（task.aclose = sub_agent.close）。"""
    closed: list = []

    @tool(name="sub_closer", risk="read_only", parallel_safe=True)
    async def sub_closer(x: str = "a") -> str:
        """子代理持有的占位资源。

        Args:
            x: 任意。
        """
        return x

    sub_closer.aclose = lambda: closed.append("sub")
    sub = Agent(FakeModel([text_response("子完成")]), tools=[sub_closer],
                workdir=tmp_path, permission_mode="allow_all")
    parent = Agent(
        FakeModel([tool_call_response(("task", {"prompt": "x"})), text_response("父完成")]),
        tools=[sub.as_tool()], workdir=tmp_path, permission_mode="allow_all")

    async def main():
        r = await parent.run("委派")
        assert r.stop_reason == "end_turn"
        assert closed == []                      # 运行期间不释放
        await parent.close()
        assert closed == ["sub"]                 # 级联释放
        await parent.close()                     # 可重复调用

    asyncio.run(main())


def test_fanout_runner_releases_own_resources(tmp_path, monkeypatch):
    """fan-out 的派生实例用完即 close（close_tools=False：工具对象与兄弟共享，
    不强制结束；释放的是派生实例自己的 MCP 等资源）。实例绑定的委派不关
    （生命周期归父 agent）。"""
    closed: list = []
    close_calls: list = []

    @tool(name="fan_closer", risk="read_only", parallel_safe=True)
    async def fan_closer(x: str = "a") -> str:
        """子代理持有的占位资源。

        Args:
            x: 任意。
        """
        return x

    fan_closer.aclose = lambda: closed.append("fan")
    sub = Agent(FakeModel([text_response("子完成")]), tools=[fan_closer],
                workdir=tmp_path, permission_mode="allow_all")

    orig_close = Agent.close

    async def spy_close(self, *, close_tools: bool = True):
        close_calls.append((id(self), close_tools))
        await orig_close(self, close_tools=close_tools)

    monkeypatch.setattr(Agent, "close", spy_close)

    parent = Agent(
        FakeModel([tool_call_response(("task", {"prompt": "x"})), text_response("父完成")]),
        tools=[sub.as_tool(parallel_safe=True)], workdir=tmp_path, permission_mode="allow_all")

    async def main():
        r = await parent.run("委派")
        assert r.stop_reason == "end_turn" and r.text == "父完成"
        spawned_closes = [ct for sid, ct in close_calls if sid != id(sub)]
        assert spawned_closes, "派生实例应被显式 close"
        assert all(not ct for ct in spawned_closes)   # close_tools=False

    asyncio.run(main())

needs_bash = pytest.mark.skipif(
    os.name == "nt" or not Path("/bin/bash").exists(), reason="需要 /bin/bash")


def _alive(marker: str) -> list[str]:
    """精确匹配本测试实例启动的 sleep，避免并行测试相互干扰。"""
    r = subprocess.run(["pgrep", "-fx", marker.replace(".", "[.]")], check=False, capture_output=True, text=True)
    return r.stdout.split()


def _closer_tools(closed: list):
    @tool(name="sync_closer", risk="read_only", parallel_safe=True)
    async def sync_closer(x: str = "a") -> str:
        """无副作用的占位工具。

        Args:
            x: 任意。
        """
        return x

    @tool(name="async_closer", risk="read_only", parallel_safe=True)
    async def async_closer(x: str = "a") -> str:
        """无副作用的占位工具。

        Args:
            x: 任意。
        """
        return x

    @tool(name="plain", risk="read_only", parallel_safe=True)
    async def plain(x: str = "a") -> str:
        """无副作用的占位工具。

        Args:
            x: 任意。
        """
        return x

    async def close_async():
        closed.append("async")

    sync_closer.aclose = lambda: closed.append("sync")
    async_closer.aclose = close_async
    return sync_closer, async_closer, plain


def test_agent_close_calls_tool_aclose(tmp_path):
    """Agent.close() 调用带 aclose 的工具（同步与 async 钩子、含延迟加载的）；
    close_tools=False 不调；可重复调用。"""
    closed: list = []
    sync_closer, async_closer, plain = _closer_tools(closed)

    async def main():
        agent = Agent(FakeModel([]), tools=[sync_closer, plain],
                      deferred_tools=["sync_closer"], workdir=tmp_path,
                      permission_mode="allow_all")
        await agent.close(close_tools=False)
        assert closed == []
        await agent.close()
        assert closed == ["sync"]             # 延迟加载（未进注册表）的工具也被释放

        agent2 = Agent(FakeModel([]), tools=[sync_closer, async_closer, plain],
                       workdir=tmp_path, permission_mode="allow_all")
        closed.clear()
        await agent2.close()
        assert sorted(closed) == ["async", "sync"]
        await agent2.close()
        assert sorted(closed) == ["async", "async", "sync", "sync"]   # 每次都调（资源惰性重建）

    asyncio.run(main())


@needs_bash
def test_agent_close_ends_persistent_shell(tmp_path):
    """内置 bash 的 aclose 结束常驻 shell（含后台任务）；之后 agent 仍可用（shell 自动重启）。"""

    marker = f"sleep 97.37{os.getpid()}"

    async def main():
        model = FakeModel([
            tool_call_response(("bash", {"command": f"{marker} & echo started"})),
            text_response("done"),
            tool_call_response(("bash", {"command": "echo back"})),
            text_response("done again"),
        ])
        agent = Agent(model, workdir=tmp_path, permission_mode="allow_all")
        await agent.run("起个后台任务")
        assert _alive(marker)
        await agent.close()
        await asyncio.sleep(0.3)
        assert not _alive(marker), "close 后后台任务仍在运行（孤儿）"
        r = await agent.run("close 之后再用")
        assert r.stop_reason == "end_turn" and r.text == "done again"
        await agent.close()

    try:
        asyncio.run(main())
    finally:
        subprocess.run(["pkill", "-fx", marker.replace(".", "[.]")], check=False, capture_output=True)


@needs_bash
def test_suspend_keeps_persistent_shell(tmp_path):
    """审批挂起只关 MCP，不结束常驻 shell：批准后 export 的环境变量还在。"""

    @tool(name="deploy", risk="dangerous")
    async def deploy(target: str) -> str:
        """部署。

        Args:
            target: 目标。
        """
        return "deployed"

    model = FakeModel([
        tool_call_response(("bash", {"command": "export SVT_KEEP=alive"})),
        tool_call_response(("deploy", {"target": "prod"})),
        tool_call_response(("bash", {"command": "echo keep=$SVT_KEEP"})),
        text_response("done"),
    ])
    agent = Agent(model, tools=[*default_tools(workdir=tmp_path), deploy],
                  workdir=tmp_path,
                  permission_hook=lambda t, a: Suspend(reason="审批") if t.name == "deploy" else Allow())

    async def main():
        r1 = await agent.run("部署")
        assert r1.stop_reason == "suspended"
        r2 = await agent.resume(Allow())
        assert r2.stop_reason == "end_turn" and r2.text == "done"
        results = [getattr(b, "content", "")
                   for m in agent.messages if m.role == "user" and not isinstance(m.content, str)
                   for b in m.blocks]
        assert any("keep=alive" in c for c in results)
        await agent.close()

    asyncio.run(main())
