"""MCP 集成测试：通过官方 SDK 与真实 stdio server 全链路（连接 → 列工具 → 调用 → 循环内回喂）。"""
import asyncio
import sys
from pathlib import Path

import pytest

from svtagent import Agent, FakeModel, text_response, tool_call_response

SERVER = Path(__file__).parent / "fixtures" / "mcp_echo_server.py"


def test_mcp_http_client_matches_installed_sdk(monkeypatch):
    """用实际 SDK 的调用签名检查带请求头的连接，不请求远程服务。"""
    import inspect
    from importlib.metadata import version

    import mcp.client.streamable_http as sdk

    from svtagent.mcp_client import McpConnection

    class Connected(Exception):
        pass

    name = "streamable_http_client" if hasattr(sdk, "streamable_http_client") else "streamablehttp_client"
    signature = inspect.signature(getattr(sdk, name))
    opened = []

    def intercept(*args, **kwargs):
        params = signature.bind(*args, **kwargs).arguments
        client = params.get("http_client")
        if client is None:
            # 旧版 SDK 通过工厂接收 HTTP 客户端，模拟它的实际调用约定。
            assert callable(params["httpx_client_factory"])
            assert params["headers"]["X-Run"] == "1"
            client = params["httpx_client_factory"](headers=params["headers"], timeout=30, auth=None)
        opened.append(client)
        expected = "httpx" if version("mcp").startswith("1.") else "httpx2"
        assert type(client).__module__.split(".")[0] == expected
        assert client.headers["X-Run"] == "1"
        assert not client.trust_env and not client.follow_redirects
        raise Connected()

    monkeypatch.setattr(sdk, name, intercept)
    conn = McpConnection("echo", url="https://example.invalid", headers={"X-Run": "1"}, strict_http=True)
    async def scenario():
        try:
            with pytest.raises(Connected):
                await conn.start()
        finally:
            if name == "streamablehttp_client":  # 代替旧 SDK 关闭工厂创建的实例。
                for client in opened:
                    await client.aclose()
        assert len(opened) == 1 and opened[0].is_closed

    asyncio.run(scenario())


@pytest.mark.parametrize("repeat", [False, True])
def test_mcp_list_tools_uses_sdk_pagination(monkeypatch, repeat):
    import inspect

    from mcp import ClientSession
    from mcp.types import ListToolsResult, PaginatedRequestParams

    from svtagent.mcp_client import McpConnection

    signature = inspect.signature(ClientSession.list_tools)
    cursors = []

    class Pages:
        async def list_tools(self, *, params=None):
            signature.bind(self, params=params)
            if params is not None:
                assert isinstance(params, PaginatedRequestParams)
            cursors.append(params.cursor if params is not None else None)
            return ListToolsResult.model_validate({
                "tools": [{"name": f"tool{len(cursors)}", "inputSchema": {"type": "object"}}],
                "nextCursor": "next" if params is None or repeat else None,
            })

    conn = McpConnection("pages", command="unused")
    monkeypatch.setattr(conn, "session", Pages())
    if repeat:
        with pytest.raises(ValueError, match="分页异常"):
            asyncio.run(conn.list_tools())
    else:
        assert [tool.name for tool in asyncio.run(conn.list_tools())] == ["tool1", "tool2"]
    assert cursors == [None, "next"]


def make_agent(model, tmp_path, tools=None):
    return Agent(model, tools, workdir=tmp_path, permission_mode="allow_all")


def test_mcp_stdio_connect_and_call(tmp_path):
    pytest.importorskip("mcp")
    agent = make_agent(FakeModel([]), tmp_path)

    async def main():
        try:
            added = await agent.connect_mcp("echo", command=sys.executable, args=[str(SERVER)])
            assert "mcp__echo__echo" in added
            assert "mcp__echo__add" in added

            t = agent.registry.get("mcp__echo__echo")
            assert t.source == "mcp" and t.risk == "network"
            r = await t.run({"text": "你好"})
            assert not r.is_error and "echo: 你好" in r.content

            r2 = await agent.registry.get("mcp__echo__add").run({"a": 2, "b": 40})
            assert "42" in r2.content
        finally:
            await agent.close()

    asyncio.run(main())


def test_mcp_duplicate_server_rejected(tmp_path):
    pytest.importorskip("mcp")
    agent = make_agent(FakeModel([]), tmp_path)

    async def main():
        try:
            await agent.connect_mcp("echo", command=sys.executable, args=[str(SERVER)])
            with pytest.raises(ValueError, match="已连接"):
                await agent.connect_mcp("echo", command=sys.executable, args=[str(SERVER)])
        finally:
            await agent.close()

    asyncio.run(main())


def test_mcp_tool_in_agent_loop(tmp_path):
    pytest.importorskip("mcp")
    model = FakeModel([
        tool_call_response(("mcp__echo__add", {"a": 2, "b": 3})),
        text_response("两数之和是 5"),
    ])
    agent = make_agent(model, tmp_path)

    async def main():
        try:
            await agent.connect_mcp("echo", command=sys.executable, args=[str(SERVER)])
            return await agent.run("算 2+3")
        finally:
            await agent.close()

    result = asyncio.run(main())
    tr = agent.messages[2].blocks[0]
    assert not tr.is_error and "5" in tr.content
    assert result.text == "两数之和是 5"


# ---------------------------------------------------------------- P1-2 健壮性


def test_looks_like_connection_error_classification():
    from svtagent.mcp_client import looks_like_connection_error

    class ClosedResourceError(Exception): ...
    class MCPError(Exception): ...
    class ConnectionClosedError(MCPError): ...
    class RequestTimeoutError(MCPError): ...

    assert not looks_like_connection_error(RuntimeError("参数错误"))
    assert looks_like_connection_error(ClosedResourceError())
    assert looks_like_connection_error(MCPError("Connection closed"))
    assert looks_like_connection_error(ConnectionClosedError("stream ended"))
    assert not looks_like_connection_error(RequestTimeoutError("timeout"))
    assert not looks_like_connection_error(type("ConnectionClosedError", (Exception,), {})())
    assert looks_like_connection_error(ExceptionGroup("g", [ValueError("v"), ClosedResourceError()]))
    assert not looks_like_connection_error(ExceptionGroup("g", [ValueError("v")]))


def test_mcp_reconnects_after_server_crash(tmp_path):
    """server 自杀后：同调用自动重建重试、后续调用再次自动重建成功。"""
    pytest.importorskip("mcp")
    agent = make_agent(FakeModel([]), tmp_path)

    async def main():
        try:
            await agent.connect_mcp("echo", command=sys.executable, args=[str(SERVER)])
            reconnects = []
            agent.on("mcp_reconnecting", lambda ev: reconnects.append(ev.data["server"]))

            # die 杀掉 server #1 → 自动重建 → 新 server 再次执行 die 自杀 → 重试失败回喂
            r1 = await agent.registry.get("mcp__echo__die").run({})
            assert r1.is_error
            assert reconnects == ["echo"]

            # 连接此时已死：echo 调用再次触发自动重建，这次成功
            r2 = await agent.registry.get("mcp__echo__echo").run({"text": "复活"})
            assert not r2.is_error and "echo: 复活" in r2.content
            assert reconnects == ["echo", "echo"]
        finally:
            await agent.close()

    asyncio.run(main())


def test_mcp_tools_changed_refreshes_registry(tmp_path):
    pytest.importorskip("mcp")
    agent = make_agent(FakeModel([]), tmp_path)

    async def main():
        try:
            await agent.connect_mcp("echo", command=sys.executable, args=[str(SERVER)])
            events = []
            agent.on("mcp_tools_changed", lambda ev: events.append(ev))
            old = agent.registry.get("mcp__echo__echo")
            assert old is not None

            # 模拟 server 发来 tools/list_changed（真实通知由 message_handler 触发同一路径）
            conn = agent._mcp[0]
            await conn.on_tools_changed()

            new = agent.registry.get("mcp__echo__echo")
            assert new is not old  # 注册表条目已重建
            assert "mcp__echo__echo" in agent.registry.names()
            r = await new.run({"text": "刷新后仍可用"})
            assert not r.is_error and "echo: 刷新后仍可用" in r.content
            assert events and events[0].data["server"] == "echo"
        finally:
            await agent.close()

    asyncio.run(main())


def test_registry_remove():
    from svtagent.tools.base import ToolRegistry, tool

    reg = ToolRegistry()

    @tool(name="a")
    def a() -> str:
        """测试工具。"""
        return "ok"

    reg.add(a)
    assert reg.remove("a") is True
    assert reg.get("a") is None
    assert reg.remove("a") is False


def test_disconnect_mcp_roundtrip(tmp_path):
    """A5：disconnect_mcp 退役单 server（工具+连接+快照全清），同名可重连。"""
    pytest.importorskip("mcp")
    agent = make_agent(FakeModel([]), tmp_path)

    async def main():
        try:
            added = await agent.connect_mcp("echo", command=sys.executable,
                                            args=[str(SERVER)],
                                            headers={"X-Run": "1"})
            assert added
            specs = agent.mcp_connections()
            assert specs["echo"]["headers"] == {"X-Run": "1"}
            assert specs["echo"]["command"] == sys.executable

            events = []
            agent.on("mcp_disconnected", lambda e: events.append(e.data))
            n = await agent.disconnect_mcp("echo")
            assert n == len(added)
            assert all(agent.registry.get(name) is None for name in added)
            assert agent.mcp_connections() == {}
            assert events == [{"server": "echo", "tools": n}]
            assert await agent.disconnect_mcp("echo") == 0      # 幂等
            assert await agent.disconnect_mcp("no-such") == 0

            # 换凭证重连（on-behalf-of 场景）
            again = await agent.connect_mcp("echo", command=sys.executable,
                                           args=[str(SERVER)],
                                           headers={"X-Run": "2"})
            assert set(again) == set(added)
            assert agent.mcp_connections()["echo"]["headers"] == {"X-Run": "2"}
        finally:
            await agent.close()

    asyncio.run(main())


def test_allowlist_survives_refresh(tmp_path):
    pytest.importorskip("mcp")
    agent = make_agent(FakeModel([]), tmp_path)

    async def main():
        try:
            allowed = ["mcp__echo__echo"]
            assert await agent.connect_mcp("echo", command=sys.executable, args=[str(SERVER)],
                                           allowed_tools=allowed) == allowed
            await agent._mcp[0].on_tools_changed()
            assert agent.registry.get("mcp__echo__echo")
            assert not agent.registry.get("mcp__echo__add")
        finally:
            await agent.close()

    asyncio.run(main())


@pytest.fixture
def local_mcp(monkeypatch):
    """只替换传输和远端响应，保留连接锁、重建与关闭路径。"""
    from types import SimpleNamespace

    from svtagent.mcp_client import McpConnection

    started, closed = [], []

    async def start(self):
        self.session = object()
        started.append(self)

    async def teardown(self):
        if self.session is not None:
            closed.append(self)
        self.session = None

    async def listing(self):
        return [SimpleNamespace(name=name, description=name) for name in ("ping", "pong")]

    async def call(self, name, arguments):
        return name, False, []

    monkeypatch.setattr(McpConnection, "_start", start)
    monkeypatch.setattr(McpConnection, "_teardown", teardown)
    monkeypatch.setattr(McpConnection, "list_tools", listing)
    monkeypatch.setattr(McpConnection, "_call_once", call)
    return SimpleNamespace(cls=McpConnection, started=started, closed=closed, listing=listing)


def test_disconnect_clears_deferred_and_stale_handles(tmp_path, local_mcp):
    agent = Agent(FakeModel([]), [], workdir=tmp_path, deferred_tools=["mcp__*__pong"])

    async def main():
        await agent.connect_mcp("a", command="local")
        await agent.connect_mcp("a__b", command="local")
        old = agent.registry.get("mcp__a__ping")
        assert old is not None
        refresh = agent._mcp[0].on_tools_changed
        assert await agent.disconnect_mcp("a") == 2
        await refresh()
        loader = agent.registry.get("load_tools")
        assert loader is not None
        await loader.run({"patterns": ["*"]})
        assert not agent.registry.get("mcp__a__ping") and not agent.registry.get("mcp__a__pong")
        assert agent.registry.get("mcp__a__b__ping") and agent.registry.get("mcp__a__b__pong")
        await agent.connect_mcp("a", command="new")
        assert (await old.run({})).is_error
        current = agent.registry.get("mcp__a__ping")
        assert current is not None and not (await current.run({})).is_error
        await agent.close()
        assert local_mcp.started == local_mcp.closed

    asyncio.run(main())


@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
def test_list_tools_failure_rolls_back_connection(tmp_path, local_mcp, monkeypatch, error):
    agent = make_agent(FakeModel([]), tmp_path, [])

    async def fail(self):
        raise error()

    async def main():
        monkeypatch.setattr(local_mcp.cls, "list_tools", fail)
        with pytest.raises(error):
            await agent.connect_mcp("a", command="local")
        assert local_mcp.started == local_mcp.closed
        assert not agent.mcp_connections() and not agent._mcp
        monkeypatch.setattr(local_mcp.cls, "list_tools", local_mcp.listing)
        await agent.connect_mcp("a", command="retry")
        await agent.close()
        assert local_mcp.started == local_mcp.closed

    asyncio.run(main())


def test_connect_timeout_covers_first_listing_and_releases_name(tmp_path, local_mcp, monkeypatch):
    agent = make_agent(FakeModel([]), tmp_path, [])
    entered = []

    async def listing(self):
        entered.append(self.name)
        if self.command == "slow":
            await asyncio.sleep(0.2)
        return await local_mcp.listing(self)

    async def scenario():
        monkeypatch.setattr(local_mcp.cls, "list_tools", listing)
        try:
            with pytest.raises(TimeoutError):
                await agent.connect_mcp("a", command="slow", timeout=0.05)
            assert entered == ["a"] and local_mcp.started == local_mcp.closed
            assert not agent.mcp_connections() and not agent._mcp_pending
            assert not agent.registry.names()
            assert await agent.connect_mcp("a", command="retry")
        finally:
            await agent.close()
        assert local_mcp.started == local_mcp.closed

    asyncio.run(asyncio.wait_for(scenario(), 3))


@pytest.mark.parametrize("allowed", [[], None])
def test_connect_duplicate_without_active_tools(tmp_path, local_mcp, allowed):
    agent = Agent(FakeModel([]), [], workdir=tmp_path, deferred_tools=["mcp__*"])

    async def main():
        assert not await agent.connect_mcp("same", command="local", allowed_tools=allowed)
        with pytest.raises(ValueError, match="已连接"):
            await agent.connect_mcp("same", command="duplicate")
        assert len(local_mcp.started) == 1
        assert await agent.disconnect_mcp("same") == (0 if allowed == [] else 2)
        assert not agent._deferred

    asyncio.run(main())


@pytest.mark.parametrize("action", ["duplicate", "close", "cancel"])
def test_connect_reserves_name_until_commit(tmp_path, local_mcp, monkeypatch, action):
    agent = make_agent(FakeModel([]), tmp_path, [])

    async def main():
        ready, release = asyncio.Event(), asyncio.Event()

        async def listing(self):
            if self.command == "first":
                ready.set()
                await release.wait()
            return await local_mcp.listing(self)

        monkeypatch.setattr(local_mcp.cls, "list_tools", listing)
        task = asyncio.create_task(agent.connect_mcp("same", command="first"))
        outcome: list[str] | BaseException
        await ready.wait()
        try:
            if action == "duplicate":
                with pytest.raises(ValueError, match="已连接"):
                    await agent.connect_mcp("same", command="duplicate")
            elif action == "close":
                await agent.close()
            else:
                task.cancel()
            assert agent.mcp_connections() == {}
        finally:
            release.set()
            outcome, = await asyncio.gather(task, return_exceptions=True)
            await agent.close()
        if action == "close":
            assert isinstance(outcome, RuntimeError)
            assert not agent.mcp_connections()
        elif action == "cancel":
            assert isinstance(outcome, asyncio.CancelledError)
        else:
            assert isinstance(outcome, list)
        assert local_mcp.started == local_mcp.closed

    asyncio.run(main())


def test_mcp_registration_failure_discards_partial_state(tmp_path, local_mcp, monkeypatch):
    agent = Agent(FakeModel([]), [], workdir=tmp_path, deferred_tools=["*pong"])
    add = agent.registry.add

    def fail_loader(t):
        if t.name == "load_tools":
            raise RuntimeError("loader")
        add(t)

    async def main():
        monkeypatch.setattr(agent.registry, "add", fail_loader)
        with pytest.raises(RuntimeError, match="loader"):
            await agent.connect_mcp("a", command="local")
        assert not agent.registry.names() and not agent._deferred and not agent.mcp_connections()
        assert local_mcp.started == local_mcp.closed

    asyncio.run(main())


def test_stdio_deferred_retirement(tmp_path):
    pytest.importorskip("mcp")
    agent = Agent(FakeModel([]), [], workdir=tmp_path, deferred_tools=["mcp__echo__*"])

    async def main():
        await agent.connect_mcp("echo", command=sys.executable, args=[str(SERVER)])
        conn = agent._mcp[0]
        try:
            expected = len(agent._deferred)
            assert expected > 0
            assert await agent.disconnect_mcp("echo") == expected
            loader = agent.registry.get("load_tools")
            assert loader is not None
            await loader.run({"patterns": ["mcp__echo__*"]})
            assert not agent.registry.get("mcp__echo__echo")
            assert conn.session is None
        finally:
            await conn.close()
            await agent.close()

    asyncio.run(main())


@pytest.mark.parametrize("operation", ["close", "disconnect"])
def test_shutdown_drains_pending_catalog(tmp_path, local_mcp, monkeypatch, operation):
    agent = make_agent(FakeModel([]), tmp_path, [])

    async def main():
        ready = asyncio.Event()

        async def blocked(self):
            ready.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(local_mcp.cls, "list_tools", blocked)
        task = asyncio.create_task(agent.connect_mcp("a", command="first"))
        try:
            await ready.wait()
            await (agent.close() if operation == "close" else agent.disconnect_mcp("a"))
            assert local_mcp.started == local_mcp.closed
            assert not agent.mcp_connections()
            monkeypatch.setattr(local_mcp.cls, "list_tools", local_mcp.listing)
            assert await agent.connect_mcp("a", command="retry")
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await agent.close()

    asyncio.run(asyncio.wait_for(main(), 3))


@pytest.mark.parametrize("separate_task", [False, True])
def test_mcp_opens_and_closes_in_same_task(tmp_path, local_mcp, monkeypatch, separate_task):
    agent = make_agent(FakeModel([]), tmp_path, [])
    tasks = []

    async def start(self):
        tasks.append(asyncio.current_task())
        self.session = object()

    async def close(self):
        tasks.append(asyncio.current_task())
        self.session = None

    async def main():
        monkeypatch.setattr(local_mcp.cls, "_start", start)
        monkeypatch.setattr(local_mcp.cls, "_teardown", close)
        await agent.connect_mcp("a", command="local")
        close_request = agent.disconnect_mcp("a")
        await (asyncio.create_task(close_request) if separate_task else close_request)
        assert len(tasks) == 2 and tasks[0] is tasks[1]

    asyncio.run(main())


def test_close_retires_all_pending_before_waiting(tmp_path, local_mcp, monkeypatch):
    agent = make_agent(FakeModel([]), tmp_path, [])

    async def main():
        ready = {name: asyncio.Event() for name in ("a", "b")}
        release = asyncio.Event()

        async def listing(self):
            ready[self.name].set()
            try:
                await release.wait()
                return await local_mcp.listing(self)
            finally:
                if self.name == "a":
                    release.set()
                    await asyncio.sleep(0)

        monkeypatch.setattr(local_mcp.cls, "list_tools", listing)
        tasks = [asyncio.create_task(agent.connect_mcp(name, command="local")) for name in ready]
        await asyncio.gather(*(event.wait() for event in ready.values()))
        await agent.close()
        await asyncio.gather(*tasks, return_exceptions=True)
        assert not agent.mcp_connections() and not agent._mcp
        assert all(c.session is None for c in local_mcp.started)

    asyncio.run(asyncio.wait_for(main(), 3))


@pytest.mark.parametrize("abort", ["failure", "cancel", "timeout"])
def test_mcp_partial_start_releases_owner(tmp_path, local_mcp, monkeypatch, abort):
    agent = make_agent(FakeModel([]), tmp_path, [])

    async def main():
        started = asyncio.Event()
        original = local_mcp.cls._start

        async def partial(self):
            await original(self)
            started.set()
            if abort == "failure":
                raise RuntimeError("startup")
            await asyncio.Event().wait()

        monkeypatch.setattr(local_mcp.cls, "_start", partial)
        task = asyncio.create_task(agent.connect_mcp(
            "a", command="local", timeout=0.05 if abort == "timeout" else 5))
        await started.wait()
        if abort == "cancel":
            task.cancel()
        with pytest.raises({"failure": RuntimeError, "cancel": asyncio.CancelledError,
                            "timeout": TimeoutError}[abort]):
            await task
        assert local_mcp.started == local_mcp.closed
        assert not agent.mcp_connections() and not agent._mcp_pending
        assert not any(t.get_name() == "mcp:a" for t in asyncio.all_tasks())

    asyncio.run(asyncio.wait_for(main(), 3))
