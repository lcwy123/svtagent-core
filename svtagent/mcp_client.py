"""MCP client：把 MCP server 的工具动态并入 ToolRegistry（stdio + streamable HTTP）。

- 命名约定（Claude Code 同款）：mcp__{server}__{tool}；
- 与本地 @tool 汇入同一张注册表、同一条执行管线、同一套权限钩子；
- MCP 工具默认 risk="network"（default 权限模式下每次调用先询问，--yolo 放行）；
- 连接生命周期由 AsyncExitStack 持有，Agent.close() 统一释放；
- 依赖官方 `mcp` SDK，1.x 与 2.x 双兼容（2026-11-21 复核：2.x 的 ClientSession.initialize
  行为正常；两代差异按需适配——协议字段 snake_case 改名、streamable_http_client 改名）。
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from typing import TYPE_CHECKING

from .lifecycle import DiagnosticLogger
from .tools.base import Tool, ToolResult

_logger = DiagnosticLogger(__name__)

if TYPE_CHECKING:
    from mcp import ClientSession

_IMAGE_EXTENSIONS = {
    "image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp",
}


def looks_like_connection_error(e: BaseException) -> bool:
    """判断异常是否为「连接已死」类（值得重建连接而非原样上抛）。

    兼容两代 SDK 的死亡形状：
    - 1.x：anyio ClosedResourceError / BrokenResourceError，可能包在 ExceptionGroup 里；
    - 2.x：MCPError 的关闭消息，或其专用子类 ConnectionClosedError。
    避免将超时及其他工具错误当作断连而重复派发。
    """

    def _match(x: BaseException) -> bool:
        name = type(x).__name__
        if name in ("ClosedResourceError", "BrokenResourceError"):
            return True
        if name == "ConnectionClosedError":
            # SDK 2.4 拆出专用异常。只匹配 MCP 异常族，避免同名第三方异常。
            return any(base.__name__ == "MCPError" for base in type(x).__mro__)
        if name in ("MCPError", "McpError"):
            text = str(x).lower()
            return "connection_closed" in text or "connection closed" in text
        return False

    if _match(e):
        return True
    for sub in getattr(e, "exceptions", ()) or ():  # ExceptionGroup / BaseExceptionGroup
        if looks_like_connection_error(sub):
            return True
    return False


class McpConnection:
    """一个 MCP server 连接（stdio 子进程或 HTTP 端点）。"""

    def __init__(
        self,
        name: str,
        *,
        command: str | None = None,
        args: list[str] | None = None,
        url: str | None = None,
        headers: dict | None = None,
        env: dict | None = None,   # stdio server 附加环境变量（叠加 SDK 白名单之上）
        cwd: str | None = None,    # stdio server 工作目录
        strict_http: bool = False,
    ) -> None:
        if not command and not url:
            raise ValueError(f"MCP 连接 {name!r} 需要 command（stdio）或 url（HTTP）之一")
        self.name = name
        self.command = command
        self.args = list(args or [])
        self.url = url
        self.headers = headers or {}
        self.env = dict(env or {})
        self.cwd = cwd
        self.strict_http = strict_http
        self.session: ClientSession | None = None
        self._stack: AsyncExitStack | None = None
        self._owner: asyncio.Task | None = None
        self._stop = asyncio.Event()
        self._lock = asyncio.Lock()  # 重建与调用串行化（审查 R3-4；B-10 起close 也持锁）
        self.retired = False  # 主动退役后，即使旧工具引用仍在也不再建立连接。
        self._closed = False         # 显式 close 过（call 的惰性重建仍允许，R3-4 语义）
        # 回调由 Agent.connect_mcp 装配（异步函数）：
        self.on_reconnecting: Callable[[], None] | None = None
        self.on_tools_changed: Callable[[], Awaitable[None]] | None = None

    async def start(self, timeout: float = 30.0) -> None:
        """在同一任务中进入和退出 SDK 的 anyio 作用域，即使审批跨任务恢复。"""
        if self.retired:
            raise RuntimeError(f"MCP {self.name} 已断开")
        if self._owner is not None:
            await self._stop_owner()
        ready, self._stop = asyncio.Event(), asyncio.Event()

        async def serve():
            try:
                await self._start()
                ready.set()
                await self._stop.wait()
            finally:
                await self._teardown()

        owner = self._owner = asyncio.create_task(serve(), name=f"mcp:{self.name}")
        owner.add_done_callback(lambda _: ready.set())  # 初始化失败也要唤醒连接方
        try:
            async with asyncio.timeout(timeout):
                await ready.wait()
            if owner.done():
                owner.result()  # 原样传播启动错误
                raise RuntimeError(f"MCP {self.name} 初始化期间连接关闭")
        except BaseException:
            owner.cancel()
            await asyncio.gather(owner, return_exceptions=True)
            self._owner = None
            raise

    async def _stop_owner(self) -> None:
        owner = self._owner
        if owner is None:
            if self.session is not None or self._stack is not None:
                await self._teardown()
            return
        self._stop.set()
        # 外层清理被取消时让 SDK 按原顺序退出，下一次 close 可继续等待。
        await asyncio.shield(asyncio.gather(owner, return_exceptions=True))
        self._owner = None

    async def _start(self) -> None:
        try:
            from mcp import ClientSession, StdioServerParameters
        except ImportError as e:  # pragma: no cover
            raise ImportError("使用 MCP 需安装: pip install 'mcp>=1.22.0,<3'") from e

        self._stack = AsyncExitStack()
        if self.command:
            from mcp.client.stdio import get_default_environment, stdio_client

            # SDK 默认只继承白名单环境变量——显式 env 叠加其上（审查 R8-5：
            # GITHUB_TOKEN 等此前传不进 server）。env=None 时保持 SDK 默认。
            params = StdioServerParameters(
                command=self.command, args=self.args,
                env={**get_default_environment(), **self.env} if self.env else None,
                cwd=self.cwd,
            )
            read, write = await self._stack.enter_async_context(stdio_client(params))
        else:
            from importlib import import_module
            from importlib.metadata import version

            from mcp.client import streamable_http

            if not self.url:
                raise ValueError(f"MCP {self.name} 缺少 HTTP 地址")
            if hasattr(streamable_http, "streamable_http_client"):
                if self.headers or self.strict_http:
                    # 较新的 1.x 也有新接口。按已安装的 SDK 加载其对应的 HTTP 库。
                    transport = import_module("httpx") if version("mcp").startswith("1.") else import_module("httpx2")
                    http = transport.AsyncClient(
                        headers=self.headers, timeout=transport.Timeout(30, read=300),
                        trust_env=not self.strict_http, follow_redirects=False,
                    )
                    await self._stack.enter_async_context(http)
                    context = streamable_http.streamable_http_client(self.url, http_client=http)
                else:
                    context = streamable_http.streamable_http_client(self.url)
            elif hasattr(streamable_http, "streamablehttp_client"):  # 较早的 1.x
                if self.strict_http:
                    transport = import_module("httpx")

                    def client(headers: dict[str, str] | None = None, timeout=None, auth=None):
                        return transport.AsyncClient(
                            headers=headers, timeout=timeout, auth=auth,
                            trust_env=False, follow_redirects=False,
                        )

                    context = streamable_http.streamablehttp_client(
                        self.url, headers=self.headers or None, httpx_client_factory=client
                    )
                else:
                    context = streamable_http.streamablehttp_client(self.url, headers=self.headers or None)
            else:
                raise ImportError("当前 MCP SDK 未提供 Streamable HTTP 客户端")
            streams = await self._stack.enter_async_context(context)
            # 1.x 返回 3 元组（含 get_session_id 回调），2.x 返回 2 元组
            read, write = streams[0], streams[1]
        session = await self._stack.enter_async_context(
            ClientSession(read, write, message_handler=self._on_message)
        )
        self.session = session
        await session.initialize()

    async def _on_message(self, message) -> None:
        """ClientSession 消息回调（1.x 有 .root 包装、2.x 是裸实例，兼容取法）。

        只关心 tools/list_changed——server 热更新工具时刷新注册表。
        """
        msg = getattr(message, "root", message)
        if type(msg).__name__ == "ToolListChangedNotification" and self.on_tools_changed:
            await self.on_tools_changed()

    async def list_tools(self) -> list:
        from mcp.types import PaginatedRequestParams

        session = self.session
        if session is None:
            raise RuntimeError(f"MCP {self.name} 未连接")
        res = await session.list_tools()
        tools = list(res.tools)
        seen: set[str] = set()
        while cursor := getattr(res, "next_cursor", None) or getattr(res, "nextCursor", None):
            if cursor in seen or len(seen) >= 15:
                raise ValueError("MCP 工具清单分页异常")
            seen.add(cursor)
            # 1.22 起两代 SDK 都支持 params，2.x 不再接受旧的 cursor 关键字。
            res = await session.list_tools(params=PaginatedRequestParams(cursor=cursor))
            tools.extend(res.tools)
        return tools

    async def call(
        self, tool_name: str, arguments: dict
    ) -> tuple[str, bool, list[tuple[str, str]]]:
        """调用远端工具，返回 (文本, 是否错误, [(base64 数据, MIME 类型)])。

        连接断开（server 崩溃/被杀）时自动重建连接并重试一次——对模型透明；
        第二次仍失败则异常上抛，由上层管线收敛为 is_error 回喂。连接已被
        Agent.close() 关闭（如审批挂起、会话重建）时惰性重建（审查 R3-4：
        此前挂起→同进程 resume 后再调 MCP 工具恒报 NoneType，被批准的那次
        调用本身就失败）。重建与调用在实例锁上串行化：并发调用不会各起一个
        server 子进程。
        """
        async with self._lock:
            if self.retired:
                raise RuntimeError(f"MCP {self.name} 已断开")
            if self.session is None:  # 此前被 close()：惰性重建（R3-4 语义保留）
                await self.start(timeout=30.0)
            try:
                return await self._call_once(tool_name, arguments)
            except Exception as e:
                if not looks_like_connection_error(e):
                    raise
                if self.on_reconnecting:
                    try:
                        self.on_reconnecting()
                    except Exception as exc:
                        _logger.debug("MCP 重连通知失败", exc_info=exc)
                await self._stop_owner()
                await self.start(timeout=30.0)
                return await self._call_once(tool_name, arguments)

    async def _call_once(
        self, tool_name: str, arguments: dict
    ) -> tuple[str, bool, list[tuple[str, str]]]:
        """调用远端工具一次，结果格式与 call 相同。"""
        if self.session is None:
            raise RuntimeError(f"MCP {self.name} 未连接")
        result = await self.session.call_tool(tool_name, arguments or {})
        parts: list[str] = []
        images: list[tuple[str, str]] = []
        skipped: list[str] = []
        for c in result.content:
            text = getattr(c, "text", None)
            if text:
                parts.append(text)
                continue
            mime = getattr(c, "mime_type", None) or getattr(c, "mimeType", None)
            if getattr(c, "type", None) == "image" or (getattr(c, "data", None) and mime):
                data = getattr(c, "data", "")
                if mime not in _IMAGE_EXTENSIONS:
                    skipped.append("图片 MIME 类型缺失或不支持，已省略")
                elif len(data) <= 7_000_000:   # base64 量级 ≈ 5MB 原始
                    images.append((data, mime))
                else:
                    skipped.append("图片过大已省略")
                continue
            res = getattr(c, "resource", None)
            rtext = getattr(res, "text", None) if res is not None else None
            if rtext:
                parts.append(rtext)
                continue
            skipped.append(f"不支持的内容类型: {getattr(c, 'type', type(c).__name__)}")
        # 结构化结果（2.x structuredContent / 1.x 兼容取法）：与文本是同一份
        # 数据时不再重复（B-11：SDK 对纯文本结果会包成 {"result": 同文}，
        # 此前两份都回喂，15k 字符结果实测回喂 31.5k）
        sc = getattr(result, "structured_content", None) or getattr(
            result, "structuredContent", None)
        if isinstance(sc, dict) and sc:
            import json as _json

            joined = "\n".join(parts).strip()
            if not (set(sc.keys()) == {"result"} and joined
                    and str(sc.get("result")) == joined):
                parts.append("[structured] " + _json.dumps(sc, ensure_ascii=False))
        for note in skipped:
            parts.append(f"[{note}]")
        text = "\n".join(parts).strip() or "(空结果)"
        # 2.x 字段改名 isError -> is_error；两代分别只存在其一
        is_error = bool(getattr(result, "is_error", False) or getattr(result, "isError", False))
        return text, is_error, images

    async def close(self) -> None:
        """显式关闭。持锁与在途调用串行化（B-10）：此前 close 与在途调用的
        重试路径竞态——teardown 后在途重试把连接重建「复活」（实测 3/3，
        server 子进程越关越多）；现在 close 等在途调用收尾再拆。关闭后的
        惰性重建仍允许（R3-4：挂起→同进程 resume 后再调 MCP 工具）。"""
        self._closed = True
        async with self._lock:
            await self._stop_owner()

    async def _teardown(self) -> None:
        if self._stack is not None:
            stack, self._stack = self._stack, None
            try:
                await stack.aclose()
            except Exception as exc:
                _logger.debug("关闭 MCP 传输失败", exc_info=exc)
        self.session = None


def _sanitize_tool_name(raw: str, *, budget: int = 64) -> str:
    """把远端工具名净化成合法的注册表名（审查 R8-5；B-10 修正长度预算）。

    远端名字可能含 `.`/空格/非 ASCII 或超长——非法字符替换 `_`；超过
    budget（注册名全长上限减去 mcp__{server}__ 前缀的余量）截断 + 原名
    sha1 前 6 位后缀防撞。此前按 64 截断、加上前缀必然超长，注册必失败
    且连接泄漏（实测 >55 字符的名字永远接不进来）。"""
    import hashlib
    import re as _re

    name = _re.sub(r"[^A-Za-z0-9_-]", "_", raw or "")
    budget = max(8, min(64, budget))
    if len(name) > budget:
        suffix = hashlib.sha1(raw.encode()).hexdigest()[:6]
        name = name[: budget - 7] + "_" + suffix
    return name or "_"


def build_mcp_tool(conn: McpConnection, remote_tool) -> Tool:
    """把 MCP 工具描述包装成本地 Tool（进同一注册表与执行管线）。"""
    prefix = f"mcp__{conn.name}__"
    name = prefix + _sanitize_tool_name(remote_tool.name, budget=64 - len(prefix))
    # 2.x 字段改名 inputSchema -> input_schema（wire 格式不变，仅属性访问名变）
    schema = getattr(remote_tool, "input_schema", None) or getattr(
        remote_tool, "inputSchema", None
    )
    if not isinstance(schema, dict) or not schema:
        schema = {"type": "object", "properties": {}}

    async def _call(**kwargs) -> ToolResult:
        text, is_error, images = await conn.call(remote_tool.name, kwargs)
        img_paths: list[str] = []
        if images:
            import base64
            import tempfile

            for b64, mime in images:
                ext = _IMAGE_EXTENSIONS[mime]
                try:
                    raw = base64.b64decode(b64)
                except (TypeError, ValueError) as exc:
                    _logger.debug("MCP 图片解码失败", exc_info=exc)
                    continue
                # 会话重放依赖图片路径。关闭连接时保留，由宿主在会话过期后清理。
                with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
                    f.write(raw)
                img_paths.append(f.name)
        return ToolResult(call_id="", content=text, is_error=is_error, images=img_paths)

    # 连接归属跟随函数元数据。工具改名或被 GuardedTool 包装后仍可按连接清理。
    _call.__dict__["_mcp_connection"] = conn
    return Tool(
        name=name,
        description=(remote_tool.description or f"{conn.name} 提供的工具 {remote_tool.name}").strip(),
        parameters=schema,
        func=_call,
        parallel_safe=False,
        risk="network",  # 外部调用：default 权限模式询问，--yolo 放行
        timeout=120.0,
        source="mcp",
    )
