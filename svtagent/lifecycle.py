"""内核生命周期原语：可进度的资源清理与结构化任务作用域。

本模块把两类容易被补丁式开发遗漏的控制流收进机制：

- **清理进度**（:func:`run_cleanup_steps`）：逐个资源执行关闭步骤，记录
  已完成/失败结果；区分「当前任务新到的外部取消」与「被等待对象自身取消
  （例如等待已取消的 Future、aclose 自身抛 CancelledError）」。只有新到的
  外部取消才会打断当前步骤并只重试该步骤；资源自身取消与普通异常只记失败
  并继续后续资源，不会变成无界重入。已完成步骤不会因后续步骤被取消而重复。
  清理在调用任务内执行，保留 MCP/anyio cancel scope 的任务归属约束。

- **结构化任务作用域**（:class:`TaskScope`）：任务一旦创建成功立即登记；
  任何退出路径（正常、普通异常、BaseException、外部取消、清理期再次取消）
  都会先取消未完成任务并等待它们真正结束，未启动的协程对象在创建失败时
  关闭，避免孤儿任务与无人取回的异常。
"""
from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable, Coroutine, Iterable
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, Literal, Self, TypeVar

_T = TypeVar("_T")


def _debug_error(exc: BaseException) -> RuntimeError:
    """保留扩展异常的类型和出错位置，不向日志传递正文、文件路径或栈帧。"""
    tb = exc.__traceback__
    if tb is None:
        return RuntimeError(type(exc).__name__)
    while tb.tb_next is not None:
        tb = tb.tb_next
    return RuntimeError(f"{type(exc).__name__} ({tb.tb_frame.f_code.co_name}, line {tb.tb_lineno})")


class DiagnosticLogger(logging.LoggerAdapter):
    """扩展及清理路径的日志不携带原异常，也不能让宿主的日志故障中断清理。"""

    def __init__(self, name: str) -> None:
        super().__init__(logging.getLogger(name), {})

    def log(self, level, msg, *args, **kwargs) -> None:
        with suppress(Exception):
            if not self.isEnabledFor(level):
                return
            exc = kwargs.get("exc_info")
            if isinstance(exc, BaseException):
                kwargs["exc_info"] = _debug_error(exc)
            super().log(level, msg, *args, **kwargs)


_logger = DiagnosticLogger(__name__)


@dataclass(frozen=True)
class CleanupFailure:
    """单个资源清理步骤的失败记录（资源自身取消也记在这里）。"""

    resource: str
    error: BaseException


@dataclass
class CleanupReport:
    """一次清理的进度与结果；``cancel`` 仅表示清理期间收到的新外部取消。"""

    completed: list[str] = field(default_factory=list)
    failures: list[CleanupFailure] = field(default_factory=list)
    cancel: asyncio.CancelledError | None = None

    @property
    def ok(self) -> bool:
        return not self.failures


CleanupStep = tuple[str, Callable[[], Any]]


async def run_cleanup_steps(steps: Iterable[CleanupStep]) -> CleanupReport:
    """按顺序清理资源，返回可观测的进度报告。

    关键判定：进入一次 await 前记录 ``Task.cancelling()``，捕获
    ``CancelledError`` 后若计数增加，说明是当前任务新到的外部取消，只重试
    当前步骤（同一任务内，保持 MCP 作用域归属）；计数不变说明取消来自被
    等待对象自身，记为清理失败而不重试、不向运行传播为取消。外部取消打断
    的步骤每次取消最多重试一次，因此不会形成忙循环。
    """
    report = CleanupReport()
    task = asyncio.current_task()
    for label, closer in steps:
        while True:
            before = task.cancelling() if task is not None else 0
            try:
                result = closer()
                if inspect.isawaitable(result):
                    await result
            except asyncio.CancelledError as exc:
                after = task.cancelling() if task is not None else 0
                if after > before:
                    if report.cancel is None:
                        report.cancel = exc
                    continue   # 新到的外部取消：只重试当前未完成步骤
                report.failures.append(CleanupFailure(label, exc))
                break
            except Exception as exc:
                _logger.debug("资源清理步骤失败", exc_info=exc)
                report.failures.append(CleanupFailure(label, exc))
                break
            else:
                report.completed.append(label)
                break
    # 清理集中同步求值后让出一次调度，避免排队的回调/心跳被同步清理饿死。
    # 这不是忙循环兜底：循环重试严格受外部取消次数约束，资源自身取消不重试。
    if task is not None:
        before = task.cancelling()
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError as exc:
            after = task.cancelling()
            if after > before:
                if report.cancel is None:
                    report.cancel = exc
            else:
                report.failures.append(CleanupFailure("yield", exc))
    return report


async def drain_tasks(tasks: Iterable[asyncio.Task]) -> bool:
    """等待任务真正结束；清理期间的重复取消不打断等待。

    返回期间是否收到过取消；已完成任务的异常会被读回，避免未取回告警。
    """
    items = list(tasks)
    pending = {t for t in items if not t.done()}
    saw_cancel = False
    while pending:
        try:
            _, pending = await asyncio.wait(pending)
        except asyncio.CancelledError:
            saw_cancel = True
            continue
    for task in items:
        if task.done() and not task.cancelled():
            task.exception()
    return saw_cancel


async def cancel_and_drain(tasks: Iterable[asyncio.Task]) -> bool:
    """取消尚未完成的受管任务（不重复取消正在清理的任务）并等待结束。"""
    items = list(tasks)
    for task in items:
        if not task.done() and task.cancelling() == 0:
            task.cancel()
    return await drain_tasks(items)


async def _await_result(awaitable: Awaitable[_T]) -> _T:
    """让 create_task 也能接收 Future 等非协程 awaitable。"""
    return await awaitable


class TaskScope:
    """结构化任务作用域：创建即登记，退出前保证所有任务真正结束。

    用法::

        async with TaskScope() as scope:
            task = scope.spawn(coro)
            ...

    任何离开作用域的路径（含异常与取消）都会取消未完成任务并排空；尚未
    调度的协程在 ``spawn`` 创建失败时会被关闭。作用域只负责生命周期，不
    吞掉任务异常：调用方需要结果时自行等待读取，未读取的异常会在排空时
    被读回以避免未取回告警。
    """

    def __init__(self, *, name: str | None = None) -> None:
        self._name = name
        self._tasks: list[asyncio.Task] = []
        self._closed = False

    @property
    def tasks(self) -> tuple[asyncio.Task, ...]:
        return tuple(self._tasks)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> Literal[False]:
        # 主体正常退出但仍有任务在跑，或主体异常/取消退出：都取消并排空。
        # 清理期间新到的取消由 drain_tasks 吸收后仍等全部任务结束；主体本来
        # 没有异常时把这个取消继续向上传播，已有异常则保留原异常语义。
        if not self._closed:
            saw_cancel = await self.cancel_and_drain()
            if saw_cancel and exc is None:
                raise asyncio.CancelledError
        return False

    def spawn(self, coro: Awaitable[_T], *, name: str | None = None) -> asyncio.Task[_T]:
        """创建并登记任务；``create_task`` 失败时关闭尚未调度的协程。"""
        if self._closed:
            _close_coro(coro)
            raise RuntimeError("任务作用域已关闭")
        scheduled = coro if isinstance(coro, Coroutine) else _await_result(coro)
        try:
            task = asyncio.create_task(scheduled, name=name)
        except BaseException:
            if scheduled is not coro:
                _close_coro(scheduled)
            _close_coro(coro)
            raise
        self._tasks.append(task)
        return task

    async def cancel_and_drain(self) -> bool:
        """取消全部未完成任务并等待结束；多次取消不会跳过排空。"""
        if self._closed:
            return False
        self._closed = True
        return await cancel_and_drain(self._tasks)

    async def drain(self) -> bool:
        """等待当前全部任务结束而不主动取消（供异常后语义化收尾）。"""
        return await drain_tasks(self._tasks)


def _close_coro(awaitable: Any) -> None:
    """关闭尚未被调度执行的协程对象（非协程 awaitable 无 close 则忽略）。"""
    close = getattr(awaitable, "close", None)
    if callable(close):
        try:
            close()
        except Exception as exc:
            # 关闭失败不应掩盖原来的任务创建异常。
            _logger.debug("释放未调度的协程失败", exc_info=exc)
