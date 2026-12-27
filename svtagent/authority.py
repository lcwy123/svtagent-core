"""内核执行授权原语（R01 第五轮 A2）：可撤销执行上下文与受保护对象包装。

核心约束：

- **普通会话不受影响**：``Agent`` 未传 ``execution_authority`` 时沿用旧行为。
- **能力随对象传递**：传入 ``ExecutionGuard`` 后，模型被 ``GuardedModel`` 包装、
  工具注册表被 ``guarded_tool`` 包装，任何经 ``agent.model`` / ``agent.registry``
  的模型调用与工具派发都会先取得授权，而不依赖调用循环里零散的自觉检查。
- **重试不被绕过**：``Agent._complete`` 每轮重试都调用被包装的模型（并且循环
  内显式再校验一次）；工具的超时重试与并行派发同样经过受保护对象。
- **清理权限与业务执行权限分离**：``aclose`` / 资源清理不经过执行授权，
  已失权或已进入终态的运行仍能关闭模型客户端与工具资源（O46）。
- **拒绝不是可重试错误**：``ExecutionDenied`` 继承 ``RuntimeError`` 但不是
  瞬时模型错误，也不会被 Agent 的工具错误收敛路径吞掉，直接中止当前 run。
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Protocol, runtime_checkable


class ExecutionDenied(RuntimeError):
    """运行执行权限被拒绝（失权、终态、关闭或授权无法确认）。"""

    code = "execution_denied"

    def __init__(self, reason: str, *, kind: str = "execution",
                 target: str | None = None, code: str | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.kind = kind
        self.target = target
        if code:
            self.code = code


@runtime_checkable
class ExecutionGuard(Protocol):
    """运行执行授权接口（同步/异步由实现决定，统一 await ``authorize``）。"""

    async def authorize(self, kind: str, target: str | None = None) -> None:
        """在发起新的外部执行前取得授权；拒绝时抛 :class:`ExecutionDenied`。"""
        ...


_active: ContextVar[ExecutionGuard | None] = ContextVar("execution_guard", default=None)


@contextmanager
def execution_scope(guard):
    """任务局部绑定，子任务继承，禁止嵌套切换到另一运行。"""
    current = _active.get()
    if current is not None and guard is not current:
        raise ExecutionDenied("跨运行嵌套调用")
    token = _active.set(guard)
    try:
        yield
    finally:
        _active.reset(token)


async def authorize_attempt(target: str, *, dispatch=False):
    guard = _active.get()
    if guard is not None:
        await guard.authorize("dispatch" if dispatch else "attempt", target)


class ExternalAttempt:
    """一次适配器尝试。内建 HTTP 适配器在连接出队后才标记派发。"""

    def __init__(self):
        self.dispatched = False
        self.http = False
        self.entered = False

    @property
    def unsent(self):
        # 自定义适配器一旦进入，无法证明取消发生在副作用之前。
        return not self.entered or (self.http and not self.dispatched)

    async def complete(self, adapter, *args, **kwargs):
        await authorize_attempt(str(getattr(adapter, "name", "model")))
        self.entered = True
        token = _attempt.set(self)
        try:
            return await adapter.complete(*args, **kwargs)
        except Exception as exc:
            # SDK 可能将授权异常封装成可重试的连接错误。
            cause = exc.__cause__
            seen = {id(exc)}
            while cause is not None and id(cause) not in seen:
                seen.add(id(cause))
                if isinstance(cause, ExecutionDenied):
                    raise cause from None
                cause = cause.__cause__
            raise
        finally:
            _attempt.reset(token)


_attempt: ContextVar[ExternalAttempt | None] = ContextVar("external_attempt", default=None)


async def _prepare_request(request):
    guard = _active.get()
    if guard is None:
        return
    attempt = _attempt.get() or ExternalAttempt()
    attempt.http = True
    previous = request.extensions.get("trace")

    async def trace(event, info):
        if previous:
            await previous(event, info)
        if event.endswith(".send_request_headers.started"):
            if attempt.dispatched:
                raise ExecutionDenied("禁止同一尝试隐式重发")
            await guard.authorize("dispatch", "http")
            attempt.dispatched = True

    request.extensions["trace"] = trace


def protect_sdk(client):
    """两家 SDK 共用 httpx 请求钩子，排队、连接建立后再确认发送权限。"""
    if _active.get() is None:
        return
    transport = getattr(client, "_client", None)
    hooks = getattr(transport, "event_hooks", {}).get("request")
    if hooks is None or client.max_retries != 0:
        raise ExecutionDenied("受管模型需要可监督的传输和关闭 SDK 重试")
    if _prepare_request not in hooks:
        hooks.append(_prepare_request)


_GUARD_DENIED_ATTR = "_svtagent_guarded"


class GuardedModel:
    """受执行授权保护的模型代理，逻辑调用与内部尝试共享可撤销上下文。

    - 其余属性（name / context_window / pool_ref / max_tokens / set_call_context
      / aclose …）经 ``__getattr__`` 透传；``aclose`` 属于清理，不要求执行授权。
    - 不提供公开解包入口；宿主不得对受保护模型调用 ``unwrap()`` 后绕过授权。
      需要读取池身份时直接访问属性即可（``__getattr__`` 会透传）。
    """

    def __init__(self, inner: Any, guard: ExecutionGuard) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_guard", guard)
        object.__setattr__(self, _GUARD_DENIED_ATTR, True)

    async def complete(self, messages, tools, *, system=None, on_delta=None,
                       on_thinking=None, opts=None, dynamic_system=None):
        await self._guard.authorize("model", str(getattr(self._inner, "name", "model")))
        with execution_scope(self._guard):
            return await ExternalAttempt().complete(
                self._inner, messages, tools, system=system, on_delta=on_delta,
                on_thinking=on_thinking, opts=opts, dynamic_system=dynamic_system)

    async def aclose(self) -> None:
        closer = getattr(self._inner, "aclose", None)
        if callable(closer):
            await closer()

    def __getattr__(self, name: str):
        if name.startswith("_") or name in ("unwrap", "client"):
            raise AttributeError(name)
        value = getattr(self._inner, name)
        if callable(value) and name != "set_call_context":
            raise AttributeError(name)
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_inner", "_guard", _GUARD_DENIED_ATTR):
            object.__setattr__(self, name, value)
        else:
            setattr(self._inner, name, value)


def guard_model(model: Any, guard: ExecutionGuard) -> Any:
    """给模型套上授权包装；已包装或无需包装时保持幂等。"""
    if guard is None:
        return model
    if isinstance(model, GuardedModel):
        if model._guard is guard:
            return model
        model = model._inner
    return GuardedModel(model, guard)


__all__ = [
    "ExecutionDenied",
    "ExecutionGuard",
    "ExternalAttempt",
    "GuardedModel",
    "authorize_attempt",
    "execution_scope",
    "guard_model",
    "protect_sdk",
]
