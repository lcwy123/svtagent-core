"""R01 第五轮 A2：内核执行授权原语与受保护对象包装的契约测试。"""
from __future__ import annotations

import asyncio
from types import MethodType

import pytest

from svtagent import Agent, FakeModel, text_response, tool_call_response
from svtagent.authority import ExecutionDenied, GuardedModel
from svtagent.tools.base import GuardedTool, Tool, ToolRegistry, tool


class ScriptedGuard:
    """可编排的授权闸门：按调用序记录 kind/target，可随时撤销或断言拒绝。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []
        self.denied_reasons: dict[str, str] = {}
        self.revoked = False
        self.reason = "revoked"

    async def authorize(self, kind: str, target: str | None = None) -> None:
        self.calls.append((kind, target))
        if self.revoked or kind in self.denied_reasons:
            raise ExecutionDenied(self.denied_reasons.get(kind, self.reason),
                                  kind=kind, target=target,
                                  code="authority_revoked")

    def revoke(self, reason: str = "revoked") -> None:
        self.revoked = True
        self.reason = reason


class RecordingModel(FakeModel):
    def __init__(self, responses, *, on_call=None):
        super().__init__(responses)
        self.on_call = on_call
        self.attempts = 0
        self.aclose_calls = 0

    async def complete(self, *args, **kwargs):
        self.attempts += 1
        if self.on_call is not None:
            self.on_call(self.attempts)
        return await super().complete(*args, **kwargs)

    async def aclose(self):
        self.aclose_calls += 1
        await super().aclose()


def test_agent_wraps_model_and_tools_and_denies_after_revoke():
    guard = ScriptedGuard()
    model = RecordingModel([text_response("ok")])
    agent = Agent(model, [], execution_authority=guard)
    assert isinstance(agent.model, GuardedModel)
    complete = agent.model.complete
    assert isinstance(complete, MethodType) and complete.__self__ is agent.model
    # 普通文本调用：run + model 都经过授权
    result = asyncio.run(agent.run("hi"))
    assert result.text == "ok"
    assert model.attempts == 1
    assert ("run", "run") in guard.calls and ("model", "fake") in guard.calls
    # 撤销后直接经 agent.model 调用也会被拒绝
    guard.revoke("ownership_lost")
    with pytest.raises(ExecutionDenied):
        asyncio.run(agent.model.complete([], []))
    assert model.attempts == 1
    # 清理权限独立：撤销后 aclose 仍然可用（O46）
    asyncio.run(agent.close())
    assert model.aclose_calls == 1


def test_revocation_before_run_blocks_model_and_tool():
    guard = ScriptedGuard()
    guard.revoke("terminal")
    calls = []

    @tool(description="写副作用", risk="write")
    async def side_effect(path: str) -> str:
        calls.append(path)
        return "done"

    model = RecordingModel([tool_call_response(("side_effect", {"path": "x"}))])
    agent = Agent(model, [side_effect], execution_authority=guard,
                  permission_mode="allow_all")
    with pytest.raises(ExecutionDenied):
        asyncio.run(agent.run("go"))
    assert model.attempts == 0 and calls == []
    assert all(kind != "tool" for kind, _ in guard.calls)


def test_tool_denied_between_model_and_dispatch_has_no_side_effect():
    guard = ScriptedGuard()
    calls = []

    @tool(description="写副作用", risk="write")
    async def side_effect(path: str) -> str:
        calls.append(path)
        return "done"

    model = RecordingModel([tool_call_response(("side_effect", {"path": "x"}))])

    def on_call(attempt):
        # 第一次模型调用返回前授权仍有效；模型响应返回后、工具派发前撤销
        guard.revoke("ownership_lost")

    model.on_call = on_call
    agent = Agent(model, [side_effect], execution_authority=guard,
                  permission_mode="allow_all")
    with pytest.raises(ExecutionDenied):
        asyncio.run(agent.run("go"))
    assert model.attempts == 1 and calls == []   # 没有任何工具副作用
    assert any(kind == "tool" and target == "side_effect" for kind, target in guard.calls)


def test_tool_executes_once_then_revocation_stops_next_model_call():
    guard = ScriptedGuard()
    calls = []

    @tool(description="写副作用", risk="write")
    async def side_effect(path: str) -> str:
        calls.append(path)
        guard.revoke("takeover")   # 副作用已发生；之后对端完成接管
        return "done"

    model = RecordingModel([
        tool_call_response(("side_effect", {"path": "a"})),
        text_response("不应到达"),
    ])
    agent = Agent(model, [side_effect], execution_authority=guard,
                  permission_mode="allow_all")
    with pytest.raises(ExecutionDenied):
        asyncio.run(agent.run("go"))
    # 第一次工具副作用真实发生一次；撤销后第二次模型请求被拒绝，不再继续循环
    assert calls == ["a"]
    assert model.attempts == 1   # 没有发出下一次模型请求


def test_model_retry_rechecks_authorization():
    """瞬时错误重试前必须重新授权：撤销后不重试、不再访问上游。"""

    class TransientOnce(RecordingModel):
        async def complete(self, *args, **kwargs):
            self.attempts += 1
            if self.attempts == 1:
                exc = ConnectionError("temporary")
                raise exc
            return await FakeModel.complete(self, *args, **kwargs)

    guard = ScriptedGuard()
    model = TransientOnce([text_response("重试成功")])

    def on_attempt(_n):
        pass

    agent = Agent(model, [], execution_authority=guard, max_retries=3,
                  retry_base_delay=0.01)
    result = asyncio.run(agent.run("hi"))
    assert result.text == "重试成功"
    assert model.attempts == 2
    # 模型授权至少每次尝试一次
    assert sum(1 for kind, _ in guard.calls if kind == "model") >= 2

    # 撤销后重试前被拒绝：首次瞬时错误 + 撤销，不再发起第二次模型请求
    guard2 = ScriptedGuard()
    model2 = TransientOnce([text_response("永不返回"), text_response("永不返回")])
    model2.on_call = lambda n: guard2.revoke("lost") if n == 1 else None

    class RevokeOnFirst(RecordingModel):
        async def complete(self, *args, **kwargs):
            self.attempts += 1
            guard2.revoke("lost")
            raise ConnectionError("temporary")

    model3 = RevokeOnFirst([text_response("x")])
    agent3 = Agent(model3, [], execution_authority=guard2, max_retries=3,
                   retry_base_delay=0.01)
    with pytest.raises(ExecutionDenied):
        asyncio.run(agent3.run("hi"))
    assert model3.attempts == 1
    # 重试尝试也走授权检查（至少包含重试前的拒绝记录）
    assert sum(1 for kind, _ in guard2.calls if kind == "model") >= 2


def test_tool_registry_wraps_and_preserves_metadata():
    guard = ScriptedGuard()
    executed = []

    @tool(description="读", risk="read_only", parallel_safe=True)
    async def reader(path: str) -> str:
        """读文件。

        Args:
            path: 路径。
        """
        executed.append(path)
        return "ok"

    inner = reader
    assert isinstance(inner, Tool)
    reg = ToolRegistry(guard=guard)
    reg.add(inner)
    wrapped = reg.get("reader")
    assert isinstance(wrapped, GuardedTool)
    assert wrapped.name == "reader" and wrapped.risk == "read_only"
    assert wrapped.parallel_safe is True and wrapped.source == inner.source
    wrapped.timeout = 10
    assert inner.timeout == 10
    # 正常执行一次后授权记录带目标名
    out = asyncio.run(wrapped.run({"path": "f"}))
    assert out.content == "ok" and executed == ["f"]
    assert ("tool", "reader") in guard.calls
    # 撤销后直接经受保护工具执行被拒绝，内层不执行
    guard.revoke("lost")
    with pytest.raises(ExecutionDenied):
        asyncio.run(wrapped.run({"path": "g"}))
    assert executed == ["f"]


def test_registry_rewraps_custom_tool_without_shadowing_defaults():
    class CustomTool(Tool):
        _parent_bus: str | None = None

        def validate(self, args):
            return {"value": args["value"].strip()}

        def api_schema(self):
            return {**super().api_schema(), "custom": True}

    first, second = ScriptedGuard(), ScriptedGuard()
    inner = CustomTool("custom", "demo", {}, lambda value: value, risk="read_only")
    registry = ToolRegistry(guard=first)
    registry.add(inner)
    original = registry.get(inner.name)
    registry.set_guard(second)
    wrapped = registry.get(inner.name)
    assert isinstance(wrapped, Tool)
    assert isinstance(wrapped, GuardedTool)
    assert wrapped != original and len({original, wrapped}) == 2
    assert wrapped.validate({"value": " ok "}) == {"value": "ok"}
    assert wrapped.api_schema() == inner.api_schema()
    wrapped._parent_bus = "bus"
    assert inner._parent_bus == "bus"
    inner.timeout = 5
    wrapped.cancel_safe = True
    assert wrapped.timeout == 5 and inner.cancel_safe
    assert asyncio.run(wrapped.run({"value": "ok"})).content == "ok"
    assert not first.calls and second.calls == [("tool", "custom")]


def test_parallel_safe_spawn_inherits_execution_authority():
    guard = ScriptedGuard()
    sub_model = RecordingModel([text_response("子结果")])
    sub = Agent(sub_model, [], execution_authority=guard, interactive=False)
    task_tool = sub.as_tool(parallel_safe=True)
    parent = Agent(RecordingModel([tool_call_response(("task", {"prompt": "做子任务"})),
                                   text_response("父完成")]),
                   [task_tool], execution_authority=guard,
                   permission_mode="allow_all")
    spawned = parent._spawn()
    assert spawned._execution_authority is guard
    # 执行子任务后撤销：子代理的下一次调用无法绕过授权
    result = asyncio.run(parent.run("派发"))
    assert result.text == "父完成"
    assert sub_model.attempts == 1
    guard.revoke("takeover")
    with pytest.raises(ExecutionDenied):
        asyncio.run(sub.run("再跑"))


def test_execution_denied_not_converted_to_tool_error_or_retried():
    """ExecutionDenied 必须中止 run，不得被当作普通工具异常回喂继续。"""
    guard = ScriptedGuard()

    class DenyOnToolGuard(ScriptedGuard):
        async def authorize(self, kind, target=None):
            await super().authorize(kind, target)
            if kind == "tool":
                raise ExecutionDenied("tool denied", kind="tool", target=target)

    guard = DenyOnToolGuard()
    called = []

    @tool(description="副作用", risk="write")
    async def side(path: str) -> str:
        called.append(path)
        return "x"

    model = RecordingModel([
        tool_call_response(("side", {"path": "never"})),
        text_response("不应继续"),
    ])
    agent = Agent(model, [side], execution_authority=guard,
                  permission_mode="allow_all")
    with pytest.raises(ExecutionDenied):
        asyncio.run(agent.run("go"))
    assert called == []
    assert model.attempts == 1   # 没有下一轮模型调用


def test_parallel_subtasks_waiting_dispatch_denied_after_revoke():
    """并发子任务等待派发期间失权：等待中的子任务不能再发起模型调用。"""
    guard = ScriptedGuard()
    sub_model = RecordingModel([text_response("子一"), text_response("子二")])
    executed = []

    def revoke_after_first(attempt):
        executed.append(attempt)
        if attempt == 1:
            guard.revoke("takeover")

    sub_model.on_call = revoke_after_first
    sub = Agent(sub_model, [], execution_authority=guard, interactive=False)
    task_tool = sub.as_tool(parallel_safe=True, max_parallel=1)
    parent_model = RecordingModel([
        tool_call_response(("task", {"prompt": "一"}), ("task", {"prompt": "二"})),
        text_response("不应到达"),
    ])
    parent = Agent(parent_model, [task_tool], execution_authority=guard,
                   permission_mode="allow_all")
    with pytest.raises(ExecutionDenied):
        asyncio.run(parent.run("并行"))
    # 第一个子任务在撤销前已发出请求并返回；等待信号量/派发的第二个子任务被拒绝
    assert executed == [1]
    assert sub_model.attempts == 1
    assert parent_model.attempts == 1


def test_shared_model_rebind_and_dynamic_replacement():
    from svtagent.authority import guard_model

    good, denied = ScriptedGuard(), ScriptedGuard()
    denied.revoke()
    shared = RecordingModel([text_response("ok")])
    bound = guard_model(shared, good)
    agent = Agent(shared, [], execution_authority=denied)
    agent.model = bound
    with pytest.raises(ExecutionDenied):
        asyncio.run(agent.model.complete([], []))
    assert shared.attempts == 0
    assert asyncio.run(bound.complete([], [])).text == "ok"
    assert shared.attempts == 1


def test_http_adapter_inventory():
    """新增内建网络适配器必须登记、绑定发送守卫并补真实传输测试。"""
    import ast
    from pathlib import Path

    import svtagent.model as package

    def adapters(src):
        return {node.name for node in ast.walk(ast.parse(src))
                if isinstance(node, ast.ClassDef)
                and any(isinstance(base, ast.Name) and base.id == "Model" for base in node.bases)}

    audited = {"AnthropicModel", "OpenAICompatModel"}
    found = set()
    for path in Path(package.__file__).parent.rglob("*.py"):
        found.update(adapters(path.read_text()))
    assert found == audited
    assert adapters("class Bypass(Model): pass") - audited
