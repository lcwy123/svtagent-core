"""动态系统尾段（dynamic_system）与审批摘要携带（Suspend.preview）契约测试。

第三方视角：只用文档化公开面（Agent 构造参数 / 权限裁决 / 快照 API /
FakeModel 请求记录）；破坏这些用例 = semver major。
"""
import asyncio

import pytest

from svtagent import Agent, FakeModel, text_response
from svtagent.permissions import Allow, Deny, Suspend, rule_hook
from svtagent.tools.base import Tool


def make_pay() -> Tool:
    """带参数的资金动作工具（参数级权限与审批摘要测试的标准载体）。"""
    return Tool(
        name="pay",
        description="付款。",
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["create", "settle", "cancel"]},
                "amount": {"type": "number"},
            },
        },
        func=lambda: "ok",
        risk="write",
    )


# ---------------------------------------------------------------- dynamic_system


def test_dynamic_system_static_str_reaches_adapter():
    """字符串形态：每轮请求原样透传适配器（dynamic_system 形参）。"""
    model = FakeModel([text_response("好的"), text_response("再好")])
    agent = Agent(model, tools=[], system="静态前缀", dynamic_system="当前操作者：张三")
    asyncio.run(agent.run("hi"))
    asyncio.run(agent.run("hi again"))
    assert len(model.calls) == 2
    for c in model.calls:
        assert c["system"].startswith("静态前缀")
        assert c["dynamic_system"] == "当前操作者：张三"


def test_dynamic_system_callable_evaluated_per_request():
    """可调用形态：每次模型请求求值一次（当次时间/身份随轮次变化）。"""
    counter = {"n": 0}

    def provider() -> str:
        counter["n"] += 1
        return f"请求序号 {counter['n']}"

    model = FakeModel([text_response("a"), text_response("b")])
    agent = Agent(model, tools=[], dynamic_system=provider)
    asyncio.run(agent.run("hi"))
    asyncio.run(agent.run("hi"))
    assert [c["dynamic_system"] for c in model.calls] == ["请求序号 1", "请求序号 2"]


def test_dynamic_system_none_omitted():
    """未注入（None）：请求不携带 dynamic_system 键值（保持 None）。"""
    model = FakeModel([text_response("ok")])
    agent = Agent(model, tools=[])
    asyncio.run(agent.run("hi"))
    assert model.calls[0]["dynamic_system"] is None


def test_dynamic_system_provider_exception_swallowed():
    """求值抛错：本轮按 None 省略，run 不中断（动态段是增强信息）。"""

    def bad() -> str:
        raise RuntimeError("provider 挂了")

    model = FakeModel([text_response("仍回复")])
    agent = Agent(model, tools=[], dynamic_system=bad)
    result = asyncio.run(agent.run("hi"))
    assert result.text == "仍回复"
    assert model.calls[0]["dynamic_system"] is None


def test_dynamic_system_blank_evaluates_to_none():
    """求值结果全空白：按 None 处理（不发空块）。"""
    model = FakeModel([text_response("ok")])
    agent = Agent(model, tools=[], dynamic_system="   ")
    asyncio.run(agent.run("hi"))
    assert model.calls[0]["dynamic_system"] is None


def test_dynamic_system_carried_through_spawn_kwargs():
    """_spawn 派生子代理实例（并行 fan-out）按构造参数重建：dynamic_system 随行。"""
    model = FakeModel([text_response("ok")])
    agent = Agent(model, tools=[], dynamic_system="ctx-x")
    rebuilt = agent._spawn()
    assert rebuilt.dynamic_system == "ctx-x"


# ---------------------------------------------------------------- rule_hook 参数级谓词


def _run_with_hook(hook, tool_obj, args) -> object:
    return hook(tool_obj, args)


def test_rule_hook_param_predicate_dict_enum():
    """dict 枚举谓词：pattern 命中且参数在列 → suspend；参数不在列 → 落 fallback。"""
    pay = make_pay()
    hook = rule_hook([("suspend", "pay", {"action": ["settle", "cancel"]})],
                     base_mode="allow_all")
    assert isinstance(hook(pay, {"action": "settle", "amount": 1}), Suspend)
    assert isinstance(hook(pay, {"action": "cancel"}), Suspend)
    # create 不在列：规则不命中 → base_mode（allow_all）放行
    assert isinstance(hook(pay, {"action": "create"}), Allow)
    # 参数缺失（get None ∉ 列表）：同样不命中
    assert isinstance(hook(pay, {}), Allow)


def test_rule_hook_param_predicate_dict_equal():
    """dict 等值谓词：单字符串严格相等。"""
    pay = make_pay()
    hook = rule_hook([("deny", "pay", {"action": "settle"})], base_mode="allow_all")
    assert isinstance(hook(pay, {"action": "settle"}), Deny)
    assert isinstance(hook(pay, {"action": "create"}), Allow)


def test_rule_hook_param_predicate_callable():
    """可调用谓词：args 为校验后入参，返回真值才算命中。"""
    pay = make_pay()
    hook = rule_hook([("suspend", "pay", lambda a: a.get("amount", 0) > 100)],
                     base_mode="allow_all")
    assert isinstance(hook(pay, {"action": "create", "amount": 999}), Suspend)
    assert isinstance(hook(pay, {"action": "create", "amount": 1}), Allow)


def test_rule_hook_predicate_invalid_shape_fails_fast():
    """谓词形态非法：构造即报错（配置笔误不静默）。"""
    with pytest.raises(ValueError):
        rule_hook([("suspend", "pay", 123)])
    with pytest.raises(ValueError):
        rule_hook([("suspend", "pay", {"action": [1, 2]})])
    with pytest.raises(ValueError):
        rule_hook([("suspend", "pay", {1: "x"})])
    with pytest.raises(ValueError):
        rule_hook([("suspend", "pay", {"action": []})])


def test_rule_hook_wrong_arity_fails_fast():
    """规则长度非法（1 元/4 元组）：构造即报错。"""
    with pytest.raises(ValueError):
        rule_hook([("suspend",)])
    with pytest.raises(ValueError):
        rule_hook([("suspend", "pay", None, "extra")])


# ---------------------------------------------------------------- Suspend.preview 携带链


def test_suspend_preview_flows_through_event_and_snapshot():
    """preview 全链：verdict → run_suspended 事件 → suspend_snapshot → restore。"""
    events: list = []
    pay = make_pay()
    preview = {"title": "付款结清", "amount": "1,000.00 元"}
    hook = rule_hook([("suspend", "pay")], base_mode="allow_all")

    def custom_hook(t, args):
        v = hook(t, args)
        if isinstance(v, Suspend):
            return Suspend(reason=v.reason, preview=preview)
        return v

    model = FakeModel([
        __import__("svtagent").testing.tool_call_response(("pay", {"action": "settle"})),
    ], closable=True)
    agent = Agent(model, tools=[pay], permission_hook=custom_hook)
    agent.events.on("run_suspended", lambda ev: events.append(dict(ev.data)))
    result = asyncio.run(agent.run("付款"))
    assert result.stop_reason == "suspended"

    # 事件携带 preview
    assert events and events[0]["tool"] == "pay"
    assert events[0]["preview"] == preview

    # 快照携带 preview（JSON 安全、可跨进程）
    snap = agent.suspend_snapshot()
    assert snap["preview"] == preview

    # 全新 agent 恢复：preview 回到挂起现场
    agent2 = Agent(FakeModel([], closable=True), tools=[pay],
                   permission_hook=custom_hook)
    agent2.restore_from_snapshot(snap)
    assert agent2._suspended is not None
    assert agent2._suspended.preview == preview


def test_suspend_preview_none_omitted():
    """无 preview 的挂起：事件无该键、快照为 None、恢复后为 None。"""
    events: list = []
    pay = make_pay()
    model = FakeModel([
        __import__("svtagent").testing.tool_call_response(("pay", {"action": "create"})),
    ], closable=True)
    agent = Agent(model, tools=[pay],
                  permission_hook=rule_hook([("suspend", "pay")], base_mode="allow_all"))
    agent.events.on("run_suspended", lambda ev: events.append(dict(ev.data)))
    asyncio.run(agent.run("付款"))
    assert "preview" not in events[0]

    snap = agent.suspend_snapshot()
    assert snap["preview"] is None

    agent2 = Agent(FakeModel([], closable=True), tools=[pay],
                   permission_hook=rule_hook([("suspend", "pay")], base_mode="allow_all"))
    agent2.restore_from_snapshot(snap)
    assert agent2._suspended is not None
    assert agent2._suspended.preview is None


def test_restore_rejects_unknown_snapshot_version():
    """NV-4 K2 反向锁定：快照版本不受支持 → ValueError（不做缺键兼容）。"""
    agent = Agent(FakeModel([], closable=True), tools=[make_pay()],
                  permission_hook=rule_hook([("suspend", "pay")], base_mode="allow_all"))
    snap = {"version": 99, "messages": [], "pending_call": {"id": "c", "name": "pay", "input": {}},
            "question": False, "preview": None}
    with pytest.raises(ValueError, match="挂起快照版本不受支持"):
        agent.restore_from_snapshot(snap)
