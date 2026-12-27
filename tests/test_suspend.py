"""审批挂起测试：Suspend 裁决、resume(Allow/Deny)、并发守卫、同批取消、事件。"""
import asyncio
import json

import pytest

from svtagent import Agent, FakeModel, text_response, tool_call_response
from svtagent.permissions import Allow, Deny, Suspend
from svtagent.tools.base import tool
from svtagent.types import ToolResultBlock, ToolUseBlock


def make_agent(tmp_path, responses, hook, **kw):
    tools = kw.pop("tools", None)
    return Agent(FakeModel(responses), tools, workdir=tmp_path,
                 permission_mode="allow_all", permission_hook=hook, **kw)


@tool(name="deploy", risk="dangerous")
def deploy(env: str) -> str:
    """部署到指定环境。

    Args:
        env: 目标环境名。
    """
    return f"已部署到 {env}"


def test_suspend_then_resume_allow(tmp_path):
    """Suspend 挂起 -> resume(Allow) 执行 pending 调用并跑到自然结束。"""
    hook_calls = []

    def hook(t, args):
        hook_calls.append(t.name)
        return Suspend(reason="生产环境需人工审批") if t.name == "deploy" else Suspend(reason="x")

    agent = make_agent(tmp_path, [
        tool_call_response(("deploy", {"env": "prod"})),
        text_response("部署完成，任务结束"),
    ], hook=hook, tools=[deploy])

    result = asyncio.run(agent.run("部署到 prod"))
    assert result.stop_reason == "suspended"
    assert result.turns == 1
    assert agent._suspended is not None
    assert agent._suspended.call.input == {"env": "prod"}
    # 挂起时 pending 调用不带结果，历史待 resume 补
    last = agent.messages[-1]
    assert last.role == "assistant"

    final = asyncio.run(agent.resume(Allow()))
    assert final.stop_reason == "end_turn"
    assert "部署完成" in final.text
    # Allow 路径不再过权限钩子（本次决定即审批）
    tr = agent.messages[-2].blocks[0]
    assert isinstance(tr, ToolResultBlock) and not tr.is_error
    assert "已部署到 prod" in tr.content
    # resume 后无挂起现场
    assert agent._suspended is None


def test_resume_deny_feeds_rejection_back(tmp_path):
    from svtagent import Session

    session = Session.create(tmp_path)

    def hook(t, args):
        return Suspend(reason="需要审批")

    agent = make_agent(tmp_path, [
        tool_call_response(("deploy", {"env": "prod"})),
        text_response("好的，不部署了"),
    ], hook=hook, tools=[deploy], session=session)

    asyncio.run(agent.run("部署到 prod"))
    final = asyncio.run(agent.resume(Deny(reason="今天不发版")))
    assert final.stop_reason == "end_turn"
    tr = agent.messages[-2].blocks[0]
    assert tr.is_error and "今天不发版" in tr.content
    assert tr.execution == "not_started"
    stored = Session.resume(session.path).load()[-2].blocks[0]
    assert isinstance(stored, ToolResultBlock) and stored.execution == "not_started"


def test_double_resume_and_non_suspended_resume_raise(tmp_path):
    def hook(t, args):
        return Suspend()

    agent = make_agent(tmp_path, [
        tool_call_response(("deploy", {"env": "prod"})),
        text_response("done"),
    ], hook=hook, tools=[deploy])

    asyncio.run(agent.run("部署"))

    # 并发 resume：一个成功，另一个命中恢复中守卫
    async def both():
        return await asyncio.gather(
            agent.resume(Allow()), agent.resume(Allow()), return_exceptions=True
        )

    r1, r2 = asyncio.run(both())
    errors = [r for r in (r1, r2) if isinstance(r, RuntimeError)]
    oks = [r for r in (r1, r2) if not isinstance(r, Exception)]
    assert len(oks) == 1 and len(errors) == 1  # 一个成功、一个被守卫拒绝
    assert ("只能调用一次" in str(errors[0])) or ("没有挂起中的 run" in str(errors[0]))

    # 挂起现场已消费：第三个 resume 报「没有挂起中的 run」
    with pytest.raises(RuntimeError, match="没有挂起中的 run"):
        asyncio.run(agent.resume(Allow()))
    # 非挂起状态的新 agent 同样报错
    with pytest.raises(RuntimeError, match="没有挂起中的 run"):
        asyncio.run(Agent(FakeModel([]), tools=[], workdir=tmp_path).resume(Allow()))


def test_run_while_suspended_raises(tmp_path):
    def hook(t, args):
        return Suspend()

    agent = make_agent(tmp_path, [
        tool_call_response(("deploy", {"env": "prod"})),
    ], hook=hook, tools=[deploy])
    asyncio.run(agent.run("部署"))

    with pytest.raises(RuntimeError, match="挂起"):
        asyncio.run(agent.run("再来一个任务"))


def test_bad_decision_type_rejected(tmp_path):
    def hook(t, args):
        return Suspend()

    agent = make_agent(tmp_path, [
        tool_call_response(("deploy", {"env": "p"})),
        text_response("done"),
    ], hook=hook, tools=[deploy])
    asyncio.run(agent.run("部署"))
    # 非法类型：报错且无副作用（现场保留）
    with pytest.raises(TypeError, match="Allow"):
        asyncio.run(agent.resume("allow"))
    final = asyncio.run(agent.resume(Allow()))
    assert final.stop_reason == "end_turn"


def test_parallel_batch_suspend_cancels_siblings(tmp_path):
    """同批并行调用中一个挂起：其余取消并补合成结果，历史配对完整。"""
    from svtagent.tools.base import tool as _tool

    @_tool(name="read_a", parallel_safe=True, risk="read_only")
    def read_a() -> str:
        """读 a。"""
        return "A"

    def hook(t, args):
        return Suspend(reason="审批") if t.name == "deploy" else None or Allow()

    agent = make_agent(tmp_path, [
        tool_call_response(("read_a", {}), ("deploy", {"env": "prod"})),
        text_response("收尾"),
    ], hook=hook, tools=[read_a, deploy])

    result = asyncio.run(agent.run("干活"))
    assert result.stop_reason == "suspended"
    # 挂起前已补 read_a 的取消结果（紧随 assistant 之后）
    tr_msg = agent.messages[-1]
    assert tr_msg.role == "user"
    blocks = [b for b in tr_msg.blocks if isinstance(b, ToolResultBlock)]
    assert len(blocks) == 1 and blocks[0].is_error and "挂起" in blocks[0].content
    # resume 后 deploy 执行，历史完整
    final = asyncio.run(agent.resume(Allow()))
    assert final.stop_reason == "end_turn"


def test_background_suspend_keeps_completed_sibling_results(tmp_path):
    """后台 parallel_safe 调用挂起时，同批已完成的串行调用结果不得丢失。

    回归：_execute 的挂起路径只给未完成（None）的兄弟调用补合成结果，
    已完成的兄弟结果既不进历史也不进 sibling_results——历史出现无配对的
    tool_use，resume 后真实 provider（严格校验 tool_use/tool_result 配对）
    后续每个请求都 400。挂起调用本身的结果仍由 resume 补（设计如此）。
    """
    @tool(name="deploy_slow", risk="dangerous")
    async def deploy_slow(env: str) -> str:
        """部署（内部有真实 await，保证后台挂起裁决先上抛、串行调用先完成）。

        Args:
            env: 目标环境名。
        """
        await asyncio.sleep(0.05)
        return f"已部署到 {env}"

    @tool(name="par_read", parallel_safe=True, risk="read_only")
    def par_read() -> str:
        """并行读取。"""
        return "PAR"

    def hook(t, args):
        return Suspend(reason="审批") if t.name == "par_read" else Allow()

    agent = make_agent(tmp_path, [
        tool_call_response(("deploy_slow", {"env": "prod"}), ("par_read", {})),
        text_response("收尾"),
    ], hook=hook, tools=[deploy_slow, par_read])

    result = asyncio.run(agent.run("干活"))
    assert result.stop_reason == "suspended"

    def use_ids_and_results(msgs):
        use_ids, res = set(), {}
        for m in msgs:
            if isinstance(m.content, str):
                continue
            for b in m.blocks:
                if isinstance(b, ToolUseBlock):
                    use_ids.add(b.id)
                elif isinstance(b, ToolResultBlock):
                    res[b.call_id] = b
        return use_ids, res

    # 挂起现场：除挂起调用本身外全部有结果配对；串行调用的真实结果在历史里
    use_ids, res = use_ids_and_results(agent.messages)
    pending_id = agent._suspended.call.id
    assert use_ids - set(res) == {pending_id}
    deployed = res[next(i for i in res if i != pending_id)]
    assert not deployed.is_error and "已部署到 prod" in deployed.content

    # resume 后：整批 tool_use 与 tool_result 严格配对（回归主断言）
    asyncio.run(agent.resume(Allow()))
    use_ids, res = use_ids_and_results(agent.messages)
    assert use_ids <= set(res), f"悬空 tool_use: {sorted(use_ids - set(res))}"


def test_run_suspended_event_emitted(tmp_path):
    def hook(t, args):
        return Suspend(reason="走审批")

    agent = make_agent(tmp_path, [tool_call_response(("deploy", {"env": "prod"}))],
                       hook=hook, tools=[deploy])
    seen = []
    agent.on("*", lambda e: seen.append(e.type))
    asyncio.run(agent.run("部署"))
    assert "run_suspended" in seen


def test_default_hook_never_suspends(tmp_path):
    """default_hook 行为不变：allow_all 下 deploy 直接执行，无挂起。"""
    agent = Agent(FakeModel([
        tool_call_response(("deploy", {"env": "dev"})),
        text_response("完成"),
    ]), tools=[deploy], workdir=tmp_path, permission_mode="allow_all")
    result = asyncio.run(agent.run("部署到 dev"))
    assert result.stop_reason == "end_turn"


def test_rule_hook_suspend_action(tmp_path):
    """DSL 新增 suspend 动作：规则数据化即可驱动审批挂起（平台权限配置用）。"""
    from svtagent.permissions import rule_hook

    hook = rule_hook([("suspend", "risk:dangerous")], base_mode="allow_all")
    verdict = hook(deploy, {"env": "prod"})
    assert isinstance(verdict, Suspend)

    agent = make_agent(tmp_path, [
        tool_call_response(("deploy", {"env": "prod"})),
        text_response("审批后完成"),
    ], hook=hook, tools=[deploy])
    result = asyncio.run(agent.run("部署"))
    assert result.stop_reason == "suspended"
    final = asyncio.run(agent.resume(Allow()))
    assert "已部署到 prod" in agent.messages[-2].blocks[0].content
    assert final.stop_reason == "end_turn"


@pytest.mark.parametrize("snapshot", [False, True])
@pytest.mark.parametrize("current", ["", "本项进度"])
def test_early_stop_text_after_resume(tmp_path, snapshot, current):
    def hook(t, args):
        return Suspend() if args["env"] == "second" else Allow()

    agent = make_agent(tmp_path, [
        text_response("上一项结论"),
        tool_call_response(("deploy", {"env": "first"}), text=current),
        tool_call_response(("deploy", {"env": "second"})),
    ], hook, tools=[deploy], max_turns=2)
    asyncio.run(agent.run("上一项"))
    assert asyncio.run(agent.run("本项")).stop_reason == "suspended"
    if snapshot:
        snap = json.loads(json.dumps(agent.suspend_snapshot()))
        agent = make_agent(tmp_path, [], hook, tools=[deploy])
        agent.restore_from_snapshot(snap)
    result = asyncio.run(agent.resume(Allow()))
    assert result.stop_reason == "max_turns" and result.segment_turns == 0
    assert result.text == current


@pytest.mark.parametrize("current", ["", "本项进度"])
def test_early_stop_text_legacy_snapshot(tmp_path, current):
    hook = lambda *_: Suspend()
    agent = make_agent(tmp_path, [
        text_response("上一项结论"),
        tool_call_response(("deploy", {"env": "test"}), text=current),
    ], hook, tools=[deploy], max_turns=1)
    asyncio.run(agent.run("第一项"))
    asyncio.run(agent.run("第二项"))
    snap = agent.suspend_snapshot()
    snap.pop("run_text", None)
    fresh = make_agent(tmp_path, [], hook, tools=[deploy])
    fresh.restore_from_snapshot(snap)
    assert asyncio.run(fresh.resume(Allow())).text == current


@pytest.mark.parametrize("target", ["empty", "late_empty", "existing", "late_existing"])
@pytest.mark.parametrize("decision", [Allow(), Deny(reason="取消")])
def test_single_snapshot_session_replay(tmp_path, target, decision):
    from svtagent import Session

    session = Session.create(tmp_path)
    hook = lambda *_: Suspend()
    agent = make_agent(tmp_path, [
        text_response("前文"), tool_call_response(("deploy", {"env": "test"})),
    ], hook, tools=[deploy], session=session if target.endswith("existing") else None)
    asyncio.run(agent.run("第一项"))
    assert asyncio.run(agent.run("第二项")).stop_reason == "suspended"
    snap = json.loads(json.dumps(agent.suspend_snapshot()))
    late = target.startswith("late_")
    fresh = make_agent(tmp_path, [text_response("完成")], hook, tools=[deploy],
                       session=None if late else session)
    before = session.path.read_bytes() if target.endswith("existing") else None
    fresh.restore_from_snapshot(snap)
    if late:
        fresh.session = session
    else:
        assert session.load() == fresh.messages
    assert asyncio.run(fresh.resume(decision)).text == "完成"
    if before is not None:
        tail = session.path.read_bytes()[len(before):]
        assert b'"compact"' not in tail and "第一项".encode() not in tail
    reloaded = Session.resume(session.path).load()
    assert reloaded == fresh.messages == session.load()
    assert len(reloaded) == 6 and reloaded[:4] == agent.messages
    call, result = reloaded[3].blocks[0], reloaded[4].blocks[0]
    assert isinstance(call, ToolUseBlock) and isinstance(result, ToolResultBlock)
    assert result.call_id == call.id
    assert result.is_error == isinstance(decision, Deny)


def test_single_snapshot_session_replay_requires_matching_history(tmp_path):
    from svtagent import Session

    hook = lambda *_: Suspend()
    agent = make_agent(tmp_path, [tool_call_response(("deploy", {"env": "test"}))],
                       hook, tools=[deploy])
    asyncio.run(agent.run("本项"))
    session = Session.create(tmp_path)
    prior = make_agent(tmp_path, [text_response("不同结论")], hook, tools=[deploy], session=session)
    asyncio.run(prior.run("不同任务"))
    fresh = make_agent(tmp_path, [], hook, tools=[deploy], session=session)
    with pytest.raises(RuntimeError, match="仅可用于全新"):
        fresh.restore_from_snapshot(agent.suspend_snapshot())
    assert session.load() == prior.messages == fresh.messages


@pytest.mark.parametrize("multi", [False, True])
def test_late_bound_snapshot_requires_matching_history(tmp_path, multi):
    from svtagent import Session

    calls = []

    @tool
    def once():
        calls.append(1)

    hook = lambda t, args: Suspend() if t.name == "once" else Allow()
    batch = [("deploy", {"env": "test"})] if multi else []
    first = make_agent(tmp_path, [tool_call_response(*batch, ("once", {}))],
                       hook, tools=[deploy, once])
    asyncio.run(first.run("本项"))
    session = Session.create(tmp_path)
    prior = make_agent(tmp_path, [text_response("前文")], hook, session=session)
    asyncio.run(prior.run("不同任务"))
    before = session.path.read_bytes()
    fresh = make_agent(tmp_path, [text_response("完成")], hook, tools=[once])
    fresh.restore_from_snapshot(first.suspend_snapshot())
    fresh.session = session
    with pytest.raises(RuntimeError, match="历史"):
        asyncio.run(fresh.resume(Allow()))
    assert not calls and fresh.is_suspended and session.path.read_bytes() == before


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("late", [False, True])
def test_snapshot_persists_prefix_and_rejects_started_call(tmp_path, multi, late):
    from svtagent import Session

    session = Session.create(tmp_path)
    captured = []

    @tool
    def once():
        captured.append(session.path.read_bytes())
        return "ok"

    hook = lambda t, args: Suspend() if t.name == "once" else Allow()
    batch = [("deploy", {"env": "test"})] if multi else []
    first = make_agent(tmp_path, [tool_call_response(*batch, ("once", {}))],
                       hook, tools=[deploy, once])
    asyncio.run(first.run("本项"))
    snapshot = json.loads(json.dumps(first.suspend_snapshot()))

    def restore(target):
        fresh = make_agent(tmp_path, [text_response("完成")], hook, tools=[once],
                           session=None if late else target)
        fresh.restore_from_snapshot(snapshot)
        if late:
            fresh.session = target
        return fresh

    asyncio.run(restore(session).resume(Allow()))
    interrupted = Session.create(tmp_path)
    interrupted.path.write_bytes(captured[0])
    assert interrupted.load() == first.messages
    with pytest.raises(RuntimeError, match="已派发"):
        asyncio.run(restore(interrupted).resume(Allow()))
    assert len(captured) == 1 and interrupted.path.read_bytes() == captured[0]


@pytest.mark.parametrize("started", [False, True])
def test_legacy_snapshot_rechecks_dispatch_at_resume(tmp_path, started):
    from svtagent import Session

    hook = lambda *_: Suspend()
    first = make_agent(tmp_path, [tool_call_response(("deploy", {"env": "test"}))],
                       hook, tools=[deploy])
    asyncio.run(first.run("本项"))
    snapshot = first.suspend_snapshot()
    snapshot.pop("run_text")
    session = Session.create(tmp_path)
    session.record_compact(first.messages)  # 旧版历史没有派发跟踪起点
    fresh = make_agent(tmp_path, [text_response("完成")], hook, tools=[deploy], session=session)
    fresh.restore_from_snapshot(snapshot)
    if started:
        session.record_tool_state(snapshot["pending_call"]["id"])
        with pytest.raises(RuntimeError, match="已派发"):
            asyncio.run(fresh.resume(Allow()))
    else:
        assert asyncio.run(fresh.resume(Allow())).text == "完成"


def test_suspend_snapshot_roundtrip(tmp_path):
    """挂起现场导出 -> 全新 agent 导入 -> resume 续跑（跨进程审批的内核底座）。"""
    from svtagent.permissions import rule_hook

    hook = rule_hook([("suspend", "risk:dangerous")], base_mode="allow_all")
    agent = make_agent(tmp_path, [
        tool_call_response(("deploy", {"env": "prod"})),
        text_response("部署完成"),
    ], hook=hook, tools=[deploy])
    asyncio.run(agent.run("部署到 prod"))
    assert agent._suspended is not None

    snap = agent.suspend_snapshot()
    snap = json.loads(json.dumps(snap))  # 过一遍 JSON 证明可入库/过网络
    assert snap["pending_call"]["name"] == "deploy"

    fresh = make_agent(tmp_path, [text_response("部署完成")], hook=hook, tools=[deploy])
    fresh.restore_from_snapshot(snap)
    assert len(fresh.messages) == len(agent.messages)
    with pytest.raises(RuntimeError, match="仅可用于全新"):
        fresh.restore_from_snapshot(snap)  # 重复导入拒绝

    final = asyncio.run(fresh.resume(Allow()))
    assert final.stop_reason == "end_turn"
    tr = fresh.messages[-2].blocks[0]
    assert "已部署到 prod" in tr.content


def test_deferred_pending_tool_survives_snapshot_resume(tmp_path):
    """延迟工具挂起 -> 快照恢复（重建后仍延迟）-> 审批放行自动回载并执行。

    回归：_execute_approved 此前只查 registry，延迟工具在跨进程恢复时被
    deferred_tools 重建回 _deferred，审批续跑会误报「未知工具」。
    """
    from svtagent.permissions import rule_hook

    hook = rule_hook([("suspend", "risk:dangerous")], base_mode="allow_all")
    agent = make_agent(tmp_path, [
        tool_call_response(("load_tools", {"patterns": ["deploy"]})),
        tool_call_response(("deploy", {"env": "prod"})),
        text_response("部署完成"),
    ], hook=hook, tools=[deploy], deferred_tools=["deploy"])
    asyncio.run(agent.run("部署到 prod"))
    assert agent._suspended is not None
    snap = agent.suspend_snapshot()

    fresh = make_agent(tmp_path, [text_response("部署完成")], hook=hook,
                       tools=[deploy], deferred_tools=["deploy"])
    assert fresh.registry.get("deploy") is None   # 重建后仍延迟
    fresh.restore_from_snapshot(snap)

    final = asyncio.run(fresh.resume(Allow()))
    assert final.stop_reason == "end_turn"
    tr = fresh.messages[-2].blocks[0]
    assert not tr.is_error and "已部署到 prod" in tr.content
    assert fresh.registry.get("deploy") is not None   # 审批放行时已回载


def test_snapshot_json_safe_and_requires_suspended(tmp_path):
    agent = make_agent(tmp_path, [text_response("x")], hook=lambda t, a: Allow())
    with pytest.raises(RuntimeError, match="没有挂起现场"):
        agent.suspend_snapshot()


def test_suspend_does_not_close_model(tmp_path):
    """FX-1（2026-11-29 E2E 计划）：审批挂起只释放 MCP 连接，不得关闭模型客户端。

    0.8.0 回归：_suspend 走 close(close_tools=False)，而 C-6 之后 close() 在
    close_tools 判断之前就关掉模型客户端——挂起 → 批准 → 续跑必报
    「client has been closed」。closable 替身让「关闭」在测试里可见。"""
    model = FakeModel([
        tool_call_response(("deploy", {"env": "prod"})),
        text_response("部署完成，任务结束"),
    ], closable=True)
    agent = Agent(model, [deploy], workdir=tmp_path,
                  permission_mode="allow_all",
                  permission_hook=lambda t, a: Suspend(reason="需审批"))

    result = asyncio.run(agent.run("部署到 prod"))
    assert result.stop_reason == "suspended"
    assert model.closed is False   # 挂起不得关闭模型客户端

    final = asyncio.run(agent.resume(Allow()))
    assert final.stop_reason == "end_turn"
    assert "部署完成" in final.text
    assert model.closed is False   # 续跑完成后也没人去关它


def test_close_still_closes_model(tmp_path):
    """FX-1 对照：close() 的终结性释放语义不变——模型客户端照常关闭。"""
    model = FakeModel([text_response("好的")], closable=True)
    agent = Agent(model, [], workdir=tmp_path, permission_mode="allow_all")
    asyncio.run(agent.run("你好"))
    assert model.closed is False
    asyncio.run(agent.close())
    assert model.closed is True
    with pytest.raises(RuntimeError, match="client has been closed"):
        asyncio.run(agent.run("再来一句"))   # 已关闭的替身拒绝服务


def test_changed_default_needs_new_approval(tmp_path):
    calls = []

    def make_tool(default):
        @tool(risk="write")
        async def reserve(order: str, count: int = default):
            calls.append((order, count))
            return "已预订"
        return reserve

    first = make_agent(tmp_path, [tool_call_response(("reserve", {"order": "A"}))],
                       lambda *_: Suspend(), tools=[make_tool(1)])
    asyncio.run(first.run("预订"))
    second = make_agent(tmp_path, [text_response("完成")],
                        lambda *_: Suspend(), tools=[make_tool(2)])
    second.restore_from_snapshot(first.suspend_snapshot())
    assert asyncio.run(second.resume(Allow())).stop_reason == "suspended"
    assert not calls
    assert second.suspend_snapshot()["approval_input"] == {"order": "A", "count": 2}
    assert asyncio.run(second.resume(Allow())).stop_reason == "end_turn"
    assert calls == [("A", 2)]


def test_concurrent_resume_claims_before_async_authorization(tmp_path):
    calls = []

    class Guard:
        async def authorize(self, kind, target):
            if target == "resume":
                await asyncio.sleep(0)

    @tool
    def once():
        calls.append("executed")
        return "ok"

    async def run():
        agent = make_agent(tmp_path, [tool_call_response(("once", {})),
                                      text_response("done"), text_response("duplicate")],
                           lambda *_: Suspend(), tools=[once], execution_authority=Guard())
        await agent.run("test")
        results = await asyncio.gather(agent.resume(Allow()), agent.resume(Allow()),
                                       return_exceptions=True)
        assert calls == ["executed"]
        assert sum(isinstance(r, RuntimeError) for r in results) == 1
        assert not agent.is_suspended

    asyncio.run(run())


@pytest.mark.parametrize("cancel", [True, False])
def test_failed_resume_authorization_keeps_pending_call(tmp_path, cancel):
    class Guard:
        fail = True

        async def authorize(self, kind, target):
            if target == "resume" and self.fail:
                self.fail = False
                raise asyncio.CancelledError() if cancel else RuntimeError("denied")

    async def run():
        agent = make_agent(tmp_path, [tool_call_response(("deploy", {"env": "dev"})),
                                      text_response("done")], lambda *_: Suspend(),
                           tools=[deploy], execution_authority=Guard())
        await agent.run("test")
        before = agent.suspend_snapshot()
        with pytest.raises(asyncio.CancelledError if cancel else RuntimeError):
            await agent.resume(Allow())
        assert agent.suspend_snapshot() == before
        assert (await agent.resume(Allow())).text == "done"

    asyncio.run(run())


@pytest.mark.parametrize("gate", [1, 2])
@pytest.mark.parametrize("failure", ["cancel", "denied", "revoked"])
def test_resume_tool_authorization_boundary(tmp_path, gate, failure):
    from svtagent.authority import ExecutionDenied

    async def scenario():
        waiting = asyncio.Event()
        calls = []

        class Guard:
            count = 0

            async def authorize(self, kind, target):
                if kind == "tool":
                    self.count += 1
                    if self.count == gate:
                        waiting.set()
                        if failure == "cancel":
                            await asyncio.Future()
                        code = "authority_revoked" if failure == "revoked" else "authority_expired"
                        raise ExecutionDenied("lost", code=code)

        @tool
        def once():
            calls.append(1)
            return "ok"

        a = make_agent(tmp_path, [tool_call_response(("once", {})), text_response("done")],
                       lambda *_: Suspend(), tools=[once], execution_authority=Guard())
        await a.run("go")
        before = a.suspend_snapshot()
        t = asyncio.create_task(a.resume(Allow()))
        await asyncio.wait_for(waiting.wait(), 2)
        if failure == "cancel":
            with pytest.raises(RuntimeError):
                await a.resume(Allow())
            t.cancel()
        with pytest.raises(asyncio.CancelledError if failure == "cancel" else ExecutionDenied):
            await t
        assert calls == []
        if failure == "revoked":
            assert not a.is_suspended
            assert "撤销" in a.messages[-1].blocks[0].content
        else:
            assert a.suspend_snapshot() == before
            assert (await a.resume(Allow())).text == "done"
            assert calls == [1]

    asyncio.run(scenario())


@pytest.mark.parametrize("snapshot", [False, True])
@pytest.mark.parametrize("decision", [Allow(), Deny(reason="stop")])
def test_resume_preserves_batch_order_and_images(tmp_path, snapshot, decision):
    from svtagent import Session
    from svtagent.model.openai_compat import OpenAICompatModel
    from svtagent.types import ToolResult

    @tool
    def picture():
        return ToolResult("", "image", images=["one.png", "two.png"])

    hook = lambda t, args: Suspend() if t.name == "deploy" else Allow()
    s = Session.create(tmp_path)
    batch = tool_call_response(("picture", {}), ("deploy", {"env": "test"}), ("picture", {}))
    a = make_agent(tmp_path, [batch, text_response("done")], hook, tools=[picture, deploy], session=s)
    assert asyncio.run(a.run("go")).stop_reason == "suspended"
    if snapshot:
        snap = a.suspend_snapshot()
        a = make_agent(tmp_path, [text_response("done")], hook, tools=[picture, deploy])
        a.restore_from_snapshot(snap)
        a.session = s
    asyncio.run(a.resume(decision))
    assert a.messages == s.load()
    ids = [c.id for c in batch.tool_calls]
    pending = next(b for b in s.load()[2].blocks if isinstance(b, ToolResultBlock) and b.call_id == ids[1])
    assert pending.execution == ("not_started" if isinstance(decision, Deny) else "executed")
    m = object.__new__(OpenAICompatModel)
    m.supports_images = True
    wire = m._messages(a.messages, None)
    assert [msg.get("tool_call_id") for msg in wire[2:5]] == ids
    assert wire[5]["role"] == "user"
    assert [getattr(b, "path", None) for b in a.messages[2].blocks[1:3]] == ["one.png", "two.png"]


def test_cancel_after_approved_tool_starts_is_not_retriable(tmp_path):
    @tool
    async def cancel():
        raise asyncio.CancelledError()

    a = make_agent(tmp_path, [tool_call_response(("cancel", {}))], lambda *_: Suspend(), tools=[cancel])
    asyncio.run(a.run("go"))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(a.resume(Allow()))
    assert not a.is_suspended
    assert "结果未知" in a.messages[-1].blocks[0].content


def test_approved_call_cannot_recover_as_unstarted(tmp_path):
    from svtagent import Session

    s = Session.create(tmp_path)
    snapshots = []

    @tool
    def capture():
        snapshots.append(s.path.read_bytes())
        return "ok"

    a = make_agent(tmp_path, [tool_call_response(("capture", {})), text_response("ok")],
                   lambda *_: Suspend(), tools=[capture], session=s)
    asyncio.run(a.run("go"))
    pending = s.load()
    asyncio.run(a.resume(Allow()))
    interrupted = Session.create(tmp_path)
    interrupted.path.write_bytes(snapshots[0])
    other = Agent(FakeModel([text_response("ok")]), [], session=interrupted, workdir=tmp_path)
    asyncio.run(other.run("recover"))
    result = other.messages[2].blocks[0]
    assert isinstance(result, ToolResultBlock) and "未知" in result.content
    assert pending[-1].role == "assistant"


def test_approval_survives_timeout_inside_guard(tmp_path):
    class Guard:
        count = 0

        async def authorize(self, kind, target):
            if kind == "tool":
                self.count += 1
                if self.count == 2:
                    await asyncio.Future()

    calls = []

    @tool(timeout=0.05)
    def once():
        calls.append(1)
        return "ok"

    a = make_agent(tmp_path, [tool_call_response(("once", {})), text_response("ok")],
                   lambda *_: Suspend(), tools=[once], execution_authority=Guard())
    asyncio.run(a.run("go"))
    with pytest.raises(TimeoutError):
        asyncio.run(a.resume(Allow()))
    assert a.is_suspended and not calls
    assert asyncio.run(a.resume(Allow())).text == "ok"
    assert calls == [1]


def test_single_approval_keeps_assistant_at_file_boundary(tmp_path):
    import json

    from svtagent import Session

    s = Session.create(tmp_path)
    a = make_agent(tmp_path, [tool_call_response(("deploy", {"env": "dev"}))],
                   lambda *_: Suspend(), tools=[deploy], session=s)
    asyncio.run(a.run("go"))
    assert json.loads(s.path.read_text().splitlines()[-1])["role"] == "assistant"
    restored = Agent(FakeModel([text_response("ok")]), [], session=s, workdir=tmp_path)
    asyncio.run(restored.run("continue"))
    result = restored.messages[2].blocks[0]
    assert isinstance(result, ToolResultBlock) and result.execution == "not_started"
