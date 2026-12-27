"""P0 可靠性测试：模型请求重试/退避、预算与时限中止、中止后历史仍满足配对可续聊。"""
import asyncio
from types import SimpleNamespace

import pytest

from svtagent import (
    Agent,
    Allow,
    FakeModel,
    Suspend,
    text_response,
    tool,
    tool_call_response,
)
from svtagent.agent import is_transient_model_error
from svtagent.model.base import Model
from svtagent.tools.builtin import default_tools
from svtagent.types import (
    Message,
    ModelResponse,
    ToolCall,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
)


class Fake5xx(Exception):
    """带 status_code 的假瞬时错误（各 SDK 的 HTTP 错误都带这个属性）。"""

    status_code = 503


class ScriptedModel(Model):
    """按脚本依次抛异常或返回响应：重试测试用。"""

    name = "scripted"

    def __init__(self, script) -> None:
        self.script = list(script)
        self.n = 0

    async def complete(self, messages, tools, *, system=None, on_delta=None,
                       on_thinking=None, opts=None, dynamic_system=None):
        item = self.script[self.n]
        self.n += 1
        if isinstance(item, Exception):
            raise item
        return item


def make_agent(model, tmp_path, **kw):
    tools = kw.pop("tools", None) or default_tools(workdir=tmp_path)
    kw.setdefault("permission_mode", "allow_all")
    kw.setdefault("retry_base_delay", 0.0)  # 测试不等待退避
    return Agent(model, tools, workdir=tmp_path, **kw)


# ---------------------------------------------------------------- 瞬时错误分类


def test_transient_classification():
    class HttpError(Exception):
        def __init__(self, status_code: int):
            self.status_code = status_code

    assert is_transient_model_error(Fake5xx("x"))
    assert is_transient_model_error(Exception.__new__(Exception)) is False
    e429 = HttpError(429)
    e401 = HttpError(401)
    assert is_transient_model_error(e429)
    assert not is_transient_model_error(e401)  # 认证错误不该重试
    assert is_transient_model_error(ConnectionError("reset"))
    assert is_transient_model_error(TimeoutError("t/o"))
    assert not is_transient_model_error(RuntimeError("boom"))


# ---------------------------------------------------------------- 重试


def test_transient_errors_retried_then_succeed(tmp_path):
    model = ScriptedModel([Fake5xx("a"), Fake5xx("b"), text_response("第三次成功")])
    agent = make_agent(model, tmp_path)
    retried: list[dict] = []
    agent.on("model_retry", lambda ev: retried.append(ev.data))

    result = asyncio.run(agent.run("x"))

    assert result.text == "第三次成功" and result.stop_reason == "end_turn"
    assert len(retried) == 2
    assert [r["attempt"] for r in retried] == [1, 2]
    assert model.n == 3  # 首次 + 2 次重试


def test_non_transient_error_raises_immediately(tmp_path):
    model = ScriptedModel([RuntimeError("bad request"), text_response("x")])
    agent = make_agent(model, tmp_path)

    with pytest.raises(RuntimeError):
        asyncio.run(agent.run("x"))
    assert model.n == 1  # 未重试


def test_retries_exhausted_raises(tmp_path):
    model = ScriptedModel([Fake5xx("x")] * 5)
    agent = make_agent(model, tmp_path, max_retries=2)
    retried: list[dict] = []
    agent.on("model_retry", lambda ev: retried.append(ev.data))

    with pytest.raises(Fake5xx):
        asyncio.run(agent.run("x"))
    assert model.n == 3  # 首次 + max_retries 次
    assert len(retried) == 2


def test_compaction_also_retries(tmp_path):
    # compact 的摘要请求走同一重试通道：第一次 5xx，第二次成功
    model = ScriptedModel([Fake5xx("x"), text_response("- 要点一")])
    agent = make_agent(model, tmp_path, keep_recent=0)  # 2 条消息全部可压缩
    agent.messages = [
        Message.user("旧任务"),
        Message.assistant("旧结论"),
    ]
    assert asyncio.run(agent.compact(force=True)) is True
    assert model.n == 2


# ---------------------------------------------------------------- Retry-After


class _Headers:
    def __init__(self, **kw):
        self._d = kw

    def get(self, k):
        return self._d.get(k.lower())


class _Resp:
    def __init__(self, **headers):
        self.headers = _Headers(**headers)


class RateLimited(Exception):
    """带 429 + Retry-After 头的异常（模拟 SDK 的 HTTPStatusError 形状）。"""

    status_code = 429

    def __init__(self, retry_after: str):
        super().__init__("rate limited")
        self.response = _Resp(**{"retry-after": retry_after})


def test_retry_after_parsing():
    from svtagent.agent import retry_after_seconds

    assert retry_after_seconds(RateLimited("7")) == 7.0
    assert retry_after_seconds(Fake5xx("no response attr")) is None
    assert retry_after_seconds(RateLimited("soon")) is None  # 非数字非日期 → 回退退避曲线
    # HTTP-date 格式：60 秒后的时刻
    import time as _t
    from email.utils import formatdate

    e_date = RateLimited(formatdate(_t.time() + 60, usegmt=True))
    v = retry_after_seconds(e_date)
    assert v is not None and 55 <= v <= 60


def test_retry_after_is_honored(tmp_path, monkeypatch):
    slept: list[float] = []

    async def fake_sleep(seconds):
        slept.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)  # 不真睡，只记录
    model = ScriptedModel([RateLimited("7"), text_response("ok")])
    agent = make_agent(model, tmp_path)
    retried: list[dict] = []
    agent.on("model_retry", lambda ev: retried.append(ev.data))

    asyncio.run(agent.run("x"))

    assert len(retried) == 1
    assert retried[0]["via"] == "retry_after"
    assert retried[0]["delay"] == 7.0  # 尊重服务端指示，而不是退避曲线
    assert slept == [7.0]  # 实际等待的也是这个值


def test_retry_after_capped_at_60s(tmp_path, monkeypatch):
    async def fake_sleep(seconds):
        pass

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    model = ScriptedModel([RateLimited("3600"), text_response("ok")])
    agent = make_agent(model, tmp_path)
    retried: list[dict] = []
    agent.on("model_retry", lambda ev: retried.append(ev.data))

    asyncio.run(agent.run("x"))

    assert retried[0]["via"] == "retry_after"
    assert retried[0]["delay"] == 60.0  # 封顶：不为服务端指示睡一小时


def test_backoff_fallback_when_no_header(tmp_path):
    model = ScriptedModel([Fake5xx("x"), text_response("ok")])
    agent = make_agent(model, tmp_path)
    retried: list[dict] = []
    agent.on("model_retry", lambda ev: retried.append(ev.data))

    asyncio.run(agent.run("x"))

    assert retried[0]["via"] == "backoff"


# ---------------------------------------------------------------- 预算与超时


def test_budget_stops_and_history_stays_valid(tmp_path):
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    model = FakeModel([
        tool_call_response(("read_file", {"path": "a.txt"}), input_tokens=1000, output_tokens=10),
        text_response("不该到这里"),
    ])
    agent = make_agent(model, tmp_path, max_budget_tokens=500)

    result = asyncio.run(agent.run("读文件"))

    assert result.stop_reason == "budget_exceeded"
    assert result.turns == 1
    assert len(model.calls) == 1  # 预算在第二轮请求前掐断
    # 悬挂的 tool_use 已补合成 tool_result（provider 要求配对，resume 才不会 400）
    assert agent.messages[-1].role == "user"
    assert all(b.is_error for b in agent.messages[-1].blocks)


@pytest.mark.parametrize("reason,limits", [
    ("timeout", {"run_timeout": 0.0}),
    ("budget_exceeded", {"max_budget_tokens": 10}),
    ("max_turns", {"max_turns": 1}),
])
def test_early_stop_text_is_task_local(tmp_path, reason, limits):
    @tool
    def ping():
        return "ok"

    agent = make_agent(FakeModel([
        text_response("上一项结论"),
        tool_call_response(("ping", {}), input_tokens=20),
        tool_call_response(("ping", {}), text="本项进度", input_tokens=20),
    ]), tmp_path, tools=[ping], **limits)
    ends = []
    agent.on("run_end", lambda ev: ends.append(ev.data["result"]))
    assert asyncio.run(agent.run("第一项")).text == "上一项结论"
    for task, expected in [("第二项", ""), ("第三项", "本项进度")]:
        result = asyncio.run(agent.run(task))
        assert result.stop_reason == reason
        assert result.text == ends[-1].text == expected


def test_early_stop_text_from_message_only_adapter(tmp_path):
    step = tool_call_response(("glob", {"pattern": "*"}), text="本项进度")
    step.text = ""  # 自定义适配器只在 Message 中提供正文
    agent = make_agent(FakeModel([step]), tmp_path, max_turns=1)
    assert asyncio.run(agent.run("本项")).text == "本项进度"


def test_early_stop_text_survives_auto_compact(tmp_path):
    @tool
    def ping():
        return "ok"

    agent = make_agent(FakeModel([
        tool_call_response(("ping", {}), text="本项进度"),
        tool_call_response(("ping", {}), input_tokens=1000),
        text_response("历史摘要"),
    ]), tmp_path, tools=[ping], context_limit=100, keep_recent=1, max_turns=2)
    result = asyncio.run(agent.run("本项"))
    assert result.stop_reason == "max_turns"
    assert any("历史摘要" in m.text for m in agent.messages)
    assert result.text == "本项进度"


def test_early_stop_text_in_reused_subagent(tmp_path):
    sub = make_agent(FakeModel([
        text_response("首次结论"), tool_call_response(("glob", {"pattern": "*"})),
    ]), tmp_path, max_turns=1)
    parent = make_agent(FakeModel([
        tool_call_response(("task", {"prompt": "第一项"})),
        tool_call_response(("task", {"prompt": "第二项"})),
        text_response("完成"),
    ]), tmp_path, tools=[sub.as_tool()])
    asyncio.run(parent.run("依次委派"))
    assert "首次结论" in parent.messages[2].blocks[0].content
    second = parent.messages[4].blocks[0].content
    assert "轮数上限" in second and "首次结论" not in second


def test_run_timeout_stops_between_turns(tmp_path):
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    model = FakeModel([
        tool_call_response(("read_file", {"path": "a.txt"})),
        text_response("不该到这里"),
    ])
    agent = make_agent(model, tmp_path, run_timeout=0.0)  # 首轮结束即触发

    result = asyncio.run(agent.run("读文件"))

    assert result.stop_reason == "timeout"
    assert len(model.calls) == 1


@pytest.mark.parametrize("deadline", ["before_sleep", "after_sleep"])
@pytest.mark.parametrize("summary", [False, True])
def test_run_timeout_prevents_retry_after_backoff(tmp_path, monkeypatch, deadline, summary):
    now = 0.0
    sleeps = []

    async def sleep(delay):
        nonlocal now
        sleeps.append(delay)
        now = 1.0  # 恢复调度时已经没有剩余时间。

    monkeypatch.setattr("svtagent.agent.time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr("svtagent.agent.random.random", lambda: 0.5)
    monkeypatch.setattr("svtagent.agent.asyncio.sleep", sleep)
    first = [tool_call_response(("probe", {}), input_tokens=130_000)] if summary else []
    model = ScriptedModel([*first, Fake5xx(), text_response("unexpected")])
    agent = make_agent(model, tmp_path, keep_recent=1, run_timeout=1,
                       retry_base_delay=2 if deadline == "before_sleep" else 0.5)
    result = asyncio.run(agent.run("start"))
    assert result.stop_reason == "timeout" and result.turns == 1
    assert model.n == len(first) + 1
    assert sleeps == ([] if deadline == "before_sleep" else [0.5])
    assert result.usage.input_tokens == (130_000 if summary else 0)
    if summary:
        assert agent.messages[-1].blocks[0].execution == "not_started"


@pytest.mark.parametrize(
    "approval, duration, expected",
    [(False, 2, "timeout"), (True, 1, "timeout"), (True, 0.25, "end_turn")],
)
def test_tool_deadline_checked_before_next_turn(
    tmp_path, monkeypatch, approval, duration, expected
):
    # 只推进 Agent 的时钟，不影响事件循环或工具自身的超时。
    now = 0.0
    monkeypatch.setattr("svtagent.agent.time", SimpleNamespace(monotonic=lambda: now))

    @tool(risk="write")
    async def save() -> str:
        """保存结果。"""
        nonlocal now
        now += duration
        return "saved"

    model = FakeModel([
        tool_call_response(("save", {}), input_tokens=7),
        text_response("完成"),
    ])
    agent = make_agent(
        model, tmp_path, tools=[save], run_timeout=1,
        permission_hook=lambda t, args: Suspend() if approval else Allow(),
    )
    starts = []
    agent.on("turn_start", lambda e: starts.append(e.data["turn"]))
    result = asyncio.run(agent.run("保存"))
    if approval:
        assert result.stop_reason == "suspended"
        now += 100  # 审批等待不占用续跑时限。
        result = asyncio.run(agent.resume(Allow()))
        assert result.segment_turns == (0 if expected == "timeout" else 1)

    assert result.stop_reason == expected
    assert result.turns == len(model.calls)
    if expected == "timeout":
        assert result.turns == 1 and starts == [1]
        assert result.usage.input_tokens == 7
        block, = agent.messages[-1].blocks
        assert not block.is_error and block.content == "saved"
    else:
        assert result.turns == 2 and starts == [1, 2]


def test_max_turns_repairs_dangling_tool_use_and_resumes(tmp_path):
    model = FakeModel([
        tool_call_response(("read_file", {"path": "a.txt"})),
        tool_call_response(("read_file", {"path": "a.txt"})),
    ])
    agent = make_agent(model, tmp_path, max_turns=2)

    result = asyncio.run(agent.run("永远读"))
    assert result.stop_reason == "max_turns"
    assert agent.messages[-1].role == "user"
    assert all(b.is_error for b in agent.messages[-1].blocks)

    # 中止后的历史可以直接续聊（新任务接在合成结果之后，不再有悬挂 tool_use）
    model.responses.append(text_response("续上了"))
    result2 = asyncio.run(agent.run("继续"))
    assert result2.text == "续上了"


def test_anthropic_adapter_coalesces_consecutive_users():
    """中止修复后接续任务会产生连续 user 消息；发送前必须合并（Anthropic 严格交替）。"""
    from svtagent.model.anthropic import AnthropicModel
    from svtagent.types import Message, ToolResultBlock

    m = AnthropicModel.__new__(AnthropicModel)  # 跳过 __init__（不依赖 anthropic SDK）
    msgs = [
        Message.user("旧任务"),
        Message("user", [ToolResultBlock("call_1", "[任务在 max_turns 处中止…]", is_error=True)]),
        Message.user("继续"),
    ]
    out = m._api_messages(msgs)
    assert [x["role"] for x in out] == ["user"]  # 三条合成一条
    assert len(out[0]["content"]) == 3
    assert out[0]["content"][2]["type"] == "text"


# ---- repair_dangling_tool_calls（REPL Ctrl-C 中断后的历史修复）----


def test_repair_dangling_fixes_pairing(tmp_path):
    """悬空 tool_use 补合成结果，配对完整后可继续对话。"""
    import asyncio as _asyncio

    from svtagent import Agent, FakeModel, TextBlock, ToolUseBlock, text_response
    from svtagent.tools.builtin import default_tools

    model = FakeModel([text_response("续上了")])
    agent = Agent(model, default_tools(workdir=tmp_path),
                  permission_mode="allow_all", workdir=tmp_path)
    agent.messages = [
        Message.user("任务"),
        Message("assistant", [TextBlock("先看文件"),
                              ToolUseBlock("c1", "read_file", {"path": "x"})]),
    ]

    assert agent.repair_dangling_tool_calls("用户中断") == 1
    last = agent.messages[-1]
    assert last.role == "user"
    repaired = last.blocks[0]
    assert isinstance(repaired, ToolResultBlock)
    assert repaired.call_id == "c1" and repaired.is_error
    assert agent.repair_dangling_tool_calls("用户中断") == 0  # 已无悬空

    result = _asyncio.run(agent.run("继续"))
    assert result.text == "续上了"  # 配对完整，模型正常接续


def test_repair_dangling_noop_when_last_is_user(tmp_path):
    from svtagent import Agent, FakeModel
    from svtagent.tools.builtin import default_tools

    agent = Agent(FakeModel([]), default_tools(workdir=tmp_path),
                  permission_mode="allow_all", workdir=tmp_path)
    agent.messages = [Message.user("任务")]
    assert agent.repair_dangling_tool_calls("用户中断") == 0
    assert len(agent.messages) == 1  # 没有多余合成消息


def test_repl_interrupt_preserves_history_for_next_turn(tmp_path):
    """端到端：工具执行中 Ctrl-C → run 任务取消、assistant 悬空 tool_use 补配、可继续对话。

    复现真实 REPL 时序：complete 返回工具调用并入历史 → 工具执行中被打断
    （此刻最后一条消息就是 assistant，repair 才有东西可补）。
    """
    import asyncio as _asyncio

    from svtagent import (
        Agent,
        FakeModel,
        ToolUseBlock,
        text_response,
        tool_call_response,
    )
    from svtagent.tools.base import tool

    @tool(risk="write", timeout=60)
    async def hang() -> str:
        """挂住不返回（模拟卡死的工具）。"""
        await _asyncio.sleep(30)
        return "不该到达"

    model = FakeModel([
        tool_call_response(("hang", {})),
        text_response("续上了"),
    ])
    agent = Agent(model, [hang], permission_mode="allow_all", workdir=tmp_path)

    async def scenario():
        task = _asyncio.ensure_future(agent.run("跑个任务"))
        await _asyncio.sleep(0.2)  # complete 返回、hang 开始执行
        assert agent.messages[-1].role == "assistant"  # 真实中断窗口：assistant 是最后一条
        task.cancel()  # 等价于 REPL 收到 Ctrl-C 后的 cancel
        try:
            await task
        except _asyncio.CancelledError:
            pass
        return agent.repair_dangling_tool_calls("用户中断")

    n = _asyncio.run(scenario())
    assert n == 1
    result = _asyncio.run(agent.run("继续"))
    assert result.text == "续上了"  # 配对完整，下一轮正常
    assert any(
        isinstance(b, ToolUseBlock)
        for m in agent.messages if m.role == "assistant"
        for b in m.blocks
    )
    # 每个悬空过的 tool_use 都有配对结果
    for m in agent.messages:
        if m.role != "assistant":
            continue
        for u in [b for b in m.blocks if isinstance(b, ToolUseBlock)]:
            assert any(
                getattr(b, "call_id", None) == u.id
                for mm in agent.messages if mm.role == "user"
                for b in mm.blocks
            ), f"tool_use {u.id} 仍无配对结果"


# ---- retry 策略模块抽离（model/retry.py）——旧导入路径兼容 ----


def test_retry_policy_importable_from_both_paths():
    """svtagent.agent 保留 re-export；model.retry 是本体。"""
    from svtagent.agent import is_transient_model_error as via_agent
    from svtagent.model.retry import is_transient_model_error as via_retry

    assert via_agent is via_retry


# ---- openai chat 线 max_tokens 不兼容端点的报错指引 ----


def test_openai_chat_max_tokens_hint(monkeypatch):
    """端点拒收 max_tokens 时，报错附带 api="responses" 指引。"""
    import asyncio as _asyncio

    from svtagent.model.openai_compat import OpenAICompatModel
    from svtagent.types import Message

    m = OpenAICompatModel("m", api="chat", api_key="sk-test")

    async def reject(**kwargs):
        raise ValueError("Unsupported parameter: 'max_tokens' is not supported with this model, "
                        "use 'max_completion_tokens' instead.")

    monkeypatch.setattr(m.client.chat.completions, "create", reject)

    async def call():
        await m.complete([Message.user("x")], [])

    try:
        _asyncio.run(call())
        raise AssertionError("应抛出 RuntimeError")
    except RuntimeError as e:
        assert "max_completion_tokens" in str(e)
        assert 'api="responses"' in str(e)


def test_max_tokens_truncated_tool_calls_not_executed(tmp_path):
    """B-15：stop_reason=max_tokens 且带 tool_calls——不执行，补合成错误
    结果回喂（此前截断数组中途的调用被静默少参执行）。"""
    import asyncio

    from svtagent import Agent, FakeModel, text_response
    from svtagent.tools.base import tool as _tool
    from svtagent.types import Message, ModelResponse, ToolCall, ToolUseBlock, Usage

    executed = []

    @_tool(name="deploy", risk="dangerous", description="部署")
    async def deploy(target: str) -> str:
        """部署。"""
        executed.append(target)
        return "ok"

    # 截断轮：assistant 消息里 tool_use 的 input 缺 target（数组/对象被砍）
    msg = Message("assistant", [ToolUseBlock("call_1", "deploy", {})])
    truncated = ModelResponse(message=msg, text="", stop_reason="max_tokens",
                              tool_calls=[ToolCall("call_1", "deploy", {})],
                              usage=Usage(10, 5))
    model = FakeModel([truncated, text_response("已重试")])
    agent = Agent(model, [deploy], workdir=str(tmp_path), permission_mode="allow_all")
    r = asyncio.run(agent.run("部署"))
    assert executed == [], "截断轮的工具被执行了"
    tr_block = next(b for m in agent.messages if isinstance(m.content, list)
                    for b in m.content if isinstance(b, ToolResultBlock) and b.call_id == "call_1")
    assert tr_block.is_error and "截断" in tr_block.content
    assert r.stop_reason == "end_turn"


# ---------------------------------------------------------------- TA-1：截断续轮不绕过预算/时限


def make_truncated_script(n):
    """n 轮「max_tokens 截断 + 带工具调用」响应：每轮 400 in + 100 out。"""
    responses = []
    for i in range(n):
        call = ToolCall(f"tc{i}", "write_file", {"path": "a.txt", "content": "x"})
        msg = Message("assistant", [ToolUseBlock(call.id, call.name, call.input)])
        responses.append(ModelResponse(
            message=msg, text="", stop_reason="max_tokens",
            tool_calls=[call], usage=Usage(400, 100),
        ))
    return responses


def test_truncation_respects_budget(tmp_path):
    """TA-1 回归：此前截断分支 continue 绕过 1066 行检查点，模型持续截断
    会超预算空转直到耗尽 max_turns（FakeModel 脚本用尽会抛断言）。"""
    model = FakeModel(make_truncated_script(8))
    agent = make_agent(model, tmp_path, max_budget_tokens=1000, max_turns=10)
    r = asyncio.run(agent.run("写长文档"))
    assert r.stop_reason == "budget_exceeded"
    assert r.turns == 2                       # 第 2 轮累计 1000 tok 即掐断
    assert len(model.responses) == 6          # 脚本剩余：确实在预算处停，不是跑完脚本
    assert r.limits == {"max_turns": 10, "max_budget_tokens": 1000}   # TA-2 出口一致


def test_truncation_respects_timeout(tmp_path):
    model = FakeModel(make_truncated_script(4))
    agent = make_agent(model, tmp_path, run_timeout=0, max_turns=10)
    r = asyncio.run(agent.run("x"))
    assert r.stop_reason == "timeout"
    assert r.turns == 1
    assert len(model.responses) == 3


def test_text_truncation_passthrough(tmp_path):
    """纯文本 max_tokens 截断：provider 值原样透传（内核不伪装成 end_turn），
    消费端据 stop_reason + limits 出醒目提示（前端 TC 依赖此语义）。"""
    tr = text_response("写了一半的长回复")
    tr.stop_reason = "max_tokens"
    model = FakeModel([tr])
    agent = make_agent(model, tmp_path, max_budget_tokens=99999)
    r = asyncio.run(agent.run("写鹈鹕踩单车网页"))
    assert r.stop_reason == "max_tokens"
    assert r.text == "写了一半的长回复"
    assert r.limits == {"max_turns": 50, "max_budget_tokens": 99999}


@pytest.mark.parametrize("reason", ["max_tokens", "incomplete", "content_filter", "provider_failure", "end_turn"])
def test_text_stop_reason_survives_session_and_replay(tmp_path, reason):
    from svtagent import Session
    from svtagent.evals import from_session

    response = text_response("reply")
    response.stop_reason = reason
    session = Session.create(tmp_path)
    agent = Agent(FakeModel([response]), [], workdir=tmp_path, session=session)
    result = asyncio.run(agent.run("question"))
    assert result.stop_reason == reason
    assert (session.load()[-1].stop_reason or "end_turn") == reason
    for mode in ("recorded", "verified", "live"):
        case = from_session(session.path, grade=lambda ctx: True, replay_mode=mode)
        replay = Agent(case.model_factory(), [], workdir=tmp_path)
        assert asyncio.run(replay.run(case.task)).stop_reason == reason


def test_limits_reports_model_output_cap(tmp_path):
    """limits.max_output_tokens 取适配器声明的输出上限（截断的真源头）。"""
    class LimitedModel(FakeModel):
        max_tokens = 1234

    model = LimitedModel([text_response("done")])
    agent = make_agent(model, tmp_path)
    r = asyncio.run(agent.run("hi"))
    assert r.limits["max_output_tokens"] == 1234
