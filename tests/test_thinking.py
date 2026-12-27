"""thinking / reasoning_effort 透传测试：预算、模式覆盖、流式回调、chat 线捕获、兼容降级。"""
import asyncio
from types import SimpleNamespace as NS

import pytest

from svtagent import Agent, FakeModel, Message, ModelResponse, Usage, text_response
from svtagent.testing import tool_call_response

# ---------------------------------------------------------------- Anthropic 线


class FakeStream:
    def __init__(self, events, final):
        self._events, self._final = events, final

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def __aiter__(self):
        return self._agen()

    async def _agen(self):
        for e in self._events:
            yield e

    async def get_final_message(self):
        return self._final


def _anthropic(monkeypatch, *, thinking="adaptive", thinking_budget=None):
    captured: dict[str, object] = {}

    class FakeAsyncAnthropic:
        def __init__(self, **kw):
            self.messages = self

        def stream(self, **kwargs):
            captured.update(kwargs)
            final = NS(
                content=[NS(type="thinking"), NS(type="text", text="答案")],
                usage=NS(input_tokens=10, output_tokens=5,
                         cache_read_input_tokens=0, cache_creation_input_tokens=0),
                stop_reason="end_turn",
            )
            events = [
                NS(type="content_block_start", index=0, content_block=NS(type="thinking")),
                NS(type="content_block_delta", index=0,
                   delta=NS(type="thinking_delta", thinking="思考中")),
                NS(type="content_block_stop", index=0),
                NS(type="content_block_start", index=1, content_block=NS(type="text")),
                NS(type="content_block_delta", index=1,
                   delta=NS(type="text_delta", text="答案")),
                NS(type="content_block_stop", index=1),
                NS(type="message_delta", delta=NS(stop_reason="end_turn")),
                NS(type="message_stop"),
            ]
            return FakeStream(events, final)

    import sys

    monkeypatch.setitem(sys.modules, "anthropic", NS(AsyncAnthropic=FakeAsyncAnthropic))
    from svtagent.model.anthropic import AnthropicModel

    model = AnthropicModel("m", api_key="test", thinking=thinking, thinking_budget=thinking_budget)
    return model, captured


def _run(agent, **kw):
    return asyncio.run(agent.run("任务", **kw))


def test_anthropic_thinking_budget_kwargs(monkeypatch):
    model, captured = _anthropic(monkeypatch, thinking_budget=8000)
    agent = Agent(model, workdir="/tmp", permission_mode="allow_all")
    _run(agent)
    assert captured["thinking"] == {"type": "enabled", "budget_tokens": 8000}


def test_anthropic_thinking_mode_and_absent(monkeypatch):
    model, captured = _anthropic(monkeypatch, thinking="adaptive")
    agent = Agent(model, workdir="/tmp", permission_mode="allow_all")
    _run(agent)
    assert captured["thinking"] == {"type": "adaptive"}

    model2, captured2 = _anthropic(monkeypatch, thinking=None)
    agent2 = Agent(model2, workdir="/tmp", permission_mode="allow_all")
    _run(agent2)
    assert "thinking" not in captured2


def test_anthropic_run_opts_override(monkeypatch):
    model, captured = _anthropic(monkeypatch, thinking="adaptive")
    agent = Agent(model, workdir="/tmp", permission_mode="allow_all")
    _run(agent, model_opts={"thinking": None, "max_output_tokens": 120})  # run 级关闭
    assert captured["max_tokens"] == 120
    assert "thinking" not in captured
    _run(agent, model_opts={"thinking_budget": 4000})  # run 级预算覆盖构造默认
    assert captured["thinking"] == {"type": "enabled", "budget_tokens": 4000}
    assert captured["max_tokens"] == model.max_tokens


def test_anthropic_thinking_delta_streamed_not_duplicated(monkeypatch):
    model, _captured = _anthropic(monkeypatch)
    agent = Agent(model, workdir="/tmp", permission_mode="allow_all")
    types_ = []
    agent.on("*", lambda e: types_.append(e.type))
    _run(agent)
    assert "thinking_delta" in types_
    assert "thinking" not in types_  # 已流式下发，不补发聚合事件


# ---------------------------------------------------------------- OpenAI chat 线


class FakeChatClient:
    def __init__(self, chunks, captured):
        self._chunks, self._captured = chunks, captured
        self.chat = self
        self.completions = self

    async def create(self, **kwargs):
        self._captured.update(kwargs)

        async def _gen():
            for c in self._chunks:
                yield c

        return _gen()


def _openai_chat(monkeypatch, chunks):
    captured: dict[str, object] = {}

    def make(**kw):
        return FakeChatClient(chunks, captured)

    import sys
    from types import SimpleNamespace as NSMod

    monkeypatch.setitem(sys.modules, "openai", NSMod(AsyncOpenAI=make))
    from svtagent.model.openai_compat import OpenAICompatModel

    return OpenAICompatModel("m", api="chat", api_key="k"), captured


def _chat_chunks():
    delta1 = NS(content=None, reasoning_content="思考A", tool_calls=None)
    delta2 = NS(content="答案", reasoning_content=None, tool_calls=None)
    return [
        NS(choices=[NS(delta=delta1, finish_reason=None)], usage=None),
        NS(choices=[NS(delta=delta2, finish_reason="stop")], usage=None),
    ]


def test_chat_reasoning_captured_not_in_history(monkeypatch):
    model, _ = _openai_chat(monkeypatch, _chat_chunks())
    pieces: list[str] = []
    r = asyncio.run(model.complete(
        [Message.user("任务")], [], on_thinking=pieces.append))
    assert r.thinking == "思考A"
    assert pieces == ["思考A"]
    assert r.text == "答案"
    # 历史里只有正文块（reasoning_content 不回传）
    assert all(type(b).__name__ != "RawBlock" for b in r.message.blocks), \
        "chat 线不得把 reasoning 原样写进历史（RawBlock）"


def test_chat_reasoning_absent_no_crash(monkeypatch):
    chunks = [NS(choices=[NS(delta=NS(content="好", tool_calls=None), finish_reason="stop")],
                 usage=None)]
    model, _ = _openai_chat(monkeypatch, chunks)
    r = asyncio.run(model.complete([Message.user("任务")], []))
    assert r.thinking == "" and r.text == "好"


def test_chat_effort_only_when_configured(monkeypatch):
    chunks = [NS(choices=[NS(delta=NS(content="好", reasoning_content=None, tool_calls=None),
                             finish_reason="stop")], usage=None)]
    model, captured = _openai_chat(monkeypatch, chunks)
    asyncio.run(model.complete([Message.user("任务")], []))
    assert "reasoning_effort" not in captured  # 默认不发（严格端点拒收未知参数）

    model2, captured2 = _openai_chat(monkeypatch, chunks)
    model2.reasoning_effort = "high"
    asyncio.run(model2.complete([Message.user("任务")], []))
    assert captured2["reasoning_effort"] == "high"
    asyncio.run(model2.complete([Message.user("任务")], [],
                                opts={"reasoning_effort": "low"}))  # run 级覆盖
    assert captured2["reasoning_effort"] == "low"


# ---------------------------------------------------------------- Responses 线


class FakeResponsesClient:
    def __init__(self, events, captured):
        self._events, self._captured = events, captured
        self.responses = self

    async def create(self, **kwargs):
        self._captured.update(kwargs)

        async def _gen():
            for e in self._events:
                yield e

        return _gen()


def test_responses_effort_and_summary_delta(monkeypatch):
    captured: dict[str, object] = {}
    final = NS(
        output=[NS(type="message", content=[NS(type="output_text", text="答案")])],
        usage=NS(input_tokens=10, output_tokens=5, input_tokens_details=NS(cached_tokens=0)),
        incomplete_details=None,
    )
    events = [
        NS(type="response.reasoning_summary_text.delta", delta="推理概要"),
        NS(type="response.output_text.delta", delta="答案"),
        NS(type="response.completed", response=final),
    ]

    def make(**kw):
        return FakeResponsesClient(events, captured)

    import sys

    monkeypatch.setitem(sys.modules, "openai", NS(AsyncOpenAI=make))
    from svtagent.model.openai_compat import OpenAICompatModel

    m = OpenAICompatModel("m", api="responses", api_key="k", reasoning_effort="high")
    pieces: list[str] = []
    r = asyncio.run(m.complete([Message.user("任务")], [],
                               on_thinking=pieces.append,
                               opts={"reasoning_effort": "low", "max_output_tokens": 160}))
    assert captured["max_output_tokens"] == 160 and not r.usage_estimated
    assert captured["reasoning"] == {"effort": "low"}  # opts 覆盖构造默认
    assert pieces == ["推理概要"] and r.thinking == "推理概要"


# ---------------------------------------------------------------- Agent 层：聚合补发


def test_thinking_event_fallback_when_not_streamed(tmp_path):
    resp = ModelResponse(
        message=Message.assistant("答案"), text="答案",
        stop_reason="end_turn", usage=Usage(), thinking="聚合思考",
    )
    agent = Agent(FakeModel([resp]), workdir=tmp_path, permission_mode="allow_all")
    types_ = []
    agent.on("*", lambda e: types_.append(e.type))
    asyncio.run(agent.run("任务"))
    assert "thinking" in types_  # 未流式 → 聚合补发
    assert "thinking_delta" not in types_


def test_suspend_snapshot_carries_model_opts(tmp_path):
    from svtagent import Deny, Suspend
    from svtagent.tools.base import tool

    @tool(name="echo", description="回声", risk="read_only")
    def echo(x: str) -> str:
        """原样返回。

        Args:
            x: 文本。
        """
        return x

    def hook(t, args):
        return Suspend("需审批")

    model = FakeModel([tool_call_response(("echo", {"x": "1"})), text_response("恢复完成")])
    agent = Agent(model, [echo], workdir=tmp_path, permission_hook=hook)
    result = asyncio.run(agent.run("任务", model_opts={"thinking_budget": 1234}))
    assert result.stop_reason == "suspended"
    snapshot = agent.suspend_snapshot()
    assert snapshot["model_opts"] == {"thinking_budget": 1234}

    fresh = Agent(model, [echo], workdir=tmp_path, permission_mode="allow_all")
    fresh.restore_from_snapshot(snapshot)
    resumed = asyncio.run(fresh.resume(Deny("不给")))
    assert resumed.text == "恢复完成"


def test_chat_request_output_cap_and_missing_usage(monkeypatch):
    model, captured = _openai_chat(monkeypatch, _chat_chunks())
    result = asyncio.run(model.complete([Message.user("任务")], [], opts={"max_output_tokens": 5}))
    assert result.usage_estimated and captured["max_tokens"] == 5
    asyncio.run(model.complete([Message.user("任务")], [], opts={"max_output_tokens": 10**6}))
    assert captured["max_tokens"] == model.max_tokens


@pytest.mark.parametrize("enabled,delta_only", [(False, False), (True, False), (True, True)])
def test_responses_replay_only_typed_summary(monkeypatch, tmp_path, enabled, delta_only):
    import sys

    from svtagent import Session
    from svtagent.model.openai_compat import OpenAICompatModel

    captured: dict[str, object] = {}
    raw = {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "摘要密钥"}],
           "content": [{"type": "reasoning_text", "text": "内部推理"}], "signature": "内部签名"}
    final = NS(output=[
        NS(type="reasoning", model_dump=lambda: raw,
           summary=[] if delta_only else [NS(type="summary_text", text="摘要密钥"), NS(type="other", text="不展示")]),
        NS(type="message", content=[NS(type="output_text", text="答案")]),
    ], usage=NS(input_tokens=10, output_tokens=5))
    events = [NS(type="response.reasoning_summary_text.delta", delta="摘要密"),
              NS(type="response.reasoning_summary_text.delta", delta="钥"),
              NS(type="response.completed", response=final)]
    monkeypatch.setitem(sys.modules, "openai", NS(AsyncOpenAI=lambda **kw: FakeResponsesClient(events, captured)))
    model = OpenAICompatModel("m", api="responses", api_key="k", reasoning_effort="high")
    session = Session(tmp_path / "session.jsonl")
    agent = Agent(model, [], workdir=tmp_path, session=session,
                  summary_filter=(lambda s: s.replace("密钥", "***")) if enabled else None)
    seen = []
    agent.on("*", lambda ev: seen.append(ev))
    asyncio.run(agent.run("测试"))
    assert captured["reasoning"] == ({"effort": "high", "summary": "auto"} if enabled else {"effort": "high"})
    assert [e.data["text"] for e in seen if e.type == "process_summary"] == (["摘要***"] if enabled else [])
    if enabled:
        assert not any(e.type in ("thinking", "thinking_delta") for e in seen)
    saved = session.path.read_text()
    assert all(s not in saved for s in ("内部推理", "内部签名", "密钥", "不展示"))
    restored = session.load()
    assert restored[-1].process_summary == ("摘要***" if enabled else "")
    wire = str(model._responses_input(restored))
    assert "摘要" not in wire and "rs_1" in wire


def test_summary_and_thinking_do_not_enter_trajectory(tmp_path):
    from svtagent.events import Event
    from svtagent.trajectory import TrajectoryRecorder

    agent = Agent(FakeModel([]), [], workdir=tmp_path)
    recorder = TrajectoryRecorder(tmp_path / "trace.jsonl")
    recorder.attach(agent)
    for kind in ("thinking", "thinking_delta", "process_summary"):
        agent.events.emit(kind, text="仅实时")
        agent.events.emit("subagent_event", name="child", event=Event(kind, {"text": "仅实时"}))
    assert not recorder.rows
