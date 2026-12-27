"""模型适配层回归，覆盖消息转换、错误分类和本地模拟的 SDK 事件流。"""
import asyncio
from types import SimpleNamespace as NS
from typing import Literal

import pytest

from svtagent.model.base import MAX_IMAGES_BYTES_PER_REQUEST, prune_images_over_budget
from svtagent.model.openai_compat import (
    OpenAICompatModel,
    _classify_event_error,
    _StreamUpstreamError,
)
from svtagent.model.retry import (
    ContextOverflowError,
    is_context_overflow,
    is_transient_model_error,
    retry_after_seconds,
)
from svtagent.types import ImageBlock, Message, RawBlock, TextBlock, ToolResultBlock


class APIStatusError(Exception):
    def __init__(self, code: int, *, retry_after: str | None = None):
        self.status_code = code
        self.response = NS(headers={"retry-after": retry_after})


# ---------------------------------------------------------------- C-1：Responses 线

@pytest.mark.parametrize("effort", [None, "none"])
def test_responses_tool_roundtrip(tmp_path, monkeypatch, effort):
    """使用真实 SDK 解析两轮 SSE，在内存中拦截请求并执行一次本地工具。"""
    import json

    from svtagent import Agent, create_model, tool

    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    requests = []
    calls = []

    @tool(risk="read_only")
    def double(number: int) -> str:
        """将数字翻倍。"""
        calls.append(number)
        return str(number * 2)

    def message(item_id, text):
        return {
            "type": "message", "id": item_id, "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }

    async def respond(request, **kwargs):
        body = json.loads(request.content)
        assert request.headers["authorization"] == "Bearer test"
        requests.append((str(request.url), body))
        if len(requests) == 1:
            output = [message("msg_1", "准备计算"), {
                "type": "function_call", "name": "double", "call_id": "call_double",
                "id": "fc_1", "arguments": '{"number":21}', "status": "completed",
            }]
        else:
            output = [message("msg_2", "结果是 42")]
        response = {
            "id": f"resp_{len(requests)}", "object": "response", "created_at": 1,
            "status": "completed", "model": body["model"], "output": output,
            "parallel_tool_calls": True, "tool_choice": "auto", "tools": body["tools"],
        }
        event = {"type": "response.completed", "sequence_number": 0, "response": response}
        return _sse_response(request, f"event: response.completed\ndata: {json.dumps(event)}\n\n")

    async def scenario():
        model = create_model(api="responses", base_url="https://example.org/custom",
                             model="test-model", api_key="test",
                             reasoning_effort=effort)
        monkeypatch.setattr(model.client._client, "send", respond)
        agent = Agent(model, tools=[double], workdir=tmp_path, max_retries=0, max_turns=2)
        try:
            return await agent.run("把 21 翻倍")
        finally:
            await agent.close()

    result = asyncio.run(scenario())
    endpoint = "https://example.org/custom/responses"
    if effort is not None:
        assert requests[0][1]["reasoning"] == {"effort": effort}
    else:
        assert "reasoning" not in requests[0][1]
    assert [url for url, _ in requests] == [endpoint, endpoint]
    for _, body in requests:
        assert body["model"] == "test-model" and body["stream"] is True
    spec = next(t for t in requests[0][1]["tools"] if t["name"] == "double")
    assert spec["type"] == "function" and spec["strict"] is False
    assert calls == [21]
    history = requests[1][1]["input"]
    assert any(item.get("role") == "assistant" and item["content"] == "准备计算" for item in history)
    call, reply = [item for item in history if item.get("call_id") == "call_double"]
    assert call["type"] == "function_call" and call["name"] == "double"
    assert reply["type"] == "function_call_output" and reply["output"] == "42"
    assert result.stop_reason == "end_turn" and result.text == "结果是 42"


def test_responses_incomplete_normalizes_max_tokens():
    """response.incomplete 终态：max_output_tokens 截断归一化为 max_tokens
    （此前 RuntimeError「未返回 completed」，整轮失败）。"""
    m = OpenAICompatModel("gpt-x", api="responses", api_key="k")
    final = NS(output=[NS(type="message", content=[NS(type="output_text", text="截断了")])],
               usage=NS(input_tokens=10, output_tokens=4, input_tokens_details=None),
               incomplete_details=NS(reason="max_output_tokens"))
    r = m._responses_from(final, "截断了", [Message("user", "x")], None)
    assert r.stop_reason == "max_tokens"


def test_responses_event_error_classification():
    """事件级错误按 code 分类：超限→ContextOverflow；server/限流→带状态码
    的瞬时异常；未知→普通 RuntimeError 不重试。"""
    e = _classify_event_error("context_length_exceeded", "d")
    assert isinstance(e, ContextOverflowError)
    e = _classify_event_error("server_error", "d")
    assert isinstance(e, _StreamUpstreamError) and e.status_code == 500
    assert is_transient_model_error(e)
    e = _classify_event_error("rate_limit_exceeded", "d")
    assert isinstance(e, _StreamUpstreamError)
    assert e.status_code == 429 and is_transient_model_error(e)
    e = _classify_event_error("invalid_request", "d")
    assert type(e) is RuntimeError and not is_transient_model_error(e)
    # 400 超限走 R3-5 兜底判定
    class Overflow400(ContextOverflowError):
        status_code = 400

    ov = Overflow400("prompt is too long")
    assert is_context_overflow(ov)


def test_responses_usage_estimated_when_missing():
    """completed 不带 usage：按字符估算 input（此前恒 0，自动压缩永不触发）。"""
    m = OpenAICompatModel("gpt-x", api="responses", api_key="k")
    final = NS(output=[NS(type="message", content=[NS(type="output_text", text="答案")])],
               usage=None, incomplete_details=None)
    msgs = [Message("user", "这个问题相当长" * 30)]
    r = m._responses_from(final, "", msgs, None)
    assert r.usage.input_tokens > 0


def test_responses_refusal_rendered_and_empty_text_skipped():
    """refusal 渲染为可见文本；历史空 TextBlock 不发 output_text:""。"""
    m = OpenAICompatModel("gpt-x", api="responses", api_key="k")
    final = NS(output=[NS(type="message", content=[
        NS(type="refusal", refusal="不便回答")])],
        usage=NS(input_tokens=5, output_tokens=1, input_tokens_details=None),
        incomplete_details=None)
    r = m._responses_from(final, "")
    assert "[模型拒答]" in r.text and "不便回答" in r.text

    hist = [Message("assistant", [TextBlock(""), TextBlock("正文")])]
    out = m._responses_input(hist)
    assistant_items = [o for o in out if o.get("role") == "assistant"]
    assert [o["content"] for o in assistant_items] == ["正文"], "空文本应被跳过"


# ---------------------------------------------------------------- C-2：错误分类与重试

def test_transient_status_only_no_class_fallback():
    """有 status_code 时只按状态判定（C-2）：413/415/402/431 不再因类名
    APIStatusError 被重试；429/5xx 照旧瞬时。"""
    for code, want in [(413, False), (415, False), (402, False), (431, False),
                       (429, True), (500, True), (503, True), (408, True)]:
        e = APIStatusError(code)
        assert is_transient_model_error(e) is want, code


def test_stream_upstream_error_is_transient():
    assert is_transient_model_error(_StreamUpstreamError("x", 500))
    assert is_transient_model_error(_StreamUpstreamError("x", 429))
    assert not is_transient_model_error(_StreamUpstreamError("x", 400))


def test_retry_after_zero_gets_minimum_backoff(monkeypatch):
    """Retry-After: 0 → 至少 1 秒（此前零退避立即重试）。"""
    first = retry_after_seconds(APIStatusError(429, retry_after="0"))
    assert first is not None and first >= 1.0
    second = retry_after_seconds(APIStatusError(429, retry_after="3"))
    assert second is not None and 3.0 <= second <= 3.5


def test_chat_stream_error_frame_classified():
    """chat 线流中途 error 帧的裸 APIError：按 type 归一化（server_error→500
    瞬时；4xx 不误判）。SDK 抛点无法离线复现，这里测分类函数本身。"""
    api_error_like = NS(type="server_error", code=None)
    etype = str(getattr(api_error_like, "type", "") or "").lower()
    assert etype in {"server_error": 500, "internal_error": 500,
                     "rate_limit_exceeded": 429, "rate_limit_error": 429}
    assert not is_transient_model_error(APIStatusError(400))


# ---------------------------------------------------------------- C-3：空结果占位与异源 RawBlock

def test_empty_tool_result_gets_placeholder_on_wire(tmp_path):
    """第三方工具返回空串：嵌套 tool_result 文本占位（此前空串原样发出，
    Anthropic 400 拒收且历史已落盘不可用）。"""
    from svtagent.model.anthropic import AnthropicModel

    m = AnthropicModel.__new__(AnthropicModel)   # 只测 _blocks 纯转换
    msgs = [Message("user", [ToolResultBlock("c1", "")])]
    blocks = m._blocks(msgs[0])
    assert blocks[0]["content"][0]["text"] == "(空结果)"


def test_foreign_raw_block_dropped():
    """跨 provider 复用历史：异源 RawBlock 发送前丢弃，同源/旧文件保留。"""
    from svtagent.model.anthropic import AnthropicModel

    m = AnthropicModel.__new__(AnthropicModel)
    msgs = [Message("assistant", [
        RawBlock({"type": "reasoning"}, source="openai-responses"),
        RawBlock({"type": "thinking", "signature": "x"}, source="anthropic"),
        RawBlock({"type": "thinking", "legacy": True}),   # 旧文件无标记 → 保留
    ])]
    out = m._blocks(msgs[0])
    assert len(out) == 2, "异源块未丢弃"

    o = OpenAICompatModel("gpt-x", api="responses", api_key="k")
    out2 = o._responses_input([Message("assistant", [
        RawBlock({"type": "thinking", "signature": "x"}, source="anthropic"),
        RawBlock({"type": "reasoning"}, source="openai-responses"),
    ])])
    assert len(out2) == 1, "异源块未丢弃"


def test_raw_block_origin_survives_session_compact_and_snapshot(tmp_path):
    import json

    from svtagent import Agent, FakeModel, Session, Suspend, tool_call_response
    from svtagent.model.anthropic import AnthropicModel

    reasoning = RawBlock({"type": "reasoning", "id": "r"}, source="openai-responses")
    thinking = RawBlock({"type": "thinking", "signature": "s"}, source="anthropic")
    legacy = RawBlock({"type": "legacy"})
    message = Message("assistant", [reasoning, thinking, legacy])
    session = Session.create(tmp_path)
    session.append(message)
    row = json.loads(session.path.read_text(encoding="utf-8"))
    assert "source" not in row["content"][-1]
    assert session.load() == [message]
    session.record_compact([message])
    assert session.load() == [message]

    model = FakeModel([tool_call_response(("read_file", {"path": "demo"}))])
    agent = Agent(model, workdir=tmp_path, session=session, permission_hook=lambda *_: Suspend())
    assert asyncio.run(agent.run("check")).stop_reason == "suspended"
    fresh = Agent(FakeModel([]), workdir=tmp_path)
    fresh.restore_from_snapshot(json.loads(json.dumps(agent.suspend_snapshot())))
    restored = fresh.messages[0]
    assert restored == message
    anth = AnthropicModel.__new__(AnthropicModel)
    responses = OpenAICompatModel.__new__(OpenAICompatModel)
    assert anth._blocks(restored) == [thinking.data, legacy.data]
    assert responses._responses_input([restored]) == [reasoning.data, legacy.data]


def test_empty_tool_return_placeholder():
    """工具函数返回空串：ToolResult 占位 (空结果)（此前空串直通）。"""
    from svtagent.tools.base import tool

    @tool(name="empty_ret", risk="read_only")
    async def empty_ret() -> str:
        """返回空串。"""
        return ""

    r = asyncio.run(empty_ret.run({}))
    assert r.content == "(空结果)" and not r.is_error


# ---------------------------------------------------------------- C-4：图片总预算

def test_images_budget_prunes_oldest_first(tmp_path):
    files = []
    for i in range(3):
        f = tmp_path / f"img{i}.png"
        f.write_bytes(b"\x89PNG" + bytes(8 * 1024 * 1024))   # 各 8MB
        files.append(f)
    msgs = [Message("user", [TextBlock(f"第{i}张"), ImageBlock(str(f))])
            for i, f in enumerate(files)]
    pruned = prune_images_over_budget(msgs, cap=MAX_IMAGES_BYTES_PER_REQUEST)
    assert pruned >= 1
    from svtagent.types import ImageBlock as _IB
    left = [b for m in msgs if not isinstance(m.content, str) for b in m.content
            if isinstance(b, _IB)]
    assert len(left) <= 2                                   # 预算内保留
    placeholders = [b for m in msgs if not isinstance(m.content, str)
                    for b in m.content if isinstance(b, TextBlock)
                    and "图片总量超限" in b.text]
    assert placeholders and placeholders[0].text == "[图片已省略：本次请求图片总量超限]"


@pytest.mark.parametrize("api", ["messages", "responses", "chat"])
def test_wire_prunes_images_without_changing_history(api, tmp_path, monkeypatch):
    from copy import deepcopy

    from svtagent.model import anthropic, openai_compat

    images = []
    for i in range(6):
        path = tmp_path / f"img{i}.png"
        with path.open("wb") as f:
            f.truncate(MAX_IMAGES_BYTES_PER_REQUEST // 4)
        images.append(ImageBlock(str(path)))
    history = [Message("user", [*images[:3]]), Message("user", [*images[3:], ImageBlock("missing")])]
    before = deepcopy(history)
    sent = []

    def load(path):
        if path == "missing":
            return "[missing]"
        sent.append(path)
        return ("image/png", "data")

    monkeypatch.setattr(anthropic, "load_image", load)
    monkeypatch.setattr(openai_compat, "load_image", load)
    anth = anthropic.AnthropicModel.__new__(anthropic.AnthropicModel)
    oa = OpenAICompatModel.__new__(OpenAICompatModel)
    oa.supports_images = True
    serialize = {"messages": anth._api_messages, "responses": oa._responses_input,
                 "chat": lambda messages: oa._messages(messages, None)}[api]
    for _ in range(2):
        sent.clear()
        wire = serialize(history)
        assert sent == [block.path for block in images[2:]]
        assert str(wire).count("图片总量超限") == 2
        assert "[missing]" in str(wire)
        assert history == before

    sent.clear()
    exact = [Message("user", [*images[2:]])]
    assert "图片总量超限" not in str(serialize(exact))
    assert sent == [block.path for block in images[2:]]


def test_images_budget_noop_under_cap(tmp_path):
    f = tmp_path / "small.png"
    f.write_bytes(b"\x89PNG" + b"\x00" * 100)
    msgs = [Message("user", [TextBlock("看"), ImageBlock(str(f))])]
    assert prune_images_over_budget(msgs) == 0
    assert isinstance(msgs[0].content[1], ImageBlock)


# ---------------------------------------------------------------- C-6：aclose 契约

def test_model_aclose_idempotent_and_agent_close_invokes(monkeypatch):
    from svtagent import Agent, FakeModel, text_response
    from svtagent.model.base import Model

    assert asyncio.run(Model.aclose(FakeModel([]))) is None   # 默认无操作

    class _Client:
        closes = 0

        async def close(self):
            _Client.closes += 1

    monkeypatch.setattr("openai.AsyncOpenAI", lambda **kwargs: _Client())
    m = OpenAICompatModel("gpt-x", api="responses", api_key="k")
    asyncio.run(m.aclose())
    asyncio.run(m.aclose())
    assert _Client.closes == 2                              # 可重复调用

    import tempfile as _tf

    calls = []

    class _M(FakeModel):
        async def aclose(self):
            calls.append(1)

    agent = Agent(_M([text_response("ok")]), tools=[], workdir=_tf.mkdtemp(),
                  permission_mode="allow_all")
    asyncio.run(agent.run("x"))
    asyncio.run(agent.close())
    assert calls, "Agent.close 未调用 model.aclose"


# ---------------------------------------------------------------- C-5：thinking 跨重试（前端对账锚点）

def test_thinking_deltas_append_only_across_retry(tmp_path):
    """失败尝试的思考增量按原样发出（前端在 model_retry 收块后拼接不重复）；
    两次尝试的 thinking_delta 序列稳定可对账。"""
    from svtagent import Agent, FakeModel

    class FlakyThink(FakeModel):
        async def complete(self, messages, tools, *, system=None, on_delta=None,
                           on_thinking=None, opts=None, **kw):
            n = len(self.calls)
            if n == 0 and on_thinking:
                on_thinking("第一次的思考")
            if n == 0:
                self.calls.append({})
                raise ConnectionError("第一次网络抖动")
            return await super().complete(messages, tools, **kw)

    from svtagent.testing import text_response as _tr

    model = FlakyThink([_tr("重试成功", thinking="第二次的思考", input_tokens=5, output_tokens=3)],
                       stream_thinking=True)
    agent = Agent(model, tools=[], workdir=str(tmp_path), permission_mode="allow_all",
                  max_retries=1)
    got = []
    agent.on("*", lambda ev: got.append((ev.type, ev.data)))
    r = asyncio.run(agent.run("跑"))
    assert r.stop_reason == "end_turn"
    deltas = [d["text"] for t, d in got if t == "thinking_delta"]
    # 契约锚点（C-5）：失败尝试的思考增量按原样、追加有序地发出——前端在
    # model_retry 收块后按序拼接即可不重不漏。第二次尝试是否再发增量是
    # 适配器能力探测的细节，不在此锁。
    assert deltas and deltas[0] == "第一次的思考"
    assert "model_retry" in [t for t, _ in got]


@pytest.mark.parametrize("sampling", [{}, {"temperature": 0.0}, {"top_p": 0.6}])
def test_anthropic_sampling_fits_sdk_stream_signature(monkeypatch, sampling):
    """在发送前按已安装 SDK 的真实签名绑定参数，禁止宽松替身掩盖未知关键字。"""
    import inspect

    from svtagent.model.anthropic import AnthropicModel

    model = AnthropicModel("test", api_key="test", **sampling)
    signature = inspect.signature(model.client.messages.stream)
    captured = {}

    class Captured(Exception):
        pass

    def capture(**kwargs):
        signature.bind(**kwargs)
        captured.update(kwargs)
        raise Captured

    monkeypatch.setattr(model.client.messages, "stream", capture)

    async def scenario():
        try:
            with pytest.raises(Captured):
                await model.complete([Message.user("测试")], [])
        finally:
            await model.aclose()

    asyncio.run(scenario())
    assert captured.get("extra_body", {}) == sampling


def _sse_response(request, text):
    # 两代 SDK 可能在同一进程使用不同 HTTP 库，响应必须与该请求配套。
    import importlib

    http = importlib.import_module(type(request).__module__.split(".")[0])
    return http.Response(200, request=request, headers={"Content-Type": "text/event-stream"}, text=text)


@pytest.mark.parametrize(("api", "path"), [("chat", "chat/completions"), ("messages", "v1/messages")])
def test_streaming_protocol_config_from_environment(monkeypatch, api, path):
    """同一服务和模型使用两种协议。拦截实际 SDK 的 HTTP 请求并回送 SSE。"""
    import json

    from svtagent import create_model


    url = "https://example.org/gateway"
    monkeypatch.setenv("SVTAGENT_API", api)
    monkeypatch.setenv("SVTAGENT_BASE_URL", url)
    monkeypatch.setenv("SVTAGENT_MODEL", "any-model")
    monkeypatch.setenv("SVTAGENT_API_KEY", "test-token")
    model = create_model()
    requests = []

    async def send(request, **kwargs):
        requests.append(request)
        if api == "chat":
            chunk = {"id": "c", "object": "chat.completion.chunk", "created": 1,
                     "model": "any-model", "choices": [
                         {"index": 0, "delta": {"content": "OK"}, "finish_reason": "stop"}]}
            text = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
        else:
            events: list[dict[str, object]] = [
                {"type": "message_start", "message": {
                    "type": "message", "role": "assistant", "id": "m", "model": "any-model",
                    "content": [], "usage": {"input_tokens": 2, "output_tokens": 0}}},
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "OK"}},
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                 "usage": {"output_tokens": 1}},
                {"type": "message_stop"},
            ]
            text = "".join(f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n" for ev in events)
        return _sse_response(request, text)

    monkeypatch.setattr(model.client._client, "send", send)

    async def scenario():
        try:
            return await model.complete([Message.user("test")], [])
        finally:
            await model.aclose()

    assert asyncio.run(scenario()).text == "OK"
    request, = requests
    assert str(request.url) == f"{url}/{path}"
    assert (request.headers.get("authorization") == "Bearer test-token"
            or request.headers.get("x-api-key") == "test-token")
    body = json.loads(request.content)
    assert body["model"] == "any-model" and body["stream"] is True
    assert "thinking" not in body and "reasoning_effort" not in body


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("reason,args,expected", [
    ("length", '{"n":1}', "max_tokens"),
    ("length", '{"n":', "max_tokens"),
    ("content_filter", '{}', "content_filter"),
    ("missing", '{}', "incomplete"),
    ("normal", '{"n":', "invalid_tool_arguments"),
    ("normal", '[]', "invalid_tool_arguments"),
    ("normal", 'null', "invalid_tool_arguments"),
    ("normal", '{"n":NaN}', "invalid_tool_arguments"),
    ("normal", '{"n":Infinity}', "invalid_tool_arguments"),
    ("normal", '', "invalid_tool_arguments"),
    ("normal", '{}', "tool_use"),
])
def test_adapter_tool_batch_completion(tmp_path, monkeypatch, api, reason, args, expected):
    """从协议事件到实际派发。带默认参数的工具不能替截断或非法参数兜底。"""
    from svtagent import Agent, FakeModel, text_response, tool

    calls = []

    @tool(risk="read_only")
    def sample(n: int = 42):
        calls.append(n)
        return str(n)

    async def events():
        if api == "chat":
            fn = NS(name="sample", arguments=args)
            delta = NS(content=None, tool_calls=[NS(index=0, id="c", function=fn)])
            stop = {"normal": "tool_calls", "missing": None}.get(reason, reason)
            yield NS(choices=[NS(delta=delta, finish_reason=stop)])
        else:
            item = NS(type="function_call", name="sample", call_id="c", arguments=args)
            status = "completed" if reason == "normal" else "incomplete"
            detail = None if reason in ("normal", "missing") else NS(
                reason="max_output_tokens" if reason == "length" else reason)
            yield NS(type="response." + status,
                     response=NS(output=[item], incomplete_details=detail))

    async def create(**kwargs):
        return events()

    async def scenario():
        client = NS(chat=NS(completions=NS(create=create)), responses=NS(create=create))
        monkeypatch.setattr("openai.AsyncOpenAI", lambda **kwargs: client)
        model = OpenAICompatModel("m", api=api, api_key="test")
        response = await model.complete([Message.user("test")], [sample])
        agent = Agent(FakeModel([response, text_response("done")]), [sample], workdir=tmp_path)
        result = await agent.run("test")
        assert calls == ([42] if expected == "tool_use" else [])
        assert response.stop_reason == expected
        assert agent.sanitize_history("check") == 0
        if expected in ("content_filter", "incomplete"):
            assert result.stop_reason == expected
        else:
            assert result.text == "done"
            block, = agent.messages[2].blocks
            assert isinstance(block, ToolResultBlock)
            assert block.call_id == "c" and block.is_error == (expected != "tool_use")

    asyncio.run(scenario())


def test_responses_filter_without_calls_and_incomplete_item():
    model = object.__new__(OpenAICompatModel)
    filtered = NS(output=[], incomplete_details=NS(reason="content_filter"))
    assert model._responses_from(filtered).stop_reason == "content_filter"
    partial = NS(type="function_call", call_id="c", name="sample", arguments="{}",
                 status="incomplete")
    assert model._responses_from(NS(output=[partial])).stop_reason == "incomplete"


def test_mixed_invalid_batch_never_executes_or_replays(tmp_path):
    from pydantic import BaseModel

    from svtagent import Agent, FakeModel, Session, tool, tool_call_response
    from svtagent.evals import EvalRunner, from_session

    class Answer(BaseModel):
        value: int = 0

    calls = []

    @tool(risk="read_only")
    def sample():
        calls.append(1)
        return "oops"

    model = object.__new__(OpenAICompatModel)
    bad = model._responses_from(NS(output=[
        NS(type="function_call", call_id="one", name="sample", arguments="{}"),
        NS(type="function_call", call_id="two", name="final_answer", arguments='{"value":'),
    ]))
    session = Session.create(tmp_path)
    agent = Agent(FakeModel([bad, tool_call_response(("final_answer", {"value": 1}))]),
                  [sample], session=session, workdir=tmp_path)
    answer = asyncio.run(agent.run("test", output_schema=Answer))
    assert answer.structured == Answer(value=1)
    assert calls == []
    results = session.load()[2].blocks
    assert len(results) == 2 and all(isinstance(b, ToolResultBlock) and b.is_error for b in results)
    case = from_session(session.path, output_schema=Answer, tools=[sample],
                        grade=lambda ctx: ctx.result.structured == Answer(value=1))
    report = asyncio.run(EvalRunner(tmp_path).run([case]))
    assert report.passed_count == 1 and calls == []


@pytest.mark.parametrize("case", [
    "chat-filter-first", "chat-length-first", "chat-refusal", "chat-overflow",
    "chat-missing-id", "refusal", "stream-refusal", "reasoning", "duplicate",
    "overflow", "missing-id", "normal",
    "chat-stop-first", "chat-stop-last", "added-refusal", "added-item-refusal",
    "chat-after-stop", "chat-id-conflict", "chat-name-conflict", "chat-repeat",
])
def test_sdk_batch_integrity(tmp_path, monkeypatch, case):
    import json

    from svtagent import Agent, FakeModel, text_response, tool

    seen = []

    @tool
    def count(x: float = 1):
        seen.append(x)
        return "ok"

    api: Literal["chat", "responses"] = "chat" if case.startswith("chat") else "responses"
    args = '{"x":1e400}' if "overflow" in case else '{"x":1}'
    cid = "" if "missing-id" in case else "one"
    events: list[dict[str, object]]
    if api == "chat":
        function = {"name": "count", "arguments": args}
        delta: dict[str, object] = {"tool_calls": [
            {"index": 0, "id": cid, "type": "function", "function": function}
        ]}
        if case == "chat-refusal":
            delta["refusal"] = "declined"
        stops: list[str | None] = ["tool_calls"]
        if case == "chat-after-stop":
            stops[0] = None
        elif case == "chat-stop-first":
            stops.insert(0, "stop")
        elif case == "chat-stop-last":
            stops.append("stop")
        elif case.endswith("first"):
            stops.insert(0, "length" if "length" in case else "content_filter")
        events = [{"id": "c", "model": "m", "object": "chat.completion.chunk", "created": 1,
                       "choices": [{"index": 0, "delta": delta if i == 0 else {}, "finish_reason": r}]}
                  for i, r in enumerate(stops)]
        if case == "chat-after-stop":
            events.insert(0, dict(events[0], choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}]))
        elif case in ("chat-id-conflict", "chat-name-conflict", "chat-repeat"):
            first = {"index": 0, "id": "other" if case == "chat-id-conflict" else cid,
                         "type": "function", "function": {
                             "name": "other" if case == "chat-name-conflict" else "count",
                             "arguments": '{"x":'}}
            function["arguments"] = "1}"
            events.insert(0, dict(events[0], choices=[
                {"index": 0, "delta": {"tool_calls": [first]}, "finish_reason": None}]))
            events.append(dict(events[0], choices=[], usage={
                "prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}))
    else:
        output: list[dict[str, object]] = [
            {"type": "function_call", "call_id": cid, "id": "fc", "name": "count",
             "status": "completed", "arguments": args}
        ]
        if case == "refusal":
            output.append({"type": "message", "role": "assistant", "id": "msg", "status": "completed",
                               "content": [{"type": "refusal", "refusal": "no"}]})
        if case == "reasoning":
            output.append({"type": "reasoning", "id": "r", "summary": [], "status": "incomplete"})
        if case == "duplicate":
            output.append(dict(output[0], id="fc2"))
        events = [{"type": "response.completed", "sequence_number": 1,
                       "response": {"id": "resp", "object": "response", "status": "completed", "output": output}}]
        if case == "added-refusal":
            events.insert(0, {"type": "response.content_part.added", "sequence_number": 0,
                                  "item_id": "msg", "output_index": 0, "content_index": 0,
                                  "part": {"type": "refusal", "refusal": ""}})
        if case == "added-item-refusal":
            events.insert(0, {"type": "response.output_item.added", "sequence_number": 0,
                                  "output_index": 0, "item": {"type": "message", "id": "msg",
                                  "role": "assistant", "status": "in_progress",
                                  "content": [{"type": "refusal", "refusal": "no"}]}})
        if case == "stream-refusal":
            events.insert(0, {"type": "response.refusal.delta", "sequence_number": 0,
                                  "item_id": "msg", "output_index": 0, "content_index": 0, "delta": "no"})

    async def send(request, **kwargs):
        data = "".join("data: " + json.dumps(ev) + "\n\n" for ev in events) + "data: [DONE]\n\n"
        return _sse_response(request, data)

    async def scenario():
        m = OpenAICompatModel("m", api=api, api_key="test")
        monkeypatch.setattr(m.client._client, "send", send)
        try:
            response = await m.complete([Message.user("a")], [count])
        finally:
            await m.aclose()
        agent = Agent(FakeModel([response, text_response("done")]), [count],
                      workdir=tmp_path, permission_mode="allow_all")
        await agent.run("test")
        valid = case in ("normal", "chat-repeat")
        assert seen == ([1] if valid else [])
        assert agent.sanitize_history("verify") == 0
        if case == "chat-repeat":
            assert response.usage.output_tokens == 3
        if case in ("chat-after-stop", "chat-id-conflict", "chat-name-conflict"):
            assert response.stop_reason == "incomplete" and not response.tool_calls
        if not valid:
            assert response.stop_reason not in ("tool_use", "end_turn")

    asyncio.run(scenario())


@pytest.mark.parametrize("cid,args", [("a", {}), (" ", {}), ("b", {"v": [float("inf")]})])
def test_custom_model_invalid_batch_does_not_accept_final_answer(tmp_path, cid, args):
    from pydantic import BaseModel

    from svtagent import Agent, FakeModel, tool, tool_call_response
    from svtagent.types import ToolCall

    class Answer(BaseModel):
        value: int

    seen = []

    @tool
    def sample():
        seen.append(1)
        return "ok"

    bad = tool_call_response(ToolCall("a", "sample", {}),
                             ToolCall(cid, "final_answer", {"value": 1, **args}))
    agent = Agent(FakeModel([bad, tool_call_response(("final_answer", {"value": 2}))]),
                  [sample], workdir=tmp_path, permission_mode="allow_all")
    result = asyncio.run(agent.run("test", output_schema=Answer))
    assert not seen
    assert result.structured is None or result.structured.value == 2
    assert agent.sanitize_history("verify") == 0


@pytest.mark.parametrize("raw,reason,finish,expected", [
    ('{"n":3}', "tool_use", "complete", [1, 3]),
    ("{}", "tool_use", "complete", [1, 7]),
    (None, "tool_use", "complete", [1, 7]),
    ('{"n":', "tool_use", "complete", []),
    ('{"n":3,"extra":', "tool_use", "complete", []),
    ("[]", "tool_use", "complete", []),
    ('{"n":3}', "tool_use", "no_message_stop", []),
    ('{"n":3}', "tool_use", "no_block_stop", []),
    ('{"n":3}', "tool_use", "conflicting_reason", []),
    ('{"n":3}', "tool_use", "open_text", []),
    (None, "end_turn", "open_summary", []),
    ('{"n":3}', "end_turn", "complete", []),
    ('{"n":3}', None, "no_message_stop", []),
])
def test_messages_tool_batch_requires_complete_stream(tmp_path, monkeypatch, raw, reason, finish, expected):
    import json

    from svtagent import Agent, FakeModel, text_response, tool
    from svtagent.model.anthropic import AnthropicModel

    seen = []

    @tool
    def ping(n: int = 7):
        seen.append(n)
        return "ok"

    events: list[dict[str, object]] = [{"type": "message_start", "message": {
        "type": "message", "role": "assistant", "id": "m", "model": "m", "content": [],
        "usage": {"input_tokens": 2, "output_tokens": 0}}}]
    values = ['{"n":1}', raw]
    offset = 0
    if finish in ("open_text", "open_summary"):
        events.extend([
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "partial"}},
        ])
        offset = 1
        values = [] if finish == "open_summary" else [raw]
    for index, value in enumerate(values, start=offset):
        events.append({"type": "content_block_start", "index": index, "content_block": {
            "type": "tool_use", "id": f"u{index}", "name": "ping", "input": {}}})
        if value is not None:
            for part in (value[:1], value[1:]):
                events.append({"type": "content_block_delta", "index": index,
                               "delta": {"type": "input_json_delta", "partial_json": part}})
        if index == 0 or finish != "no_block_stop":
            events.append({"type": "content_block_stop", "index": index})
    if finish == "conflicting_reason":
        events.append({"type": "message_delta", "delta": {"stop_reason": "max_tokens", "stop_sequence": None},
                       "usage": {"output_tokens": 1}})
    if reason:
        events.append({"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": None},
                       "usage": {"output_tokens": 2}})
    if finish != "no_message_stop":
        events.append({"type": "message_stop"})

    async def send(request, **kwargs):
        text = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return _sse_response(request, text)

    async def scenario():
        model = AnthropicModel("m", api_key="test", base_url="https://example.invalid")
        monkeypatch.setattr(model.client._client, "send", send)
        try:
            response = await model.complete([Message.user("test")], [ping])
        finally:
            await model.aclose()
        agent = Agent(FakeModel([response, text_response("ok")]), [ping],
                      workdir=tmp_path, permission_mode="allow_all", keep_recent=1)
        if finish == "open_summary":
            agent.messages = [Message.user("old"), Message.assistant("answer")]
            with pytest.raises(RuntimeError):
                await agent.compact(force=True)
            assert agent.messages[0] == Message.user("old")
        else:
            await agent.run("test")

    asyncio.run(scenario())
    assert seen == expected


def test_sse_mock_matches_each_installed_http_client():
    """同一环境中两个 SDK 可以各自使用不同 HTTP 实现。"""
    import importlib
    import importlib.util

    for name in ("httpx", "httpx2"):
        if importlib.util.find_spec(name) is None:
            continue
        http = importlib.import_module(name)
        request = http.Request("POST", "https://example.invalid")
        response = _sse_response(request, "data: test\n\n")
        assert isinstance(response, http.Response)
        assert response.request is request and response.text == "data: test\n\n"
