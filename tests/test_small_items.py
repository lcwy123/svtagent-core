"""小项测试：权限 DSL、web_search（离线后端）、延迟加载、OTel 桥。"""
import asyncio

import pytest

from svtagent import Agent, FakeModel, text_response, tool_call_response
from svtagent.events import Event
from svtagent.permissions import Allow, Ask, Deny, Suspend, rule_hook
from svtagent.tools.base import tool
from svtagent.tools.builtin.search import web_search_tool
from svtagent.types import ToolResultBlock

# ---------------------------------------------------------------- 权限 DSL


@tool(name="deploy_prod", risk="dangerous")
def deploy_prod(env: str) -> str:
    """部署。

    Args:
        env: 环境。
    """
    return f"deployed {env}"


@tool(name="read_thing", risk="read_only")
def read_thing() -> str:
    """读点东西。"""
    return "thing"


def test_rule_hook_first_match_wins(tmp_path):
    hook = rule_hook([("deny", "deploy_*"), ("allow", "deploy_prod"), ("allow", "read_*")],
                     base_mode="allow_all")
    agent = Agent(
        FakeModel([
            tool_call_response(("deploy_prod", {"env": "p"})),
            tool_call_response(("read_thing", {})),
            text_response("结束"),
        ]),
        tools=[deploy_prod, read_thing], workdir=tmp_path, permission_hook=hook,
    )
    asyncio.run(agent.run("x"))
    b1, b2 = agent.messages[2].blocks[0], agent.messages[4].blocks[0]
    assert isinstance(b1, ToolResultBlock) and isinstance(b2, ToolResultBlock)
    assert b1.is_error and "权限规则拒绝" in b1.content      # 首条 deny 命中
    assert not b2.is_error                                   # read_thing 走 allow


def test_rule_hook_risk_matcher_and_fallback(tmp_path):
    hook = rule_hook([("ask", "risk:dangerous")], base_mode="allow_all")
    assert isinstance(hook(deploy_prod, {}), Ask)            # risk:dangerous -> ask
    assert isinstance(hook(read_thing, {}), Allow)           # 未命中回落 base_mode
    assert isinstance(rule_hook([], base_mode="read_only")(deploy_prod, {}), Deny)


def test_rule_hook_invalid_action():
    with pytest.raises(ValueError, match="allow/deny/ask"):
        rule_hook([("block", "*")])


# ---------------------------------------------------------------- web_search（离线后端）


def test_web_search_with_injected_backend(tmp_path):
    async def backend(q, n):
        return [
            {"title": "第一条", "url": "https://a.example/x", "snippet": "摘要 A"},
            {"title": "第二条", "url": "https://b.example/y", "snippet": ""},
        ]

    t = web_search_tool(backend=backend, max_results=5)
    r = asyncio.run(t.run({"query": "svtagent"}))
    assert not r.is_error
    assert "https://a.example/x" in r.content and "摘要 A" in r.content and "第二条" in r.content


def test_web_search_backend_error_feeds_back(tmp_path):
    async def boom(q, n):
        raise ConnectionError("网络炸了")

    t = web_search_tool(backend=boom)
    r = asyncio.run(t.run({"query": "x"}))
    assert r.is_error and "网络炸了" in r.content


# ---------------------------------------------------------------- 延迟加载


def test_deferred_tools_load_on_demand(tmp_path):
    (tmp_path / "note.txt").write_text("hello", encoding="utf-8")
    agent = Agent(
        FakeModel([
            tool_call_response(("load_tools", {"patterns": ["read_file"]})),
            tool_call_response(("read_file", {"path": "note.txt"})),
            text_response("读完：hello"),
        ]),
        tools=None, workdir=tmp_path, permission_mode="allow_all",
        deferred_tools=["read_*"],   # 延迟所有读类工具
    )
    # 延迟的不在注册表；load_tools 元工具在
    assert "read_file" not in agent.registry.names()
    assert "load_tools" in agent.registry.names()

    result = asyncio.run(agent.run("读 note.txt"))
    assert result.text == "读完：hello"
    # 载入后 read_file 进入注册表，且真正执行成功
    assert "read_file" in agent.registry.names()
    tr = [b for m in agent.messages if m.role == "user"
          for b in m.blocks if isinstance(b, ToolResultBlock)]
    assert any((not b.is_error) and "hello" in b.content for b in tr)


def test_deferred_system_prompt_lists_them(tmp_path):
    agent = Agent(FakeModel([]), tools=None, workdir=tmp_path,
                  deferred_tools=["read_file", "glob"])
    sp = agent._system_prompt()
    assert "延迟工具" in sp and "read_file" in sp and "glob" in sp


def test_deferred_unknown_until_loaded(tmp_path):
    agent = Agent(FakeModel([]), tools=None, workdir=tmp_path, deferred_tools=["write_file"])
    assert agent.registry.get("write_file") is None
    # 模型提前调用 -> 未知工具错误（自愈管线）
    loader = agent.registry.get("load_tools")
    assert loader is not None
    r = asyncio.run(loader.run({"patterns": ["写*"]}))
    assert "没有匹配" in r.content


# ---------------------------------------------------------------- OTel 桥


def test_otel_bridge_records_spans(tmp_path):
    otel_sdk = pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    exporter = InMemorySpanExporter()
    provider = otel_sdk.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    from svtagent.otel import OTelBridge

    (tmp_path / "note.txt").write_text("hi", encoding="utf-8")
    agent = Agent(
        FakeModel([
            tool_call_response(("read_file", {"path": "note.txt"})),
            text_response("完成"),
        ]),
        tools=None, workdir=tmp_path, permission_mode="allow_all",
    )
    bridge = OTelBridge()
    bridge._tracer = provider.get_tracer("test")   # 注入而非 set_tracer_provider（进程级副作用）
    bridge.attach(agent)
    result = asyncio.run(agent.run("读文件"))
    assert result.stop_reason == "end_turn"

    names = [s.name for s in exporter.get_finished_spans()]
    assert "agent.run" in names and "tool.read_file" in names
    # run span 已结束（挂起/结束事件都会收口）
    assert all(s.end_time is not None for s in exporter.get_finished_spans())


def test_otel_bridge_tool_span_under_run_span():
    """B-14：工具 span 挂在 run span 之下（同 trace、parent=run span）；
    失败 run 的 span 状态是 ERROR；异常 run_start 先收掉僵尸 span。"""
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import (
        SimpleSpanProcessor,
        SpanExporter,
        SpanExportResult,
    )

    from svtagent.otel import OTelBridge

    class _Sink(SpanExporter):
        def __init__(self):
            self.spans = []

        def export(self, spans):
            self.spans.extend(spans)
            return SpanExportResult.SUCCESS

    sink = _Sink()
    tp = TracerProvider()
    tp.add_span_processor(SimpleSpanProcessor(sink))

    class _Ev:
        def __init__(self, type_, data):
            self.type, self.data = type_, data

    b = OTelBridge(tracer_name="t")
    b._tracer = tp.get_tracer("t")     # 注入 SDK tracer（默认是 ProxyTracer）
    _res = type("R", (), {"call_id": "c1", "content": "x" * 12, "is_error": False})
    for ev in [_Ev("run_start", {"task": "t1"}),
               _Ev("tool_call", {"name": "big", "call_id": "c1", "input": {}}),
               _Ev("tool_result", {"result": _res()}),
               _Ev("error", {"message": "模型异常"}),
               _Ev("run_end", {"result": type("R", (), {"stop_reason": "error"})()})]:
        b._on_event(ev)
    assert not b._tool_spans, "工具 span 未收口"
    names = {s.name: s for s in sink.spans}
    assert "agent.run" in names and "tool.big" in names
    tool_span, run_span = names["tool.big"], names["agent.run"]
    assert tool_span.context.trace_id == run_span.context.trace_id, "工具 span 不在 run trace 里"
    assert tool_span.parent is not None and tool_span.parent.span_id == run_span.context.span_id
    assert run_span.status.status_code.name == "ERROR", "失败 run 的 span 状态不是 ERROR"

    # 僵尸 run span：再来一个 run_start，旧 span 被收掉
    before = len(sink.spans)
    b._run_span = tp.get_tracer("t").start_span("zombie")
    b._on_event(_Ev("run_start", {"task": "t2"}))
    assert len(sink.spans) == before + 1 and b._run_span is not None

def test_otel_bridge_run_resume_opens_new_span():
    """C-1：run_resume 开续跑段 run span（resumed=true），run_end 收口；run_input 记事件。"""
    pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    sink = InMemorySpanExporter()
    tp = TracerProvider()
    tp.add_span_processor(SimpleSpanProcessor(sink))

    class _Ev:
        def __init__(self, type_, data):
            self.type, self.data = type_, data

    from svtagent.otel import OTelBridge

    b = OTelBridge(tracer_name="t")
    b._tracer = tp.get_tracer("t")
    for ev in [
        _Ev("run_start", {"task": "t1"}),
        _Ev("run_suspended", {"call_id": "c1", "tool": "deploy"}),
        _Ev("run_resume", {"decision": "allow", "call_id": "c1", "tool": "deploy"}),
        _Ev("run_input", {"text": "插一句"}),
        _Ev("run_end", {"result": None}),
    ]:
        b._on_event(ev)

    spans = sink.get_finished_spans()
    run_spans = [s for s in spans if s.name == "agent.run"]
    assert len(run_spans) == 2   # 挂起段 + 续跑段各一个
    resumed = run_spans[-1]
    attrs = dict(resumed.attributes or {})
    assert attrs.get("svtagent.resumed") is True
    assert attrs.get("svtagent.resume_decision") == "allow"
    assert all(s.end_time is not None for s in spans)
    # run_input 作为续跑段 span 的事件
    assert any(e.name == "run_input" for e in resumed.events)


def _trace_sink(**options):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from svtagent.otel import OTelBridge

    sink = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(sink))
    bridge = OTelBridge(**options)
    bridge._tracer = provider.get_tracer("test")
    return bridge, sink


@pytest.mark.parametrize("capture", [None, False, True])
def test_otel_content_choice_covers_attributes_events_and_status(tmp_path, capture):
    from svtagent import RunResult

    agent = Agent(FakeModel([]), [], workdir=tmp_path)
    bridge, sink = _trace_sink(**({} if capture is None else {"capture_content": capture}))
    bridge.attach(agent)
    emit = agent.events.emit
    emit("run_start", task="task-marker")
    emit("tool_call", name="read", call_id="one", input={"nested": ["input-marker"]})
    emit("run_input", text="steer-marker")
    emit("model_retry", error="retry-marker", attempt=1, max_retries=2, delay=0.1, via="backoff")
    emit("compact_end", old=3, kept=2, summary_tokens=10)
    emit("error", message="error-marker")
    emit("run_end", result=RunResult(stop_reason="error"))
    spans = sink.get_finished_spans()
    assert {span.name for span in spans} == {"agent.run", "tool.read"}
    run = next(span for span in spans if span.name == "agent.run")
    assert run.status.status_code.name == "ERROR"
    assert {"run_input", "model_retry", "compact_end", "error"} <= {e.name for e in run.events}
    exported = repr([(dict(s.attributes), s.status.description,
                      [dict(e.attributes or {}) for e in s.events]) for s in spans])
    for marker in ("task-marker", "input-marker", "steer-marker", "retry-marker", "error-marker"):
        assert (marker in exported) is (capture is not False)


@pytest.mark.parametrize("decision", ["allow", "deny", "answer", "close"])
def test_otel_suspension_ends_tool_once_and_resume_reports_result(tmp_path, decision):
    from svtagent import Answer

    question = decision == "answer"
    call = ("ask_user", {"question": "choice?", "options": ["A", "B"]}) if question else (
        "deploy_prod", {"env": "demo"})
    model = FakeModel([tool_call_response(call), text_response("done")])
    agent = Agent(model, None if question else [deploy_prod], workdir=tmp_path,
                  permission_hook=lambda *_: Allow() if question else Suspend())
    bridge, sink = _trace_sink()
    bridge.attach(agent)
    results = []
    agent.on("tool_result", lambda event: results.append(event.data["result"]))

    async def scenario():
        try:
            assert (await agent.run("start")).stop_reason == "suspended"
            if decision != "close":
                choices: dict[str, Allow | Deny | Answer] = {
                    "allow": Allow(), "deny": Deny("no"), "answer": Answer(text="A"),
                }
                assert (await agent.resume(choices[decision])).stop_reason == "end_turn"
                assert len(results) == 1 and results[0].is_error == (decision == "deny")
        finally:
            await agent.close()

    asyncio.run(scenario())
    assert not bridge._tool_spans and bridge._run_span is None
    spans = sink.get_finished_spans()
    assert len([s for s in spans if s.name.startswith("tool.")]) == 1
    runs = [s for s in spans if s.name == "agent.run"]
    assert len(runs) == (1 if decision == "close" else 2)
    if decision != "close":
        outcomes = [e for e in runs[-1].events if e.name == "tool_result"]
        assert len(outcomes) == 1 and outcomes[0].attributes["svtagent.is_error"] == (decision == "deny")


@pytest.mark.parametrize("stage", ["stream", "tool", "resume"])
def test_cancel_emits_terminal_and_drains_spans(tmp_path, stage):
    async def scenario():
        started = asyncio.Event()

        @tool
        async def pause():
            started.set()
            await asyncio.Event().wait()

        class Stream(FakeModel):
            async def complete(self, messages, tools, *, on_delta=None, **kwargs):
                assert on_delta is not None
                on_delta("part")
                started.set()
                await asyncio.Event().wait()

        model = Stream([]) if stage == "stream" else FakeModel([tool_call_response(("pause", {}))])
        agent = Agent(model, [pause], workdir=tmp_path,
                      permission_hook=lambda *_: Suspend() if stage == "resume" else Allow())
        bridge, sink = _trace_sink()
        bridge.attach(agent)
        events: list[Event] = []
        agent.on("*", events.append)
        if stage == "resume":
            assert (await agent.run("go")).stop_reason == "suspended"
            events.clear()
        task = asyncio.create_task(agent.resume(Allow()) if stage == "resume" else agent.run("go"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await agent.close()
        ends = [e.data["result"] for e in events if e.type == "run_end"]
        assert len(ends) == 1 and ends[0].stop_reason == "cancelled"
        if stage == "stream":
            assert events[-2].type == "text_end" and events[-2].data == {"interrupted": True}
        if stage == "resume":
            assert ends[0].segment_turns == 0
        assert not bridge._tool_spans and bridge._run_span is None
        spans = sink.get_finished_spans()
        assert len([s for s in spans if s.name.startswith("tool.")]) == int(stage != "stream")
        assert len([s for s in spans if s.name == "agent.run"]) == (2 if stage == "resume" else 1)

    asyncio.run(asyncio.wait_for(scenario(), 3))
