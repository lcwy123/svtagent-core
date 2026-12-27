"""公开 API 契约测试（第三方视角）：平台开发者只用文档化公开面接入四个点。

这些测试把内核当外部库用：不碰任何 `_` 私有成员；破坏这些用例 = 形状锁 major。
对应文档 docs/extending.md。
"""
import asyncio
import dataclasses
import json
from pathlib import Path

import pytest
from pydantic import BaseModel

import svtagent
from svtagent import Agent, FakeModel, text_response, tool_call_response
from svtagent.events import Event, ensure_jsonable
from svtagent.permissions import Allow, Deny, Suspend
from svtagent.tools.base import Tool, tool
from svtagent.types import (
    Message,
    ToolResultBlock,
    message_from_dict,
    message_to_dict,
)


def make_deploy() -> Tool:
    """直接构造 Tool（平台自实现危险操作工具的标准形态）。"""
    return Tool(
        name="deploy",
        description="部署。",
        parameters={"type": "object", "properties": {}},
        func=lambda: "ok",
        risk="dangerous",
    )


def make_sandbox_read(workdir: Path) -> Tool:
    """装饰器路径的平台工具（闭包持有配置，如容器句柄/根目录）。"""

    @tool(name="sandbox_read", risk="read_only", parallel_safe=True)
    async def sandbox_read(path: str) -> str:
        """读文件（平台容器实现示例）。

        Args:
            path: 文件路径（相对容器根目录）。
        """
        return (workdir / path).read_text(encoding="utf-8")

    return sandbox_read


# ---------------------------------------------------------------- 接入点一：Tool 协议


def test_tool_via_decorator_runs_through_pipeline(tmp_path):
    (tmp_path / "doc.txt").write_text("契约内容", encoding="utf-8")
    agent = Agent(
        FakeModel([
            tool_call_response(("sandbox_read", {"path": "doc.txt"})),
            text_response("读完"),
        ]),
        tools=[make_sandbox_read(tmp_path)],
        workdir=tmp_path,
        permission_mode="allow_all",
    )
    result = asyncio.run(agent.run("读 doc.txt"))
    tr = agent.messages[2].blocks[0]
    assert isinstance(tr, ToolResultBlock)
    assert not tr.is_error and "契约内容" in tr.content
    assert result.stop_reason == "end_turn"


def test_tool_direct_construction(tmp_path):
    """直接构造 Tool（不经过装饰器）也是公开契约。"""
    t = Tool(
        name="echo_box",
        description="原样返回。",
        parameters={"type": "object", "properties": {"text": {"type": "string"}},
                    "required": ["text"]},
        func=lambda text: f"[{text}]",
        parallel_safe=True,
        risk="read_only",
    )
    agent = Agent(
        FakeModel([
            tool_call_response(("echo_box", {"text": "hi"})),
            text_response("ok"),
        ]),
        tools=[t], workdir=tmp_path, permission_mode="allow_all",
    )
    asyncio.run(agent.run("x"))
    tr = agent.messages[2].blocks[0]
    assert isinstance(tr, ToolResultBlock)
    assert not tr.is_error and tr.content == "[hi]"


# ---------------------------------------------------------------- 接入点二：Session 注入


class MemorySessionStore:
    """平台自建存储的鸭子类型实现：只依赖文档化的四个方法 + Message 序列化。"""

    def __init__(self) -> None:
        self._rows: list[str] = []

    def load(self) -> list[Message]:
        out: list[Message] = []
        for line in self._rows:
            obj = json.loads(line)
            if obj.get("type") == "compact":
                out = [message_from_dict(d) for d in obj["messages"]]
            else:
                out.append(message_from_dict(obj))
        return out

    def append(self, msg: Message) -> None:
        self._rows.append(json.dumps(message_to_dict(msg), ensure_ascii=False))

    def record_clear(self, edits: list[dict]) -> None:
        # 上下文编辑轻档的增量记录；替身按「本次不做重放」落一行占位
        self._rows.append(json.dumps({"type": "clear-stub", "n": len(edits)},
                                     ensure_ascii=False))

    def record_compact(self, messages: list[Message]) -> None:
        self._rows.append(json.dumps(
            {"type": "compact", "messages": [message_to_dict(m) for m in messages]},
            ensure_ascii=False,
        ))


def test_custom_session_backend(tmp_path):
    from svtagent.agent import Session

    assert Session is svtagent.Session
    store = MemorySessionStore()
    agent = Agent(
        FakeModel([
            tool_call_response(("sandbox_read", {"path": "doc.txt"})),
            text_response("第一轮完成"),
        ]),
        tools=[make_sandbox_read(tmp_path)], workdir=tmp_path, session=store,
        permission_mode="allow_all",
    )
    asyncio.run(agent.run("第一轮"))
    assert len(store._rows) == 4  # user + assistant(tool_use) + tool_results + assistant(final)

    # 同一后端注入新 Agent：历史无缝续跑
    agent2 = Agent(
        FakeModel([text_response("第二轮完成")]),
        tools=[make_sandbox_read(tmp_path)], workdir=tmp_path, session=store,
        permission_mode="allow_all",
    )
    result = asyncio.run(agent2.run("第二轮"))
    assert result.text == "第二轮完成"
    assert len(agent2.messages) == 6  # 4 条旧历史 + 本轮 user + assistant


# ---------------------------------------------------------------- 接入点三：EventBus JSON 契约


def _bridge_to_json(ev) -> str:
    """平台 SSE 桥的文档化实现：dataclass/model_dump 展开即纯 JSON。"""
    def plain(v):
        if dataclasses.is_dataclass(v) and not isinstance(v, type):
            return {k: plain(getattr(v, k)) for k in v.__dataclass_fields__}
        if isinstance(v, BaseModel):
            return plain(v.model_dump(mode="json"))
        if isinstance(v, dict):
            return {k: plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        return v
    return json.dumps({"type": ev.type, "data": plain(ev.data)}, ensure_ascii=False)


def test_bridge_serializes_structured_date_and_uuid():
    from datetime import date
    from uuid import UUID


    class Record(BaseModel):
        day: date
        key: UUID

    payload = {"structured": Record(day=date(2026, 1, 1), key=UUID(int=3))}
    ensure_jsonable(payload)
    decoded = json.loads(_bridge_to_json(Event("run_end", payload)))
    assert decoded["data"]["structured"] == {"day": "2026-01-01", "key": str(UUID(int=3))}


def test_run_end_accepts_scalar_model_serialization(tmp_path):
    from pydantic import model_serializer

    class Count(BaseModel):
        n: int

        @model_serializer
        def serialize(self) -> int:
            return self.n

    model = FakeModel([tool_call_response(("final_answer", {"n": 7}))])
    agent = Agent(model, [], workdir=tmp_path)
    ends: list[Event] = []
    agent.on("run_end", ends.append)
    result = asyncio.run(agent.run("统计", output_schema=Count))
    assert result.stop_reason == "end_turn" and result.structured == Count(n=7)
    assert len(ends) == 1 and ends[0].data["result"] is result
    assert json.loads(_bridge_to_json(ends[0]))["data"]["result"]["structured"] == 7


def test_turn_end_can_precede_max_turns(tmp_path):
    model = FakeModel([tool_call_response(("deploy", {}))])
    agent = Agent(model, [make_deploy()], workdir=tmp_path, permission_mode="allow_all", max_turns=1)
    events: list[Event] = []
    agent.on("*", events.append)
    result = asyncio.run(agent.run("测试"))
    assert result.stop_reason == "max_turns"
    assert [e.type for e in events if e.type in ("turn_start", "turn_end", "run_end")] == [
        "turn_start", "turn_end", "run_end",
    ]


def test_extending_tool_example_runs(tmp_path):
    import runpy

    doc = (Path(__file__).resolve().parents[1] / "docs/extending.md").read_text(encoding="utf-8")
    source = doc.split("```python\n", 1)[1].split("```", 1)[0]
    example = tmp_path / "extending.py"
    example.write_text(source, encoding="utf-8")
    namespace = runpy.run_path(str(example))
    for name in ("length", "manual_length"):
        result = asyncio.run(namespace[name].run({"value": "abc"}))
        assert not result.is_error and result.content == "3"


def test_all_events_survive_json_bridge(tmp_path):
    """结构化输出 + 用户图片 + 工具调用的全事件流：契约校验与桥接序列化都可行。"""
    (tmp_path / "doc.txt").write_text("内容", encoding="utf-8")
    (tmp_path / "pic.png").write_bytes(b"\x89PNG\r\n" + b"\x00" * 32)

    class Answer(BaseModel):
        summary: str

    agent = Agent(
        FakeModel([
            tool_call_response(("sandbox_read", {"path": "doc.txt"})),
            tool_call_response(("read_image", {"path": "pic.png"})),
            tool_call_response(("final_answer", {"summary": "全部完成"})),
        ]),
        tools=[make_sandbox_read(tmp_path)],
        workdir=tmp_path, permission_mode="allow_all",
    )
    events: list = []
    agent.on("*", events.append)

    result = asyncio.run(agent.run("读文件、看图", output_schema=Answer))
    assert result.structured == Answer(summary="全部完成")
    assert result.stop_reason == "end_turn"

    assert events, "没有捕获到事件"
    types = {ev.type for ev in events}
    assert {"run_start", "tool_call", "tool_result", "run_end"} <= types
    # C-1/C-2 新事件（run_resume / run_input）出现在插话/续跑路径，由
    # test_steering.py 专属用例覆盖并逐事件过 ensure_jsonable；此处 run
    # 走不到这两个事件，桥校验只覆盖本场景出现的事件
    for ev in events:
        ensure_jsonable(ev.data)   # 契约校验（emit 时已做，此处显式复验）
        _bridge_to_json(ev)        # SSE 桥序列化可行


def test_process_summary_event_contract(tmp_path):
    response = text_response("正文")
    response.display_summary = "摘要"
    agent = Agent(FakeModel([response]), [], workdir=tmp_path, summary_filter=lambda s: s)
    events = []
    agent.on("process_summary", lambda event: events.append(json.loads(_bridge_to_json(event))))
    asyncio.run(agent.run("测试"))
    assert events == [{"type": "process_summary", "data": {"text": "摘要"}}]


def test_emit_rejects_non_jsonable_payload():
    from svtagent.events import EventBus

    bus = EventBus()
    with pytest.raises(ValueError, match="非 JSON 安全"):
        bus.emit("x", payload=object())
    with pytest.raises(ValueError, match="非 JSON 安全"):
        bus.emit("x", payload={1, 2})
    with pytest.raises(ValueError, match="dict 键须为 str"):
        bus.emit("x", payload={1: "a"})


# ---------------------------------------------------------------- 接入点四：审批挂起


def test_suspend_resume_contract(tmp_path):
    def hook(t, args):
        return Suspend(reason="平台审批")

    agent = Agent(
        FakeModel([
            tool_call_response(("deploy", {})),
            text_response("完成"),
        ]),
        tools=[make_deploy()],
        workdir=tmp_path, permission_mode="allow_all", permission_hook=hook,
    )
    suspended = asyncio.run(agent.run("部署"))
    assert suspended.stop_reason == "suspended"
    final = asyncio.run(agent.resume(Allow()))
    assert final.stop_reason == "end_turn"

    # Deny 契约
    def hook2(t, args):
        return Suspend()

    agent2 = Agent(
        FakeModel([
            tool_call_response(("deploy", {})),
            text_response("不部署了"),
        ]),
        tools=[make_deploy()],
        workdir=tmp_path, permission_mode="allow_all", permission_hook=hook2,
    )
    asyncio.run(agent2.run("部署"))
    final2 = asyncio.run(agent2.resume(Deny(reason="窗口期")))
    tr = agent2.messages[-2].blocks[0]
    assert isinstance(tr, ToolResultBlock) and tr.is_error and "窗口期" in tr.content
    assert final2.stop_reason == "end_turn"


def test_queue_input_third_party_contract(tmp_path):
    """C-2 第三方视角：queue_input / pending_inputs / run_input 事件的最小用法。"""

    agent = Agent(
        FakeModel([
            tool_call_response(("sandbox_read", {"path": "doc.txt"})),
            text_response("收到插话，完成"),
        ]),
        tools=[make_sandbox_read(tmp_path)],
        workdir=tmp_path, permission_mode="allow_all",
    )
    seen: list = []
    agent.on("*", seen.append)
    assert agent.pending_inputs == ()          # 初始为空
    assert agent.queue_input("外部插话") is False   # 无 run 在跑 → False

    result = asyncio.run(agent.run("读文件"))

    assert result.stop_reason == "end_turn"
    assert agent.pending_inputs == ()
    # 无 run 时的插话不会出现在任何一轮
    assert all("外部插话" not in str(m.content) for m in agent.messages)


def test_version_matches_pyproject():
    """__version__ 与 pyproject 版本一致（0.4.x 曾漂移，本测试锁定）。"""
    import tomllib

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with pyproject.open("rb") as f:
        data = tomllib.load(f)
    assert svtagent.__version__ == data["project"]["version"]


# ---------------------------------------------------------------- B-13：公开面补齐

def test_public_surface_names_importable():
    """B-13 新公开面：可从顶层导入（extending.md 同步见 SI）。"""
    import svtagent

    for name in ("AgentBusyError", "ImageBlock", "ContextOverflowError",
                 "is_context_overflow", "resolve_inside", "assert_public_url"):
        assert hasattr(svtagent, name), f"顶层缺少 {name}"
        assert name in svtagent.__all__


def test_agent_is_suspended_and_busy_error(tmp_path):
    """is_suspended 只读公开读数；并发 run 抛 AgentBusyError（不再是裸
    RuntimeError——调用方要区分并发守卫与模型故障）。"""
    import asyncio

    from svtagent import (
        Agent,
        AgentBusyError,
        FakeModel,
        Suspend,
        text_response,
        tool_call_response,
    )

    def hook(t, a):
        return Suspend()

    from svtagent import default_tools

    agent = Agent(FakeModel([tool_call_response(("write_file", {"path": "x", "content": "1"}))]),
                  tools=default_tools(tmp_path), workdir=str(tmp_path), permission_hook=hook)
    assert agent.is_suspended is False
    asyncio.run(agent.run("挂起"))
    assert agent.is_suspended is True

    class Slow(FakeModel):
        async def complete(self, messages, tools, **kw):
            await asyncio.sleep(0.4)
            return await super().complete(messages, tools, **kw)

    busy = Agent(Slow([text_response("一"), text_response("二")]), tools=[],
                 workdir=str(tmp_path), permission_mode="allow_all")

    async def concurrent():
        t = asyncio.ensure_future(busy.run("一"))
        await asyncio.sleep(0.05)
        try:
            await busy.run("二")
            raised = None
        except AgentBusyError as e:
            raised = e
        await t
        return raised

    raised = asyncio.run(concurrent())
    assert isinstance(raised, AgentBusyError)


@pytest.mark.parametrize("decision", [Allow(), Deny("no")])
def test_resume_reports_segment_usage(tmp_path, decision):
    """resume() 填 segment_usage/segment_turns（本次续跑段增量）；usage/turns
    仍为累计值。挂起段 in=100，恢复段 in=500 → segment_usage.input=500。"""
    from svtagent import default_tools

    model = FakeModel([
        tool_call_response(("write_file", {"path": "x", "content": "1"}), input_tokens=100),
        text_response("续跑完成", input_tokens=500, output_tokens=10),
    ])
    agent = Agent(model, tools=default_tools(tmp_path), workdir=str(tmp_path),
                  permission_hook=lambda t, a: Suspend())
    snapshots = []
    agent.on("run_end", lambda event: snapshots.append(dataclasses.asdict(event.data["result"])))
    asyncio.run(agent.run("挂起"))
    r = asyncio.run(agent.resume(decision))
    assert len(snapshots) == 2 and snapshots[0]["segment_usage"] is None
    assert snapshots[1] == dataclasses.asdict(r)
    assert r.segment_usage is not None
    assert r.segment_usage.input_tokens == 500
    assert r.usage.input_tokens == 600          # 累计口径不变
    assert r.segment_turns is not None and r.segment_turns >= 1


def test_resume_error_event_has_segment_usage(tmp_path):
    model = FakeModel([
        tool_call_response(("deploy", {}), input_tokens=100),
        tool_call_response(("deploy", {}), input_tokens=500),
    ])
    agent = Agent(model, [make_deploy()], workdir=tmp_path,
                  permission_hook=lambda *_: Suspend())
    snapshots = []
    agent.on("run_end", lambda event: snapshots.append(dataclasses.asdict(event.data["result"])))
    asyncio.run(agent.run("task"))
    agent.permission_hook = lambda *_: Allow()
    with pytest.raises(AssertionError, match="回放脚本已用尽"):
        asyncio.run(agent.resume(Allow()))
    assert len(snapshots) == 2 and snapshots[-1]["stop_reason"] == "error"
    assert snapshots[-1]["usage"]["input_tokens"] == 600
    assert snapshots[-1]["segment_usage"]["input_tokens"] == 500
    assert snapshots[-1]["segment_turns"] == 2

# ---------------------------------------------------------------- RunResult.limits（TA-2）


def test_run_result_limits_contract(tmp_path):
    """第三方视角：run_end 结果携带 limits（「已用/上限」的自足来源），
    正常/挂起路径一致，且过 JSON 桥安全（未设的键省略）。"""
    import dataclasses

    from svtagent import (
        Agent,
        FakeModel,
        default_tools,
        text_response,
        tool_call_response,
    )
    from svtagent.events import ensure_jsonable
    from svtagent.permissions import Suspend
    from svtagent.types import RunResult

    # 字段存在且默认 None：旧调用方（位置参数/关键字构造）零影响
    assert dataclasses.fields(RunResult)[-1].name == "limits"
    assert RunResult().limits is None

    agent = Agent(
        FakeModel([
            tool_call_response(("write_file", {"path": "a.txt", "content": "x"}), input_tokens=400),
            text_response("完成", input_tokens=300, output_tokens=20),
        ]),
        tools=default_tools(tmp_path), workdir=str(tmp_path),
        permission_mode="allow_all", max_turns=7, max_budget_tokens=5000, run_timeout=30,
    )
    seen: list[Event] = []
    agent.on("run_end", seen.append)
    r = asyncio.run(agent.run("任务", max_turns=3))   # run 级覆盖生效于 limits
    assert r.limits == {"max_turns": 3, "max_budget_tokens": 5000, "run_timeout": 30}
    assert "max_output_tokens" not in r.limits         # FakeModel 未声明输出上限 → 省略
    for ev in seen:
        ensure_jsonable(ev.data)

    # 挂起出口同样带 limits（run_end 各发射点形状一致的契约）
    agent2 = Agent(
        FakeModel([tool_call_response(("write_file", {"path": "b.txt", "content": "1"}))]),
        tools=default_tools(tmp_path), workdir=str(tmp_path),
        permission_hook=lambda t, a: Suspend(),
    )
    s = asyncio.run(agent2.run("挂起"))
    assert s.stop_reason == "suspended" and s.limits == {"max_turns": 50}


# ---------------------------------------------------------------- TG 问答（Answer / pending_call）


def test_ask_user_third_party_contract(tmp_path):
    """第三方视角：ask_user 挂起 → pending_call 公开读数 → resume(Answer) 续跑；
    全程不触碰 `_` 私有成员。"""
    from svtagent import Answer, default_tools

    names = [t.name for t in default_tools(tmp_path)]
    assert "ask_user" in names                      # 内置工具面承诺

    agent = Agent(
        FakeModel([
            tool_call_response(("ask_user", {
                "question": "输出格式？", "options": ["HTML", "Markdown"]})),
            text_response("按 Markdown 完成"),
        ]),
        tools=default_tools(tmp_path), workdir=str(tmp_path),
        permission_mode="allow_all",
    )
    r = asyncio.run(agent.run("写文档"))
    assert r.stop_reason == "suspended" and agent.is_suspended
    pc = agent.pending_call
    assert pc == {"tool": "ask_user",
                  "input": {"question": "输出格式？", "options": ["HTML", "Markdown"]},
                  "reason": "ask_user", "question": True}
    r2 = asyncio.run(agent.resume(Answer(selections=["Markdown"])))
    assert r2.stop_reason == "end_turn" and agent.pending_call is None
