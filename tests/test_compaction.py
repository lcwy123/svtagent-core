"""compaction 测试：安全切点、完整压缩流程、session 压缩记录重放。"""
import asyncio

import pytest

from svtagent import (
    Agent,
    FakeModel,
    Message,
    Session,
    text_response,
    tool_call_response,
)
from svtagent.compaction import find_safe_cut, render_for_summary
from svtagent.tools.builtin import default_tools
from svtagent.types import ToolResult


def make_agent(model, tmp_path, **kw):
    tools = kw.pop("tools", None) or default_tools(workdir=tmp_path)
    kw.setdefault("permission_mode", "allow_all")
    return Agent(model, tools, workdir=tmp_path, **kw)


# ---------------------------------------------------------------- 单元


def test_find_safe_cut_skips_tool_result_messages():
    msgs = [
        Message.user("任务"),
        Message("assistant", []),   # tool_use
        Message.tool_results([ToolResult("c1", "结果")]),  # 孤儿 tool_result 会被剥离
        Message.user("用户新指令"),
        Message.assistant("回复"),
    ]
    # 轻档保留从第一条 user 消息开始的内容，包括 tool_result。
    assert find_safe_cut(msgs, keep_recent=3) == 2
    assert find_safe_cut(msgs, keep_recent=99) == 0
    assert find_safe_cut(msgs, keep_recent=1) == 5  # 末条是 assistant，无合法位置 → 全压缩


def test_strip_orphan_tool_results():
    from svtagent.compaction import strip_orphan_tool_results
    from svtagent.types import TextBlock, ToolResultBlock

    m = Message("user", [TextBlock("说明文字"), ToolResultBlock("c1", "孤儿结果")])
    stripped = strip_orphan_tool_results(m)
    assert [type(b).__name__ for b in stripped.blocks] == ["TextBlock"]
    description = stripped.blocks[0]
    assert isinstance(description, TextBlock) and description.text == "说明文字"

    empty = strip_orphan_tool_results(Message("user", [ToolResultBlock("c1", "x")]))
    placeholder = empty.blocks[0]
    assert isinstance(placeholder, TextBlock) and placeholder.text == ""


def test_render_for_summary_skips_thinking():
    from svtagent.types import RawBlock, ToolUseBlock
    msgs = [
        Message.user("任务"),
        Message("assistant", [RawBlock({"type": "thinking", "x": 1}), ToolUseBlock("c1", "read_file", {"path": "a"})]),
    ]
    text = render_for_summary(msgs)
    assert "thinking" not in text
    assert "read_file" in text and "任务" in text


# ---------------------------------------------------------------- 集成


def test_auto_compaction_full_flow(tmp_path):
    model = FakeModel([
        # 第 1 轮：低用量工具调用
        tool_call_response(("glob", {"pattern": "*.txt"}), input_tokens=1_000),
        # 第 2 轮：input_tokens 超阈值（默认 160k * 0.8 = 128k）→ 触发压缩
        tool_call_response(("glob", {"pattern": "*.md"}), input_tokens=200_000),
        # 第 3 轮请求被压缩器占用
        text_response("要点：用户在做冒烟测试；已两次 glob；未完成事项：汇报结果。"),
        # 第 4 轮：压缩后的最终回答
        text_response("done"),
    ])
    agent = make_agent(model, tmp_path, keep_recent=2)

    seen = []
    agent.on("*", lambda e: seen.append(e.type))
    result = asyncio.run(agent.run("做个测试"))

    assert result.text == "done"
    assert "compact_start" in seen and "compact_end" in seen
    # 压缩后历史：[摘要并入的 user] + [assistant(glob) 原文保留] + [tool_result] + [最终 assistant]
    assert len(agent.messages) == 4
    first = agent.messages[0].text
    assert "<compaction-context>" in first
    assert "未完成事项" in first          # 压缩笔记内容
    assert agent.messages[1].blocks[0].name == "glob"  # 最近一轮 assistant 原文保留

    # 事件顺序：第 2 轮触发压缩后才执行其工具调用
    assert seen.index("compact_start") < seen.index("run_end")


def test_compaction_record_replayed_from_session(tmp_path):
    session = Session.create(tmp_path, "c1")
    model = FakeModel([
        tool_call_response(("glob", {"pattern": "*"}), input_tokens=1_000),
        tool_call_response(("glob", {"pattern": "*.md"}), input_tokens=200_000),
        text_response("压缩笔记内容"),
        text_response("done"),
    ])
    agent = make_agent(model, tmp_path, session=session, keep_recent=2)
    asyncio.run(agent.run("x"))

    reloaded = Session.resume(session.path).load()
    assert [m.text[:30] for m in reloaded] == [m.text[:30] for m in agent.messages]
    assert any("<compaction-context>" in m.text for m in reloaded)


@pytest.mark.parametrize("overflow", [False, True])
def test_compaction_includes_boundary_results_and_images(tmp_path, overflow):
    """默认自动压缩及超限重试都必须保留切点处的整批证据。"""
    from svtagent import ContextOverflowError, ToolResultBlock, ToolUseBlock, tool

    @tool(risk="read_only")
    async def fetch(index: int) -> ToolResult:
        return ToolResult("", f"fact-{index}", images=[f"proof-{index}.png"])

    class Model(FakeModel):
        rejected = False

        async def complete(self, messages, tools, **kwargs):
            if overflow and len(self.calls) == 1 and not self.rejected:
                self.rejected = True
                raise ContextOverflowError("context length exceeded")
            return await super().complete(messages, tools, **kwargs)

    script = [tool_call_response(("fetch", {"index": 0}), ("fetch", {"index": 1}))]
    if not overflow:
        # 第五轮共 10 条消息，默认保留 8 条时切点落在首批工具结果。
        script.extend(tool_call_response(("fetch", {"index": i}),
                                         input_tokens=129_000 if i == 5 else 10)
                      for i in range(2, 6))
    model = Model([*script, text_response("summary"), text_response("done")])
    session = Session.create(tmp_path)
    agent = make_agent(model, tmp_path, tools=[fetch], session=session,
                       **({"keep_recent": 1} if overflow else {}))
    assert asyncio.run(agent.run("task")).text == "done"
    summary_input = model.calls[-2]["messages"][0].text
    assert "fact-0" in summary_input and "fact-1" in summary_input
    assert "proof-0.png" in summary_input and "proof-1.png" in summary_input
    restored = session.load()
    assert restored == agent.messages
    calls = [b.id for m in restored for b in m.blocks if isinstance(b, ToolUseBlock)]
    results = [b for m in restored for b in m.blocks if isinstance(b, ToolResultBlock)]
    assert calls == [b.call_id for b in results]
    expected = [] if overflow else [f"fact-{i}" for i in range(2, 6)]
    assert [b.content for b in results] == expected


def test_manual_compact_merges_summary_into_kept(tmp_path):
    model = FakeModel([text_response("这是笔记。")])
    agent = make_agent(model, tmp_path, keep_recent=2)
    agent.messages = [
        Message.user("任务A：整理文件"),
        Message.assistant("已整理 3 个文件"),
        Message.user("任务B：写报告"),
    ]
    did = asyncio.run(agent.compact())

    assert did is True
    assert len(agent.messages) == 1
    text = agent.messages[0].text
    assert "<compaction-context>" in text and "这是笔记" in text and "任务B" in text

    # 再次压缩：已经没有可压缩内容
    model2 = FakeModel([])
    agent2 = make_agent(model2, tmp_path)
    agent2.messages = list(agent.messages)
    assert asyncio.run(agent2.compact()) is False


def test_auto_compact_disabled_skips_compaction(tmp_path):
    model = FakeModel([
        tool_call_response(("glob", {"pattern": "*"}), input_tokens=200_000),
        text_response("压缩笔记"),
        text_response("done"),
    ])
    agent = make_agent(model, tmp_path, auto_compact=False)  # 关闭自动压缩
    seen = []
    agent.on("*", lambda e: seen.append(e.type))
    asyncio.run(agent.run("x"))
    assert "compact_start" not in seen


# ---------------------------------------------------------------- 空 text 块（审查 R2-2）


def test_compaction_leaves_no_empty_text_blocks(tmp_path):
    """压缩后历史不得含空 TextBlock；Anthropic wire 不得含空 text 块。

    切点落在纯工具结果上时，摘要消息要能直接发送给 Anthropic。"""
    from svtagent import tool
    from svtagent.model.anthropic import AnthropicModel
    from svtagent.types import TextBlock

    @tool(name="probe", parallel_safe=True, risk="read_only")
    async def probe(x: str) -> str:
        """探测。

        Args:
            x: 任意。
        """
        return "r"

    script = [tool_call_response(("probe", {"x": str(i)}),
                                 input_tokens=130_000 if i == 5 else 20_000)
              for i in range(6)]
    script += [text_response("【摘要笔记】", input_tokens=100),
               text_response("最终回答", input_tokens=100)]
    agent = make_agent(FakeModel(script), tmp_path)   # 默认阈值：累计 230k 触发压缩
    result = asyncio.run(agent.run("任务"))

    assert result.stop_reason == "end_turn"
    assert agent.messages[0].blocks[0].text.startswith("<compaction-context>")  # 压缩确实发生
    for m in agent.messages:
        for b in m.blocks:
            assert not (isinstance(b, TextBlock) and b.text == ""), \
                f"历史含空 TextBlock（{m.role}）"
    wire = AnthropicModel("m", api_key="dummy-for-wire-only")._api_messages(agent.messages)
    for msg in wire:
        for blk in msg["content"]:
            assert blk.get("type") != "text" or blk.get("text") != ""


# ---------------------------------------------------------------- B-5

def test_compaction_keeps_pending_tool_use_keep_recent_1(tmp_path):
    """keep_recent=1：自动压缩发生在「assistant(tool_use) 已入历史、结果未
    回喂」之间——切分不得越过待执行的调用，否则回喂结果成孤儿且
    sanitize_history 修不了（此前 compact_end old=4 kept=0、孤儿 tool_result）。"""
    import asyncio

    from svtagent import Agent, FakeModel, text_response, tool_call_response
    from svtagent.types import Message, ToolResultBlock, ToolUseBlock

    wd = tmp_path / "wd"
    wd.mkdir()
    model = FakeModel([
        tool_call_response(("read_file", {"path": "a.txt"}), input_tokens=10_000),
        text_response("- 要点笔记"),                     # 压缩器摘要
        text_response("压缩后继续"),
    ])
    agent = Agent(model, tools=[], workdir=wd, permission_mode="allow_all",
                  auto_compact=True, context_limit=100, compact_at=0.5)
    agent.keep_recent = 1
    agent.messages = [
        Message.user("旧任务"),
        Message.assistant("旧结论"),
        Message.user("继续"),
        Message.assistant("好"),
    ]
    got = []
    agent.on("compact_end", lambda ev: got.append(ev.data))
    result = asyncio.run(agent.run("跑"))
    assert got, "压缩未触发"
    ce = got[0]
    assert ce["kept"] >= 1, f"待执行调用被压掉: {ce}"
    # pending assistant 原样保留在 kept 里（摘要单独成一条 user 消息前置）
    assert any(isinstance(b, ToolUseBlock) for m in agent.messages
               if not isinstance(m.content, str) for b in m.content), "pending tool_use 被压掉"
    trs = [b for m in agent.messages if not isinstance(m.content, str)
           for b in m.content if isinstance(b, ToolResultBlock)]
    tus = [b for m in agent.messages if not isinstance(m.content, str)
           for b in m.content if isinstance(b, ToolUseBlock)]
    assert len(trs) == len(tus) == 1, f"配对不完整: use={len(tus)} result={len(trs)}"
    assert result.stop_reason == "end_turn"


def test_compaction_usage_counted_in_run_usage_and_budget(tmp_path):
    """只有计入摘要的输入和输出后才达到上限，待执行工具应被拦下。"""
    model = FakeModel([
        tool_call_response(("read_file", {"path": "a.txt"}), input_tokens=1000, output_tokens=100),
        text_response("摘要内容", input_tokens=500, output_tokens=10),
        text_response("压缩后继续"),
    ])
    agent = make_agent(model, tmp_path, context_limit=100, keep_recent=1, max_budget_tokens=1610)
    result = asyncio.run(agent.run("跑"))
    assert result.usage.input_tokens == 1500
    assert result.usage.output_tokens == 110
    assert result.stop_reason == "budget_exceeded"
    assert len(model.calls) == 2


@pytest.mark.parametrize("reason", ["incomplete", "content_filter", "max_tokens", "", "tool_use"])
def test_compact_requires_complete_summary(tmp_path, reason):
    session = Session.create(tmp_path, "partial")
    session.append(Message.user("original"))
    session.append(Message.assistant("answer"))
    response = text_response("partial")
    response.stop_reason = reason
    agent = make_agent(FakeModel([response]), tmp_path, session=session, keep_recent=1)
    original = session.load()
    with pytest.raises(RuntimeError):
        asyncio.run(agent.compact(force=True))
    assert agent.messages == session.load() == original


@pytest.mark.parametrize("interference", ["run", "compact", "mutation"])
def test_compact_owns_history_until_commit(tmp_path, interference):
    from svtagent.agent import AgentBusyError

    async def scenario():
        ready, release = asyncio.Event(), asyncio.Event()

        class Slow(FakeModel):
            async def complete(self, *args, **kwargs):
                if not ready.is_set():
                    ready.set()
                    await release.wait()
                return text_response("summary")

        agent = make_agent(Slow([]), tmp_path, keep_recent=1)
        agent.messages = [Message.user("old"), Message.assistant("reply")]
        task = asyncio.create_task(agent.compact(force=True))
        await ready.wait()
        try:
            if interference == "mutation":
                agent.messages.append(Message.user("new"))
            else:
                with pytest.raises(AgentBusyError):
                    await (agent.run("new") if interference == "run" else agent.compact(force=True))
        finally:
            release.set()
            if interference == "mutation":
                with pytest.raises(RuntimeError):
                    await task
                assert agent.messages[-1] == Message.user("new")
            else:
                assert await task
        assert (await agent.run("next")).stop_reason == "end_turn"

    asyncio.run(scenario())


@pytest.mark.parametrize("damage", [False, True])
def test_pending_batch_survives_compact_attempt(tmp_path, damage):
    from svtagent import tool
    from svtagent.agent import AgentBusyError
    from svtagent.permissions import Allow, Suspend
    from svtagent.types import ToolResultBlock

    seen = []

    @tool
    def ping():
        seen.append(1)
        return "ok"

    session = Session.create(tmp_path, "pending")
    model = FakeModel([tool_call_response(("ping", {}), ("ping", {})), text_response("ok")])
    agent = make_agent(model, tmp_path, tools=[ping], keep_recent=1, session=session,
                       permission_hook=lambda *_: Suspend())
    assert asyncio.run(agent.run("task")).stop_reason == "suspended"
    if damage:
        agent.messages.pop(-2)
        with pytest.raises(RuntimeError):
            asyncio.run(agent.resume(Allow()))
        assert not seen and agent.is_suspended
        return
    with pytest.raises(AgentBusyError):
        asyncio.run(agent.compact(force=True))
    assert asyncio.run(agent.resume(Allow())).stop_reason == "end_turn"
    assert seen == [1]
    assert len([b for m in session.load() for b in m.blocks if isinstance(b, ToolResultBlock)]) == 2


def test_auto_compact_charges_only_current_request(tmp_path):
    from svtagent import tool

    @tool
    def ping():
        return "ok"

    def step():
        return tool_call_response(("ping", {}), input_tokens=1000)

    model = FakeModel([
        step(), text_response("first", input_tokens=50, output_tokens=2),
        step(), text_response("second", input_tokens=60, output_tokens=3),
        text_response("done"), text_response("manual", input_tokens=200),
        step(), text_response("next", input_tokens=20), text_response("done"),
    ])
    agent = make_agent(model, tmp_path, tools=[ping], context_limit=100, keep_recent=1)
    first = asyncio.run(agent.run("go", max_budget_tokens=2120))
    assert first.usage.input_tokens == 2110 and first.usage.output_tokens == 5
    assert first.stop_reason == "end_turn"
    assert asyncio.run(agent.compact(force=True))
    second = asyncio.run(agent.run("next"))
    assert second.usage.input_tokens == 1020 and second.usage.output_tokens == 0


@pytest.mark.parametrize("incomplete", [True, False])
@pytest.mark.parametrize("budget", [100, 200])
def test_overflow_summary_usage_before_retry(tmp_path, incomplete, budget):
    from svtagent.model.retry import ContextOverflowError

    class Overflow(FakeModel):
        first = True

        async def complete(self, *args, **kwargs):
            if self.first:
                self.first = False
                raise ContextOverflowError("context length exceeded")
            return await super().complete(*args, **kwargs)

    summary = text_response("summary", input_tokens=120, output_tokens=3)
    if incomplete:
        summary.stop_reason = "incomplete"
    model = Overflow([summary, text_response("done", input_tokens=10)])
    agent = make_agent(model, tmp_path, keep_recent=1, max_budget_tokens=budget)
    agent.messages = [Message.user("early"), Message.assistant("old")]
    result = asyncio.run(agent.run("go"))
    assert result.usage.output_tokens == 3
    assert result.usage.input_tokens == (120 if budget == 100 else 130)
    assert result.stop_reason == ("budget_exceeded" if budget == 100 else "end_turn")
    assert len(model.calls) == (1 if budget == 100 else 2)


def test_exhausted_budget_does_not_start_extra_summary(tmp_path):
    model = FakeModel([
        tool_call_response(("ping", {}), input_tokens=1000),
        text_response("unnecessary", input_tokens=90),
    ])
    agent = make_agent(model, tmp_path, keep_recent=1, context_limit=100)
    result = asyncio.run(agent.run("start", max_budget_tokens=1000))
    assert result.stop_reason == "budget_exceeded"
    assert result.usage.input_tokens == 1000
    assert len(model.calls) == 1


def test_early_run_error_does_not_report_previous_summary_usage(tmp_path):
    from pydantic import BaseModel

    from svtagent import Usage, tool

    @tool
    def final_answer():
        return "ok"

    model = FakeModel([tool_call_response(("ping", {}), input_tokens=1000),
                       text_response("summary", input_tokens=120, output_tokens=10)])
    agent = make_agent(model, tmp_path, tools=[final_answer], keep_recent=1, context_limit=100)
    ends = []
    agent.on("run_end", lambda ev: ends.append(ev.data["result"]))
    assert asyncio.run(agent.run("go", max_budget_tokens=1100)).stop_reason == "budget_exceeded"
    with pytest.raises(ValueError, match="final_answer"):
        asyncio.run(agent.run("next", output_schema=BaseModel))
    assert ends[-1].usage == Usage() and ends[-1].turns == 0


def test_overflow_after_deadline_skips_summary(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from svtagent.model.retry import ContextOverflowError

    clock = [0]
    monkeypatch.setattr("svtagent.agent.time", SimpleNamespace(monotonic=lambda: clock[0]))

    class Overflow(FakeModel):
        async def complete(self, *args, **kwargs):
            if not clock[0]:
                clock[0] += 2
                raise ContextOverflowError("context length exceeded")
            return await super().complete(*args, **kwargs)

    model = Overflow([text_response("summary", input_tokens=100)])
    agent = make_agent(model, tmp_path, keep_recent=1, run_timeout=1)
    agent.messages = [Message.user("early"), Message.assistant("old")]
    result = asyncio.run(agent.run("go"))
    assert result.stop_reason == "timeout" and not model.calls
