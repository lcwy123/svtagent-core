"""流式边界事件测试（0.4.1）：turn_start / text_start / text_end 序列、
思考聚合兜底、多轮配对。事件契约受 semver 保护（新增类型非破坏）。"""
import asyncio

import pytest

from svtagent import Agent, FakeModel, default_tools, text_response, tool_call_response
from svtagent.events import Event


def make_agent(model, tmp_path, **kw):
    tools = kw.pop("tools", None) or default_tools(workdir=tmp_path)
    kw.setdefault("permission_mode", "allow_all")
    return Agent(model, tools, workdir=tmp_path, **kw)


def _types(agent, task):
    seen: list[str] = []
    agent.on("*", lambda e: seen.append(e.type))
    asyncio.run(agent.run(task))
    return seen


def test_streaming_boundaries_order(tmp_path):
    """流式 thinking + 流式 text：turn_start → thinking_delta → text_start →
    text_delta → text_end → run_end；聚合兜底 thinking 被抑制。"""
    model = FakeModel(
        [text_response("你好", thinking="推理一下", input_tokens=10, output_tokens=5)],
        stream_text=True, stream_thinking=True,
    )
    agent = make_agent(model, tmp_path)
    types = _types(agent, "在吗")
    assert types[0] == "run_start"
    assert types[1] == "turn_start"
    i_think = types.index("thinking_delta")
    i_start = types.index("text_start")
    i_delta = types.index("text_delta")
    i_end = types.index("text_end")
    assert i_think < i_start < i_delta < i_end   # 思考先于正文；边界闭合
    assert "thinking" not in types               # 已流式，聚合兜底被抑制
    assert types[-1] == "run_end"


def test_thinking_aggregate_fallback(tmp_path):
    """未流式：thinking 聚合补发一次，无 thinking_delta；无边界事件（非流式路径）。"""
    model = FakeModel([text_response("答案", thinking="推理", input_tokens=1, output_tokens=1)])
    agent = make_agent(model, tmp_path)
    types = _types(agent, "在吗")
    assert types.count("thinking") == 1
    assert "thinking_delta" not in types
    assert "text_start" not in types and "text_end" not in types
    assert "text_delta" not in types


def test_turn_start_end_pairs_multi_turn(tmp_path):
    """多轮：每轮 turn_start（含工具轮与收尾轮）；turn_end 只在继续的轮发。"""
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    model = FakeModel([
        tool_call_response(("read_file", {"path": "a.txt"})),
        text_response("完成"),
    ])
    agent = make_agent(model, tmp_path)
    types = _types(agent, "读一下 a.txt")
    assert types.count("turn_start") == 2
    assert types.count("turn_end") == 1
    assert types.index("turn_start") < types.index("tool_call")


def test_text_end_emitted_when_completion_fails_midstream(tmp_path):
    """text_start 已发后补全中途失败：text_end 仍必须补发（边界必须闭合）。

    流式进行到一半断掉（网络中断、重试耗尽）时，harness 靠 text_end 收口
    一条助手消息的渲染边界；缺发会让边界一直悬着直到 run_end 才兜底。
    """
    class MidstreamFailure(FakeModel):
        async def complete(self, messages, tools, *, system=None, on_delta=None,
                           on_thinking=None, opts=None, dynamic_system=None):
            if on_delta is not None:
                on_delta("半截")  # 已开流：text_start / text_delta 均已下发
            raise ConnectionError("流中断")

    agent = make_agent(MidstreamFailure([]), tmp_path, max_retries=0)
    seen: list[str] = []
    agent.on("*", lambda e: seen.append(e.type))
    with pytest.raises(ConnectionError):
        asyncio.run(agent.run("任务"))
    assert "text_start" in seen
    assert seen.index("text_delta") < seen.index("text_end") < seen.index("error")


def test_retry_reopens_stream_boundary(tmp_path):
    """瞬时错误重试：失败尝试已下发的增量先以 text_end 闭合，重试成功的
    首个增量重新 text_start——半截输出不与重试输出拼成一条（审查 R2-4）。

    此前边界归 _run_loop 管理，而瞬时错误的重试发生在 _complete 内部：
    失败尝试的增量与重试输出之间没有边界事件，前端按 text_start/text_end
    划界会把两段拼成一条消息（实测复现）。"""
    from svtagent.types import Message, ModelResponse

    class FlakyThenOk(FakeModel):
        def __init__(self):
            super().__init__([])
            self.n = 0

        async def complete(self, messages, tools, *, system=None, on_delta=None,
                           on_thinking=None, opts=None, dynamic_system=None):
            self.n += 1
            if self.n == 1:
                if on_delta is not None:
                    on_delta("半截输出")
                raise ConnectionError("流中断")
            if on_delta is not None:
                on_delta("重试后的完整回答")
            return ModelResponse(
                message=Message.assistant("重试后的完整回答"),
                text="重试后的完整回答", stop_reason="end_turn",
            )

    agent = make_agent(FlakyThenOk(), tmp_path, retry_base_delay=0.01)
    seen: list[str] = []
    agent.on("*", lambda e: seen.append(e.type))
    result = asyncio.run(agent.run("任务"))

    assert result.text == "重试后的完整回答"
    seq = [t for t in seen
           if t in ("text_start", "text_delta", "text_end", "model_retry")]
    assert seq == ["text_start", "text_delta", "text_end", "model_retry",
                   "text_start", "text_delta", "text_end"]


@pytest.mark.parametrize("retry", ["aggregate", "empty", "stream"])
def test_retry_uses_only_successful_attempt_to_decide_aggregate(tmp_path, retry):
    class Flaky(FakeModel):
        first = True

        async def complete(self, messages, tools, *, on_delta=None, on_thinking=None, **kwargs):
            assert on_delta is not None and on_thinking is not None
            if self.first:
                self.first = False
                on_thinking("first thought")
                on_delta("partial")
                raise ConnectionError("stream stopped")
            if retry != "aggregate":
                on_thinking("second thought" if retry == "stream" else "")
                on_delta("final" if retry == "stream" else "")
            return text_response("final", thinking="second thought")

    agent = Agent(Flaky([]), [], workdir=tmp_path, retry_base_delay=0)
    events: list[Event] = []
    agent.on("*", events.append)
    assert asyncio.run(agent.run("task")).text == "final"
    endings = [e.data for e in events if e.type == "text_end"]
    assert endings == [{"interrupted": True}] + ([{}] if retry == "stream" else [])
    after = events[next(i for i, e in enumerate(events) if e.type == "model_retry") + 1:]
    assert [e.data["text"] for e in after if e.type in ("text", "text_delta")] == ["final"]
    assert [e.data["text"] for e in after if e.type in ("thinking", "thinking_delta")] == ["second thought"]
