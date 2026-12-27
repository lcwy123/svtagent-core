"""上下文超限兜底与模型窗口（审查 R3-5）。

长会话在压缩阈值之前撞上 provider 上下文上限（HTTP 400 + 文案）时，
循环先清除/压缩再重试本轮（至多 2 次），而不是让整个 run 报废；
Agent 未显式传 context_limit 时以模型声明的窗口为准。
"""
import asyncio

from svtagent import Agent, FakeModel, Message, text_response
from svtagent.model.anthropic import AnthropicModel
from svtagent.model.retry import ContextOverflowError, is_context_overflow
from svtagent.types import ToolResultBlock


class _FakeOverflow(Exception):
    """模拟 provider 的上下文超限错误（HTTP 400 + 文案特征）。"""

    status_code = 400

    def __str__(self):
        return "This model's maximum context length is 200000 tokens"


class OverflowThenSummaryThenOk(FakeModel):
    def __init__(self):
        super().__init__([])
        self.n = 0

    async def complete(self, messages, tools, *, system=None, on_delta=None,
                       on_thinking=None, opts=None, dynamic_system=None):
        self.n += 1
        if self.n == 1:
            raise _FakeOverflow()
        if self.n == 2:
            return text_response("要点：旧任务做了一半；剩余事项见新任务。")  # 压缩器的摘要
        return text_response("压缩后继续完成")


def test_is_context_overflow_detection():
    assert is_context_overflow(_FakeOverflow())
    assert not is_context_overflow(RuntimeError("maximum context length"))  # 无 status_code
    class OtherBadRequest(Exception):
        status_code = 400

    assert not is_context_overflow(OtherBadRequest("unknown parameter"))
    assert not is_context_overflow(ValueError("x"))


def test_context_limit_from_model_window(tmp_path):
    class TinyWindow(FakeModel):
        context_window = 100

    assert Agent(TinyWindow([]), tools=[], workdir=tmp_path).context_limit == 100
    assert Agent(FakeModel([]), tools=[], workdir=tmp_path,
                 context_limit=5000).context_limit == 5000
    assert Agent(FakeModel([]), tools=[], workdir=tmp_path).context_limit == 160_000
    assert AnthropicModel("m", api_key="x", context_window=50_000).context_window == 50_000


def test_overflow_triggers_compaction_and_retry(tmp_path):
    model = OverflowThenSummaryThenOk()
    agent = Agent(model, tools=[], workdir=tmp_path, permission_mode="allow_all",
                  keep_recent=2)
    big = "x" * 5000
    agent.messages = [
        Message.user("旧任务：整理台账"),
        Message.assistant("旧回答"),
        Message("user", [ToolResultBlock("c1", big)]),
    ]
    events = []
    agent.on("*", lambda e: events.append(e.type))
    result = asyncio.run(agent.run("新任务：继续"))

    assert result.stop_reason == "end_turn"
    assert result.text == "压缩后继续完成"
    assert "context_overflow" in events            # 新事件已发
    assert agent.messages[0].text.startswith("<compaction-context>")  # 压缩确实发生
    # 压缩后历史里不再有 5000 字的原始结果（被清除/压缩掉了）
    assert all(
        len(getattr(b, "content", "")) < 5000
        for m in agent.messages if not isinstance(m.content, str)
        for b in m.blocks
    )


def test_overflow_gives_up_after_two_retries(tmp_path):
    class AlwaysOverflow(FakeModel):
        async def complete(self, messages, tools, *, system=None, on_delta=None,
                           on_thinking=None, opts=None, dynamic_system=None):
            raise _FakeOverflow()

    agent = Agent(AlwaysOverflow([]), tools=[], workdir=tmp_path, keep_recent=2)
    agent.messages = [Message.user("旧任务"), Message.assistant("旧回答")]
    events = []
    agent.on("*", lambda e: events.append(e.type))
    try:
        asyncio.run(agent.run("继续"))
        raise AssertionError("应当最终抛出")
    except ContextOverflowError:
        pass
    assert events.count("context_overflow") == 2   # 重试 2 次后放弃
