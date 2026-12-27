"""测试辅助：FakeModel 脚本化回放，无需网络与 API key。

也可用于用户自己的 eval：把预期的模型响应按顺序排好，断言工具调用与最终输出。
"""
from __future__ import annotations

from collections.abc import Sequence

from .model.base import Model
from .types import (
    Block,
    Message,
    ModelResponse,
    TextBlock,
    ToolCall,
    ToolUseBlock,
    Usage,
)

_CALL_ID_SEQ = [0]


def _unique_call_id() -> str:
    _CALL_ID_SEQ[0] += 1
    return f"call_{_CALL_ID_SEQ[0]:05d}"


class FakeModel(Model):
    name = "fake"

    def __init__(self, responses: Sequence[ModelResponse], *,
                 stream_text: bool = False,
                 stream_thinking: bool = False,
                 closable: bool = False) -> None:
        self.responses = list(responses)
        # 可选流式回放（边界事件测试用）：先 thinking 后 text，与真实适配器顺序一致
        self.stream_text = stream_text
        self.stream_thinking = stream_thinking
        # FX-3（2026-11-29 E2E 计划）：替身保真度。此前 aclose 继承基类的空
        # 操作——「关闭」之后请求照常成功，客户端生命周期在测试里不存在，
        # 审批挂起关闭模型客户端的回归（0.8.0）因此漏网。closable=True 时
        # aclose 置 closed，此后 complete() 拒绝服务（与真实 SDK 同文）。
        # 凡是场景含「挂起 → 审批 → 续跑」的测试都应开启。
        self.closable = closable
        self.closed = False
        self.calls: list[dict] = []

    async def aclose(self) -> None:
        """模拟真实客户端的确定性释放（覆写基类空操作）。

        closable=False（默认）保持旧的空操作语义，既有用例零影响；
        closable=True 置 closed，此后 complete() 拒绝服务。可重复调用。"""
        if self.closable:
            self.closed = True

    async def complete(self, messages, tools, *, system=None, on_delta=None,
                       on_thinking=None, opts=None,
                       dynamic_system=None) -> ModelResponse:
        if self.closed:   # FX-3：已关闭的客户端不能再发请求（与真实 SDK 行为一致）
            raise RuntimeError("Cannot send a request, as the client has been closed.")
        self.calls.append({"messages": list(messages), "tools": list(tools),
                           "system": system, "dynamic_system": dynamic_system})
        if not self.responses:
            raise AssertionError("FakeModel 回放脚本已用尽（模型被请求了比预期更多的轮次）")
        resp = self.responses.pop(0)
        if self.stream_thinking and on_thinking is not None and resp.thinking:
            on_thinking(resp.thinking)
        if self.stream_text and on_delta is not None and resp.text:
            on_delta(resp.text)
        return resp


def text_response(text: str, *, thinking: str = "",
                  input_tokens: int = 0, output_tokens: int = 0) -> ModelResponse:
    """构造一轮纯文本回复。thinking 传推理文本（配合 FakeModel stream_thinking 测边界事件）。"""
    return ModelResponse(
        message=Message.assistant(text),
        text=text,
        stop_reason="end_turn",
        usage=Usage(input_tokens, output_tokens),
        thinking=thinking,
    )


def tool_call_response(
    *calls: tuple[str, dict] | ToolCall,
    text: str = "",
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> ModelResponse:
    """构造一轮工具调用回复。calls 传 (name, input) 元组或 ToolCall。"""
    prepared: list[ToolCall] = [
        c if isinstance(c, ToolCall) else ToolCall(
            _unique_call_id(), c[0], c[1])   # D-6：全局唯一（判分按 id 配对的兜底）
        for i, c in enumerate(calls, 1)
    ]
    blocks: list[Block] = []
    if text:
        blocks.append(TextBlock(text))
    for c in prepared:
        blocks.append(ToolUseBlock(c.id, c.name, c.input))
    return ModelResponse(
        message=Message("assistant", blocks or [TextBlock("")]),
        text=text,
        tool_calls=prepared,
        stop_reason="tool_use",
        usage=Usage(input_tokens, output_tokens),
    )
