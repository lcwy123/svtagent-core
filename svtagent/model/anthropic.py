"""Anthropic 官方 SDK 适配（Messages API，流式 + prompt cache + preserved thinking）。

要点：
- thinking 块用 RawBlock 原样回传（preserved thinking 要求）；
- 双 cache_control 断点做增量缓存：system 末尾缓存「system + tools」静态前缀，
  最后一条消息末块再挂一个，把覆盖推进到整个对话前缀（长会话输入成本降约 85-90%）；
- eager_input_streaming 开启：大工具入参边生成边流式下发。
"""
from __future__ import annotations

from collections.abc import Sequence

from ..lifecycle import DiagnosticLogger
from ..tools.base import Tool
from ..types import (
    Block,
    ImageBlock,
    Message,
    ModelResponse,
    RawBlock,
    TextBlock,
    ToolCall,
    ToolUseBlock,
    Usage,
)
from .base import Model, TextDelta, budgeted_messages, load_image, parse_tool_arguments

_logger = DiagnosticLogger(__name__)


class AnthropicModel(Model):
    name = "anthropic"
    api = "messages"

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        auth_token: str | None = None,  # 显式 Bearer 凭证
        base_url: str | None = None,
        max_tokens: int = 8192,
        context_window: int | None = None,  # 模型上下文窗口（token）；Agent 未显式传 context_limit 时以此为读数上限
        thinking: str | None = None,  # "adaptive" | "enabled" | None（None = 不发送）
        thinking_budget: int | None = None,  # 给定时 thinking 以 {"type":"enabled","budget_tokens":N} 发送
        timeout: float | None = None,  # 单请求超时秒（C-7：此前无入口，只能吃 SDK 默认 10 分钟）
        temperature: float | None = None,  # MG-D：0–1；None 不发送（Anthropic 缺省 1.0）
        top_p: float | None = None,  # MG-D：0–1；None 不发送
    ) -> None:
        if (api_key is None) == (auth_token is None):
            raise ValueError("api_key 与 auth_token 必须且只能传其一")
        try:
            from anthropic import AsyncAnthropic
        except ImportError as e:  # pragma: no cover
            raise ImportError("使用 AnthropicModel 需安装: pip install anthropic") from e
        # max_retries=0：SDK 自带重试关闭，重试策略（含 Retry-After）统一由 Agent._complete 负责，
        # 避免双层重试复合（SDK 2 次 × 框架 4 次 = 最坏十几个请求、退避叠加）
        client_kwargs: dict = {"max_retries": 0}
        if timeout is not None:
            client_kwargs["timeout"] = timeout
        self.client = AsyncAnthropic(
            api_key=api_key, auth_token=auth_token, base_url=base_url, **client_kwargs
        )
        self.model = model
        self.max_tokens = max_tokens
        self.context_window = context_window
        self.thinking = thinking
        self.thinking_budget = thinking_budget
        self.temperature = temperature
        self.top_p = top_p

    # ---- 内部格式 -> Anthropic wire 格式 ----

    async def aclose(self) -> None:
        """关闭底层 HTTP 客户端（C-6 契约：可重复调用、惰性重建无、幂等）。"""
        try:
            await self.client.close()
        except Exception as exc:
            _logger.debug("关闭 Anthropic 客户端失败", exc_info=exc)

    def _blocks(self, m: Message) -> list[dict]:
        out: list[dict] = []
        for b in m.blocks:
            if isinstance(b, TextBlock):
                if not b.text:
                    continue  # 空 text 块 Anthropic 400 拒收（压缩占位/空回复等历史产物）
                out.append({"type": "text", "text": b.text})
            elif isinstance(b, ToolUseBlock):
                out.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
            elif isinstance(b, RawBlock):
                if b.source not in ("", "anthropic"):
                    continue  # C-3：异 provider 的原样块（如 openai reasoning）对端不认，丢弃
                out.append(b.data)
            elif isinstance(b, ImageBlock):
                img = load_image(b.path)
                if isinstance(img, str):  # 降级占位文本
                    out.append({"type": "text", "text": img})
                else:
                    mime, b64 = img
                    out.append({
                        "type": "image",
                        "source": {"type": "base64", "media_type": mime, "data": b64},
                    })
            else:  # ToolResultBlock
                content_text = b.content or "(空结果)"   # C-3：嵌套层空文本 Anthropic 400 拒收
                block: dict = {
                    "type": "tool_result",
                    "tool_use_id": b.call_id,
                    "content": [{"type": "text", "text": content_text}],
                }
                if b.is_error:
                    block["is_error"] = True
                out.append(block)
        return out

    def _tools(self, tools: Sequence[Tool]) -> list[dict]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.parameters,
                "eager_input_streaming": True,
            }
            for t in tools
        ]

    def _api_messages(self, messages: Sequence[Message]) -> list[dict]:
        """相邻同角色消息合并为一条。

        Anthropic 要求 user/assistant 严格交替；中止修复（max_turns/预算
        掐断后补的合成 tool_result 在 user 消息里）与任务接续可能产生
        连续 user 消息，发送前在此归并，块顺序保持不变。
        """
        out: list[dict] = []
        for m in budgeted_messages(messages):
            blocks = self._blocks(m)
            if out and out[-1]["role"] == m.role:
                out[-1]["content"].extend(blocks)
            else:
                out.append({"role": m.role, "content": blocks})
        # 全部块被过滤的消息补占位：Anthropic 同样拒收空 content 数组
        for msg in out:
            if not msg["content"]:
                msg["content"] = [{"type": "text", "text": "[空消息]"}]
        return out

    # 支持 cache_control 的内容块类型（thinking 等原样往返块不支持）
    _CACHEABLE_BLOCK_TYPES = ("text", "image", "tool_result", "tool_use", "document")

    @staticmethod
    def _mark_cache_breakpoint(api_messages: list[dict]) -> bool:
        """在最后一条消息的末个可缓存块上挂 cache_control 断点（增量缓存）。

        system 上的断点只覆盖 tools+system 静态前缀；消息区没有断点时，
        长会话的全部历史每轮按原价重算。此断点把缓存覆盖推进到整个对话
        前缀（Claude Code 同款策略）：新增部分写一次（1.25×），之后每轮
        读回（0.1×），稳态输入成本降约 85-90%。断点总数 2 ≤ 上限 4。
        末块不可缓存（如纯 thinking 回合）时向前回退；全不可缓存返回 False。
        """
        if not api_messages:
            return False
        for block in reversed(api_messages[-1]["content"]):
            if block.get("type") in AnthropicModel._CACHEABLE_BLOCK_TYPES:
                block["cache_control"] = {"type": "ephemeral"}
                return True
        return False

    @staticmethod
    def _usage_from(msg) -> Usage:
        """Anthropic usage -> 框架 Usage。

        Anthropic 的 input_tokens 只计未命中缓存的部分；框架语义里
        input_tokens 是总输入（未命中 + 缓存读 + 缓存写），compaction
        阈值判据依赖这一点，否则长会话几乎全命中缓存时自动压缩永不触发。
        """
        u = getattr(msg, "usage", None)
        raw = getattr(u, "input_tokens", 0) or 0
        read = getattr(u, "cache_read_input_tokens", 0) or 0
        write = getattr(u, "cache_creation_input_tokens", 0) or 0
        return Usage(
            raw + read + write,
            getattr(u, "output_tokens", 0) or 0,
            cache_read_tokens=read,
            cache_write_tokens=write,
        )

    # ---- complete ----

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[Tool],
        *,
        system: str | None = None,
        on_delta: TextDelta | None = None,
        on_thinking: TextDelta | None = None,
        opts: dict | None = None,
        dynamic_system: str | None = None,
    ) -> ModelResponse:
        from ..authority import protect_sdk
        protect_sdk(self.client)
        api_messages = self._api_messages(messages)
        self._mark_cache_breakpoint(api_messages)
        opts = opts or {}
        thinking = opts.get("thinking", self.thinking)
        budget = opts.get("thinking_budget", self.thinking_budget)
        kwargs: dict = {
            "model": self.model,
            "max_tokens": min(self.max_tokens, opts.get("max_output_tokens", self.max_tokens)),
            "messages": api_messages,
            "tools": self._tools(tools),
        }
        if budget:
            kwargs["thinking"] = {"type": "enabled", "budget_tokens": budget}
        elif thinking:
            kwargs["thinking"] = {"type": thinking}
        # anthropic 2.x 的 stream 不接受采样关键字。仅在显式配置时通过
        # extra_body 传给支持这些字段的端点，保留 temperature=0。
        sampling = {k: v for k, v in (("temperature", self.temperature), ("top_p", self.top_p))
                    if v is not None}
        if sampling:
            kwargs["extra_body"] = sampling
        if system:
            # 双块增量缓存：静态块独占 cache_control 断点（tools+静态 system
            # 前缀逐轮命中），动态尾块其后追加且不挂断点——动态内容（当次
            # 时间/操作者身份）每轮变化也不会打穿前缀缓存。动态块跟随静态
            # 块之后计一次写价，体积小（数百 token）可忽略。
            system_blocks = [{"type": "text", "text": system,
                              "cache_control": {"type": "ephemeral"}}]
            if dynamic_system:
                system_blocks.append({"type": "text", "text": dynamic_system})
            kwargs["system"] = system_blocks

        # 走原始事件流（text_stream 只有正文）：thinking delta 也往下发
        # SDK 会容错解析截断的 JSON。保留每个工具块的原始增量和结束边界。
        inputs: dict[int, list[str]] = {}
        next_index = 0
        active: int | None = None
        ended = invalid = malformed_stream = False
        reason = ""
        async with self.client.messages.stream(**kwargs) as stream:
            async for event in stream:
                if ended:
                    malformed_stream = True
                if event.type == "message_stop":
                    ended = True
                elif event.type == "message_delta":
                    stop = event.delta.stop_reason
                    malformed_stream |= active is not None or bool(stop and reason and stop != reason)
                    reason = stop or reason
                elif event.type == "content_block_start":
                    malformed_stream |= active is not None or event.index != next_index or bool(reason)
                    active = event.index
                    next_index += 1
                    if event.content_block.type == "tool_use":
                        inputs[event.index] = []
                elif event.type == "content_block_stop":
                    malformed_stream |= active is None or event.index != active or bool(reason)
                    active = None
                if event.type != "content_block_delta":
                    continue
                malformed_stream |= active is None or event.index != active or bool(reason)
                d = event.delta
                if d.type == "input_json_delta":
                    if event.index not in inputs:
                        invalid = True
                    else:
                        inputs[event.index].append(d.partial_json)
                elif d.type == "text_delta" and on_delta is not None:
                    on_delta(d.text)
                elif d.type == "thinking_delta" and on_thinking is not None:
                    on_thinking(d.thinking)
            msg = await stream.get_final_message()

        blocks: list[Block] = []
        calls: list[ToolCall] = []
        texts: list[str] = []
        for index, b in enumerate(msg.content):
            if b.type == "text":
                texts.append(b.text)
                blocks.append(TextBlock(b.text))
            elif b.type == "tool_use":
                parts = inputs.get(index)
                # 无参工具可以只有起始块中的显式 {}。
                data = parse_tool_arguments("".join(parts)) if parts else b.input
                if parts is None or not isinstance(data, dict):
                    invalid = True
                    data = {}
                blocks.append(ToolUseBlock(b.id, b.name, data))
                calls.append(ToolCall(b.id, b.name, data))
            else:
                # thinking / redacted_thinking / 其他 provider 块：原样往返
                raw = b.model_dump() if hasattr(b, "model_dump") else {"type": str(b.type)}
                blocks.append(RawBlock(raw, source="anthropic"))

        if (malformed_stream or not ended or not reason or reason != getattr(msg, "stop_reason", None)
                or active is not None or next_index != len(msg.content) or len(inputs) != len(calls)):
            reason = "incomplete"
        elif invalid:
            reason = "invalid_tool_arguments"
        elif bool(calls) != (reason == "tool_use") and reason in ("tool_use", "end_turn"):
            reason = "incomplete"
        counts = getattr(msg, "usage", None)
        return ModelResponse(
            message=Message("assistant", blocks),
            text="".join(texts),
            tool_calls=calls,
            stop_reason=reason,
            usage=self._usage_from(msg),
            usage_estimated=(getattr(counts, "input_tokens", None) is None
                             or getattr(counts, "output_tokens", None) is None),
        )
