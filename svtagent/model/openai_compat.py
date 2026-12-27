"""OpenAI Responses API 与 Chat Completions 适配器。

说明：
- 默认 api="responses"。仅支持 Chat Completions 的端点需要显式指定 api="chat"。
- Anthropic Messages 由 AnthropicModel 提供。
- 流式输出（含工具调用参数的增量累积）；
- 多模态默认开启（supports_images=True），模型不支持时显式传 False，
  ImageBlock 降级为占位文本而不是报错；
- provider 返回的 reasoning_content（深度思考内容）不回传、不落盘；
- 非法工具参数和供应商截断状态保留到主循环，整批不派发。
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Literal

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
    ToolResultBlock,
    ToolUseBlock,
    Usage,
    tool_batch_error,
)
from .base import Model, TextDelta, budgeted_messages, load_image, parse_tool_arguments

_logger = DiagnosticLogger(__name__)

DEFAULT_API: Literal["chat", "responses"] = "responses"


class _StreamUpstreamError(RuntimeError):
    """流中途/事件级 provider 错误的包装（C-2）：带上归一化 status_code，
    让 is_transient_model_error 按状态码正确判定瞬时性（裸 APIError 无
    status_code，类名也不在名单里——流中 error 帧此前永不重试）。"""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


_TRANSIENT_ERROR_CODES = {
    "server_error": 500, "internal_error": 500, "provider_error": 500,
    "rate_limit_exceeded": 429, "rate_limit_error": 429, "insufficient_quota": 429,
}


def _classify_event_error(code: str | None, detail: str) -> Exception:
    """Responses/chat 事件级错误 -> 带语义的异常（C-1/C-2）。"""
    code = (code or "").lower()
    if code == "context_length_exceeded" or "context" in code:
        from .retry import ContextOverflowError

        return ContextOverflowError(f"{detail}（上下文超限）")
    if code in _TRANSIENT_ERROR_CODES:
        return _StreamUpstreamError(f"{detail}", _TRANSIENT_ERROR_CODES[code])
    return RuntimeError(detail)

# provider finish_reason -> 框架归一化语义（与 Anthropic 适配器一致）
_FINISH_REASON_MAP = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "content_filter",
}


def _has_refusal(item) -> bool:
    return getattr(item, "type", None) == "refusal" or any(
        getattr(p, "type", None) == "refusal" for p in (getattr(item, "content", None) or [])
    )


class OpenAICompatModel(Model):
    name = "openai-compat"

    def __init__(
        self,
        model: str,
        *,
        api: Literal["chat", "responses"] = DEFAULT_API,
        api_key: str,
        base_url: str | None = None,
        max_tokens: int = 8192,
        context_window: int | None = None,  # 模型上下文窗口；OpenAI 线各家不一，未声明则 Agent 回落 160_000
        supports_images: bool = True,
        reasoning_effort: str | None = None,  # "low"|"medium"|"high"；仅显式配置才发送（部分端点拒收未知参数）
        temperature: float | None = None,  # MG-D：0–2；None 不发送（严格端点拒收未知参数）
        top_p: float | None = None,  # MG-D：0–1；None 不发送
        **client_kwargs,
    ) -> None:
        if api not in ("chat", "responses"):
            raise ValueError("api 必须是 'responses' 或 'chat'")
        try:
            from openai import AsyncOpenAI
        except ImportError as e:  # pragma: no cover
            raise ImportError("使用 OpenAICompatModel 需安装: pip install openai") from e
        # SDK 自带重试默认关闭（重试统一由 Agent._complete 负责，避免双层复合）；
        client_kwargs["max_retries"] = 0
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url, **client_kwargs)
        self.model = model
        self.api = api
        self.max_tokens = max_tokens
        self.context_window = context_window
        self.supports_images = supports_images
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.top_p = top_p

    async def aclose(self) -> None:
        """关闭底层 HTTP 客户端（C-6 契约：可重复调用、幂等）。"""
        try:
            await self.client.close()
        except Exception as exc:
            _logger.debug("关闭 OpenAI 客户端失败", exc_info=exc)

    # ---- 内部格式 -> OpenAI wire 格式 ----

    def _messages(self, messages: Sequence[Message], system: str | None) -> list[dict]:
        out: list[dict] = []
        if system:
            out.append({"role": "system", "content": system})
        for m in budgeted_messages(messages):
            if isinstance(m.content, str):
                out.append({"role": m.role, "content": m.content})
                continue
            if m.role == "assistant":
                text = m.text
                tool_calls = [b for b in m.blocks if isinstance(b, ToolUseBlock)]
                if tool_calls:
                    out.append({
                        "role": "assistant",
                        "content": text or None,
                        "tool_calls": [
                            {
                                "id": b.id,
                                "type": "function",
                                "function": {
                                    "name": b.name,
                                    "arguments": json.dumps(b.input, ensure_ascii=False),
                                },
                            }
                            for b in tool_calls
                        ],
                    })
                elif text:
                    out.append({"role": "assistant", "content": text})
            else:  # user：tool_result 拆为 role:"tool"；文本与图片合并为 user
                image_parts: list[dict] = []
                texts = []
                for b in m.blocks:
                    if isinstance(b, ToolResultBlock):
                        out.append({"role": "tool", "tool_call_id": b.call_id,
                                    "content": b.content or "(空结果)"})
                    elif isinstance(b, TextBlock):
                        if b.text:
                            texts.append(b.text)
                    elif isinstance(b, ImageBlock):
                        part = self._image_part(b)
                        if isinstance(part, str):  # 降级占位
                            texts.append(part)
                        else:
                            image_parts.append(part)
                if texts or image_parts:
                    if image_parts:
                        content: str | list = (
                            [{"type": "text", "text": "\n".join(texts) or "（附图）"}] + image_parts
                        )
                    else:
                        content = "\n".join(texts)
                    out.append({"role": "user", "content": content})
        return self._merge_adjacent_same_role(out)

    @staticmethod
    def _merge_adjacent_same_role(out: list[dict]) -> list[dict]:
        """相邻同角色消息合并为一条（与 Anthropic 适配器 _api_messages 同款）。

        run 中途失败后接续 run / 中止修复接续会产生连续同角色消息，部分严格
        compatible 端点拒收。role:"tool" 不参与（API 要求按 call_id 逐条），
        且天然阻断两侧 user 的相邻合并。仅合并条改变 wire 形状（str 变
        parts 列表 / 文本拼接），单条消息的常见路径零影响。
        """
        merged: list[dict] = []
        for entry in out:
            if (
                merged
                and entry["role"] == merged[-1]["role"]
                and entry["role"] in ("user", "assistant")
            ):
                last = merged[-1]
                if entry["role"] == "user":
                    lc, ec = last["content"], entry["content"]
                    if isinstance(lc, str) and isinstance(ec, str):
                        last["content"] = f"{lc}\n{ec}"  # 纯文本拼接，wire 形状不变
                    else:
                        last["content"] = OpenAICompatModel._user_parts(
                            lc
                        ) + OpenAICompatModel._user_parts(ec)
                else:  # assistant：文本拼接 + tool_calls 串联（有任一即可带双字段）
                    texts = [c for c in (last.get("content"), entry.get("content")) if c]
                    calls = (last.get("tool_calls") or []) + (entry.get("tool_calls") or [])
                    combined: dict = {"role": "assistant", "content": "\n".join(texts) or None}
                    if calls:
                        combined["tool_calls"] = calls
                    merged[-1] = combined
                continue
            merged.append(entry)
        return merged

    @staticmethod
    def _user_parts(content) -> list[dict]:
        """user content 归一为 parts 列表（str -> 单 text part），供合并拼接。"""
        if isinstance(content, str):
            return [{"type": "text", "text": content}]
        return list(content)

    def _image_part(self, b: ImageBlock) -> dict | str:
        """chat 线图片 -> image_url part；不支持/读不到 -> 占位文本。"""
        if not self.supports_images:
            return f"[图片: {b.path}]"
        img = load_image(b.path)
        if isinstance(img, str):
            return img
        mime, b64 = img
        return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}

    def _tools(self, tools: Sequence[Tool]) -> list[dict]:
        return [
            {"type": "function", "function": t.api_schema()}
            for t in tools
        ]

    @staticmethod
    def _usage_from(u) -> Usage:
        """OpenAI 系 usage -> 框架 Usage。

        prompt_tokens 本身是总输入（含缓存命中）；缓存命中明细：
        支持 prompt_cache_hit_tokens 和
        prompt_tokens_details.cached_tokens。
        """
        prompt = getattr(u, "prompt_tokens", 0) or 0
        details = getattr(u, "prompt_tokens_details", None)
        hit = getattr(u, "prompt_cache_hit_tokens", None)
        if hit is None:
            hit = getattr(details, "cached_tokens", 0) if details is not None else 0
        write = getattr(details, "cache_write_tokens", 0) if details is not None else 0
        return Usage(
            prompt,
            getattr(u, "completion_tokens", 0) or 0,
            cache_read_tokens=hit or 0,
            cache_write_tokens=write or 0,
        )

    @staticmethod
    def _estimate_input_tokens(messages: Sequence[Message], system: str | None) -> int:
        """无 usage 时的粗估：文本/调用参数/结果字符数求和 // 3。"""
        chars = len(system or "")
        for m in messages:
            for b in m.blocks:
                if isinstance(b, TextBlock):
                    chars += len(b.text)
                elif isinstance(b, ToolUseBlock):
                    chars += len(b.name) + len(json.dumps(b.input, ensure_ascii=False))
                elif isinstance(b, ToolResultBlock):
                    chars += len(b.content)
                elif isinstance(b, ImageBlock):
                    chars += 1000  # 视觉 token 粗估
        return chars // 3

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
        # 动态尾段并入 system 文本（OpenAI wire 无块级断点，provider 按
        # 前缀自动缓存——静态前缀逐字节不变即命中，动态尾每轮变化只重算尾部）
        if dynamic_system:
            system = f"{system or ''}\n\n{dynamic_system}" if system else dynamic_system
        if self.api == "responses":
            return await self._complete_responses(messages, tools, system=system,
                                                  on_delta=on_delta, on_thinking=on_thinking,
                                                  opts=opts)
        return await self._complete_chat(messages, tools, system=system,
                                         on_delta=on_delta, on_thinking=on_thinking,
                                         opts=opts)

    async def _complete_chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[Tool],
        *,
        system: str | None = None,
        on_delta: TextDelta | None = None,
        on_thinking: TextDelta | None = None,
        opts: dict | None = None,
    ) -> ModelResponse:
        opts = opts or {}
        kwargs: dict = {
            "model": self.model,
            "max_tokens": min(self.max_tokens, opts.get("max_output_tokens", self.max_tokens)),
            "messages": self._messages(messages, system),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        effort = opts.get("reasoning_effort", self.reasoning_effort)
        if effort:
            kwargs["reasoning_effort"] = effort  # 仅显式配置才发送（严格端点拒收未知参数）
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature   # MG-D：None 不发送
        if self.top_p is not None:
            kwargs["top_p"] = self.top_p
        if tools:
            kwargs["tools"] = self._tools(tools)

        try:
            stream = await self.client.chat.completions.create(**kwargs)
        except Exception as e:
            if "max_completion_tokens" in str(e) and "max_tokens" in str(e):
                raise RuntimeError(
                    f"{type(e).__name__}: {e}"
                    "（提示：该端点不收 max_tokens 参数。如服务支持 Responses，请改用 "
                    "OpenAICompatModel(..., api=\"responses\")）"
                ) from e
            raise
        content_parts: list[str] = []
        thinking_parts: list[str] = []
        slots: dict[int, dict] = {}
        invalid_fragments = False
        stop = ""
        refused = False
        usage = Usage()
        estimated = True
        try:
            async for chunk in stream:
                if getattr(chunk, "usage", None):
                    usage = self._usage_from(chunk.usage)
                    estimated = (usage.input_tokens <= 0
                                 or getattr(chunk.usage, "completion_tokens", None) is None)
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta
                refused |= bool(getattr(delta, "refusal", None))
                if delta and delta.content:
                    content_parts.append(delta.content)
                    if on_delta is not None:
                        on_delta(delta.content)
                # 推理增量仅供实时展示，不写入对话历史。
                reasoning = getattr(delta, "reasoning_content", None) if delta else None
                if reasoning:
                    thinking_parts.append(reasoning)
                    if on_thinking is not None:
                        on_thinking(reasoning)
                for tc in (delta.tool_calls or []) if delta else []:
                    # 终态后不能追加调用，同一序号的非空编号和名称也必须保持一致。
                    slot = slots.setdefault(tc.index, {"id": "", "name": "", "args": []})
                    name = tc.function.name if tc.function else None
                    if (stop or (tc.id and slot["id"] and tc.id != slot["id"])
                            or (name and slot["name"] and name != slot["name"])):
                        invalid_fragments = True
                        break
                    if tc.id:
                        slot["id"] = tc.id
                    if name:
                        slot["name"] = name
                    if tc.function and tc.function.arguments:
                        slot["args"].append(tc.function.arguments)
                end = choice.finish_reason
                if end and end != stop:
                    if not stop or end == "content_filter":
                        stop = end
                    elif stop in ("stop", "tool_calls", "function_call"):
                        stop = "incomplete" if end in ("stop", "tool_calls", "function_call") else end
        except Exception as e:
            # C-2：流中途 error 帧——SDK 抛裸 APIError（无 status_code、类名
            # 不在瞬时名单），server_error 此前一次即败、Anthropic 线同类却
            # 会重试。按 e.type/e.code 归一化成带状态码的异常让上层正确判定。
            etype = str(getattr(e, "type", "") or getattr(e, "code", "") or "").lower()
            if type(e).__name__ == "APIError" and etype in _TRANSIENT_ERROR_CODES:
                raise _StreamUpstreamError(
                    f"流中途错误（{etype}）: {e}", _TRANSIENT_ERROR_CODES[etype]) from e
            raise

        if usage.input_tokens <= 0:
            # Provider 未回传 usage（部分严格端点/自建推理栈）：按字符数估算
            # 补上上下文读数——compaction 阈值依赖 usage.input_tokens，缺了
            # 就永远不压缩（审查 R3-6）。字符//3 对中文是低估（阈值触发偏晚）。
            usage = Usage(self._estimate_input_tokens(messages, system), usage.output_tokens)

        text = "".join(content_parts)
        calls: list[ToolCall] = []
        invalid = False
        if invalid_fragments:
            slots.clear()  # 身份或边界冲突时，不把拼接的调用写进历史。
        for i in sorted(slots):
            s = slots[i]
            data = parse_tool_arguments("".join(s["args"]))
            invalid |= data is None
            calls.append(ToolCall(s["id"], s["name"], data or {}))

        reason = _FINISH_REASON_MAP.get(stop, stop or "incomplete")
        if refused or reason == "content_filter":
            reason = "content_filter"
        elif invalid_fragments:
            reason = "incomplete"
        elif calls and reason in ("end_turn", "tool_use"):
            reason = "invalid_tool_arguments" if invalid else tool_batch_error(calls) or "tool_use"

        blocks: list[Block] = []
        if text:
            blocks.append(TextBlock(text))
        for c in calls:
            blocks.append(ToolUseBlock(c.id, c.name, c.input))
        if not blocks:
            blocks = [TextBlock("")]

        return ModelResponse(
            message=Message("assistant", blocks),
            text=text,
            tool_calls=calls,
            stop_reason=reason,
            usage=usage,
            usage_estimated=estimated,
            thinking="".join(thinking_parts),
        )

    # ---- Responses API 线（api="responses"）----

    def _responses_input(self, messages: Sequence[Message]) -> list[dict]:
        """框架消息 -> Responses input 项。

        与 chat 线的关键差异：函数调用/结果是顶层带 type 的项（不属于任何
        role），图片用 input_image，文本用 input_text。reasoning 等未知项
        经 RawBlock 原样回传（推理模型要求保留 reasoning 项）。
        """
        out: list[dict] = []

        def _flush_texts(pending: list[str]) -> None:
            if pending:
                # 使用简式输入消息，避免伪造服务端输出项的 id 和状态。
                out.append({"role": "assistant", "content": "".join(pending)})
                pending.clear()

        for m in budgeted_messages(messages):
            if isinstance(m.content, str) and m.role != "assistant":
                out.append({"role": m.role, "content": [{"type": "input_text", "text": m.content}]})
                continue
            if m.role == "assistant":
                # 按块序输出（reasoning 与文本的先后有语义）；连续文本合并为一条
                pending: list[str] = []

                for b in m.blocks:
                    if isinstance(b, TextBlock):
                        if b.text:
                            pending.append(b.text)
                    elif isinstance(b, ToolUseBlock):
                        _flush_texts(pending)
                        out.append({
                            "type": "function_call",
                            "call_id": b.id,
                            "name": b.name,
                            "arguments": json.dumps(b.input, ensure_ascii=False),
                        })
                    elif isinstance(b, RawBlock):
                        _flush_texts(pending)
                        if b.source not in ("", "openai-responses"):
                            continue  # C-3：异 provider 原样块（如 anthropic thinking）丢弃
                        out.append(b.data)  # reasoning 等原样往返
                _flush_texts(pending)
            else:  # user：tool_result -> function_call_output；文本/图片 -> user 消息
                image_parts: list[dict] = []
                texts = []
                for b in m.blocks:
                    if isinstance(b, ToolResultBlock):
                        out.append({"type": "function_call_output", "call_id": b.call_id,
                                    "output": b.content})
                    elif isinstance(b, TextBlock):
                        texts.append(b.text)
                    elif isinstance(b, ImageBlock):
                        part = self._responses_image(b)
                        if isinstance(part, str):
                            texts.append(part)
                        else:
                            image_parts.append(part)
                if texts or image_parts:
                    content: list[dict] = [{"type": "input_text", "text": "\n".join(texts) or "（附图）"}]
                    out.append({"role": "user", "content": content + image_parts})
        return out

    def _responses_image(self, b: ImageBlock) -> dict | str:
        """responses 线图片 -> input_image part；不支持/读不到 -> 占位文本。"""
        if not self.supports_images:
            return f"[图片: {b.path}]"
        img = load_image(b.path)
        if isinstance(img, str):
            return img
        mime, b64 = img
        return {"type": "input_image", "image_url": f"data:{mime};base64,{b64}"}

    def _responses_tools(self, tools: Sequence[Tool]) -> list[dict]:
        """保留 Python 工具可选参数的默认值，由本地校验器验证实际参数。"""
        return [
            {"type": "function", "name": t.name, "description": t.description,
             "parameters": t.parameters, "strict": False}
            for t in tools
        ]

    async def _complete_responses(
        self,
        messages: Sequence[Message],
        tools: Sequence[Tool],
        *,
        system: str | None = None,
        on_delta: TextDelta | None = None,
        on_thinking: TextDelta | None = None,
        opts: dict | None = None,
    ) -> ModelResponse:
        opts = opts or {}
        kwargs: dict = {
            "model": self.model,
            "max_output_tokens": min(self.max_tokens, opts.get("max_output_tokens", self.max_tokens)),
            "input": self._responses_input(messages),
            "stream": True,
        }
        effort = opts.get("reasoning_effort", self.reasoning_effort)
        if effort:
            kwargs["reasoning"] = {"effort": effort}
        request_summary = opts.get("request_summary") is True
        if request_summary:
            kwargs.setdefault("reasoning", {})["summary"] = "auto"
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.top_p is not None:
            kwargs["top_p"] = self.top_p
        if system:
            kwargs["instructions"] = system
        if tools:
            kwargs["tools"] = self._responses_tools(tools)

        stream = await self.client.responses.create(**kwargs)
        deltas: list[str] = []
        thinking_parts: list[str] = []
        final = None
        incomplete_event = False
        refused = False
        async for event in stream:
            et = getattr(event, "type", "")
            if et == "response.output_text.delta":
                piece = getattr(event, "delta", "") or ""
                deltas.append(piece)
                if on_delta is not None:
                    on_delta(piece)
            elif et == "response.reasoning_summary_text.delta":
                piece = getattr(event, "delta", "") or ""
                if not isinstance(piece, str):
                    continue
                thinking_parts.append(piece)
                # 回放开启时先聚合再过滤，避免分片泄露跨段凭据。
                if not request_summary and on_thinking is not None:
                    on_thinking(piece)
            elif et in ("response.refusal.delta", "response.refusal.done"):
                refused = True
            elif et in ("response.output_item.done", "response.content_part.done",
                        "response.output_item.added", "response.content_part.added"):
                item = getattr(event, "item", None) or getattr(event, "part", None)
                refused |= _has_refusal(item)
                status = getattr(item, "status", None)
                if et.endswith(".done") or status != "in_progress":
                    incomplete_event |= status not in (None, "completed")
            elif et == "response.completed":
                incomplete_event |= final is not None
                final = getattr(event, "response", None)
            elif et == "response.incomplete":
                incomplete_event = True
                # C-1：输出被 max_output_tokens 截断时终态是 incomplete 而非
                # completed——此前落到 RuntimeError「未返回 completed」，run
                # 以错误收场（chat 线同类情况正常归一化 max_tokens）
                final = getattr(event, "response", None)
            elif et in ("response.failed", "error"):
                resp = getattr(event, "response", None)
                err = getattr(resp, "error", None) or event
                code = str(getattr(err, "code", "") or getattr(event, "code", "")
                           or getattr(err, "type", "") or getattr(event, "type", ""))
                raise _classify_event_error(
                    code, f"Responses API {'失败' if et == 'response.failed' else '错误'}: {err}")
        if final is None:
            raise RuntimeError("Responses 流未返回 response.completed / response.incomplete")

        # 正文/调用/用量一律取自最终 response 对象（流式事件只负责增量吐字）
        resp = self._responses_from(final, "".join(deltas), messages, system,
                                    incomplete_event=incomplete_event, refused=refused)
        if request_summary:
            resp.display_summary = resp.display_summary or "".join(thinking_parts)
        else:
            resp.display_summary = ""
            resp.thinking = "".join(thinking_parts)
        return resp

    def _responses_from(self, final, streamed_text: str = "",
                        messages: Sequence[Message] | None = None,
                        system: str | None = None, *, incomplete_event: bool = False,
                        refused: bool = False) -> ModelResponse:
        """解析 Responses 最终 response 对象 -> ModelResponse。"""
        blocks: list[Block] = []
        calls: list[ToolCall] = []
        texts: list[str] = []
        summaries: list[str] = []
        invalid = False
        partial = incomplete_event or getattr(final, "status", None) not in (None, "completed")
        for item in getattr(final, "output", None) or []:
            it = getattr(item, "type", None)
            refused |= _has_refusal(item)
            if getattr(item, "status", None) not in (None, "completed"):
                partial = True
            if it == "message":
                for part in getattr(item, "content", None) or []:
                    if getattr(part, "type", "") == "output_text":
                        texts.append(part.text)
                        blocks.append(TextBlock(part.text))
                    elif getattr(part, "type", "") == "refusal":
                        # C-1：拒答部分渲染为可见文本（此前静默丢弃）
                        r = getattr(part, "refusal", "") or ""
                        texts.append(f"[模型拒答] {r}")
                        blocks.append(TextBlock(f"[模型拒答] {r}"))
            elif it == "function_call":
                data = parse_tool_arguments(getattr(item, "arguments", None))
                invalid |= data is None
                call = ToolCall(getattr(item, "call_id", ""), getattr(item, "name", ""), data or {})
                calls.append(call)
                blocks.append(ToolUseBlock(call.id, call.name, call.input))
            elif it == "reasoning":
                raw = item.model_dump() if hasattr(item, "model_dump") else {"type": "reasoning"}
                for part in getattr(item, "summary", None) or []:
                    if getattr(part, "type", None) == "summary_text" and isinstance(getattr(part, "text", None), str):
                        summaries.append(part.text)
                # 模型往返仅留协议引用，摘要不通过原样块绕过回放开关或脱敏。
                protocol = {k: raw[k] for k in ("id", "encrypted_content", "status") if k in raw}
                blocks.append(RawBlock({"type": "reasoning", "summary": [], **protocol},
                                       source="openai-responses"))

        u = getattr(final, "usage", None)
        details = getattr(u, "input_tokens_details", None)
        usage = Usage(
            getattr(u, "input_tokens", 0) or 0,
            getattr(u, "output_tokens", 0) or 0,
            cache_read_tokens=getattr(details, "cached_tokens", 0) or 0,
            cache_write_tokens=getattr(details, "cache_write_tokens", 0) or 0,
        )
        estimated = usage.input_tokens <= 0 or getattr(u, "output_tokens", None) is None
        if usage.input_tokens <= 0 and messages is not None:
            # C-1：网关的 completed 不带 usage 时估算（chat 线 R3-6 同款）——
            # 不补则自动压缩阈值永不触发
            usage = Usage(self._estimate_input_tokens(messages or [], system),
                          usage.output_tokens)
        incomplete = getattr(final, "incomplete_details", None)
        if refused:
            stop = "content_filter"
        elif partial or incomplete is not None:
            reason = getattr(incomplete, "reason", None) or ""
            stop = {"max_output_tokens": "max_tokens", "content_filter": "content_filter"}.get(
                reason, "incomplete")
        elif calls:
            stop = "invalid_tool_arguments" if invalid else tool_batch_error(calls) or "tool_use"
        else:
            stop = "end_turn"
        return ModelResponse(
            message=Message("assistant", blocks or [TextBlock("")]),
            text="".join(texts) or streamed_text,
            display_summary="\n".join(summaries),
            tool_calls=calls,
            stop_reason=stop,
            usage=usage,
            usage_estimated=estimated,
        )
