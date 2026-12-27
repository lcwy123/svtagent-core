"""核心数据结构：消息、内容块、工具调用与结果、用量统计。

内部消息格式以 Anthropic 风格为超集（user/assistant 两种角色 + 内容块列表），
各 provider 适配器负责把它映射成自家 API 形状。工具结果统一放在 user 角色
的消息里（与 Anthropic 一致；OpenAI-compatible 适配器会拆成 role:"tool"）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["user", "assistant"]


# ---------------------------------------------------------------- 内容块


@dataclass
class TextBlock:
    text: str


@dataclass
class ToolUseBlock:
    """assistant 发出的工具调用（存于 assistant 消息中）。"""

    id: str
    name: str
    input: dict[str, Any]
    # 仅供中断恢复。None 表示没有派发证据（如旧会话），不写入模型消息。
    started: bool | None = field(default=None, compare=False, repr=False)


@dataclass
class ToolResultBlock:
    """工具执行结果（存于 user 消息中，与 ToolUseBlock 按 id 配对）。"""

    call_id: str
    content: str
    is_error: bool = False
    execution: str = ""  # 旧会话为空。executed / not_started / unknown / submitted
    marker_span: tuple[int, int] | None = None
    cleared: bool = field(default=False, compare=False)


@dataclass
class ImageBlock:
    """图片输入（多模态）。

    内存与会话中只存**路径引用**（session 文件不膨胀），发送时由适配器
    读文件转 base64；文件丢失/超限时适配器降级为占位文本，不抛异常。
    """

    path: str


@dataclass
class RawBlock:
    """provider 特定的原样往返块（如 Anthropic 的 thinking 签名块）。

    框架不理解其内容，只保证：模型返回什么，回传时原样带回去
    （preserved thinking 要求 thinking 块原样回传），session 落盘也能还原。

    source（C-3）：产生该块的 provider 标记——跨 provider 复用历史（换
    适配器 resume / 注入降级工厂）时，异源块发送前丢弃（别家的 wire 类型
    对端不认）。空串 = 未标注来源（历史会话文件），两线按既有行为原样保留。
    """

    data: dict[str, Any] = field(default_factory=dict)
    source: str = ""


Block = TextBlock | ToolUseBlock | ToolResultBlock | ImageBlock | RawBlock


# ---------------------------------------------------------------- 消息


@dataclass
class Message:
    role: Role
    content: str | list[Block]
    process_summary: str = ""  # 仅供界面回放，独立于发送给模型的内容块
    stop_reason: str = ""  # 保留异常终态，避免离线回放执行不完整的工具调用
    # 仅供本次运行配对判分，不写入历史。压缩保留的消息仍带原始轮次。
    run_turn: tuple[int, int] | None = field(default=None, compare=False, repr=False)
    track_dispatch: bool = field(default=False, compare=False, repr=False)

    @staticmethod
    def user(text: str) -> Message:
        return Message("user", text)

    @staticmethod
    def assistant(text: str) -> Message:
        return Message("assistant", text)

    @staticmethod
    def tool_results(results: list[ToolResult]) -> Message:
        """把一批工具结果打包成一条 user 消息（顺序与对应 tool_use 一致）。

        结果携带 images 时，图片以 ImageBlock 紧跟在对应 ToolResultBlock
        之后（Anthropic 允许 user content 混排；OpenAI 适配器负责拆成
        独立 user 消息）。
        """
        blocks: list[Block] = []
        for r in results:
            blocks.append(r.to_block())
            for p in r.images:
                blocks.append(ImageBlock(p))
        return Message("user", blocks)

    @property
    def blocks(self) -> list[Block]:
        if isinstance(self.content, str):
            return [TextBlock(self.content)]
        return list(self.content)

    @property
    def text(self) -> str:
        return "".join(b.text for b in self.blocks if isinstance(b, TextBlock))


# ---------------------------------------------------------------- 工具调用


@dataclass
class ToolCall:
    """模型发出的一次工具调用。"""

    id: str
    name: str
    input: dict[str, Any]


def tool_batch_error(calls: list[ToolCall]) -> str:
    """整批校验，避免派发无法配对或不可按标准 JSON 持久化的调用。"""
    ids = set()
    for call in calls:
        if (
            not isinstance(call.id, str)
            or not call.id.strip()
            or call.id in ids
            or not isinstance(call.name, str)
            or not call.name.strip()
        ):
            return "invalid_tool_batch"
        ids.add(call.id)
        if not isinstance(call.input, dict):
            return "invalid_tool_arguments"
        try:
            json.dumps(call.input, allow_nan=False)
        except (ValueError, TypeError, RecursionError):
            return "invalid_tool_arguments"
    return ""


@dataclass
class ToolResult:
    """回喂给模型的工具结果。

    content 给模型看（会被截断）；display 给 harness 渲染（diff、彩色输出等），
    不进入模型上下文——双通道，UI 不用解析 content。
    images 携带图片路径（如 read_image 读入的图），随结果作为 ImageBlock 回喂。
    """

    call_id: str
    content: str
    is_error: bool = False
    display: str | None = None
    images: list[str] = field(default_factory=list)
    truncated: bool = False  # D-6：agent 截断时置位（trajectory 按标志计数，不再靠找文案）
    execution: str = ""
    marker_span: tuple[int, int] | None = None

    def to_block(self) -> ToolResultBlock:
        return ToolResultBlock(
            self.call_id, self.content, self.is_error, self.execution, self.marker_span
        )


# ---------------------------------------------------------------- 响应与用量


@dataclass
class Usage:
    """一轮补全的 token 用量。

    input_tokens 是「总输入」= 未命中缓存的部分 + cache_read + cache_write
    （Anthropic 的 usage.input_tokens 只计未命中部分，适配器负责加总），
    compaction 以它为上下文读数。cache_* 字段是明细，供可观测与费用核算。
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
        )


@dataclass
class ModelResponse:
    """一轮补全的聚合结果。message 原样 append 回历史（append-only）。

    thinking 仅作实时展示，不进回放摘要。Anthropic 线要求的 thinking 块以
    RawBlock 在 message 里原样往返；OpenAI chat 线不回传 reasoning。
    """

    message: Message
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = ""
    usage: Usage = field(default_factory=Usage)
    thinking: str = ""
    usage_estimated: bool = False  # 供应商缺少完整计数，不能用估算值核销额度
    display_summary: str = ""  # 仅接收供应商明确标记为摘要的文本
    recorded_results: dict[str, ToolResult] = field(default_factory=dict, repr=False)


@dataclass
class RunResult:
    """一次 agent.run() 的最终结果。

    structured：run(output_schema=...) 时的校验后结构化结果
    （BaseModel 实例或按 dict schema 校验的值）；未使用结构化输出时为 None。
    segment_usage / segment_turns（B-13）：resume() 时填本次续跑段的增量
    （挂起段与恢复段各自落账时不重复计量）；run() 与旧代码恒为 None，
    usage / turns 仍是累计值。

    stop_reason：内核枚举 end_turn | max_turns | budget_exceeded | timeout |
    suspended | error。外部取消时仅 run_end 事件使用 cancelled，调用方仍收到
    CancelledError。**另可能原样透传 provider 值**（纯文本被截断时为
    max_tokens，内容过滤时为 content_filter 等，见 agent 主循环）。消费方
    判断异常终止请按「非 end_turn / suspended 即异常」——枚举白名单会漏。

    limits（TA-2）：本次 run 生效限额（键 max_turns / max_budget_tokens /
    run_timeout / max_output_tokens，未知或未设的键省略），供消费端展示
    「已用/上限」而无需另读配置；None = 未提供（旧调用方与循环外异常路径）。
    """

    text: str = ""
    stop_reason: str = "end_turn"
    turns: int = 0
    usage: Usage = field(default_factory=Usage)
    structured: Any = None
    segment_usage: Usage | None = None
    segment_turns: int | None = None
    limits: dict | None = None


@dataclass
class Answer:
    """用户对 ask_user 类提问的回答（TG，配合 Agent.resume）。

    挂起现场的待处理调用是 user_input 工具（如 ask_user）时，resume 只接受
    Answer（Allow/Deny 属审批挂起，互斥——类型不符即 TypeError，不消耗现场）：

    - selections：选中的选项文本（单选 1 项、多选 N 项，原样取自问题入参的
      options）；
    - text：自由文本回答（界面上的「其他」末项），可与 selections 并存；
    - skipped：用户跳过此问题——回喂非错误结果，模型据此按现有信息继续，
      不会死等答案（防无人应答时任务卡死）。
    """

    selections: list[str] = field(default_factory=list)
    text: str = ""
    skipped: bool = False


# ---------------------------------------------------------------- 序列化（JSONL session 用）


def _block_to_dict(b: Block) -> dict[str, Any]:
    if isinstance(b, TextBlock):
        return {"type": "text", "text": b.text}
    if isinstance(b, ToolUseBlock):
        return {"type": "tool_use", "id": b.id, "name": b.name, "input": b.input}
    if isinstance(b, ToolResultBlock):
        return {
            "type": "tool_result",
            "call_id": b.call_id,
            "content": b.content,
            "is_error": b.is_error,
            **({"execution": b.execution} if b.execution else {}),
            **({"marker_span": list(b.marker_span)} if b.marker_span else {}),
            **({"cleared": True} if b.cleared else {}),
        }
    if isinstance(b, ImageBlock):
        return {"type": "image", "path": b.path}
    return {"type": "__raw__", "data": b.data, **({"source": b.source} if b.source else {})}


def _block_from_dict(d: dict[str, Any]) -> Block:
    t = d["type"]
    if t == "text":
        return TextBlock(d["text"])
    if t == "tool_use":
        return ToolUseBlock(d["id"], d["name"], d.get("input") or {})
    if t == "tool_result":
        if not isinstance(d.get("content"), str) or not isinstance(d.get("is_error"), bool):
            return ToolResultBlock(d["call_id"], "[历史结果不完整]", True, "unverified")
        span = d.get("marker_span")
        return ToolResultBlock(
            d["call_id"],
            d["content"],
            d["is_error"],
            d.get("execution", ""),
            tuple(span) if span else None,
            cleared=d.get("cleared") is True,
        )
    if t == "image":
        return ImageBlock(d.get("path", ""))
    return RawBlock(d.get("data") or {}, source=d.get("source", ""))


def message_to_dict(m: Message) -> dict[str, Any]:
    content = m.content if isinstance(m.content, str) else [_block_to_dict(b) for b in m.blocks]
    row = {"role": m.role, "content": content}
    if m.role == "assistant" and m.process_summary:
        row["process_summary"] = m.process_summary
    if m.role == "assistant" and m.stop_reason:
        row["stop_reason"] = m.stop_reason
    return row


def message_from_dict(d: dict[str, Any]) -> Message:
    content = d["content"]
    if not isinstance(content, str):
        content = [_block_from_dict(b) for b in content]
    return Message(d["role"], content, d.get("process_summary", ""), d.get("stop_reason", ""))
