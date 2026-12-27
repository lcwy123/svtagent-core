"""事件总线：循环只发事件，harness（CLI / TUI / Web / 日志）只消费事件。

标准事件（type -> data）：
- run_start    task
- run_resume   decision, call_id, tool (+ answer)    续跑段开始（resume 守卫通过后发；
                                          与随后的 run_end 成对；不重发 run_start——其语义
                                          是「新任务」，字段形状变化才是破坏。
                                          decision ∈ allow/deny/answer；问答续跑带
                                          answer={selections, text, skipped}，TG 起）
- run_input    text, input_id?, interrupt?  运行中插话已送达（queue_input 排队，循环每轮
                                 请求模型前送达；先发本事件、后落盘）
- turn_start   turn            轮次起点，统计轮数以此事件为准
- text_start                   文本边界开始（首次流式增量前发）
- text_delta   text            流式文本片段
- text_end     interrupted?    流式正文结束，立即调整、失败或取消时为 True，丢弃该段未完成输出
- text         text            非流式补发的聚合正文（与 text_delta 互斥：适配器
                               没回调增量时才有，独立事件不带 start/end 边界）
- process_summary text         可展示的过程摘要（已过滤，按消息保存）
- thinking_delta text          流式推理片段（适配器支持时）
- thinking     text            聚合推理文本（未流式下发时一次性补发）
- model_retry  attempt, max_retries, delay, error   模型请求瞬时失败重试
- context_overflow attempt    Provider 上下文超限：已自动清除+压缩并重试本轮（至多 2 次）
- tool_call    name, input, call_id
- tool_result  result          result: ToolResult（name 经 call_id 关联 tool_call）
- tool_stall   tool, streak, action   失速检测（action: remind 提醒 / deny 熔断拒绝）
- compact_start / compact_end  old, kept (+ summary_tokens)
- context_clear cleared, freed_chars   上下文编辑：旧工具结果原文已清除（轻档，先于压缩）
- mcp_connected server, tools
- mcp_tools_changed server, tools          MCP server 热更新工具后注册表已刷新
- mcp_disconnected     server, tools     disconnect_mcp 退役一个 server（A5 on-behalf-of 重连面）
- mcp_reconnecting server                MCP 连接断开，自动重建中
- run_suspended call_id, tool, input, reason    挂起：权限审批待 Allow/Deny；
                                          tool == ask_user（或任何 user_input
                                          工具）时为问答待 Answer（TG），input
                                          即问题载荷 {question, options, ...}
- subagent_event  name, event              子代理事件转发（event 为子总线原始事件）
- turn_end     turn, usage     本轮处理完成，准备继续。随后检查轮数、预算或时限时
                                仍可能直接结束运行。正常答复、挂起、结构化提交等
                                直接返回的轮次不发此事件。
- run_end      result          result: RunResult
- error        message         仅在任务即将终止前发（B-8 语义收紧）；可恢复情况发 warning
- warning      kind, message   可恢复情况：context_clear_failed / compaction_failed /
                               mcp_refresh_failed 等——任务继续运行，订阅方不应收口运行态

Handler 可以是同步函数或 async 函数；async handler 通过 create_task 异步执行。
handler 内部的异常会被吞掉（harness 的 bug 不应杀死 agent 循环）。

**公开 API 契约（面向平台/SSE/落盘桥）**：payload 必须可经 `ensure_jsonable`
校验——None/bool/int/float/str、dataclass、pydantic BaseModel、list/tuple/dict
递归合规；emit 时强制校验，违规即抛 ValueError。桥接方用 dataclasses.asdict / model_dump 展开即得纯 JSON。
"""
from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any

from pydantic import BaseModel

from .lifecycle import DiagnosticLogger

Handler = Callable[[Any], Any]
_logger = DiagnosticLogger(__name__)


def ensure_jsonable(value: Any, path: str = "data") -> None:
    """公开 API 契约校验：事件 payload 必须可经文档化转换得到纯 JSON。

    允许（递归）：None / bool / int / float / str、dataclass（逐字段）、
    pydantic BaseModel（按 JSON 序列化结果）、list/tuple、键为 str 的 dict。
    违规抛 ValueError（含定位路径）。stringly 结构的开销与结构大小成正比、
    与字符串长度无关，text_delta 热路径只多一次短路判断。
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return
    if isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            ensure_jsonable(v, f"{path}[{i}]")
        return
    if isinstance(value, dict):
        invalid_key_type = next((type(key).__name__ for key in value if not isinstance(key, str)), None)
        if invalid_key_type is not None:
            raise ValueError(f"{path}: dict 键须为 str（得到 {invalid_key_type}）")
        for k, v in value.items():
            ensure_jsonable(v, f"{path}.{k}")
        return
    if is_dataclass(value) and not isinstance(value, type):
        for f in fields(value):
            ensure_jsonable(getattr(value, f.name), f"{path}.{f.name}")
        return
    if isinstance(value, BaseModel):
        # 自定义序列化器也可返回标量或列表。处理器仍收到原模型实例。
        ensure_jsonable(value.model_dump(mode="json"), path)
        return
    raise ValueError(
        f"{path}: 事件 payload 含非 JSON 安全值 {type(value).__name__}"
        "（允许 None/bool/int/float/str/dataclass/BaseModel/list/dict）"
    )


@dataclass(frozen=True)
class Event:
    type: str
    data: dict[str, Any]
    ts: float = field(default_factory=time.time)


class EventBus:
    def __init__(
        self,
        on_handler_error: Callable[[Event, Handler, BaseException], None] | None = None,
    ) -> None:
        """on_handler_error：处理器异常回调 (event, handler, exc)——平台可用它把
        harness 侧 bug 上报到错误通道；缺省只打 debug 日志（审查 R2-7：此前
        完全静默，处理器写错一个属性名也无处可查）。"""
        self._handlers: dict[str, list[Handler]] = {}
        self._on_handler_error = on_handler_error
        self._bg: set[asyncio.Future] = set()  # 持引用防 pending task 被 GC

    def on(self, event_type: str, handler: Handler) -> Callable[[], None]:
        """注册处理器；event_type 用 "*" 可订阅全部事件。返回取消订阅函数。"""
        self._handlers.setdefault(event_type, []).append(handler)

        def off() -> None:
            try:
                self._handlers[event_type].remove(handler)
            except (KeyError, ValueError):
                pass

        return off

    def _report_handler_error(self, event: Event, handler: Handler, exc: BaseException) -> None:
        """处理器异常上报（吞掉上报自身的失败——上报不能影响循环）。"""
        if self._on_handler_error is not None:
            try:
                self._on_handler_error(event, handler, exc)
            except Exception as error:
                # 自定义日志后端也可能失败，不再递归上报日志本身的异常。
                _logger.debug("事件处理器异常上报失败", exc_info=error)

    def emit(self, event_type: str, **data: Any) -> None:
        """发出事件（同步调用；async handler 转为后台 task，保持提交顺序）。

        payload 逐值做 JSON 安全契约校验（见 ensure_jsonable）——这是内核
        与平台（SSE/落盘桥）的界面纪律，违规抛 ValueError（编程错误应
        fail fast，而不是让下游桥在序列化时才炸）。
        """
        for k, v in data.items():
            ensure_jsonable(v, k)
        event = Event(event_type, data)
        handlers = self._handlers.get(event_type, []) + self._handlers.get("*", [])
        for h in handlers:
            try:
                result = h(event)
            except Exception as e:
                _logger.debug("同步事件处理器出错", exc_info=e)
                self._report_handler_error(event, h, e)  # harness 的错误不影响 agent 本体
                continue
            if inspect.isawaitable(result):
                try:
                    task = asyncio.ensure_future(result, loop=asyncio.get_running_loop())
                except RuntimeError:
                    if inspect.iscoroutine(result):
                        result.close()  # 无运行中的 loop（纯同步环境）
                    continue

                def _done(t: asyncio.Future, _ev=event, _h=h) -> None:
                    self._bg.discard(t)
                    if not t.cancelled() and (error := t.exception()) is not None:
                        _logger.debug("异步事件处理器出错", exc_info=error)
                        self._report_handler_error(_ev, _h, error)

                self._bg.add(task)
                task.add_done_callback(_done)
