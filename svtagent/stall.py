"""失速检测：模型反复以完全相同的方式调用同一工具时提醒与熔断。

动机（hillclimb round-2 实证）：弱模型在错误路径上会「自纠」多轮而每轮
参数完全不变，把预算烧光也不会跳出。Claude Code 有同款防护（repeated
identical call）。

同一签名（工具名 + 规范化参数）维护两个计数。成功结果变化时，
失速计数从本次重新开始，连续调用总数不变。错误不视为进展。
调用前按已有证据熔断，返回后再判断是否提醒，避免误报刚取得的进展。

阈值是模块常量而非 Agent 参数：这是护栏不是调优旋钮，暴露成配置反而
诱人关掉。Agent(stall_detection=False) 可整体关闭。

豁免：Agent(stall_exempt=[fnmatch 模式]) 跳过名单内的合法同参重复工具
（轮询/重试类，如 get_job_status(id)）。豁免调用完全不触碰检测器——不计数
也不重置其他工具的 streak，防穿插洗线。阈值语义不变：提醒与熔断线不随
豁免调整。
"""
from __future__ import annotations

import hashlib
import json

from .types import ToolCall, ToolResult

STALL_MAX_CALLS = 20  # 即使结果一直变化，也限制同参连续调用
STALL_REMIND_AT = 3
STALL_DENY_AT = 5    # 连续第 N 次 → 拒绝执行（is_error 回喂）

_STALL_WARNING = (
    "<system-reminder>警告：你已连续 {streak} 次以完全相同的参数调用 {name}，"
    "未观察到新进展。请停下来改变方法：调整参数、换用其他工具，"
    "或基于已有信息直接给出结论。</system-reminder>"
)

_STALL_DENIED = (
    "失速熔断：这是连续第 {streak} 次以完全相同的参数调用 {name}（未观察到新进展）。"
    "本调用已拒绝执行。请换一种方法完成任务，或直接总结已有信息作答。"
)


def call_signature(call: ToolCall) -> str:
    """一次工具调用的稳定签名：工具名 + 规范化参数。

    参数按 JSON sort_keys 序列化（键序无关）；不可序列化的值回退 repr。
    """
    try:
        args = json.dumps(call.input, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        args = repr(call.input)
    return f"{call.name}:{args}"


class StallDetector:
    """连续相同调用计数器（每个 run 一个，run 开始时 reset）。"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.last_sig: str | None = None
        self.streak = self.total = 0
        self._pending: ToolCall | None = None
        self._last_result: bytes | None = None

    def observe(self, call: ToolCall) -> str | None:
        """调用前计数。deny 立即生效，remind 待结果返回后确认。"""
        sig = call_signature(call)
        if sig != self.last_sig:
            self.reset()
            self.last_sig = sig
        self.total += 1
        self.streak += 1
        if self.total > STALL_MAX_CALLS or self.streak >= STALL_DENY_AT:
            self._pending = None
            return "deny"
        self._pending = call
        if self.streak >= STALL_REMIND_AT:
            return "remind"
        return None

    def record_result(self, call: ToolCall, result: ToolResult) -> bool:
        """仅最新派发的调用能更新进度，防止并行迟到的结果覆盖新状态。"""
        if call is not self._pending:
            return False
        self._pending = None
        if result.is_error:
            # 首次从失败恢复为成功也算进展。已有成功基线时保留它，避免交替报错绕过检测。
            if self._last_result is None:
                self._last_result = b""
        else:
            # 只比较模型可见的正文和图片路径，不包含调用 ID、展示信息或失速提醒。
            payload = json.dumps([result.content, result.images], ensure_ascii=False)
            digest = hashlib.blake2s(payload.encode("utf-8", "surrogatepass")).digest()
            # 首份结果只建立基线，不能抹掉同批已派发的并行调用。
            if self._last_result is not None and digest != self._last_result:
                self.streak = 1
            self._last_result = digest
        return self.streak >= STALL_REMIND_AT

    @staticmethod
    def warning_text(name: str, streak: int) -> str:
        return _STALL_WARNING.format(streak=streak, name=name)

    def denial(self, name: str) -> tuple[int, str]:
        if self.total > STALL_MAX_CALLS:
            return self.total, (
                f"失速熔断：同参连续调用 {name} 已达 {STALL_MAX_CALLS} 次上限。"
                "本调用已拒绝执行。请换一种方法或总结已有信息。"
            )
        return self.streak, _STALL_DENIED.format(streak=self.streak, name=name)
