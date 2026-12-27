"""模型请求的瞬时错误识别与重试等待策略（Agent._complete 的底层）。

为什么放 model/ 而不是 agent.py：这是纯 provider 层关注点（HTTP 状态码、
Retry-After 头、各家 SDK 的网络异常形状），与智能体循环无关；模型适配器
作者也可能直接复用。
"""
from __future__ import annotations

import re
import time
from datetime import UTC

from ..lifecycle import DiagnosticLogger

_logger = DiagnosticLogger(__name__)

# 视为瞬时故障的 HTTP 状态码（>=500 的都算，集合里列出非 5xx 的两个）
_TRANSIENT_STATUS = {408, 429}
# 无 status_code 属性时按异常类名识别（anthropic / openai SDK 与 httpx 的网络类错误）
_TRANSIENT_NAMES = {
    "APIConnectionError", "APITimeoutError", "RateLimitError",
    "InternalServerError",
    "ConnectError", "ConnectTimeout", "ReadTimeout", "ReadError",
    "WriteError", "PoolTimeout", "RemoteProtocolError",
}
# 注意（C-2）：APIStatusError 从类名兜底名单移除——OpenAI 的 413/415/402/431
# 都是它且判定走 status 分支；类名兜底只在无 status_code 时生效，把整个
# APIStatusError 当瞬时会让这些 4xx 被重试 4 次（Anthropic 同状态不重试）


def is_transient_model_error(e: BaseException) -> bool:
    """判断模型 API 错误是否为瞬时故障（值得重试）。

    识别顺序：status_code 属性（各 SDK 的 HTTP 错误都带）→
    内建网络异常（ConnectionError/TimeoutError/OSError）→ 异常类名
    （anthropic / openai / httpx 的连接类错误，免 import 其依赖）。
    """
    code = getattr(e, "status_code", None)
    if isinstance(code, int):
        return code >= 500 or code in _TRANSIENT_STATUS   # 有 status 就按状态定，不再类名兜底
    if isinstance(e, (ConnectionError, TimeoutError, OSError)):
        return True
    return type(e).__name__ in _TRANSIENT_NAMES


def retry_after_seconds(e: BaseException) -> float | None:
    """尽力从异常上读取 Retry-After（秒）；读不到返回 None。

    各家 SDK 的 HTTP 错误都携带 .response（httpx.Response），headers 大小写
    不敏感。按 RFC 7231 支持 delay-seconds 与 HTTP-date 两种格式；解析失败
    一律静默退回 None（由调用方走自己的退避曲线）。
    """
    headers = getattr(getattr(e, "response", None), "headers", None)
    if headers is None:
        return None
    try:
        raw = headers.get("retry-after")
    except Exception as exc:
        _logger.debug("读取提供方的重试响应头失败", exc_info=exc)
        return None
    if not raw:
        return None
    try:
        return max(1.0, float(raw))   # Retry-After: 0 至少退 1s（C-2）：零退避立即重试等于打在线上的服务
    except (TypeError, ValueError, OverflowError):
        if not isinstance(raw, str):
            return None
    try:
        from email.utils import parsedate_to_datetime

        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        delta = dt.timestamp() - time.time()
        return delta if delta > 0 else None
    except (OSError, ValueError, TypeError, OverflowError, IndexError):
        return None


# Provider 上下文超限的错误文案特征（HTTP 400 + 文案；各家措辞不同，取并集）
_OVERFLOW_RE = re.compile(
    r"context[_ ]?(length|window)|maximum context|too many tokens|"
    r"prompt is too long|input length",
    re.IGNORECASE,
)


class ContextOverflowError(RuntimeError):
    """Provider 报上下文超限（HTTP 400 + 特定文案）。

    循环捕获后先清除/压缩再重试本轮，而不是让整个 run 报废（审查 R3-5：
    此前长会话在压缩阈值之前撞上 provider 上限即任务失败）。"""


def is_context_overflow(e: BaseException) -> bool:
    """判断模型 API 错误是否为上下文超限类（status_code=400 + 文案特征）。"""
    if getattr(e, "status_code", None) != 400:
        return False
    return bool(_OVERFLOW_RE.search(str(e)))
