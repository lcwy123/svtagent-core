"""OTel 桥：把事件流映射为 OpenTelemetry spans（依赖 opentelemetry-api，随包内置）。

用法::

    from svtagent.otel import OTelBridge
    OTelBridge(capture_content=False).attach(agent)  # SDK 由宿主配置

映射：agent.run 主 span；每个工具调用一个子 span（call_id 关联、is_error 落
属性）；model_retry/compact/error 作为 run span 的事件；run_suspended 结束
run span 并记属性。未配置 SDK exporter 时 spans 为 no-op（与 mcp 2.x 同策略）。
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from opentelemetry.context import Context
    from opentelemetry.trace import Span


class OTelBridge:
    """把一个 agent 的事件流接到 OpenTelemetry tracer（构造时需已安装 otel-api）。"""

    def __init__(self, tracer_name: str = "svtagent", *, capture_content: bool = True) -> None:
        """保留历史默认行为。传 False 排除任务、工具参数、插话和异常正文。

        工具名、调用编号和运行状态仍可见。此设置只影响该桥的 span。
        """
        try:
            from opentelemetry import trace
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "使用 OTelBridge 需安装: pip install opentelemetry-api"
            ) from e
        self._trace = trace
        self._capture_content = capture_content
        self._tracer = trace.get_tracer(tracer_name)
        self._run_span: Span | None = None
        self._run_ctx: Context | None = None
        self._tool_spans: dict[str, Span] = {}

    def attach(self, agent) -> None:
        agent.on("*", self._on_event)

    def _end_pending_tools(self, reason: str) -> None:
        """审批可能跨进程，工具 span 的寿命限定在发起调用的运行段内。"""
        while self._tool_spans:
            _, span = self._tool_spans.popitem()
            span.set_attribute("svtagent.stop_reason", reason)
            span.end()

    def _on_event(self, ev) -> None:
        t = ev.type
        d = ev.data or {}
        if t in ("run_start", "run_resume"):
            self._end_pending_tools("interrupted")
        if t == "run_start":
            # 上一轮 run span 没收口（异常路径漏发 run_end 等）：先收掉，
            # 不让工具 span 挂到僵尸上下文上（B-14）
            if self._run_span is not None:
                self._run_span.end()
                self._run_span = None
            self._run_span = self._tracer.start_span("agent.run")
            if self._capture_content:
                self._run_span.set_attribute("svtagent.task", str(d.get("task", ""))[:500])
            self._run_ctx = self._trace.set_span_in_context(self._run_span)
        elif t == "tool_call":
            # 工具 span 挂在 run span 上下文（B-14）：此前各自成根，整条
            # trace 在后端里是散落的孤立 span，链路视图不可用
            span = self._tracer.start_span(f"tool.{d.get('name', '?')}",
                                           context=self._run_ctx)
            span.set_attribute("svtagent.call_id", str(d.get("call_id", "")))
            if self._capture_content:
                span.set_attribute("svtagent.input", str(d.get("input", ""))[:500])
            self._tool_spans[str(d.get("call_id", ""))] = span
        elif t == "tool_result":
            r = d.get("result")
            result_span = self._tool_spans.pop(getattr(r, "call_id", ""), None)
            if result_span is not None:
                result_span.set_attribute("svtagent.is_error", bool(getattr(r, "is_error", False)))
                result_span.set_attribute("svtagent.result_len", len(getattr(r, "content", "")))
                if getattr(r, "is_error", False):
                    result_span.set_status(self._trace.Status(self._trace.StatusCode.ERROR, "tool error"))
                result_span.end()
            elif self._run_span is not None:
                # 挂起时已结束原工具 span，在续跑段记录结果，不重复计一次调用。
                self._run_span.add_event("tool_result", {
                    "svtagent.call_id": str(getattr(r, "call_id", "")),
                    "svtagent.is_error": bool(getattr(r, "is_error", False)),
                    "svtagent.result_len": len(getattr(r, "content", "")),
                })
        elif t == "run_resume":
            # C-1：续跑段开新 run span（resumed=true）——此前续跑段没有
            # span，后端链路视图缺审批后的最后一段
            if self._run_span is not None:
                self._run_span.end()
                self._run_span = None
            self._run_span = self._tracer.start_span("agent.run")
            self._run_span.set_attribute("svtagent.resumed", True)
            self._run_span.set_attribute("svtagent.resume_decision", str(d.get("decision", "")))
            self._run_ctx = self._trace.set_span_in_context(self._run_span)
        elif t == "run_input":
            # C-2：插话送达作为 run span 的事件
            if self._run_span is not None:
                attrs = {"text": str(d.get("text", ""))[:300]} if self._capture_content else {}
                self._run_span.add_event("run_input", attrs)
        elif t in ("model_retry", "compact_end"):
            if self._run_span is not None:
                if self._capture_content:
                    self._run_span.add_event(t, {"detail": str(d)[:300]})
                else:
                    keys = ("attempt", "max_retries", "delay", "old", "kept", "summary_tokens")
                    self._run_span.add_event(t, {k: d[k] for k in keys if isinstance(d.get(k), (int, float))})
        elif t == "error":
            if self._run_span is not None:
                # 置 ERROR 但不收口（B-14）：error 之后紧跟 run_end(error)，
                # 收口过早会让失败 run 的 usage 属性丢失、后随工具 span 变孤儿
                message = str(d.get("message", ""))[:300] if self._capture_content else ""
                self._run_span.set_status(self._trace.Status(
                    self._trace.StatusCode.ERROR, message[:200] or None))
                self._run_span.add_event("error", {"message": message} if self._capture_content else {})
        elif t in ("run_end", "run_suspended"):
            res = d.get("result")
            stop = getattr(res, "stop_reason", "suspended") if t == "run_end" else "suspended"
            self._end_pending_tools(str(stop))
            if self._run_span is not None:
                self._run_span.set_attribute("svtagent.stop_reason", str(stop))
                self._run_span.end()
                self._run_span = None
                self._run_ctx = None
