"""子代理即工具：把一个 Agent 实例注册为另一个 agent 的工具（Claude Code 的 Task 思路）。

多智能体零新机制：子代理有自己的工具集、权限、记忆与 session；
父 agent 通过 task(prompt) 委派，只拿回最终结论。

两种委派形态：
- 实例绑定（默认）：task 调用跑在同一个子代理实例上，历史在实例里延续，
  一次只跑一个委派（parallel_safe=False）；
- 并行 fan-out（parallel_safe=True）：每次调用经 ``Agent._spawn()`` 派生一个
  隔离实例（同构造参数、空历史、无 session），可同批并发多个 task——
  共享实例并发跑两个 run 会互相污染历史，这正是需要 spawn 的原因。
"""
from __future__ import annotations

import asyncio
import weakref
from contextlib import suppress
from contextvars import ContextVar
from typing import TYPE_CHECKING

from .tools.base import Tool, ToolResult, tool

if TYPE_CHECKING:
    from .agent import Agent
    from .events import EventBus

DEFAULT_DESCRIPTION = (
    "把一个子任务委派给子代理独立完成。子代理拥有自己的工具集与权限，看不到父任务"
    "的上下文，只返回最终结论。适合可以整体描述、独立执行的子步骤（如大范围调研、"
    "批量处理、用不同模型跑子任务）。"
)

_EARLY_STOP_NOTES = {
    "max_turns": "[注意：子代理因轮数上限提前停止，以下是部分结果] ",
    "budget_exceeded": "[注意：子代理因 token 预算用尽提前停止，以下是部分结果] ",
    "timeout": "[注意：子代理因运行时限提前停止，以下是部分结果] ",
}


def _format_task_result(result) -> tuple[str, bool]:
    """→ (回喂文本, 是否按 is_error 结果回喂)。

    异常结束必须显式告知父模型（审查 R2-5）：提前停止的带前缀提示（父模型
    知道拿到的是部分结果而非最终结论）；权限审批挂起的子代理没有任何产出
    （现场存进子代理等 resume），父侧只能拿到错误结果——按 is_error 回喂，
    父模型据此换路或放弃，而不是把空输出当结论。"""
    if result.stop_reason == "suspended":
        return "[错误：子代理因权限审批挂起而未完成，没有产出结果]", True
    if result.stop_reason != "end_turn" and result.stop_reason not in _EARLY_STOP_NOTES:
        return f"[错误：子代理未完成（{result.stop_reason}），以下仅为部分结果] {result.text.strip()}", True
    note = _EARLY_STOP_NOTES.get(result.stop_reason, "")
    text = note + result.text.strip()
    return (text or "(子代理无输出)"), False


def agent_tool(
    sub_agent: Agent,
    *,
    name: str = "task",
    description: str | None = None,
    propagate_events: bool = True,
    parallel_safe: bool = False,
    max_turns: int | None = None,
    max_budget_tokens: int | None = None,
    max_parallel: int | None = None,
) -> Tool:
    """把子代理包装成 task 工具。

    propagate_events=True 时在 Tool 上记录转发意愿。串行实例由父 Agent
    构造时接线，并行实例在各次调用时绑定调用者的事件总线。
    转发形态：子总线事件 -> 父总线 ``subagent_event``（data: name, event）。

    parallel_safe=True 时每次调用 spawn 隔离实例并发跑（事件经 Tool 上的
    _parent_bus_context 动态接线，父派发时写入）；max_turns/max_budget_tokens 覆盖
    子代理 run 的同名默认值（fan-out 时防单个子任务烧穿）。

    max_parallel（须配合 parallel_safe=True）限制同批 fan-out 的最大同时
    运行数：满载调用在 per-tool 实例 per 事件循环的 asyncio.Semaphore 上
    **排队等待**，等待+执行共享 task 工具既有超时预算（执行管线的
    wait_for 兜底，零新错误路径）；默认 None 不限流。跨多次
    asyncio.run() 复用同一工具实例安全（loop 退出即 GC）。
    """
    if max_parallel is not None:
        if max_parallel < 1:
            raise ValueError(f"max_parallel 必须 >= 1，得到 {max_parallel}")
        if not parallel_safe:
            raise ValueError(
                "max_parallel 仅在 parallel_safe=True（fan-out）时有意义："
                "实例绑定本身一次只跑一个委派"
            )
    # 排队后 Semaphore 会引用事件循环。仅由运行和等待中的协程强持有它，
    # 避免缓存的值反向保留已经关闭的循环。
    semaphores: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
    parent_bus: ContextVar[EventBus | None] = ContextVar("svtagent_parent_bus", default=None)

    @tool(
        name=name,
        risk="dangerous",  # 委派会触发子代理的工具调用，default 模式下先询问
        timeout=1800.0,
        result_limit=60_000,
        parallel_safe=parallel_safe,
        description=description or DEFAULT_DESCRIPTION,
    )
    async def task(prompt: str) -> str | ToolResult:
        """委派一个子任务给子代理。

        Args:
            prompt: 给子代理的完整、自包含的任务描述（它看不到父任务的上下文）。
        """
        sem = None
        if max_parallel is not None:
            loop = asyncio.get_running_loop()
            ref = semaphores.get(loop)
            sem = ref() if ref is not None else None
            if sem is None:
                sem = asyncio.Semaphore(max_parallel)
                semaphores[loop] = weakref.ref(sem)
            # 排队时不派生实例，避免超时或取消后遗留下层代理的事件订阅。
            await sem.acquire()
        unbind = runner = None
        try:
            runner = sub_agent._spawn() if parallel_safe else sub_agent
            bus = parent_bus.get()
            if parallel_safe and propagate_events and bus is not None:

                def _forward(ev, _name=name):
                    if ev.type != "subagent_event":  # 防御：父子共享总线时避免自递归
                        bus.emit("subagent_event", name=_name, event=ev)

                unbind = runner.on("*", _forward)
            result = await runner.run(
                prompt, max_turns=max_turns, max_budget_tokens=max_budget_tokens
            )
        finally:
            if sem is not None:
                sem.release()
            if unbind is not None:
                unbind()
            if parallel_safe and runner is not None:
                # 派生的隔离实例用完即释放其 MCP 等资源（R4-1）。常驻工具
                # （bash 等）的对象与兄弟 spawn 及 sub_agent 共享，这里刻意
                # 不强制结束（close_tools=False）——残留进程由工具自身的
                # 进程组/超时机制与 __del__ 兜底收敛
                # 自定义清理失败不能覆盖委派结果或原异常，外部取消仍会传播。
                with suppress(Exception):
                    await runner.close(close_tools=False)
        text, is_err = _format_task_result(result)
        if is_err:
            return ToolResult(call_id="", content=text, is_error=True)
        return text

    task._sub_agent = sub_agent
    if parallel_safe and propagate_events:
        task._parent_bus_context = parent_bus
    task._propagate_events = propagate_events
    task.source = "task"  # /tools 展示与来源过滤时区分、委派深度护栏按此识别
    # 父 agent close 时级联释放子代理资源（R4-1）：MCP 连接、常驻 shell 等。
    # 同一子代理被多个父共享（diamond）时，先 close 的父会释放共享资源，
    # 兄弟父下次使用时惰性重建（MCP 惰性重连 / bash 自动重启）。
    task.aclose = sub_agent.close
    return task
