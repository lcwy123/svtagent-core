"""E1 评测骨架：评测驱动 agent 自进化的地基。

目标（2026-11-21 定案，参考阿里 AgentLoop/Evolution 的思路）：不严守单一纪律，
以「通过评测手段实现 agent 自进化」为准绳——
- 每次运行完整记录推理轨迹（trace.jsonl），可回溯、可定位优化点；
- 判分默认看最终工件（确定性验证物是回归门的地基），但 grade 拿得到完整
  轨迹与红信号诊断，想评过程也行；
- Diagnostics 红信号直接指向「改 prompt / 修工具 / 调循环参数」哪一层。

用法（库）::

    runner = EvalRunner(out_dir=tmp_path)
    report = await runner.run(cases)
    report.save(...)          # manifest.json + 每 case 的 verdict/trace

用法（命令行）::

    python -m svtagent.evals <cases 目录...> [--real] [--trust] [--filter ID] [--out 目录] [--concurrency N]

case 发现：目录下每个 *.py 暴露 ``CASES: list[EvalCase]``。
real=True 的 case 需要真实模型与密钥，默认跳过（--real 才跑）。
"""
from __future__ import annotations

import asyncio
import importlib.util
import inspect
import json
import math
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, overload
from uuid import uuid4

from .authority import ExecutionDenied
from .lifecycle import DiagnosticLogger, TaskScope
from .model.base import Model
from .session import Session
from .trajectory import Diagnostics, TrajectoryRecorder, diagnose
from .types import (
    ImageBlock,
    Message,
    ModelResponse,
    RunResult,
    ToolCall,
    ToolResult,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
)

_logger = DiagnosticLogger(__name__)

DEFAULT_OUT_DIR = ".svtagent/evals"


# ---------------------------------------------------------------- case 定义


@dataclass
class EvalCase:
    """一个评测 case：任务 + 模型脚本（或真模型）+ 判分。

    grade 返回 True/False；返回 str 视为失败原因（比 False 信息量大）；
    也可为 async 函数（llm_judge 即异步判分，runner 会 await）。
    """

    id: str
    task: str
    model_factory: Callable[[], Any]           # () -> Model（FakeModel 离线 / 真模型在线）
    grade: Callable[[GradeContext], Any]     # bool | str | awaitable[bool | str]
    tools: Sequence[Any] | None = None         # None = 默认工具集
    system: str | None = None
    max_budget_tokens: int = 50_000            # 预算超限即未完成（复用 P0 机制）
    real: bool = False                         # True = 需要密钥，默认跳过
    output_schema: Any = None                  # pydantic BaseModel 子类；给定时启用结构化输出
    pricing: CostTable | None = None         # 提供则核算本 case 成本
    setup: Callable[[Path], None] | None = None          # 造 fixture 文件（run 前）
    setup_agent: Callable[[Any], Any] | None = None      # 调 agent（可异步，如 connect_mcp）
    agent_kwargs: dict = field(default_factory=dict)     # 透传 Agent 构造器（max_turns/keep_recent...）
    tools_factory: Callable[[], Sequence[Any]] | None = None  # 有状态工具每次评测独立创建，与 tools 互斥


@dataclass
class GradeContext:
    """判分函数的全部视野：最终结果 + 工作目录工件 + 完整轨迹 + 红信号。"""

    agent: Any
    result: RunResult
    workdir: Path
    trajectory: list[dict]
    diagnostics: Diagnostics


@dataclass
class CaseResult:
    id: str
    passed: bool
    detail: str
    usage: Usage
    turns: int
    seconds: float
    stop_reason: str
    diagnostics: Diagnostics
    trace_path: str
    cost: float | None = None                  # 美元；case.pricing 提供时才有
    trace_error: str = ""                      # 轨迹缺失或不完整时记录原因


@dataclass
class CostTable:
    """模型单价（美元 / 百万 token）。价格随官方调整，由调用方提供——内核不内置价格表。

    框架语义里 input_tokens 是总输入（含缓存读/写），计费时按行业惯例拆回：
    未命中部分按 input 价，cache_read / cache_write 各按自己的单价。
    """

    input_per_mtok: float
    output_per_mtok: float
    cache_read_per_mtok: float = 0.0           # Anthropic 惯例约为 input 的 1/10
    cache_write_per_mtok: float = 0.0          # 惯例约为 input 的 1.25 倍

    def cost_of(self, usage: Usage) -> float:
        raw_in = max(
            0, usage.input_tokens - usage.cache_read_tokens - usage.cache_write_tokens
        )
        total = (
            raw_in * self.input_per_mtok
            + usage.output_tokens * self.output_per_mtok
            + usage.cache_read_tokens * self.cache_read_per_mtok
            + usage.cache_write_tokens * self.cache_write_per_mtok
        )
        return total / 1_000_000


# ---------------------------------------------------------------- 判分辅助（outcome 优先）


def file_contains(path: str, text: str, encoding: str = "utf-8") -> Callable[[GradeContext], bool]:
    """最终工件判分：工作目录下某文件包含某文本。"""

    def grade(ctx: GradeContext) -> bool:
        p = ctx.workdir / path
        return p.is_file() and text in p.read_text(encoding=encoding)

    return grade


def file_matches(path: str, pattern: str) -> Callable[[GradeContext], bool]:
    """最终工件判分：某文件匹配正则。"""
    import re

    def grade(ctx: GradeContext) -> bool:
        p = ctx.workdir / path
        return p.is_file() and bool(re.search(pattern, p.read_text(encoding="utf-8")))

    return grade


def final_text_contains(text: str) -> Callable[[GradeContext], bool]:
    """结果判分：最终回复包含某文本。"""

    def grade(ctx: GradeContext) -> bool:
        return text in ctx.result.text

    return grade


def tool_was_called(name: str) -> Callable[[GradeContext], bool]:
    """过程判分（慎用）：轨迹里出现过某工具调用。"""

    def grade(ctx: GradeContext) -> bool:
        return any(
            r.get("type") == "tool_call" and (r.get("data") or {}).get("name") == name
            for r in ctx.trajectory
        )

    return grade


_ResultsByCall = dict[tuple[int, str], ToolResultBlock | None]


def _history_results(ctx: GradeContext, name: str) -> _ResultsByCall:
    """按当前运行中的原始轮次配对，压缩后仍保留相同的轮次。"""
    serial = getattr(ctx.agent, "_run_serial", 0)
    turn = 0
    pending: set[str] = set()
    results: _ResultsByCall = {}
    for message in ctx.agent.messages:
        if message.role == "assistant":
            pending.clear()
            if serial:
                if not message.run_turn or message.run_turn[0] != serial:
                    continue
                turn = message.run_turn[1]
            else:
                turn += 1
            calls = [b for b in message.blocks if isinstance(b, ToolUseBlock)]
            counts = Counter(b.id for b in calls)
            pending = {b.id for b in calls if b.id and b.name == name and counts[b.id] == 1}
        elif pending:
            for block in message.blocks:
                if isinstance(block, ToolResultBlock) and block.call_id in pending:
                    key = (turn, block.call_id)
                    results[key] = None if key in results and results[key] != block else block
    return results


def _trace_results(ctx: GradeContext, name: str) -> _ResultsByCall:
    """只看最近一次 run。重复编号及冲突的结果均不能采信。"""
    turn = 0
    calls: dict[str, str | None] = {}
    results: _ResultsByCall = {}
    for row in ctx.trajectory:
        kind, data = row.get("type"), row.get("data") or {}
        if kind == "run_start":
            turn = 0
            calls.clear()
            results.clear()
        elif kind == "turn_start":
            turn = data.get("turn") or turn + 1
            calls.clear()
        elif kind == "tool_call" and data.get("call_id"):
            turn = turn or 1
            cid = data["call_id"]
            if cid in calls:
                calls[cid] = None
                results[turn, cid] = None
            else:
                calls[cid] = data.get("name")
        elif kind == "tool_result":
            result = data.get("result")
            if not isinstance(result, dict):
                continue
            cid = result.get("call_id")
            if not cid or calls.get(cid) != name:
                continue
            error, content = result.get("is_error"), result.get("content")
            if not isinstance(error, bool) or not isinstance(content, str):
                continue
            if "content_chars" in data:
                content = content[:data["content_chars"]]
            elif re.fullmatch(r"\.\.\.\[截断，原始 \d+ 字符\]", content[4000:]):
                content = content[:4000]  # 旧轨迹的显示后缀
            span = result.get("marker_span")
            block = ToolResultBlock(cid, content, error, result.get("execution", ""),
                                    tuple(span) if span else None)
            key = (turn, cid)
            results[key] = None if key in results and results[key] != block else block
    return results


def _count_results(ctx: GradeContext, name: str, *, error: bool, contains: str | None) -> int:
    history = _history_results(ctx, name)
    trace = _trace_results(ctx, name)
    count = 0
    for key in history.keys() | trace.keys():
        primary = history.get(key)
        secondary = trace.get(key)
        if (key in history and primary is None) or (key in trace and secondary is None):
            continue
        if primary and secondary and primary.is_error != secondary.is_error:
            continue
        block = primary or secondary
        if block is None or block.is_error is not error or block.execution in ("unverified", "recorded", "unknown"):
            continue
        if not error and block.execution not in ("", "executed"):
            continue
        if block.cleared and secondary:
            block = secondary
        content = block.content
        parts = [] if block.cleared else [content]
        if block.marker_span and parts:
            start, end = block.marker_span
            parts = [content[:start], content[end:]]
        if not contains or any(contains in part for part in parts):
            count += 1
    return count


def tool_succeeded(name: str, *, contains: str | None = None,
                   times: int = 1) -> Callable[[GradeContext], bool | str]:
    """过程判分（结果导向）：该工具至少 times 次成功执行且结果已进入模型上下文。

    与 tool_was_called（只看轨迹里有没有事件）不同——这里要求真实执行的
    **成功结果**存在，FakeModel 的台词不再能替代工具行为（2026-11-26 审查
    R6-4：此前离线门一半判分只看台词，read_file 弄坏 + 权限全放行仍 10/10，
    已实测变异）。慎用纪律同 tool_was_called。"""
    def grade(ctx: GradeContext) -> bool | str:
        count = _count_results(ctx, name, error=False, contains=contains)
        return count >= times or f"{name} 成功执行 {count} 次，期望 ≥ {times} 次"
    return grade


def tool_failed(name: str, *, contains: str = "") -> Callable[[GradeContext], bool | str]:
    """过程判分：该工具的调用结果为错误（且含指定文案），证明错误被回喂。"""
    def grade(ctx: GradeContext) -> bool | str:
        hit = _count_results(ctx, name, error=True, contains=contains)
        return bool(hit) or f"{name} 没有产生含「{contains}」的错误结果"
    return grade


_Grade = Callable[[GradeContext], bool | str | Awaitable[bool | str]]


@overload
def all_of(*grades: Callable[[GradeContext], bool | str]) -> Callable[[GradeContext], bool | str]: ...


@overload
def all_of(*grades: _Grade) -> _Grade: ...


def all_of(*grades: _Grade) -> _Grade:
    """按顺序判分，只接受 True，首个失败即停止。遇到异步判分时返回可等待对象。"""

    async def finish(ctx: GradeContext, pending: Awaitable[bool | str], start: int) -> bool | str:
        result = await pending
        for check in grades[start:]:
            if result is not True:
                break
            value = check(ctx)
            result = await value if inspect.isawaitable(value) else value
        return result if isinstance(result, (bool, str)) else False

    def grade(ctx: GradeContext) -> bool | str | Awaitable[bool | str]:
        for index, check in enumerate(grades):
            result = check(ctx)
            if inspect.isawaitable(result):
                return finish(ctx, result, index + 1)
            if result is not True:
                return result if isinstance(result, str) else False
        return True

    return grade


# ---------------------------------------------------------------- 运行器


async def _close_agent(agent) -> asyncio.CancelledError | None:
    """在当前任务内完成 Agent.close，并带回清理期间新到的外部取消。

    必须在当前任务内调用：MCP 连接的 anyio cancel scope 绑定创建它的任务，
    换任务关闭会破坏作用域归属。清理进度与重试边界由 Agent.close 统一
    处理（资源自身取消记失败不重试，外部取消只重试当前步骤后传播），这里
    不再整段重跑 close()，避免无界重入与重复释放。
    """
    try:
        await agent.close()
    except asyncio.CancelledError as exc:
        return exc
    except Exception as exc:
        _logger.debug("评测资源关闭失败", exc_info=exc)
    return None


async def _run_bounded(coros, cancel_signal: asyncio.Event | None = None) -> list:
    """在统一任务作用域内运行同批用例任务，任一取消/异常先回收其余任务。

    作用域从第一个用例任务创建开始覆盖到最后一个工作任务与辅助监听任务
    （``cancel_signal.wait()``）退出：任何创建失败、普通异常、BaseException
    或外部/内部取消都会取消已登记任务并等待其真正结束，未调度协程关闭。
    cancel_signal 由子任务在收到取消时（进入清理前）立即置位，避免清理尚未
    完成时其他同批任务仍在继续执行。
    """
    coros = list(coros)
    index = 0
    tasks: list[asyncio.Task] = []
    failure: tuple[str, BaseException | None] | None = None
    async with TaskScope(name="eval-batch") as scope:
        try:
            for coro in coros:
                index += 1
                tasks.append(scope.spawn(coro))
        except BaseException:
            for rest in coros[index:]:
                rest.close()
            raise
        signal_waiter: asyncio.Task | None = None
        while True:
            pending = {t for t in tasks if not t.done()}
            if not pending:
                break
            if (cancel_signal is not None and not cancel_signal.is_set()
                    and (signal_waiter is None or signal_waiter.done())):
                signal_waiter = scope.spawn(cancel_signal.wait())
            waiters: set = set(pending)
            if signal_waiter is not None and not signal_waiter.done():
                waiters.add(signal_waiter)
            await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            if cancel_signal is not None and cancel_signal.is_set():
                failure = ("cancelled", None)
                break
            if signal_waiter is not None and signal_waiter.done():
                if signal_waiter.cancelled():
                    failure = ("cancelled", None)
                    break
                exc = signal_waiter.exception()
                if exc is not None:
                    failure = ("error", exc)
                    break
                # wait() 正常返回意味着事件已置位；若事件尚未置位说明监听任务
                # 被异常地提前完成，按管理失败处理，不能继续空转重建。
                if cancel_signal is not None and not cancel_signal.is_set():
                    failure = ("error", RuntimeError("取消监听任务提前结束"))
                    break
            for task in tasks:
                if not task.done():
                    continue
                if task.cancelled():
                    failure = ("cancelled", None)
                    break
                exc = task.exception()
                if exc is not None:
                    failure = ("error", exc)
                    break
            if failure is not None:
                break
        if failure is None and signal_waiter is not None and signal_waiter.done():
            # 用例任务已完成但监听任务异常/取消结束（例如被外部取消），
            # 不能当作正常成功结果忽略，需让本次运行取消并排空。
            if signal_waiter.cancelled():
                failure = ("cancelled", None)
            else:
                exc = signal_waiter.exception()
                if exc is not None:
                    failure = ("error", exc)
                elif cancel_signal is not None and not cancel_signal.is_set():
                    failure = ("error", RuntimeError("取消监听任务提前结束"))
        if failure is None:
            # 全部用例任务已完成；作用域退出时回收仍在等待的监听任务。
            return [t.result() for t in tasks]
        saw_cancel = await scope.cancel_and_drain()
        if failure[0] == "error" and isinstance(failure[1], ExecutionDenied):
            raise failure[1]   # 执行授权拒绝优先于并发取消传播（不得吞成普通取消）
        if failure[1] is None or saw_cancel:
            raise asyncio.CancelledError
        raise failure[1]


class _CaseIdConflict(ValueError):
    pass


def _check_case_dirs(cases: Sequence[EvalCase], sources: Sequence[Path] | None = None) -> None:
    """目录名跨平台可复现。运行 fixture 或启动并发任务前先检查冲突。"""
    from unicodedata import normalize

    seen: dict[str, str] = {}
    for i, case in enumerate(cases):
        key = normalize("NFC", os.path.normpath(case.id).casefold())
        label = f"{case.id!r} ({sources[i]})" if sources is not None else f"{case.id!r} (#{i + 1})"
        if key in seen:
            raise _CaseIdConflict(f"评测用例工作目录重复，{seen[key]} 与 {label}，请使用不同的 ID")
        seen[key] = label


class EvalRunner:
    """跑一组 EvalCase：每 case 独立工作目录 + 轨迹记录 + 判分 + 报告。"""

    def __init__(self, out_dir: str | Path = DEFAULT_OUT_DIR) -> None:
        self.out_dir = Path(out_dir)

    async def run(
        self,
        cases: Sequence[EvalCase],
        *,
        real: bool = False,
        workdir_prefix: str | Path | None = None,
        on_case: Callable[[CaseResult], None] | None = None,
        max_concurrency: int = 1,
    ) -> EvalReport:
        """跑全部 case。max_concurrency>1 时有界并发（workdir/轨迹本就 per-case
        隔离，安全）：--real 批量与 hillclimb 迭代是纯墙钟浪费，5 并发约 5× 提速。
        结果按输入顺序归位（报告可复现），on_case 在各 case 完成时即触发。
        """
        # 同秒启动的多轮评测也要隔离工件。目录仍由 run_case 在授权后创建。
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex
        prefix = Path(workdir_prefix) if workdir_prefix else self.out_dir / run_id
        runnable = [c for c in cases if not (c.real and not real)]
        _check_case_dirs(runnable)
        skipped = [c.id for c in cases if c.real and not real]

        async def _one(case: EvalCase, cancel_signal=None) -> CaseResult:
            r = await self.run_case(case, prefix / case.id,
                                    _cancel_signal=cancel_signal)
            if on_case is not None:
                try:
                    on_case(r)
                except Exception as exc:
                    _logger.debug("评测结果回调失败", exc_info=exc)
            return r

        if max_concurrency <= 1:
            results = [await _one(c) for c in runnable]  # 串行：默认行为不变
        else:
            sem = asyncio.Semaphore(max_concurrency)
            cancel_signal = asyncio.Event()

            async def _bounded(case: EvalCase) -> CaseResult:
                async with sem:
                    return await _one(case, cancel_signal)

            results = await _run_bounded(
                [_bounded(c) for c in runnable], cancel_signal)
        from . import (
            __version__ as _version,  # 框架版本进元数据（多版本对比的数据基础）
        )
        from .buildinfo import commit as _commit  # 提交戳：版本暂停期间的可追溯锚点

        return EvalReport(
            cases=results,
            skipped=skipped,
            meta={"run_id": run_id, "framework_version": _version,
                  "framework_commit": _commit(),
                  "real": real, "started": time.strftime("%Y-%m-%d %H:%M:%S")},
            out_dir=self.out_dir,
        )

    async def run_case(self, case: EvalCase, workdir: Path, *,
                       _cancel_signal: asyncio.Event | None = None) -> CaseResult:
        from .agent import Agent

        # 新样本（含 setup 写夹具）之前校验执行授权：失权后不得继续产生副作用。
        guard = case.agent_kwargs.get("execution_authority")
        if guard is not None:
            await guard.authorize("sample", case.id)
        agent = None
        try:
            workdir.mkdir(parents=True, exist_ok=True)
            if case.setup is not None:
                case.setup(workdir)   # D-7：setup 抛错收敛成该 case 失败（此前炸整批）
        except ExecutionDenied:
            raise
        except Exception as e:
            _logger.debug("评测初始化失败", exc_info=e)
            return CaseResult(id=case.id, passed=False,
                              detail=f"setup 失败: {type(e).__name__}: {e}",
                              usage=Usage(), turns=0, seconds=0, stop_reason="error",
                              diagnostics=diagnose([]), trace_path="")
        recorder = TrajectoryRecorder(workdir / "trace.jsonl")
        t0 = time.monotonic()
        result: RunResult | None = None

        def capture_end(event) -> None:
            # 运行异常时，Agent 先报告已消耗的用量，再把异常抛给调用方。
            nonlocal result
            result = event.data["result"]

        detail = ""
        passed = False
        cancel_exc: asyncio.CancelledError | None = None
        try:
            # TG：评测无人值守——默认不暴露 ask_user（模型调它也会被降级
            # 回喂，不会挂起卡死）；个别 case 需测问答可经 agent_kwargs 覆写
            kwargs = {"permission_mode": "allow_all", "interactive": False,
                      **case.agent_kwargs}
            if case.tools_factory is not None and case.tools is not None:
                raise ValueError("评测用例的 tools 和 tools_factory 不能同时设置")
            tools = case.tools_factory() if case.tools_factory is not None else case.tools
            agent = Agent(
                case.model_factory(),
                tools,
                workdir=workdir,
                system=case.system,
                max_budget_tokens=case.max_budget_tokens,
                **kwargs,
            )
            recorder.attach(agent)
            if case.setup_agent is not None:
                r = case.setup_agent(agent)
                if hasattr(r, "__await__"):
                    await r
            unsubscribe = agent.on("run_end", capture_end)
            try:
                result = await agent.run(case.task, output_schema=case.output_schema)
            finally:
                unsubscribe()
            g = case.grade(GradeContext(agent, result, workdir, recorder.rows,
                                        diagnose(recorder.rows)))
            if inspect.isawaitable(g):          # llm_judge 等异步判分
                g = await g
            if g is True:
                passed = True
            elif isinstance(g, str):
                detail = g
            else:
                detail = "判分未通过"
        except asyncio.CancelledError as exc:
            cancel_exc = exc
            if _cancel_signal is not None:
                _cancel_signal.set()
        except ExecutionDenied:
            # 执行授权拒绝：不是单 case 的业务失败，必须中止整个评测运行，
            # 不得把拒绝文本当作普通失败结果继续下一 case。
            raise
        except Exception as e:
            _logger.debug("评测运行失败", exc_info=e)
            detail = f"运行异常: {type(e).__name__}: {e}"
        finally:
            if recorder is not None:
                recorder.close()
            if agent is not None:
                cleanup_cancel = await _close_agent(agent)
                if cleanup_cancel is not None:
                    if _cancel_signal is not None:
                        _cancel_signal.set()
                    if cancel_exc is None:
                        cancel_exc = cleanup_cancel
        if cancel_exc is not None:
            raise cancel_exc
        # 未启动或未取得终态时没有费用数据，区别于确实使用了零个 token。
        cost = case.pricing.cost_of(result.usage) if result is not None and case.pricing else None
        if result is None:
            result = RunResult(stop_reason="error")
        return CaseResult(
            id=case.id,
            passed=passed,
            detail=detail,
            usage=result.usage,
            turns=result.turns,
            seconds=round(time.monotonic() - t0, 3),
            stop_reason=result.stop_reason,
            diagnostics=diagnose(recorder.rows),
            trace_path=str(recorder.path) if recorder.rows and not recorder.error else "",
            cost=cost,
            trace_error=recorder.error,
        )


@dataclass
class EvalReport:
    cases: list[CaseResult]
    skipped: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    out_dir: Path | None = None

    @property
    def passed_count(self) -> int:
        return sum(1 for c in self.cases if c.passed)

    @property
    def pass_rate(self) -> float:
        return self.passed_count / len(self.cases) if self.cases else 0.0

    @property
    def total_cost(self) -> float | None:
        """全部 case 成本合计（美元）；无任何 case 提供定价时为 None。"""
        costs = [c.cost for c in self.cases if c.cost is not None]
        return sum(costs) if costs else None

    def save(self, directory: str | Path | None = None) -> Path:
        """落盘 manifest.json（汇总 + 每 case 判分与红信号）；trace 已在 case 目录。"""
        d = Path(directory) if directory else self.out_dir
        if d is None:
            raise ValueError("未指定报告目录")
        d.mkdir(parents=True, exist_ok=True)
        summary = {"passed": self.passed_count, "total": len(self.cases),
                   "rate": round(self.pass_rate, 4), "skipped": self.skipped}
        if self.total_cost is not None:
            summary["cost_usd"] = round(self.total_cost, 6)
        manifest = {
            "meta": self.meta,
            "summary": summary,
            "cases": [asdict(c) for c in self.cases],
        }
        path = d / "manifest.json"
        # 并发评测可同时更新兼容路径。读者应始终读到一份完整清单。
        temp = d / f".manifest-{uuid4().hex}.tmp"
        try:
            temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        return path


# ---------------------------------------------------------------- E2：llm_judge / 成本 / 会话转 case

JUDGE_SYSTEM = (
    "你是独立的评审员（judge），只评不改、不亲自完成任务。"
    "按给出的评分标准对 agent 的工作打分，只输出 JSON，不要输出其他内容。"
)


@dataclass
class Rubric:
    """评分标准：逐条判据（等权），总分 0-10，达到 pass_threshold 即通过。"""

    criteria: list[str]
    pass_threshold: float = 7.0


def _text_response_error(resp: ModelResponse) -> str:
    """判分和提案都只请求文本，截断或带工具调用的回复不能用来做决定。"""
    if resp.stop_reason != "end_turn":
        return f"未正常结束（{resp.stop_reason or '缺少停止原因'}）"
    if resp.tool_calls or any(isinstance(b, ToolUseBlock) for b in resp.message.blocks):
        return "返回了未请求的工具调用"
    return ""


def llm_judge(
    judge_model: Model,
    rubric: Rubric,
    *,
    max_score: float = 10.0,
) -> Callable[[GradeContext], Any]:
    """llm_judge：judge≠worker——用独立模型按 rubric 评审轨迹与结果（异步判分）。

    评审输入：用户任务、最终答复、轨迹摘要（工具调用序列与成败红信号——
    这正是 E1 轨迹记录的用途之一）。要求 judge 输出
    ``{"score": 0-10, "reasons": [...]}``；score >= pass_threshold 通过。
    输出无法解析按未通过处理（detail 带原始输出便于排查 judge 本身）。
    """

    async def grade(ctx: GradeContext) -> bool | str:
        traj_lines: list[str] = []
        for r in ctx.trajectory:
            data = r.get("data") or {}
            if r.get("type") == "tool_call":
                args = json.dumps(data.get("input", {}), ensure_ascii=False)[:200]
                traj_lines.append(f"调用 {data.get('name')}({args})")
            elif r.get("type") == "tool_result":
                res = data.get("result") or {}
                tag = "错误" if res.get("is_error") else "成功"
                traj_lines.append(f"  -> {tag}: {str(res.get('content', ''))[:200]}")
        task = next(
            (m.text for m in ctx.agent.messages if m.role == "user" and m.text),
            ctx.result.text,
        )
        prompt = (
            f"# 用户任务\n{task}\n\n"
            f"# 最终答复\n{ctx.result.text or '(无)'}\n\n"
            f"# 执行轨迹\n" + ("\n".join(traj_lines) or "（无工具调用）") + "\n\n"
            f"# 评分标准（满分 {max_score:g}，各条等权）\n"
            + "\n".join(f"- {c}" for c in rubric.criteria)
            + f"\n\n输出 JSON：{{\"score\": 0-{max_score:g} 的数字, \"reasons\": [\"…\"]}}。只输出 JSON。"
        )
        resp = None
        for attempt in range(3):   # D-7：judge 瞬时错误退避重试（此前限流被当成能力失败）
            try:
                resp = await judge_model.complete(
                    [Message.user(prompt)], [], system=JUDGE_SYSTEM
                )
                break
            except Exception as e:
                from .model.retry import is_transient_model_error as _iso

                if not _iso(e) or attempt == 2:
                    raise
                await asyncio.sleep(2 ** attempt)
        if resp is None:
            return "judge 无响应"
        if error := _text_response_error(resp):
            return f"judge {error}"
        m = re.search(r"\{.*\}", resp.text, re.DOTALL)
        if m is None:
            return f"judge 输出无法解析（未找到 JSON）: {resp.text[:200]}"
        try:
            verdict = json.loads(m.group(0))
            raw_score = verdict["score"]
            if isinstance(raw_score, bool):
                return "judge 分数不能是布尔值"
            score = float(raw_score)
            if not math.isfinite(score) or not 0 <= score <= max_score:
                return f"judge 分数超出允许范围 0–{max_score:g}"
            reasons = verdict.get("reasons")
            if reasons is None:
                reasons = []
            elif isinstance(reasons, str):
                reasons = [reasons]   # D-7：字符串理由整体保留（此前 "; ".join 逐字拆散）
            elif not isinstance(reasons, list):
                return "judge 理由格式错误"
        except (ValueError, KeyError, TypeError, OverflowError, RecursionError) as e:
            return f"judge 输出解析失败（{type(e).__name__}）: {resp.text[:200]}"
        if score >= rubric.pass_threshold:
            return True
        reasons_text = "; ".join(str(x) for x in reasons) or "未给出理由"
        return f"judge 打分 {score:g}/{max_score:g}（阈值 {rubric.pass_threshold:g}）: {reasons_text}"

    return grade


class ReplayModel(Model):
    """按既有会话的 assistant 消息顺序回放（from_session 缺省工厂）。

    from_session 按回放策略附带历史结果。没有历史结果的调用进入正常工具管线。
    """

    name = "replay"

    def __init__(self, responses: list[ModelResponse]) -> None:
        self.responses = deepcopy(responses)

    async def complete(self, messages, tools, *, system=None, on_delta=None,
                       on_thinking=None, opts=None, dynamic_system=None) -> ModelResponse:
        if not self.responses:
            raise AssertionError("ReplayModel 回放脚本已用尽（会话比回放长？）")
        return self.responses.pop(0)


def _message_to_response(m: Message) -> ModelResponse:
    calls = [ToolCall(b.id, b.name, dict(b.input)) for b in m.blocks if isinstance(b, ToolUseBlock)]
    return ModelResponse(message=m, text=m.text, tool_calls=calls, usage=Usage(),
                         stop_reason=m.stop_reason)


def _replay_script(messages: list[Message], mode: str, structured: bool) -> list[ModelResponse]:
    """单轮内配对，历史证据不跨轮使用。离线结果不触发工具调度或真实执行事件。"""
    script = []
    for i, message in enumerate(messages):
        if message.role != "assistant":
            continue
        response = _message_to_response(message)
        script.append(response)
        if not response.tool_calls:
            continue
        records = {}
        j = i + 1
        while j < len(messages) and messages[j].role == "user":
            current = None
            for block in messages[j].blocks:
                if isinstance(block, ToolResultBlock):
                    current = ToolResult(block.call_id, block.content, block.is_error,
                                         execution=block.execution, marker_span=block.marker_span)
                    records[block.call_id] = None if block.call_id in records else current
                elif current and isinstance(block, ImageBlock):
                    current.images.append(block.path)
                else:
                    current = None
            j += 1
        for call in response.tool_calls:
            record = records.get(call.id)
            legacy_truncated = (record and not record.execution and record.is_error and
                                record.content == "模型输出被 max_tokens 截断，工具参数可能不完整，未执行；请重试")
            if structured and call.name == "final_answer":
                if record and not record.is_error and record.execution in ("submitted", ""):
                    continue  # 仅校验已提交答案，无工具副作用
            elif not legacy_truncated and (mode == "live" or (
                    mode == "verified" and record and record.execution == "executed")):
                continue
            if record is None:
                record = ToolResult(call.id, "[缺少唯一的历史结果，跳过执行]", is_error=True)
            record.execution = "recorded"
            response.recorded_results[call.id] = record
    if script and script[-1].tool_calls:
        # 预算中止等会话没有下一条助手回复，不能伪造成功结束。
        script.append(ModelResponse(Message.assistant("[历史会话在工具批次后结束]"),
                                    stop_reason="incomplete"))
    return script


def from_session(
    path: str | Path,
    *,
    grade: Callable[[GradeContext], Any],
    model_factory: Callable[[], Model] | None = None,
    task_text: str | None = None,
    replay_mode: str = "verified",
    **case_kwargs: Any,
) -> EvalCase:
    """把真实会话 JSONL 转成 EvalCase（线上轨迹沉淀为评测集——AgentLoop 思路）。

    - model_factory 缺省用 ReplayModel 按会话 assistant 消息顺序回放；
    - verified 只重跑有派发证据的调用，recorded 仅读历史，live 使用当前权限重跑；
    - task 取会话首条带文本的 user 消息（task_text 可覆盖）；
    - grade 必须由调用方提供（确定性验证物纪律不变）；
    - 其余 kwargs 透传 EvalCase（setup/real/pricing...）。
    """
    if replay_mode not in ("verified", "recorded", "live"):
        raise ValueError("replay_mode 应为 verified、recorded 或 live")
    if model_factory is not None and replay_mode != "verified":
        raise ValueError("自定义 model_factory 不使用会话回放策略")
    messages = Session(Path(path)).load(repair_tail=False)
    task = task_text or next(
        (m.text for m in messages if m.role == "user" and m.text), ""
    )
    if not task:
        raise ValueError(f"会话 {path} 中没有可用的 user 任务文本")
    if model_factory is None:
        responses = _replay_script(messages, replay_mode, case_kwargs.get("output_schema") is not None)
        if replay_mode == "live":
            case_kwargs["agent_kwargs"] = {"permission_mode": "default",
                                           **case_kwargs.get("agent_kwargs", {})}
        def replay_model() -> ReplayModel:
            return ReplayModel(responses)

        model_factory = replay_model
    return EvalCase(
        id=f"session_{Path(path).stem}",
        task=task,
        model_factory=model_factory,
        grade=grade,
        **case_kwargs,
    )


# ---------------------------------------------------------------- 命令行入口


def load_cases(directory: str | Path) -> list[EvalCase]:
    """发现目录下所有 *.py 里的 CASES 列表（文件名排序，保证可复现）。"""
    return [case for case, _ in _discover_cases(directory)]


def _discover_cases(directory: str | Path):
    for f in sorted(Path(directory).glob("*.py")):
        if f.name.startswith("_"):
            continue
        spec = importlib.util.spec_from_file_location(f"evals_{f.stem}", f)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        items = getattr(mod, "CASES", None)
        if items:
            for case in items:
                yield case, f


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m svtagent.evals",
        description="跑评测：目录下每个 *.py 暴露 CASES: list[EvalCase]（文件名排序，可复现）",
    )
    p.add_argument("cases_dir", nargs="+", help="case 目录（可多个，全部加载合并跑）")
    p.add_argument("--real", action="store_true", help="包含 real=True 的 case（需真实模型与密钥）")
    p.add_argument("--trust", action="store_true", help="与 --real 配合，记录对用例目录 .svtagent/.env 的信任")
    p.add_argument("--filter", default=None, metavar="ID", help="只跑 id 含该子串的 case")
    p.add_argument("--out", default=DEFAULT_OUT_DIR, metavar="目录", help="报告与运行产物目录")
    p.add_argument("--concurrency", type=int, default=1, metavar="N",
                   help="并发 case 数（默认 1 串行；--real 批量时提高 N 提速）")
    args = p.parse_args(list(sys.argv[1:] if argv is None else argv))

    if args.real:
        # real case 需要密钥：与 CLI 同一套信任规则（D-1）。cases 目录的
        # .env 属仓库自带文件，未信任即拒绝——同样防 BASH_ENV/端点改道注入。
        from .envfile import is_trusted, load_env_file, trust

        dirs = [Path(d).resolve() for d in args.cases_dir]
        # 读取任何目录的配置前统一确认，以免前一个目录的配置改变后续判断。
        for env_dir in dirs:
            if ((env_dir / ".svtagent" / ".env").is_file()
                    and not is_trusted(env_dir)
                    and os.environ.get("SVTAGENT_TRUST_WORKDIR") != "1"):
                if not args.trust:
                    sys.exit(f"{env_dir} 含未受信任的 .svtagent/.env，未加载。"
                             "确认目录可信后加 --trust，或设置 SVTAGENT_TRUST_WORKDIR=1")
                trust(env_dir)
        for env_dir in dirs:
            load_env_file(env_dir / ".svtagent" / ".env")
        load_env_file(Path.home() / ".svtagent" / ".env")
    cases, sources = [], []
    for d in args.cases_dir:
        for case, source in _discover_cases(d):
            if not args.filter or args.filter in case.id:
                cases.append(case)
                sources.append(source)
    try:
        selected = [(c, f) for c, f in zip(cases, sources) if args.real or not c.real]
        _check_case_dirs([c for c, _ in selected], [f for _, f in selected])
    except _CaseIdConflict as error:
        print(error, file=sys.stderr)
        return 2
    if not cases:
        print(f"目录 {', '.join(args.cases_dir)} 下没有找到 case（每个 *.py 暴露 CASES 列表）")
        return 2

    async def _run():
        # D-7：不传 workdir_prefix → 产物落 out/<run_id>/，同一 --out 多轮
        # 互不复用（此前 out/<case_id> 跨轮复用，旧工件造成假通过，实测）
        return await EvalRunner(out_dir=args.out).run(
            cases, real=args.real, max_concurrency=args.concurrency,
        )

    report = asyncio.run(_run())
    if not report.cases:
        print("没有可执行的 case（过滤后为空，或全部为 real 且未带 --real）")
        return 2
    for c in report.cases:
        flag = "✓" if c.passed else "✗"
        flags = ",".join(c.diagnostics.red_flags())
        tail = f"  [{flags}]" if flags and not c.passed else ""
        extra = f"  {c.detail}" if c.detail else ""
        cost = f" ${c.cost:.4f}" if c.cost is not None else ""
        print(f"{flag} {c.id}  {c.turns}轮 {c.usage.input_tokens}+{c.usage.output_tokens}tok "
              f"{c.seconds}s{cost}{extra}{tail}")
    for sid in report.skipped:
        print(f"- {sid}（real，跳过；--real 才跑）")
    print(f"\n通过 {report.passed_count}/{len(report.cases)}（{report.pass_rate:.0%}）")
    report.save(Path(args.out) / report.meta["run_id"])
    manifest = report.save()
    print(f"报告: {manifest}")
    return 0 if report.passed_count == len(report.cases) else 1


if __name__ == "__main__":
    sys.exit(main())
