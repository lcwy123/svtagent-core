"""Agent：智能体循环。框架只管机制，模型管决策。

循环 = while：补全 -> 有工具调用则执行并回喂 -> 否则结束。
不做任何流程编排；多智能体 = 把一个 Agent 注册为另一个的工具。

工具执行管线（每次调用走同一条六步路，见 _dispatch）：
查找 -> schema 校验 -> 权限裁决 -> 执行(超时) -> 截断 -> 发事件回喂。
一切错误以 is_error 的 ToolResult 回喂模型，永不打断循环。

结构化输出（run(output_schema=...)）：向模型注入 final_answer 出口工具，
完成后由模型调用提交结果；参数经 pydantic 校验，不符则按普通工具错误
回喂自纠——全 provider 便携，不依赖各家 response_format 兼容性。
"""
from __future__ import annotations

import asyncio
import inspect
import json
import random
import time
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel, TypeAdapter, ValidationError

from .authority import ExecutionDenied, guard_model
from .compaction import (
    COMPACTION_PROMPT,
    COMPACTION_PROMPT_END,
    COMPACTION_SYSTEM,
    clear_tool_results_with_edits,
    find_safe_cut,
    find_summary_cut,
    render_for_summary,
    summary_blocks,
)
from .events import EventBus
from .lifecycle import (
    CleanupReport,
    CleanupStep,
    DiagnosticLogger,
    TaskScope,
    run_cleanup_steps,
)

# ---------------------------------------------------------------- 模型错误分类
# 瞬时错误识别与 Retry-After 解析已抽到 model/retry.py（provider 层关注点）；
# 此处保留旧导入路径（测试与外部用户从 svtagent.agent 导入仍可用）
from .model.retry import (
    ContextOverflowError,
    is_context_overflow,
    is_transient_model_error,
    retry_after_seconds,
)
from .permissions import Allow, Ask, AskHandler, Deny, Hook, Suspend, default_hook
from .session import Session, SessionStore
from .skills import SkillRegistry, skill_read_tool
from .stall import StallDetector
from .tools.base import GuardedTool, Tool, ToolError, ToolRegistry, _same_argument, tool
from .tools.builtin import MemoryScope, default_memory_scopes, default_tools
from .types import (
    Answer,
    Block,
    ImageBlock,
    Message,
    ModelResponse,
    RunResult,
    TextBlock,
    ToolCall,
    ToolResult,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
    message_from_dict,
    message_to_dict,
    tool_batch_error,
)

# ---------------------------------------------------------------- 结构化输出

_logger = DiagnosticLogger(__name__)
_FINAL_ANSWER_NAME = "final_answer"


def _structured_output_spec(output_schema: type[BaseModel]) -> tuple[Tool, Any]:
    """结构化输出：构造 final_answer 出口工具 + 校验函数。

    校验失败抛 pydantic.ValidationError，由 run 循环按普通工具错误回喂
    让模型自纠——复用既有错误回喂管线，全 provider 便携。pydantic 无法
    校验裸 JSON Schema dict（SchemaError），故只收 BaseModel 子类。
    """
    if not (isinstance(output_schema, type) and issubclass(output_schema, BaseModel)):
        raise TypeError(
            "output_schema 需为 pydantic BaseModel 子类"
            "（框架校验依赖 pydantic，裸 JSON Schema dict 无法直接校验）"
        )
    schema = output_schema.model_json_schema()
    schema.pop("title", None)

    def validate(input_: dict):
        return output_schema.model_validate(input_)

    tool = Tool(
        name=_FINAL_ANSWER_NAME,
        description=(
            "任务完成后调用本工具提交最终结构化结果。"
            "arguments 必须严格符合 parameters 描述的 JSON Schema；完成工作前不要调用。"
        ),
        parameters=schema,
        func=lambda **kw: kw,  # 不会被真正执行（run 循环拦截）
        parallel_safe=True,
        risk="read_only",
    )
    return tool, validate


def _schema_hint(tool: Tool, cap: int = 800) -> str:
    """工具参数 JSON Schema 的紧凑提示（校验错误回喂时附上，加速模型自纠）。"""
    try:
        s = json.dumps(tool.parameters, ensure_ascii=False)
    except (TypeError, ValueError):  # pragma: no cover — parameters 恒为 dict，防御性
        return ""
    return s[:cap] + "…" if len(s) > cap else s


def _propagate_depth(agent: Agent, depth: int, _seen: set[int] | None = None) -> None:
    """自顶向下标注委派深度（agent._depth + 其 task 工具包裹的子代理递归 +1）。

    子代理通常先于父构造（as_tool 在子上调用），彼时的深度标注是临时的；
    父构造完成时从这里整树刷新。共享/diamond 接线（同一实例被多层包裹）
    以最深的路径为准之外后写者胜，语义上取「构造顺序最后的父」——depth
    防环守卫保证最坏情形只是标注偏差而非死循环。
    """
    if _seen is None:
        _seen = set()
    if id(agent) in _seen:
        return
    _seen.add(id(agent))
    agent._depth = depth
    for t in agent.registry.all():
        sub = getattr(t, "_sub_agent", None)
        if sub is not None:
            _propagate_depth(sub, depth + 1, _seen)


_ARGUMENTS = TypeAdapter(dict[str, Any])


class RunSuspended(Exception):
    """内部信号：run 循环据此挂起。kind="approval" 权限裁决返回 Suspend
    （见 permissions.Suspend）；kind="question" user_input 工具等待回答
    （TG，见 tools/base.py 协议标记）。"""

    def __init__(self, call: ToolCall, reason: str = "", kind: str = "approval",
                 preview: dict | None = None, approval_input: dict | None = None) -> None:
        super().__init__(reason or call.name)
        self.approval_input = approval_input
        self.call = call
        self.reason = reason
        self.kind = kind
        self.preview = preview   # 挂起动作的人类可读摘要（Suspend.preview 原样携带）
        self.sibling_results: list[ToolResult] = []  # 同批并行/后续调用被取消的合成结果


@dataclass
class _SuspendState:
    """挂起现场：resume 所需的全部内存态（v1 同进程；跨进程转交由平台负责）。"""

    call: ToolCall          # 待审批的工具调用
    reason: str
    turn: int               # 挂起时的轮数（resume 从下一轮继续）
    usage: Usage            # 预算计数保留
    final_tool: Tool | None  # 结构化输出出口工具（若有）
    validate: Any
    max_turns: int          # 本次 run 的有效轮数上限（run 级覆盖保留）
    max_budget_tokens: int | None  # 本次 run 的有效预算上限
    model_opts: dict | None = None  # 本次 run 的请求级参数覆盖
    approval_input: dict | None = None  # 首次裁决时已验证、含默认值的实际参数
    resuming: bool = False  # 并发 resume 守卫
    restored: bool = False  # 平台可在 restore 后、resume 前才绑定会话
    question: bool = False  # TG：待处理是问答（resume 只收 Answer）而非审批
    preview: dict | None = None  # 挂起动作的人类可读摘要（随快照跨进程携带）


def _limit_content(result: ToolResult, original: str, limit: int) -> None:
    """含截断标记的首尾摘录。重新分配提醒空间时始终从原文截取。"""
    if len(original) <= limit:
        return
    marker = f"\n... [结果过长已截断，原始 {len(original)} 字符，中段省略] ...\n"
    if len(marker) + 2 > limit:
        marker = "…"[:limit]
    remaining = limit - len(marker)
    head = int(remaining * 0.8)
    tail = remaining - head
    suffix = original[-tail:] if tail else ""
    result.content = original[:head] + marker + suffix
    result.marker_span = (head, head + len(marker)) if marker else None
    result.truncated = True


def _unknown_result(call_id: str, reason: str) -> ToolResult:
    return ToolResult(call_id, f"[{reason}，执行结果未知。请先核实，勿直接重试。]",
                      is_error=True, execution="unknown")


def _not_started(call_id: str, reason: str) -> ToolResult:
    return ToolResult(call_id, f"[{reason}，此工具调用未执行]", True, execution="not_started")


class AgentBusyError(Exception):
    """同一 Agent 上已有 run/resume 在进行（并发守卫，B-13）。

    调用方需要区分「并发守卫」与「模型故障」时以本类为准（如 harness 的
    降级链不能把并发冲突当模型故障换模型）。"""


class _RetryDeadlineReached(Exception):
    """下一次模型尝试已超出运行时限，按 timeout 正常收尾。"""


class Agent:
    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, value):
        # 动态换模与初次构造共用绑定，不能复用另一运行的许可。
        self._model = guard_model(value, self._execution_authority)

    def __init__(
        self,
        model,
        tools: Sequence[Tool] | None = None,
        *,
        system: str | None = None,
        workdir: str | Path = ".",
        memory_scopes: Sequence[MemoryScope] | None = None,   # 记忆分层（2026-12-18）：None = 内核默认单范围 <workdir>/.svtagent/memory；[] = 不挂记忆
        skills_dirs: Sequence[str | Path] | None = None,  # None = 默认 <workdir>/.svtagent/skills；[] = 关闭
        max_turns: int = 50,
        auto_compact: bool = True,
        context_limit: int | None = None,  # None = 取模型声明的窗口（model.context_window），再回落 160_000
        compact_at: float = 0.8,
        context_editing: bool = True,  # 轻档：先清除旧工具结果原文（两级递进，见 compaction.py）
        clear_at: float = 0.5,  # 清除阈值（占 context_limit 比例；清除后缓存断点照常推进）
        clear_spill: bool = True,  # 被清除原文存档到 workdir/.svtagent/cleared（模型可取回）
        keep_recent: int = 8,
        permission_mode: str = "default",  # default | allow_all | read_only
        permission_hook: Hook | None = None,
        ask_handler: AskHandler | None = None,
        session: Session | SessionStore | None = None,
        deferred_tools: Sequence[str] | None = None,  # 延迟加载名单（fnmatch）：schema 不进请求，模型经 load_tools 按需载入
        eventbus: EventBus | None = None,
        max_retries: int = 4,  # 模型请求瞬时错误（429/5xx/网络）的最大重试次数
        retry_base_delay: float = 1.0,  # 指数退避基数（秒），实际延迟 ×[0.5,1.5] 抖动，上限 30s
        max_budget_tokens: int | None = None,  # 单次 run 的 token 总量上限（in+out），超限中止
        run_timeout: float | None = None,  # 单次 run 的墙钟时限（秒，轮间检查）
        summary_filter: Callable[[str], str] | None = None,  # 仅处理供应商可展示摘要
        stall_detection: bool = True,  # 失速检测：连续相同调用先提醒后熔断（见 stall.py）
        stall_exempt: Sequence[str] | None = None,  # 失速豁免名单（fnmatch 模式）：轮询/重试类合法同参重复工具
        max_delegate_depth: int = 2,  # 子代理委派深度上限（task 工具嵌套层数；1 = 只许一层）
        interactive: bool = True,  # TG：无人值守（评测/批处理）置 False，user_input 工具不进请求
        dynamic_system: str | Callable[[], str] | None = None,  # 动态系统尾段（每次请求求值；缓存友好）
        runtime_dir: str | Path | None = None,  # 内核运行态目录（清除存档 cleared/ 与任务清单 todos.json 的落点）；None = <workdir>/.svtagent（RS-2：可指到工作目录之外，项目目录零平台写入）
        execution_authority=None,  # R01 第五轮 A2：可撤销执行授权（None=普通会话旧行为）
    ) -> None:
        # 构造参数原样留存：_spawn() 派生隔离实例（并行 fan-out 子代理）时按此重建
        self._init_kwargs = {
            "model": model, "tools": tools, "system": system, "workdir": workdir,
            "memory_scopes": memory_scopes, "skills_dirs": skills_dirs, "max_turns": max_turns,
            "auto_compact": auto_compact, "context_limit": context_limit, "compact_at": compact_at,
            "context_editing": context_editing, "clear_at": clear_at, "clear_spill": clear_spill,
            "keep_recent": keep_recent, "permission_mode": permission_mode,
            "permission_hook": permission_hook, "ask_handler": ask_handler, "session": session,
            "deferred_tools": deferred_tools, "eventbus": eventbus, "max_retries": max_retries,
            "retry_base_delay": retry_base_delay, "max_budget_tokens": max_budget_tokens,
            "run_timeout": run_timeout, "stall_detection": stall_detection,
            "stall_exempt": list(stall_exempt or []),
            "max_delegate_depth": max_delegate_depth,
            "interactive": interactive,
            "dynamic_system": dynamic_system,
            "summary_filter": summary_filter,
            "runtime_dir": runtime_dir,
            "execution_authority": execution_authority,
        }
        if execution_authority is not None and not callable(
                getattr(execution_authority, "authorize", None)):
            raise TypeError("execution_authority 必须提供可调用的 authorize(kind, target)")
        self._execution_authority = execution_authority
        self.model = model
        self._owns_model = True
        self.interactive = interactive   # TG：user_input 工具是否可暴露/可挂起
        self.workdir = Path(workdir).resolve()
        # RS-2：运行态与工作目录解耦——给了 runtime_dir 就收在那儿（路径来自
        # 宿主而非模型，不需要 confined 防护）；缺省行为与历史逐字一致
        self.runtime_dir = (
            Path(runtime_dir).resolve() if runtime_dir
            else self.workdir / ".svtagent"
        )
        # 2026-12-18 记忆分层：memory_dir 单目录形态整体换成多范围挂载
        # （None = 内核默认单范围 <workdir>/.svtagent/memory；[] = 不挂记忆）。
        self.memory_scopes: list[MemoryScope] = (
            list(memory_scopes) if memory_scopes is not None
            else default_memory_scopes(self.workdir)
        )
        self.max_turns = max_turns
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.max_budget_tokens = max_budget_tokens
        self.run_timeout = run_timeout
        self.summary_filter = summary_filter
        self.stall_detection = stall_detection
        # 豁免名单构造期定格（与 deferred_tools 一致，不做运行期旋钮）；
        # fnmatch 模式，如 ["mcp__biz__*", "get_job_status"]
        self._stall_exempt = list(stall_exempt or [])
        self._stall = StallDetector()
        self.max_delegate_depth = max_delegate_depth
        self._depth = 0  # 委派深度：顶层 0；子代理由父构造时经 _propagate_depth 改写
        self.auto_compact = auto_compact
        # 上下文读数上限：显式 > 模型声明窗口（Anthropic 200k；OpenAI 线未声明
        # 则回落 160_000）——窗口与模型脱钩会在接近 provider 上限时直接炸
        # （审查 R3-5；显式传入行为不变）
        self.context_limit = int(
            context_limit or getattr(model, "context_window", None) or 160_000)
        self.compact_at = compact_at
        self.context_editing = context_editing
        self.clear_at = clear_at
        self.clear_spill = clear_spill
        self.keep_recent = keep_recent
        self._compact_threshold = int(self.context_limit * compact_at)
        self._clear_threshold = int(self.context_limit * clear_at)
        self.system = system
        self.dynamic_system = dynamic_system
        self.ask_handler = ask_handler
        self.permission_hook = permission_hook or default_hook(permission_mode)
        self.events = eventbus or EventBus()
        self.session = session

        self.registry = ToolRegistry(guard=execution_authority)
        resolved_tools = (
            default_tools(workdir=self.workdir, memory_scopes=self.memory_scopes,
                          runtime_dir=self.runtime_dir)
            if tools is None
            else list(tools)
        )
        for t in resolved_tools:
            self.registry.add(t)
        # 记忆索引注入（2026-12-18，D11）：会话启动把各范围的条目索引快照
        # 进系统提示（取代旧的「长期记忆目录: <宿主绝对路径>」——模型不再
        # 从系统提示里摸到数据根坐标）。仅当记忆工具已装配（memory_list 在
        # 注册表里）时注入——builtin_tools=false 的纯业务工具面不注入。
        self._memory_index = ""
        if self.memory_scopes and any(t.name == "memory_list" for t in self.registry.all()):
            from .tools.builtin.memory import memory_index_section

            self._memory_index = memory_index_section(self.memory_scopes)

        # 子代理事件转发：as_tool 在子代理上调用（当时父还不存在），由父在这里接线。
        # 不透传原事件（会混淆父子事件流语义），统一包装为 subagent_event。
        # 并行工具在实际调用时绑定总线，同一工具可在多个父代理间复用。
        self._forward_unbinds: list = []   # B-12：子代理转发订阅的解绑句柄
        for t in self.registry.all():
            sub: Agent | None = getattr(t, "_sub_agent", None)
            if sub is not None:
                if t.parallel_safe:
                    continue
                if getattr(t, "_propagate_events", False):
                    def _forward(ev, _sub=sub, _name=t.name):
                        if ev.type != "subagent_event":  # 防御：父子共享总线时避免自递归
                            self.events.emit("subagent_event", name=_name, event=ev)
                    self._forward_unbinds.append(sub.on("*", _forward))

        # Skills：清单进 system prompt，全文由模型按需通过 skill_read 拉取
        resolved_skill_dirs = (
            [Path(d) for d in skills_dirs]
            if skills_dirs is not None
            else [self.workdir / ".svtagent" / "skills"]
        )
        self.skills = SkillRegistry(resolved_skill_dirs)
        if len(self.skills):
            self.registry.add(skill_read_tool(self.skills))

        self.messages: list[Message] = list(session.load()) if session else []
        self._run_serial = 0
        self._run_text = ""  # 当前逻辑任务最后一段正文，独立于可压缩的会话历史
        self._ask_lock = asyncio.Lock()
        self._mcp: list = []  # McpConnection 列表
        self._mcp_pending: dict = {}  # 首次 await 前预留名称，完成注册后才对外可见。
        self._mcp_specs: dict = {}   # name → 连接参数快照（disconnect/reconnect 用）
        self._suspended: _SuspendState | None = None  # 审批挂起现场（见 resume；公开读数见 is_suspended）
        self._compacting = False
        self._running = False  # 并发 run 守卫（见 run/resume 的 RuntimeError）
        self._cur_turn = 0      # 当前轮次/累计用量（异常路径的 run_end 读取，B-8）
        self._cur_usage = Usage()
        self._run_limits: dict | None = None  # 本次 run 生效限额（RunResult.limits，TA-2）
        self._interruptible: set[asyncio.Timeout] = set()
        self._input_queue: list[dict] = []  # 插话在同一事件循环内入队、撤回和消费
        self.last_cleanup_report: CleanupReport | None = None  # 最近一次 close() 的可观测清理结果

        # 工具延迟加载：命中的工具移出注册表暂存，模型经 load_tools 按需载入
        # （工具很多/部分工具很少用时，省 schema token；与 Skills 两级披露同构）
        from fnmatch import fnmatch as _fnmatch

        self._defer_patterns = [str(p) for p in (deferred_tools or [])]
        self._deferred: dict = {}
        if self._defer_patterns:
            for t in list(self.registry.all()):
                if any(_fnmatch(t.name, pat) for pat in self._defer_patterns):
                    self.registry.remove(t.name)
                    self._deferred[t.name] = t
            if self._deferred:
                self.registry.add(self._make_load_tools_tool())

        # 委派深度标注：本 agent 构造完成即刷新整棵委派子树的深度
        # （子代理先于父构造时带着临时深度，这里自顶向下重写；顶层 _depth=0）
        _propagate_depth(self, self._depth)

    # ------------------------------------------------------------------ 公共 API

    def on(self, event_type: str, handler) -> Callable[[], None]:
        """订阅事件（见 events.py 的事件表）。返回取消订阅函数。"""
        return self.events.on(event_type, handler)

    async def connect_mcp(
        self,
        name: str,
        *,
        command: str | None = None,
        args: list[str] | None = None,
        url: str | None = None,
        headers: dict | None = None,
        env: dict | None = None,   # stdio server 附加环境变量（GITHUB_TOKEN 等）
        cwd: str | None = None,    # stdio server 工作目录
        timeout: float = 30.0,
        allowed_tools: Sequence[str] | None = None,
        strict_http: bool = False,
    ) -> list[str]:
        """连接一个 MCP server，把它的工具并入注册表（命名 mcp__{server}__{tool}）。

        Args:
            name: server 名（进工具名前缀，需唯一）。
            command/args: stdio 方式启动的 server 命令。
            env/cwd: stdio server 的附加环境变量与工作目录（env 叠加 SDK
                白名单之上；不传则保持 SDK 默认）。
            url/headers: streamable HTTP 方式的端点。
            timeout: 初始化和首次获取完整工具清单共用的秒数。
        Returns:
            新增的工具名列表。
        """
        import re as _re

        from .mcp_client import McpConnection, build_mcp_tool

        if not _re.fullmatch(r"[A-Za-z0-9_-]{1,32}", name or ""):
            raise ValueError(f"MCP server 名非法: {name!r}（只允许 1-32 位字母数字下划线连字符）")
        if name in self._mcp_pending or name in self._mcp_specs:
            raise ValueError(f"MCP server '{name}' 已连接或正在连接")

        conn = McpConnection(name, command=command, args=args, url=url, headers=headers,
                             env=env, cwd=cwd, strict_http=strict_http)
        spec = {"command": command, "args": list(args) if args is not None else None,
                "url": url, "headers": dict(headers or {})}
        allowed = frozenset(allowed_tools) if allowed_tools is not None else None

        def selected(remote):
            tools = [build_mcp_tool(conn, mt) for mt in remote]
            if allowed is None:
                return tools
            # 规范名发生碰撞时拒绝两者，避免新工具借用已有授权。
            from collections import Counter

            counts = Counter(t.name for t in tools)
            return [t for t in tools if t.name in allowed and counts[t.name] == 1]

        def install(tools) -> list[str]:
            """初次注册和热刷新共用无等待的提交步骤。失败时恢复原有工具。"""
            import hashlib
            from fnmatch import fnmatch

            previous, deferred = self._remove_mcp_tools(conn)
            added = []
            try:
                for t in tools:
                    original = t.name
                    for attempt in range(5):
                        if self.registry.get(t.name) is None and t.name not in self._deferred:
                            break
                        suffix = hashlib.sha1(f"{original}:{attempt}".encode()).hexdigest()[:6]
                        t = replace(t, name=f"{original[:57]}_{suffix}")
                    else:
                        raise ValueError(f"工具 {original} 无法注册（多次撞名）")
                    if any(fnmatch(original, pat) for pat in self._defer_patterns):
                        self._deferred[t.name] = t
                    else:
                        self.registry.add(t)
                        added.append(t.name)
                if self._deferred and self.registry.get("load_tools") is None:
                    self.registry.add(self._make_load_tools_tool())
            except BaseException:
                self._remove_mcp_tools(conn)
                self._deferred.update(deferred)
                for t in previous:
                    self.registry.add(t)
                raise
            return added

        async def safe_refresh_tools() -> None:
            if conn.retired or conn not in self._mcp:
                return
            try:
                tools = selected(await conn.list_tools())
                # 等待清单期间可能已经断开，甚至同名换了一条连接。
                if conn.retired or conn not in self._mcp:
                    return
                added = install(tools)
                self.events.emit("mcp_tools_changed", server=name, tools=added)
            except Exception as e:
                _logger.debug("刷新 MCP 工具清单失败", exc_info=e)
                self.events.emit(
                    "warning", kind="mcp_refresh_failed",
                    message=f"MCP {name} 工具清单刷新失败: {type(e).__name__}: {e}"
                )

        # 关闭方只触发连接阶段的取消范围，等待回滚，不取消宿主任务后续操作。
        opening = asyncio.timeout(timeout)
        finished = asyncio.Event()
        self._mcp_pending[name] = (conn, opening, finished)
        try:
            try:
                async with opening:
                    await conn.start(timeout)
                    if conn.retired:
                        raise RuntimeError(f"MCP {name} 连接已取消")
                    tools = selected(await conn.list_tools())
                if opening.expired():
                    raise TimeoutError(f"MCP {name} 连接超时")
            except TimeoutError:
                if conn.retired:
                    raise RuntimeError(f"MCP {name} 连接已取消") from None
                raise
            if conn.retired:
                raise RuntimeError(f"MCP {name} 连接已取消")
            activated = install(tools)
            conn.on_tools_changed = safe_refresh_tools
            conn.on_reconnecting = lambda: self.events.emit("mcp_reconnecting", server=name)
            self._mcp.append(conn)
            self._mcp_specs[name] = spec
        except BaseException as exc:
            conn.retired = True
            try:
                await conn.close()
            except Exception as error:
                _logger.debug("回收未完成的 MCP 连接失败", exc_info=error)
                exc.add_note(f"MCP {name} 连接清理失败: {error}")
            raise
        finally:
            self._mcp_pending.pop(name, None)
            finished.set()
        self.events.emit("mcp_connected", server=name, tools=activated)
        return activated

    def _remove_mcp_tools(self, conn) -> tuple[list[Tool], dict[str, Tool]]:
        # 名称允许双下划线，按前缀清理 a 会误伤 a__b。按实际连接归属匹配。
        def owned(t):
            return getattr(getattr(t, "func", None), "_mcp_connection", None) is conn

        active = [t for t in self.registry.all() if owned(t)]
        deferred = {k: t for k, t in self._deferred.items() if owned(t)}
        for t in active:
            self.registry.remove(t.name)
        for k in deferred:
            del self._deferred[k]
        return active, deferred

    def mcp_connections(self) -> dict:
        """已连 MCP server 的连接参数快照 {name: {command,args,url,headers}}。

        A5 on-behalf-of：harness 换身份重连时按快照原样重连、只替换
        headers——不必自行保存连接配置。返回浅拷贝。"""
        return {n: dict(spec) for n, spec in self._mcp_specs.items()}

    def _cancel_mcp_open(self, name: str) -> asyncio.Event:
        conn, opening, finished = self._mcp_pending[name]
        if not conn.retired:
            conn.retired = True
            if not opening.expired():
                opening.reschedule(asyncio.get_running_loop().time())
        return finished

    async def disconnect_mcp(self, name: str) -> int:
        """断开一个 MCP server：关连接、移出连接表、删其全部工具，返回删除数。

        场景：常驻 agent 需以不同凭证/配置重连同一 server（如 harness 的
        on-behalf-of 身份切换）。与 close() 的语义区别：close 释放**全部**
        活连接留给 resume 惰性重建；本方法是确定性退役单个 server——
        连接不复活、工具不再出现。server 名不存在时返回 0（幂等）。"""
        conn = next((c for c in self._mcp if c.name == name), None)
        if conn is None:
            if name in self._mcp_pending:
                await self._cancel_mcp_open(name).wait()
            return 0
        conn.retired = True
        conn.on_tools_changed = conn.on_reconnecting = None
        active, deferred = self._remove_mcp_tools(conn)
        removed = len(active) + len(deferred)
        # 完成释放前保留连接表项，避免同名重连与清理交错。取消时仍可重试清理。
        await conn.close()
        if conn not in self._mcp:
            return 0
        self._mcp.remove(conn)
        self._mcp_specs.pop(name, None)
        self.events.emit("mcp_disconnected", server=name, tools=removed)
        return removed

    async def _release_mcp(self) -> None:
        """只释放 MCP 连接（审批挂起专用，FX-1）。

        与 close() 的区别：不解绑子代理事件转发（_forward_unbinds）、不关
        模型客户端——挂起只是「等审批」不是终结，模型客户端与事件转发都要
        留给 resume 用。可重复调用：连接的 teardown 幂等，_mcp 列表不清空
        （连环审批时第二次挂起还要遍历到同一条连接，审查 R3-4）。
        连接在当前任务内逐个关闭（保留 anyio cancel scope 归属）；资源自身
        抛出的 CancelledError 记失败，外部取消在完成其余连接后继续传播。

        背景（0.8.0 回归，2026-11-29 E2E 计划 FX-1）：挂起曾走
        close(close_tools=False)，而 C-6 之后 close() 在 close_tools 判断之前
        就关掉模型客户端——每次审批挂起都把客户端关掉，批准后续跑必报
        「client has been closed」。"""
        steps: list[CleanupStep] = [
            (f"mcp:{getattr(conn, 'name', '?')}", conn.close)
            for conn in list(self._mcp)
        ]
        report = await run_cleanup_steps(steps)
        if report.failures:
            _logger.warning(
                "挂起释放 MCP 存在失败步骤: %s",
                ", ".join(f"{f.resource}({type(f.error).__name__})"
                          for f in report.failures))
        if report.cancel is not None:
            raise report.cancel

    def _cleanup_steps(self, *, close_tools: bool) -> list[CleanupStep]:
        """收集本次清理的步骤表：顺序固定、每步只对应一个资源。"""
        def unbind_forwarders() -> None:
            try:
                for off in self._forward_unbinds:
                    try:
                        off()  # 父代理关闭时解绑，避免复用子代理时处理器持续累积。
                    except Exception as error:
                        _logger.debug("解绑子代理事件转发失败", exc_info=error)
            finally:
                self._forward_unbinds.clear()

        steps: list[CleanupStep] = [("unbind", unbind_forwarders)]
        # 首次等待前统一退役，避免后续连接在前一个清理期间才完成注册。
        for name in list(self._mcp_pending):
            steps.append((f"mcp_open:{name}", self._cancel_mcp_open(name).wait))
        for conn in list(self._mcp):
            steps.append((f"mcp:{getattr(conn, 'name', '?')}", conn.close))
        model_aclose = getattr(self.model, "aclose", None)   # C-6：客户端确定性释放
        if self._owns_model and callable(model_aclose):
            steps.append(("model", model_aclose))
        if close_tools:
            for t in [*self.registry.all(), *self._deferred.values()]:
                closer = getattr(t, "aclose", None)   # 鸭子类型的工具可能没有该属性
                if not callable(closer):
                    continue
                steps.append((f"tool:{t.name}", closer))
        return steps

    async def close(self, *, close_tools: bool = True) -> CleanupReport:
        """终结性释放本 agent 持有的资源：解绑子代理事件转发、关闭 MCP 连接
        与模型客户端（带 aclose 的），close_tools=True 时再释放带 aclose 的
        工具（常驻 shell 等）；返回本次清理报告（失败步骤可观测）。

        清理按步骤推进：已完成步骤不会因后续步骤被外部取消而重复执行；资源
        自身抛出的 CancelledError 只记为该资源清理失败，不重试、不传播为
        运行取消；清理期间新到的外部取消只重试当前被中断步骤（同一任务内，
        保留 MCP/anyio cancel scope 归属），全部步骤收尾后再向上传播取消。

        可重复调用：MCP 连接的 teardown 幂等；工具的 aclose 每次显式调用
        都会执行（资源惰性重建——常驻 shell 被结束后下次调用自动重启）。
        _mcp 列表不清空——连环审批需再次遍历同一连接（审查 R3-4）。

        审批挂起**不用**本方法（FX-1）：挂起是「等审批」不是终结，走
        _release_mcp() 只释放 MCP 连接——模型客户端与子代理事件转发都要
        留给 resume。

        注意：工具实例被多个 agent 共享时（显式传入同一批 tools），关闭其中
        一个会释放共享资源，兄弟 agent 下次调用时自动重建。
        """
        report = await run_cleanup_steps(self._cleanup_steps(close_tools=close_tools))
        self.last_cleanup_report = report
        if report.failures:
            _logger.warning(
                "Agent 清理存在失败步骤: %s",
                ", ".join(f"{f.resource}({type(f.error).__name__})"
                          for f in report.failures))
        if report.cancel is not None:
            raise report.cancel
        return report

    def as_tool(
        self,
        *,
        name: str = "task",
        description: str | None = None,
        propagate_events: bool = True,
        parallel_safe: bool = False,
        max_turns: int | None = None,
        max_budget_tokens: int | None = None,
        max_parallel: int | None = None,
    ) -> Tool:
        """把本 agent 包装成一个工具（供父 agent 委派子任务，见 subagent.py）。

        propagate_events=True（默认）时，串行子代理由父 agent 构造时接线，并行子代理按调用接线，
        经父的事件总线以 subagent_event 转发，harness 可见子任务进度。
        parallel_safe=True 时每次调用派生隔离实例（_spawn），同批多个
        task 调用可并发（fan-out）；默认 False 跑在实例自身上，委派间
        共享子代理历史。max_turns/max_budget_tokens 覆盖子代理 run 的
        同名默认值——fan-out 时防单个子任务烧穿预算。max_parallel
        （须配合 parallel_safe=True）限制同批 fan-out 的最大同时运行数，
        满载调用排队等待；默认 None 不限流。
        """
        from .subagent import agent_tool

        return agent_tool(self, name=name, description=description,
                          propagate_events=propagate_events,
                          parallel_safe=parallel_safe, max_turns=max_turns,
                          max_budget_tokens=max_budget_tokens,
                          max_parallel=max_parallel)

    def _spawn(self) -> Agent:
        """按本实例的构造参数派生一个全新 agent（空历史、新事件总线、无 session）。

        并行 fan-out 子代理的基础设施：同一个实例并发跑两个 run 会互相污染
        共享历史，parallel_safe 的 task 工具每次调用经这里拿隔离实例。
        委派深度与原实例同级（它就是这次调用里的「这个子代理」）；
        MCP 连接不继承（需要时对派生实例自行 connect_mcp）。
        """
        kw = dict(self._init_kwargs)
        kw["session"] = None
        kw["eventbus"] = None   # B-12：派生实例必须用新总线——透传父总线时
        inst = Agent(**kw)      # 构造期转发与 runner 转发双通道，父总线收到重复事件
        # 派生实例借用模型，由创建它们的 Agent 统一关闭。
        inst._owns_model = False
        _propagate_depth(inst, self._depth)
        return inst

    async def run(
        self,
        task: str,
        *,
        output_schema: type[BaseModel] | None = None,
        images: Sequence[str] | None = None,
        max_turns: int | None = None,
        max_budget_tokens: int | None = None,
        model_opts: dict | None = None,
    ) -> RunResult:
        """执行一个任务：把 task 加入历史并循环直到模型给出最终回答。

        images 给定时作为多模态输入（图片路径列表，随任务文本一起进
        user 消息；模型/适配器需支持视觉，见 ImageBlock）。

        output_schema（pydantic BaseModel 子类）给定时启用结构化输出：
        注入 final_answer 出口工具，模型完成工作后调用提交结果；参数经
        pydantic 校验写入 RunResult.structured（校验后的模型实例）。
        校验不符按工具错误回喂自纠；模型以纯文本收尾则提醒改用工具
        （max_turns 兜底，不死循环）。

        max_turns / max_budget_tokens 为本次 run 级覆盖（None = 用 Agent
        构造默认值）——并行子代理 fan-out 时经 task 工具给每个子任务
        单独设限。

        model_opts：请求级参数覆盖，透传给模型适配器（按各家语义取键）：
        Anthropic 线 {"thinking": "adaptive"|"enabled"|None, "thinking_budget": N}；
        OpenAI 线 {"reasoning_effort": "low"|"medium"|"high"}。键在适配器
        侧未知时忽略；模型每轮的推理文本经 thinking/thinking_delta 事件
        与 ModelResponse.thinking 暴露（不进历史）。

        除 end_turn / max_turns 外，还会因预算超限（budget_exceeded）、
        时限（timeout）或权限审批挂起（suspended，见 permissions.Suspend
        与 resume）中止——前两种在执行下一批工具前掐断，未执行的
        tool_use 补合成结果保持历史可续（见 _stop_early）。
        """
        if self._suspended is not None:
            raise RuntimeError("存在挂起中的 run：请先 agent.resume(decision)，或置 agent._suspended = None 放弃")
        if self._execution_authority is not None:
            await self._execution_authority.authorize("run", "run")
            if self._suspended is not None:
                raise RuntimeError("授权等待期间已有 run 挂起，请先恢复该任务")
        if self._running or self._compacting:
            # 并发守卫：消息历史共享，两个 run 交错 append 必然互相污染。
            # harness（会话托管）之外库用户没有这层保护，内核自己挡；
            # 并行需求走 task 工具的 parallel_safe fan-out（_spawn 隔离实例）
            # B-13：专属异常类——调用方（如 harness 降级链）需要把它与模型
            # 故障区分开，不能当模型异常处理
            raise AgentBusyError(
                "同一 Agent 已有 run 在进行中：并发 run 会互相污染共享历史"
                "（并行委派请用 as_tool(parallel_safe=True)，或另建 Agent 实例）"
            )
        self._running = True
        self._input_queue.clear()   # C-2 规则 5：上一次 run 未送达的插话由平台处置，新 run 不继承
        self._cur_turn, self._cur_usage = 0, Usage()
        self._run_limits = None     # 限额在 _run_loop 入口定格；此前异常路径报 None，不报上一轮陈旧值
        try:
            # 破损历史修复（审查 R3-1）：崩溃/中断可能留下「assistant 带
            # tool_use、tool_result 没写」的半截历史，发给 provider 直接 400；
            # 新任务入口统一修复。resume 不调用——挂起现场的待审批调用等着
            # resume 回喂结果，不能被当成悬空。
            self.sanitize_history("上次运行被中断")
            self._stall.reset()  # 新任务重新计数（resume 不重置——是同一个任务的延续）
            self._run_serial += 1
            self._run_text = ""
            self.events.emit("run_start", task=task)
            if images:
                from .types import ImageBlock

                self._append(Message(
                    "user",
                    [TextBlock(task), *[ImageBlock(str(p)) for p in images]],
                ))
            else:
                self._append(Message.user(task))

            final_tool = validate = None
            if output_schema is not None:
                if self.registry.get(_FINAL_ANSWER_NAME) is not None:
                    # B-3：用户工具与出口工具重名会把后者劫持（模型调用的
                    # 名字解析到用户的实现，提交被当成结构化结果）
                    raise ValueError(
                        f"注册表中已有名为 {_FINAL_ANSWER_NAME} 的工具，"
                        "无法启用结构化输出（请改名后重试）")
                final_tool, validate = _structured_output_spec(output_schema)

            result = await self._run_loop(
                turn_start=1, usage=Usage(), started=time.monotonic(),
                final_tool=final_tool, validate=validate,
                max_turns=self.max_turns if max_turns is None else max_turns,
                max_budget_tokens=(
                    self.max_budget_tokens if max_budget_tokens is None else max_budget_tokens
                ),
                model_opts=model_opts,
            )
            return self._emit_run_end(result)
        except (Exception, asyncio.CancelledError) as exc:
            # 先通知订阅方本段结束，保留已知用量并原样传递异常或取消。
            reason = "cancelled" if isinstance(exc, asyncio.CancelledError) else "error"
            result = RunResult(text="", stop_reason=reason,
                               turns=self._cur_turn, usage=self._cur_usage,
                               limits=self._run_limits)
            self._emit_run_end(result)
            raise
        finally:
            self._running = False  # 异常路径同样释放，实例可继续复用

    async def resume(self, decision: Allow | Deny | Answer) -> RunResult:
        """恢复一个因审批或问答挂起的 run（见 permissions.Suspend 与 TG Answer）。

        审批现场：decision=Allow 执行待审批调用（不再过权限钩子——本次决定
        即审批），循环继续；decision=Deny 按用户拒绝回喂，模型换路完成。
        问答现场（user_input 工具挂起）：只接受 Answer——把选择/自由文本
        格式化成工具结果回喂模型；skipped=True 回喂「用户跳过」非错误结果。
        两类现场与 decision 类型互斥，不符即 TypeError（不消耗现场）。
        并发/重复 resume 直接抛错；run_timeout 时钟在恢复时重新起算，
        预算计数保留。
        """
        st = self._suspended
        if st is None:
            raise RuntimeError("没有挂起中的 run（仅 stop_reason=='suspended' 后可 resume）")
        if st.resuming:
            raise RuntimeError("该 run 已在恢复中：resume 只能调用一次")
        if st.question:
            # TG：类型校验先行——非法调用不消耗挂起现场，无副作用
            if not isinstance(decision, Answer):
                raise TypeError("问答挂起需 resume(Answer(selections=…, text=…, skipped=…))")
        elif not isinstance(decision, (Allow, Deny)):
            raise TypeError("decision 需为 Allow() 或 Deny(reason=...) 实例")
        if self._running or self._compacting:
            # 与 run 的并发守卫同源：resume 也在跑循环，同样不许与别的 run 交错
            raise AgentBusyError("同一 Agent 已有 run 在进行中：无法 resume（并发会互相污染共享历史）")
        # 第一个 await 前领取现场。授权失败或取消时尚无执行副作用，允许重新审批。
        st.resuming = True
        try:
            if self._execution_authority is not None:
                await self._execution_authority.authorize("run", "resume")
            self._validate_pending_batch(st.call)
            if st.restored:
                self._persist_snapshot_prefix(self.messages, st.call.id)
        except BaseException as exc:
            self._resume_interrupted(st, exc, started=False)
            raise
        self._suspended = None
        self._cur_turn, self._cur_usage = st.turn, st.usage
        self._run_limits = None     # 同上：循环前异常不得报上一轮 run 的陈旧限额

        self._running = True
        try:
            started = time.monotonic()  # 排除等待审批的时间，计入获批工具的执行时间
            # C-1：续跑段开始信号，与随后的 run_end 成对（run_start 语义是
            # 「新任务」，不在此重发、也不加字段——见 docs/extending.md）
            if isinstance(decision, Answer):
                # TG：answer 载荷随事件下发——前端问题卡盖章、
                # 审计与轨迹回放据此复现「答了什么」
                self.events.emit("run_resume", decision="answer",
                                 call_id=st.call.id, tool=st.call.name,
                                 answer={"selections": list(decision.selections),
                                         "text": decision.text,
                                         "skipped": decision.skipped})
                results = [self._format_answer(st.call, decision)]
            elif isinstance(decision, Deny):
                self.events.emit("run_resume", decision="deny",
                                 call_id=st.call.id, tool=st.call.name)
                results = [ToolResult(st.call.id, f"工具调用被用户拒绝: {decision.reason}",
                                      is_error=True, execution="not_started")]
            elif isinstance(decision, Allow):
                self.events.emit("run_resume", decision="allow",
                                 call_id=st.call.id, tool=st.call.name)
                try:
                    started_tool = False

                    def mark_started():
                        nonlocal started_tool
                        record = getattr(type(self.session), "record_tool_state", None)
                        if record is not None:
                            record(self.session, st.call.id)
                        started_tool = True

                    results = [await self._execute_approved(st.call, st.approval_input, mark_started)]
                except RunSuspended as pending:
                    # 重新校验后参数变化，保持原调用悬空，不补工具结果、不重复计费。
                    result = await self._suspend(
                        pending, turn=st.turn, usage=st.usage, resp=None,
                        final_tool=st.final_tool, validate=st.validate,
                        max_turns=st.max_turns, max_budget_tokens=st.max_budget_tokens,
                        model_opts=st.model_opts)
                    return self._emit_run_end(result, st)
                except BaseException as exc:
                    self._resume_interrupted(st, exc, started_tool)
                    raise
            else:
                raise TypeError("decision 需为 Allow() 或 Deny(reason=...) 实例")
            self._store_resumed(results[0])
            if not isinstance(decision, Allow):
                # 获批执行经 _finish 通知；拒绝和人工回答直接写入历史。
                self.events.emit("tool_result", result=results[0])

            result = await self._run_loop(
                turn_start=st.turn + 1, usage=st.usage, started=started,
                final_tool=st.final_tool, validate=st.validate,
                max_turns=st.max_turns, max_budget_tokens=st.max_budget_tokens,
                model_opts=st.model_opts,
            )
            return self._emit_run_end(result, st)
        except (Exception, asyncio.CancelledError) as exc:
            reason = "cancelled" if isinstance(exc, asyncio.CancelledError) else "error"
            result = RunResult(text="", stop_reason=reason,
                               turns=self._cur_turn, usage=self._cur_usage,
                               limits=self._run_limits)
            self._emit_run_end(result, st)
            raise
        finally:
            self._running = False

    def _emit_run_end(self, result: RunResult, resumed: _SuspendState | None = None) -> RunResult:
        """同步订阅方可能立即序列化结果，发出终态前必须填好续跑段的增量。"""
        if resumed is not None:
            previous, current = resumed.usage, result.usage
            result.segment_usage = Usage(
                input_tokens=max(0, current.input_tokens - previous.input_tokens),
                output_tokens=max(0, current.output_tokens - previous.output_tokens),
                cache_read_tokens=max(0, current.cache_read_tokens - previous.cache_read_tokens),
                cache_write_tokens=max(0, current.cache_write_tokens - previous.cache_write_tokens),
            )
            result.segment_turns = max(0, result.turns - resumed.turn)
        self.events.emit("run_end", result=result)
        return result

    def _resume_interrupted(self, st: _SuspendState, exc: BaseException, started: bool) -> None:
        revoked = isinstance(exc, ExecutionDenied) and exc.code == "authority_revoked"
        if not started and not revoked:
            st.resuming = False
            self._suspended = st
            return
        self._suspended = None
        result = (_unknown_result(st.call.id, "恢复执行中断") if started else
                  _not_started(st.call.id, "执行权限已撤销"))
        try:
            self._store_resumed(result)
        except Exception as error:
            _logger.debug("记录中断的审批恢复结果失败", exc_info=error)
            exc.add_note(f"恢复结果写入失败: {error}")

    def _validate_pending_batch(self, pending: ToolCall) -> None:
        """恢复有副作用的调用前，验证结果仍能并入原来的批次。"""
        last = self.messages[-1] if self.messages else None
        results = []
        if last and last.role == "user":
            for block in last.blocks:
                if isinstance(block, ToolResultBlock):
                    results.append(block.call_id)
                elif not results or not isinstance(block, ImageBlock):
                    raise RuntimeError("挂起现场的工具结果已损坏")
            last = self.messages[-2] if len(self.messages) >= 2 and results else None
        calls = [b for b in last.blocks if isinstance(b, ToolUseBlock)] if last and last.role == "assistant" else []
        ids = [b.id for b in calls]
        if (len(set(ids)) != len(ids) or len(results) != len(ids) - 1
                or set(results) != set(ids) - {pending.id}
                or not any(b.id == pending.id and b.name == pending.name for b in calls)):
            raise RuntimeError("挂起现场的工具调用和结果无法配对")

    def _store_resumed(self, result: ToolResult) -> None:
        """挂起时已保存兄弟结果。恢复后按原序合并，避免图片打断工具结果序列。"""
        if self.messages[-1].role == "assistant":
            self._append(Message.tool_results([result]))
            return
        groups: dict[str, list[Block]] = {}
        current: list[Block]
        for block in self.messages[-1].blocks:
            if isinstance(block, ToolResultBlock):
                current = groups[block.call_id] = [block]
            elif isinstance(block, ImageBlock):
                current.append(block)
        groups[result.call_id] = Message.tool_results([result]).blocks
        blocks = [b for call in self.messages[-2].blocks if isinstance(call, ToolUseBlock)
                  for b in groups[call.id]]
        self.messages[-1] = Message("user", blocks)
        if self.session is not None:
            self.session.record_compact(self.messages)

    def suspend_snapshot(self) -> dict:
        """导出挂起现场（跨进程审批转交；JSON 安全，可入库/过网络）。

        结构化输出的校验闭包不可序列化：恢复侧须经
        restore_from_snapshot(snapshot, decision, output_schema=...) 重建。
        """
        from dataclasses import asdict

        st = self._suspended
        if st is None:
            raise RuntimeError("没有挂起现场（仅 stop_reason=='suspended' 后可导出）")
        return {
            "version": 2,
            "pending_inputs": self.queued_inputs,
            "run_text": self._run_text,
            "messages": [message_to_dict(m) for m in self.messages],
            "pending_call": {"id": st.call.id, "name": st.call.name, "input": st.call.input},
            "approval_input": deepcopy(st.approval_input),
            "reason": st.reason,
            "turn": st.turn,
            "usage": asdict(st.usage),
            "max_turns": st.max_turns,
            "max_budget_tokens": st.max_budget_tokens,
            "model_opts": st.model_opts,
            # 问答挂起标记：恢复侧据此区分 Answer/Allow/Deny
            "question": st.question,
            # 人类可读审批摘要（无摘要为 None）
            "preview": st.preview,
        }

    def _persist_snapshot_prefix(self, messages: list[Message], pending_id: str) -> None:
        if self.session is None:
            return
        history = list(self.session.load())
        if history:
            if history != messages:
                raise RuntimeError("绑定的会话历史与挂起快照不一致")
            # 派发标记不参与消息相等比较。上次进程可能在执行中退出，不能重复获批调用。
            last = next((m for m in reversed(history[-2:]) if m.role == "assistant"), None)
            if last and any(isinstance(b, ToolUseBlock) and b.id == pending_id and b.started
                            for b in last.blocks):
                raise RuntimeError("挂起调用已派发，执行结果未知，请先核实")
        elif messages:
            # 先写入原任务、调用与同批结果，以便获批工具执行中断后能重建现场。
            if messages[-1].role == "assistant" and callable(getattr(type(self.session), "record_tool_state", None)):
                messages[-1].track_dispatch = True
            self.session.record_compact(messages)

    def restore_from_snapshot(self, snapshot: dict, *, output_schema=None) -> None:
        """在**全新 agent**上重建挂起现场（之后 resume(decision) 即可续跑）。

        须在未跑过任务的全新 agent 上调用，绑定的会话须为空或与快照历史一致。
        output_schema 供挂起前使用了
        结构化输出的 run 重建校验闭包（跨进程时 schema 类由调用方提供）。
        挂起时已关闭的 MCP 连接由平台在恢复前重新 connect_mcp。
        """
        if self._suspended is not None or self._run_serial or self._running:
            raise RuntimeError("restore_from_snapshot 仅可用于全新 agent")
        if snapshot.get("version") != 2:
            raise ValueError(f"挂起快照版本不受支持: {snapshot.get('version')!r}")
        messages = [message_from_dict(d) for d in snapshot["messages"]]
        if self.messages and (self.session is None or self.messages != messages):
            raise RuntimeError("restore_from_snapshot 仅可用于全新 agent 或历史与快照一致的新会话")
        final_tool = validate = None
        if output_schema is not None:
            final_tool, validate = _structured_output_spec(output_schema)
        call_data = snapshot["pending_call"]
        call = ToolCall(call_data["id"], call_data["name"], call_data.get("input") or {})
        u = snapshot.get("usage") or {}
        usage = Usage(
            u.get("input_tokens", 0), u.get("output_tokens", 0),
            u.get("cache_read_tokens", 0), u.get("cache_write_tokens", 0),
        )
        state = _SuspendState(
            call=call, reason=snapshot.get("reason", ""), turn=snapshot.get("turn", 1),
            usage=usage, final_tool=final_tool, validate=validate,
            max_turns=snapshot.get("max_turns", self.max_turns),
            max_budget_tokens=snapshot.get("max_budget_tokens", self.max_budget_tokens),
            model_opts=snapshot.get("model_opts"),
            approval_input=deepcopy(snapshot["approval_input"]),
            question=bool(snapshot["question"]),
            preview=snapshot["preview"],
            restored=True,
        )
        self._persist_snapshot_prefix(messages, call.id)
        self._input_queue = deepcopy(snapshot.get("pending_inputs", []))
        self.messages = messages
        # 旧版 v2 未记录任务边界，只取挂起调用所在回复，不能回扫上一个任务。
        self._run_text = snapshot.get("run_text", next(
            (m.text for m in reversed(messages[-2:]) if m.role == "assistant"), ""))
        self._suspended = state

    async def _suspend(self, s: RunSuspended, *, turn: int, usage: Usage, resp,
                       final_tool, validate, max_turns: int,
                       max_budget_tokens: int | None,
                       model_opts: dict | None) -> RunResult:
        """挂起出口（常规管线与结构化拦截共用一条路，审查 R3-2）。

        同批其余调用已由 _execute 补齐合成结果；挂起现场存好等 resume，
        活连接（MCP）释放，resume 时自动重建。
        """
        if s.sibling_results:
            self._append(Message.tool_results(s.sibling_results))
        self._suspended = _SuspendState(
            call=s.call, reason=s.reason, turn=turn, usage=usage,
            final_tool=final_tool, validate=validate,
            max_turns=max_turns, max_budget_tokens=max_budget_tokens,
            model_opts=model_opts,
            approval_input=s.approval_input, question=(s.kind == "question"),
            preview=s.preview,
        )
        await self._release_mcp()   # FX-1：只释放 MCP 连接（resume 前由平台重连）；模型客户端与子代理转发留给续跑——0.8.0 曾误用 close() 把客户端一并关掉
        payload = {"call_id": s.call.id, "tool": s.call.name,
                   "input": deepcopy(s.approval_input if s.approval_input is not None else s.call.input),
                   "reason": s.reason}
        if s.preview is not None:
            payload["preview"] = s.preview   # 人类可读审批摘要
        self.events.emit("run_suspended", **payload)
        return RunResult(
            text=resp.text if resp else "", stop_reason="suspended", turns=turn, usage=usage,
            limits=self._run_limits,
        )

    async def _run_loop(
        self,
        *,
        turn_start: int,
        usage: Usage,
        started: float,
        final_tool: Tool | None,
        validate: Any,
        max_turns: int,
        max_budget_tokens: int | None,
        model_opts: dict | None = None,
    ) -> RunResult:
        """智能体主循环（run/resume 共用；turn/usage/时钟/限额由入口给定）。"""
        # 各个终态（含提前停止、挂起及异常）使用同一份生效限额。
        self._run_limits = self._limits_dict(max_turns, max_budget_tokens)
        from .readonly import stages

        turn = turn_start - 1
        deadline = started + self.run_timeout if self.run_timeout is not None else None
        tools: list[Tool] = []
        resp: ModelResponse | None = None
        streamed: set[str] = set()

        def charge(delta: Usage) -> None:
            # 每次模型返回即记账。即使摘要未被采用，请求仍有实际消耗。
            nonlocal usage
            usage = usage + delta
            self._cur_usage = usage

        async def ready():
            nonlocal turn, tools
            if turn >= max_turns:
                return await self._stop_early("max_turns", max_turns, usage)
            # 工具可能在执行期间耗尽时限。保留已写入的结果，在送达插话和开新轮前停止。
            if turn > 0 or self._adjusting:
                stop = self._budget_stop_reason(usage, started, max_budget_tokens)
                if stop:
                    return await self._stop_early(stop, turn, usage)
            turn += 1
            self._cur_turn = turn          # 异常路径的 run_end 读取（B-8）
            self._cur_usage = usage
            # C-2 规则 1：送达已排队的插话——先发事件、后落盘（UD 快照边界依赖此顺序）
            while self._input_queue:
                item = self._input_queue.pop(0)
                steer_text, steer_images = item["text"], item["images"]
                meta = {"input_id": item["input_id"]} if item.get("input_id") else {}
                if item.get("interrupt"):
                    meta["interrupt"] = True
                self.events.emit("run_input", text=steer_text, **meta)
                if steer_images:
                    from .types import ImageBlock

                    self._append(Message(
                        "user",
                        [TextBlock(steer_text), *[ImageBlock(str(p)) for p in steer_images]],
                    ))
                else:
                    self._append(Message.user(steer_text))
            self.events.emit("turn_start", turn=turn)
            tools = self.registry.all()
            # TG（D10）：无交互通道就不暴露问答工具——子代理挂起会把父的
            # task() 调用卡在无产出上，评测/无人值守同样无处可问；模型压根
            # 看不到 ask_user，从源头杜绝（dispatch 侧另有兜底降级）
            if not self._user_input_available():
                tools = [t for t in tools if not t.user_input]
            if final_tool is not None:
                tools = [*tools, final_tool]
            return "model"

        async def model():
            nonlocal resp
            overflow_retry = 0
            while True:
                try:
                    resp = await self._until_adjustment(
                        self._complete,
                        self.messages,
                        tools,
                        system=self._system_prompt(structured=final_tool is not None),
                        dynamic_system=self._dynamic_system(),
                        streamed=streamed,
                        deadline=deadline,
                        charge=charge,
                        opts=({**(model_opts or {}), "request_summary": True}
                              if self.summary_filter else model_opts),
                    )
                    break
                except _RetryDeadlineReached:
                    return await self._stop_early("timeout", turn, usage)
                except Exception as e:
                    # B-8 事件语义：error 只在任务即将终止前发；可恢复路径发
                    # warning。text_start/text_end 边界由 _complete 统一管理。
                    if isinstance(e, ContextOverflowError):
                        # Provider 上下文超限：清除 + 压缩后重试本轮（至多 2 次）——
                        # 压缩安全，出错的 assistant 消息尚未进历史（审查 R3-5）
                        stop = self._budget_stop_reason(usage, started, max_budget_tokens)
                        if stop:
                            return await self._stop_early(stop, turn, usage)
                        overflow_retry += 1
                        if overflow_retry > 2:
                            self.events.emit("error", message=f"{type(e).__name__}: {e}")
                            raise
                        self.events.emit("context_overflow", attempt=overflow_retry)
                        try:
                            if self.context_editing:
                                self.clear_old_results()
                        except Exception as ce:
                            _logger.debug("上下文超限后清除旧结果失败", exc_info=ce)
                            self.events.emit(
                                "warning", kind="context_clear_failed",
                                message=f"上下文清除失败（继续）: {type(ce).__name__}: {ce}")
                        try:
                            await self._compact(force=True, charge=charge, deadline=deadline)
                        except _RetryDeadlineReached:
                            return await self._stop_early("timeout", turn, usage)
                        except Exception as ce:
                            _logger.debug("上下文超限后压缩失败", exc_info=ce)
                            self.events.emit(
                                "warning", kind="compaction_failed",
                                message=f"compaction 失败（继续）: {type(ce).__name__}: {ce}")
                        stop = self._budget_stop_reason(usage, started, max_budget_tokens)
                        if stop:
                            return await self._stop_early(stop, turn, usage)
                        continue
                    self.events.emit("error", message=f"{type(e).__name__}: {e}")
                    raise
            if self._adjusting:
                self.events.emit("turn_end", turn=turn, usage=usage)
                return "ready"
            if resp is None:
                raise RuntimeError("模型未返回响应")
            resp.message.process_summary = ""
            if self.summary_filter and resp.display_summary:
                summary = self.summary_filter(resp.display_summary)
                if summary:
                    resp.message.process_summary = summary
                    self.events.emit("process_summary", text=summary)
            # 只记模型正文，排除下方可能生成的工具格式提示。
            reply_text = resp.text or resp.message.text
            # 自定义适配器的历史与派发列表也必须一致。
            declared = [ToolCall(b.id, b.name, b.input) for b in resp.message.blocks
                        if isinstance(b, ToolUseBlock)]
            malformed = tool_batch_error(resp.tool_calls) or tool_batch_error(declared)
            if not malformed and declared != resp.tool_calls:
                malformed = "invalid_tool_batch"
            if malformed:
                if resp.stop_reason in ("", "tool_use", "end_turn"):
                    resp.stop_reason = malformed
                # 无法配对的编号和非有限数值不能进入后续请求或历史。
                resp.message = Message.assistant(resp.text or "[工具调用格式无效，整批未执行]")
                resp.tool_calls = []
            # 先记录拒绝派发的原因。会话转离线评测时也不能重新执行这些调用。
            blocked = resp.stop_reason in ("content_filter", "incomplete", "invalid_tool_batch",
                                           "invalid_tool_arguments") or malformed or (
                bool(resp.tool_calls) and resp.stop_reason not in ("", "tool_use", "end_turn")
            )
            # 纯文本也可能因截断等原因结束。回放不能把这些回复当作正常完成。
            if blocked or (not resp.tool_calls and resp.stop_reason not in ("", "end_turn")):
                resp.message.stop_reason = resp.stop_reason
            # 单调用的跟踪起点和助手消息原子写入，挂起时保持原 JSONL 消息边界。
            track = (len(resp.tool_calls) == 1 and not blocked and
                     callable(getattr(type(self.session), "record_tool_state", None)))
            self._append(replace(resp.message, run_turn=(self._run_serial, turn), track_dispatch=track))
            if reply_text:
                self._run_text = reply_text
            if resp.thinking and "thinking" not in streamed:
                # 适配器没流式下发 thinking（如 chat 线未走增量）时一次性补发聚合文本
                self.events.emit("thinking", text=resp.thinking)
            if resp.text and "text" not in streamed:
                # P2-3：适配器没流式下发正文时补发聚合 text（与 thinking 同构）——
                # 此前非流式 provider 的回复在事件流里完全不可见（直播区空白，
                # 只能历史回放）。流式态绝不补（会与已发 delta 重复）；
                # 非流式无 text_start/text_end 边界，text 独立成事件（词表已注记）。
                self.events.emit("text", text=resp.text)

            # 先处理异常终态。不能压缩、执行同批工具或接受其中的 final_answer。
            if blocked:
                retry = resp.stop_reason in ("max_tokens", "invalid_tool_arguments", "invalid_tool_batch")
                detail = {
                    "max_tokens": "模型输出被 max_tokens 截断，请重新发送完整调用",
                    "invalid_tool_batch": "工具调用必须有名称和唯一编号，请重新发送",
                    "invalid_tool_arguments": "工具参数必须是完整的 JSON 对象，请重新发送",
                }.get(resp.stop_reason, f"模型响应未正常完成（{resp.stop_reason}）")
                if resp.tool_calls:
                    self._append(Message.tool_results([
                        resp.recorded_results.get(c.id) or
                        ToolResult(c.id, f"{detail}，本批工具未执行", is_error=True, execution="not_started")
                        for c in resp.tool_calls
                    ]))
                if not retry:
                    return RunResult(text=resp.text, stop_reason=resp.stop_reason, turns=turn,
                                     usage=usage, limits=self._run_limits)
                if not resp.tool_calls:
                    self._append(Message.user(detail))
                self.events.emit("turn_end", turn=turn, usage=usage)
                # TA-1：截断续轮前先过预算/时限检查——此前 continue 绕过下方
                # 检查点，模型持续截断时会超预算空转直到耗尽 max_turns
                stop = self._budget_stop_reason(usage, started, max_budget_tokens)
                if stop:
                    return await self._stop_early(stop, turn, usage)
                return "ready"

            # 上下文编辑（轻档）：usage 超过 clear_at 阈值时先清除旧工具结果原文，
            # 撑到 compact_at 阈值才动用 LLM 摘要压缩（两级递进，见 compaction.py 模块文档）
            if (
                self.context_editing
                and resp.tool_calls
                and resp.usage.input_tokens >= self._clear_threshold
            ):
                try:
                    self.clear_old_results()
                except Exception as e:
                    _logger.debug("自动清除旧结果失败", exc_info=e)
                    self.events.emit(
                        "warning", kind="context_clear_failed",
                        message=f"上下文清除失败（继续运行）: {type(e).__name__}: {e}"
                    )

            # 自动压缩（重档）：以真实 usage 为上下文读数；还有后续工作（有工具调用）才值得压
            if (
                self.auto_compact
                and resp.tool_calls
                and resp.usage.input_tokens >= self._compact_threshold
                and not self._budget_stop_reason(usage, started, max_budget_tokens)
            ):
                try:
                    await self._compact(charge=charge, deadline=deadline)
                except _RetryDeadlineReached:
                    return await self._stop_early("timeout", turn, usage)
                except asyncio.CancelledError as exc:
                    try:
                        self.repair_dangling_tool_calls("压缩期间中断", unstarted=True)
                    except Exception as error:
                        _logger.debug("压缩中断后修复悬空调用失败", exc_info=error)
                        exc.add_note(f"中断结果写入失败: {error}")
                    raise
                except Exception as e:
                    # 压缩失败不阻断主循环：大不了下一轮上下文超限由 provider 报错
                    _logger.debug("自动压缩上下文失败", exc_info=e)
                    self.events.emit(
                        "warning", kind="compaction_failed",
                        message=f"compaction 失败（继续运行）: {type(e).__name__}: {e}"
                    )

            return "batch" if resp.tool_calls else "finalize"

        async def resolve():
            if resp is None:
                raise RuntimeError("无法处理尚未取得的模型响应")
            # ---- 结构化输出拦截（优先于预算/时限：提交了的最终结果照单全收）----
            if final_tool is not None and resp.tool_calls:
                final_calls = [c for c in resp.tool_calls if c.name == _FINAL_ANSWER_NAME
                               and c.id not in resp.recorded_results]
                if final_calls:
                    call = final_calls[-1]
                    others = [c for c in resp.tool_calls if c not in final_calls]
                    duplicates = [
                        ToolResult(c.id, "[同轮只受理最后一次 final_answer]", is_error=True)
                        for c in final_calls[:-1]
                    ]
                    if others:
                        stop = self._budget_stop_reason(usage, started, max_budget_tokens)
                        if stop:
                            return await self._stop_early(stop, turn, usage)
                    try:
                        results = await self._execute(others, batch=resp.tool_calls,
                                                      recorded=resp.recorded_results) if others else []
                    except RunSuspended as s:
                        s.sibling_results.extend(duplicates)
                        # 同批危险调用触发审批挂起：final_answer 自身补合成
                        # 错误结果保持配对，续跑后由模型重新提交（审查 R3-2：
                        # 此前异常逃出 run()，挂起现场丢失、历史留悬空 tool_use）
                        s.sibling_results.append(ToolResult(
                            call.id,
                            "[同批调用待审批，结构化结果未受理；续跑后请重新调用"
                            " final_answer 提交]",
                            is_error=True,
                        ))
                        return await self._suspend(
                            s, turn=turn, usage=usage, resp=resp,
                            final_tool=final_tool, validate=validate,
                            max_turns=max_turns,
                            max_budget_tokens=max_budget_tokens,
                            model_opts=model_opts,
                        )
                    results.extend(duplicates)
                    if self._adjusting:
                        results.append(ToolResult(call.id, "用户已调整要求，请重新提交", is_error=True))
                        self._append(Message.tool_results(results))
                        self.events.emit("turn_end", turn=turn, usage=usage)
                        return "ready"
                    try:
                        structured = validate(call.input)
                    except ValidationError as e:
                        msg = "final_answer 参数不符合 schema: " + "; ".join(
                            f"{'.'.join(str(p) for p in err['loc']) or '(根)'}: {err['msg']}"
                            for err in e.errors()[:5]
                        )
                        results.append(ToolResult(call.id, msg, is_error=True))
                        self._append(Message.tool_results(results))
                        self.events.emit("turn_end", turn=turn, usage=usage)
                        stop = self._budget_stop_reason(usage, started, max_budget_tokens)
                        if stop:
                            return await self._stop_early(stop, turn, usage)
                        return "ready"
                    results.append(ToolResult(call.id, "[已收到结构化结果]", is_error=False, execution="submitted"))
                    self._append(Message.tool_results(results))
                    return RunResult(
                        text=resp.text, stop_reason="end_turn", turns=turn,
                        usage=usage, structured=structured,
                        limits=self._run_limits,
                    )

            if not resp.tool_calls:
                if final_tool is not None and turn < max_turns:
                    # 未按约提交：先查预算/时限再提醒（B-7）——纯文本循环此前
                    # 完全绕过预算与时限，实测 50 轮 75k token 超预算照跑
                    stop = self._budget_stop_reason(usage, started, max_budget_tokens)
                    if stop:
                        return await self._stop_early(stop, turn, usage)
                    self._append(Message.user(
                        "请通过调用 final_answer 工具提交最终结构化结果，不要用纯文本回答。"))
                    self.events.emit("turn_end", turn=turn, usage=usage)
                    return "ready"
                if final_tool is not None and turn >= max_turns:
                    # 最后一轮仍未提交：如实报 max_turns（此前 end_turn 让调用方误判成功）
                    return await self._stop_early("max_turns", turn, usage)
                # C-2 规则 2：自然结束但队列还有插话 → 不结束，继续下一轮
                #（轮顶先送达插话再 turn_start；轮数/预算/时限照常生效——预算
                # 在此处显式检查，轮数交给 for 边界，时限同预算一致检查）
                if self._input_queue and turn < max_turns:
                    stop = self._budget_stop_reason(usage, started, max_budget_tokens)
                    if stop:
                        return await self._stop_early(stop, turn, usage)
                    self.events.emit("turn_end", turn=turn, usage=usage)
                    return "ready"
                return RunResult(
                    text=resp.text,
                    stop_reason=resp.stop_reason or "end_turn",
                    turns=turn,
                    usage=usage,
                    limits=self._run_limits,
                )

            # 预算/时限：任务未完成才中止；在执行工具前掐断（危险工具不该再跑）
            stop = self._budget_stop_reason(usage, started, max_budget_tokens)
            if stop:
                return await self._stop_early(stop, turn, usage)

            try:
                results = await self._execute(resp.tool_calls, recorded=resp.recorded_results)
            except RunSuspended as s:
                # 同批其他调用取消，补合成结果保持历史配对；挂起现场存好等 resume
                return await self._suspend(
                    s, turn=turn, usage=usage, resp=resp,
                    final_tool=final_tool, validate=validate,
                    max_turns=max_turns, max_budget_tokens=max_budget_tokens,
                    model_opts=model_opts,
                )
            self._append(Message.tool_results(results))
            self.events.emit("turn_end", turn=turn, usage=usage)

            return "ready"

        handlers = {"ready": ready, "model": model, "batch": resolve, "finalize": resolve}
        return await stages("ready", handlers)

    async def _complete(self, messages, tools, *, system, streamed: set[str] | None = None,
                        opts=None, dynamic_system=None, deadline: float | None = None,
                        charge: Callable[[Usage], None] | None = None):
        """带重试的一轮补全：瞬时错误退避重试，非瞬时错误（401/400 等）立即抛出。

        延迟策略：响应带 Retry-After 时尊重服务端指示（封顶 60s，避免任务级
        长睡），否则用指数退避 ×[0.5,1.5] 抖动（上限 30s）。via 字段告诉
        harness 延迟来源。

        streamed 记录成功尝试已发出的增量类型，供主循环决定是否补发聚合文本。
        摘要请求不传 streamed，也不向模型注册增量回调。
        """
        extra: dict = {}
        if opts:
            extra["opts"] = opts
        if dynamic_system is not None:
            extra["dynamic_system"] = dynamic_system
        emitted = streamed if streamed is not None else set()

        def _boundary_delta(s: str) -> None:
            if not s:
                return
            if "text" not in emitted:
                emitted.add("text")
                self.events.emit("text_start")
            self.events.emit("text_delta", text=s)

        def _on_thinking(s: str) -> None:
            if s:
                emitted.add("thinking")
                self.events.emit("thinking_delta", text=s)

        def end_stream(*, interrupted: bool = False):
            if "text" in emitted:
                if interrupted or self._adjusting:
                    self.events.emit("text_end", interrupted=True)
                else:
                    self.events.emit("text_end")

        if streamed is not None:
            extra["on_thinking"] = _on_thinking
        task = asyncio.current_task()
        baseline = task.cancelling() if task is not None else 0

        def externally_cancelled() -> bool:
            # 插话用当前任务的局部 timeout 中断生成。它只消耗自己的一次取消。
            local = any(window.expired() for window in self._interruptible)
            return task is not None and task.cancelling() > baseline + int(local)

        attempt = 0
        while True:
            emitted.clear()
            try:
                if self._execution_authority is not None:
                    await self._execution_authority.authorize(
                        "model", str(getattr(self.model, "name", "model")))
                # 退避恢复或授权返回时可能已经过期。首轮请求沿用轮间检查语义。
                if attempt and deadline is not None and time.monotonic() >= deadline:
                    raise _RetryDeadlineReached
                resp = await self.model.complete(
                    messages, tools, system=system,
                    on_delta=_boundary_delta if streamed is not None else None,
                    **extra
                )
                # 适配器可能吞掉取消并返回完整响应。保留用量，禁止派发旧计划。
                if charge is not None:
                    charge(resp.usage)
                if externally_cancelled():
                    raise asyncio.CancelledError
                end_stream()
                return resp
            except asyncio.CancelledError:
                end_stream(interrupted=True)
                raise
            except Exception as e:
                end_stream(interrupted=True)
                # 部分适配器会把取消翻译成瞬时错误。不能用旧指令再次请求。
                if externally_cancelled():
                    raise asyncio.CancelledError from e
                if self._interruptible and self._adjusting and is_transient_model_error(e):
                    return None
                if attempt >= self.max_retries or not is_transient_model_error(e):
                    if is_context_overflow(e):
                        # 转型给循环做「清除+压缩再重试」兜底（审查 R3-5）
                        raise ContextOverflowError(str(e)) from e
                    raise
                retry_after = retry_after_seconds(e)
                if retry_after is not None:
                    delay, via = min(retry_after, 60.0), "retry_after"
                else:
                    delay = min(self.retry_base_delay * 2**attempt, 30.0) * (0.5 + random.random())
                    via = "backoff"
                if deadline is not None and time.monotonic() + delay >= deadline:
                    raise _RetryDeadlineReached from None
                self.events.emit(
                    "model_retry",
                    attempt=attempt + 1,
                    max_retries=self.max_retries,
                    delay=round(delay, 2),
                    error=f"{type(e).__name__}: {e}",
                    via=via,
                )
                attempt += 1
                await asyncio.sleep(delay)

    def _user_input_available(self) -> bool:
        """本实例能否向用户提问（TG）：顶层 + interactive。子代理（_depth≥1）
        与无人值守（interactive=False）恒 False——请求工具清单已过滤，此处是
        dispatch 兜底与平台读数（pending_call）的依据。"""
        return self.interactive and self._depth == 0

    def _limits_dict(self, max_turns: int, max_budget_tokens: int | None) -> dict:
        """本次 run 的生效限额（RunResult.limits 内容，TA-2）。

        消费端（CLI/Web/评测）据此展示「已用/上限」并给出调整指引，无需
        另读 Agent 配置。max_output_tokens 取模型适配器的单次输出上限
        （provider 截断的真源头）；未设或取不到的键省略，保持字典紧凑。
        """
        limits: dict = {"max_turns": max_turns}
        if max_budget_tokens is not None:
            limits["max_budget_tokens"] = max_budget_tokens
        if self.run_timeout is not None:
            limits["run_timeout"] = self.run_timeout
        mo = getattr(self.model, "max_tokens", None)
        if isinstance(mo, int) and mo > 0:
            limits["max_output_tokens"] = mo
        return limits

    def _budget_stop_reason(
        self, usage: Usage, started: float, max_budget_tokens: int | None
    ) -> str | None:
        if max_budget_tokens is not None and (
            usage.input_tokens + usage.output_tokens >= max_budget_tokens
        ):
            return "budget_exceeded"
        if self.run_timeout is not None and time.monotonic() - started >= self.run_timeout:
            return "timeout"
        return None

    def repair_dangling_tool_calls(self, reason: str, *, unstarted: bool = False) -> int:
        """给最后一条 assistant 的悬空调用补配结果。仅明确尚未派发时传 unstarted。

        provider 要求 tool_use 与 tool_result 严格配对，缺配对会让下一次
        请求直接 400。_stop_early 与 REPL 中断（Ctrl-C 打断当前任务）共用：
        中断可能恰好落在「assistant 已入历史、工具还没执行完」的窗口。
        返回补配的调用数（0 = 没有悬空调用）。
        """
        last = self.messages[-1] if self.messages else None
        dangling = (
            [b for b in last.blocks if isinstance(b, ToolUseBlock)]
            if last is not None and last.role == "assistant"
            else []
        )
        if dangling:
            self._append(
                Message.tool_results([
                    _not_started(b.id, reason)
                    if unstarted else _unknown_result(b.id, reason)
                    for b in dangling
                ])
            )
        return len(dangling)

    @property
    def is_suspended(self) -> bool:
        """是否处于审批挂起现场（B-13 公开读数；harness 此前经 getattr 读
        私有 `_suspended` 判断，内核重命名私有字段时它会静默失效）。"""
        return self._suspended is not None

    @property
    def pending_call(self) -> dict | None:
        """挂起现场的公开读数（TG）：{tool, input, reason, question}；无挂起
        返回 None。平台据此区分审批 vs 问答（question=True 时应答 Answer），
        不必触碰任何私有成员。"""
        st = self._suspended
        if st is None:
            return None
        return {"tool": st.call.name,
                "input": deepcopy(st.call.input if st.question else st.approval_input),
                "reason": st.reason, "question": st.question}

    def _format_answer(self, call: ToolCall, answer: Answer) -> ToolResult:
        """把用户回答格式化成回喂模型的工具结果（TG）。

        非 is_error——回答（含跳过）是正常信息输入；文本带问题原文锚点，
        多轮多问时模型能对上号。"""
        q = str((call.input or {}).get("question") or "").strip()
        q_part = f"「{q}」" if q else ""
        if answer.skipped:
            return ToolResult(
                call.id, f"用户跳过了问题{q_part}，未给出答案；"
                         "请基于现有信息自行决策，必要时在最终回答中列出假设。")
        parts: list[str] = []
        if answer.selections:
            parts.append("选择了：" + "、".join(str(s) for s in answer.selections))
        if str(answer.text or "").strip():
            parts.append(f"自由回答：{answer.text.strip()}")
        if not parts:
            parts.append("未给出具体选择")
        return ToolResult(call.id, f"用户回答问题{q_part}：" + "；".join(parts))

    @property
    def _adjusting(self) -> bool:
        return any(row.get("interrupt") for row in self._input_queue)

    async def _until_adjustment(self, func, *args, **kwargs):
        """可提前结束的局部作用域。保留当前任务身份，外层取消和正常超时继续向上传播。"""
        if self._adjusting:
            return None
        window = asyncio.timeout(None)
        try:
            async with window:
                self._interruptible.add(window)
                return await func(*args, **kwargs)
        except TimeoutError:
            if not window.expired():
                raise
            return None
        finally:
            self._interruptible.discard(window)

    def queue_input(self, text: str, images: list[str] | None = None, *,
                    input_id: str | None = None, owner: str | None = None,
                    interrupt: bool = False) -> bool:
        """运行中插话（C-2）：把一条用户消息排入当前 run。循环在每次请求模型
        之前把已排队的插话追加进历史（每条先发 run_input 事件再落盘，顺序与
        现有「先事件后落盘」一致）。只在有 run 进行或挂起等待审批时接收并
        返回 True；否则返回 False、不留存。

        interrupt=True 会立即请求取消生成与可取消的只读操作，已触发的调整不能撤回。
        挂起期间的插话保留到 resume 后第一轮送达；消费前可按编号和所属人撤回；未送达的插话
        在下一次 run() 开始时清空（平台经 pending_inputs 处置）。
        """
        if not self._running and self._suspended is None:
            return False
        if input_id and any(row.get("input_id") == input_id for row in self._input_queue):
            return False
        if interrupt and (not self._running or self.is_suspended):
            return False
        row: dict[str, str | list[str] | bool | None] = {
            "text": str(text), "images": [str(p) for p in images or []],
            "input_id": input_id, "owner": owner,
        }
        if interrupt:
            row["interrupt"] = True
        self._input_queue.append(row)
        if interrupt:
            for window in self._interruptible:
                if not window.expired():
                    window.reschedule(0)
        return True

    @property
    def pending_inputs(self) -> tuple[str, ...]:
        """已排队、尚未送达的插话文本（C-2 规则 5：取消/提前停止后由平台读取处置）。"""
        return tuple(row["text"] for row in self._input_queue)

    @property
    def queued_inputs(self) -> list[dict]:
        """未消费的插话快照，不暴露内部可变队列。"""
        return deepcopy(self._input_queue)

    def restore_pending_inputs(self, rows: list[dict]) -> None:
        """挂起续跑前以持久化现场为准，包含等待期间的新增与撤回。"""
        if not self.is_suspended or self._running:
            raise RuntimeError("只能在挂起时恢复插话")
        self._input_queue = deepcopy(rows)

    def withdraw_input(self, input_id: str, *, owner: str | None = None) -> bool:
        """与消费在同一事件循环内同步完成，已出队的消息不可撤回。"""
        for i, row in enumerate(self._input_queue):
            if input_id and row.get("input_id") == input_id and row.get("owner") == owner:
                if row.get("interrupt"):
                    return False
                del self._input_queue[i]
                return True
        return False

    def sanitize_history(self, reason: str) -> int:
        """修复历史中**任何位置**的悬空 tool_use，返回补配数。

        崩溃/中断可能把「assistant 已带 tool_use 落盘、tool_result 没写」的
        半截历史留在会话文件里——重启续跑把它原样发给 provider 会因配对
        不完整直接 400，且 harness 没有修复路径（审查 R3-1 实测复现）。
        run() 入口自动调用；挂起恢复（resume）不调用——挂起现场的待审批
        调用正等着 resume 回喂结果，不能被当成悬空。挂了 session 时以
        重建记录落盘（旧原文保留可审计）。
        """
        msgs = self.messages
        repaired = 0
        i = 0
        while i < len(msgs):
            m = msgs[i]
            i += 1
            if m.role != "assistant":
                continue
            uses = [b for b in m.blocks if isinstance(b, ToolUseBlock)]
            ids = [b.id for b in uses]
            if not ids:
                continue
            answered: set[str] = set()
            j = i
            while j < len(msgs) and msgs[j].role == "user":
                answered.update(
                    b.call_id for b in msgs[j].blocks if isinstance(b, ToolResultBlock)
                )
                j += 1
            missing = [x for x in ids if x not in answered]
            if not missing:
                continue
            # 按原调用顺序补空位，已有结果和紧随的配图保持相邻。
            blocks = msgs[i].blocks if j > i else []
            pos = 0
            for use in uses:
                call_id = use.id
                if call_id not in answered:
                    repair = _not_started if use.started is False else _unknown_result
                    blocks.insert(pos, repair(call_id, reason).to_block())
                    pos += 1
                elif (pos < len(blocks) and isinstance(result := blocks[pos], ToolResultBlock)
                      and result.call_id == call_id):
                    pos += 1
                    while pos < len(blocks) and isinstance(blocks[pos], ImageBlock):
                        pos += 1
            if j > i:
                msgs[i] = Message("user", blocks)
            else:
                msgs.insert(i, Message("user", blocks))
            repaired += len(missing)
        if repaired and self.session is not None:
            self.session.record_compact(msgs)  # 修复后的全量历史落盘
        return repaired

    async def _stop_early(self, reason: str, turns: int, usage: Usage) -> RunResult:
        """轮数耗尽 / 预算超限 / 时限中止的统一出口（配对修复见 repair_dangling_tool_calls）。"""
        self.repair_dangling_tool_calls(f"任务在 {reason} 处中止", unstarted=True)
        return RunResult(text=self._run_text, stop_reason=reason, turns=turns, usage=usage,
                         limits=self._run_limits)

    def _make_load_tools_tool(self) -> Tool:
        """load_tools 元工具：按通配模式把延迟工具载回注册表（下一轮即可用）。"""
        from fnmatch import fnmatch

        @tool(
            name="load_tools",
            risk="read_only",
            description="按通配模式载入延迟工具的完整定义（载入后下一轮即可直接调用）。在延迟工具清单里找到需要的工具时用。",
        )
        async def load_tools(patterns: list[str]) -> str:
            """载入延迟工具。

            Args:
                patterns: 工具名通配模式列表，如 ["read_file", "mcp__fs__*"]。
            """
            activated = []
            for name in sorted(self._deferred):
                if any(fnmatch(name, pat) for pat in patterns):
                    self.registry.add(self._deferred.pop(name))
                    activated.append(name)
            if not activated:
                known = ", ".join(sorted(self._deferred)) or "（无）"
                return f"没有匹配的延迟工具。当前可载入: {known}"
            return "已载入: " + ", ".join(activated) + "。下一轮即可直接调用。"

        return load_tools

    # ------------------------------------------------------------------ 内部

    def clear_old_results(self) -> tuple[int, int]:
        """清除 keep_recent 窗口之外的旧工具结果原文（上下文编辑轻档）。

        就地修改 self.messages；挂了 session 时以增量记录落盘（审查 R8-1）
        ——旧原文保留在文件前段可审计，不再全量重写。返回 (清除数, 释放字符数)。
        """
        cut = find_safe_cut(self.messages, self.keep_recent)
        if cut <= 0:
            return (0, 0)
        spill = self.runtime_dir / "cleared" if self.clear_spill else None
        # 取回提示随工具面自适应（F4）：没注册 read_file 的 agent 给出
        # 「用 read_file 取回」是死路指令——改为陈述事实，存档路径仍写出供人审计
        note = None
        if self.clear_spill and self.registry.get("read_file") is None:
            note = "内容已省略，本会话没有可取回原文的工具"
        cleared, freed, edits = clear_tool_results_with_edits(
            self.messages, cut, spill, retrieval_note=note)
        if cleared:
            if self.session is not None:
                self.session.record_clear(edits)           # 增量（R8-1；接入点二四方法之一）
            self.events.emit("context_clear", cleared=cleared, freed_chars=freed)
        return cleared, freed

    async def compact(self, *, force: bool = False) -> bool:
        """把旧历史压缩成要点笔记 + 最近 keep_recent 条原文。

        Returns:
            是否实际执行了压缩（历史太少/没有可压缩内容时返回 False）。
        """
        if self._running or self._compacting or self.is_suspended:
            raise AgentBusyError("运行、审批挂起或压缩期间无法手动压缩历史")
        self._compacting = True
        try:
            return await self._compact(force=force)
        finally:
            self._compacting = False

    async def _compact(self, *, force: bool = False,
                       charge: Callable[[Usage], None] | None = None,
                       deadline: float | None = None) -> bool:
        if not self.messages:
            return False
        if not force and len(self.messages) < 2:
            return False
        cut = find_summary_cut(self.messages, self.keep_recent)
        old, kept = self.messages[:cut], self.messages[cut:]
        if not old:
            return False

        snapshot = deepcopy(self.messages)
        self.events.emit("compact_start", old=len(old), kept=len(kept))
        prompt = Message.user(
            COMPACTION_PROMPT + render_for_summary(old) + COMPACTION_PROMPT_END
        )
        resp = await self._complete([prompt], [], system=COMPACTION_SYSTEM, deadline=deadline, charge=charge,
                                    opts={"purpose": "compaction"})   # MG-D：账本标记调用来源
        if resp.stop_reason != "end_turn" or resp.tool_calls or any(
                isinstance(b, ToolUseBlock) for b in resp.message.blocks):
            raise RuntimeError(f"压缩器未正常完成摘要（{resp.stop_reason}）")
        if self.messages != snapshot:
            raise RuntimeError("压缩期间历史发生变化，已放弃提交摘要")
        summary = resp.text.strip()
        if not summary:
            raise RuntimeError("压缩器返回了空摘要")

        if kept and kept[0].role == "user":
            # 笔记并入首条用户消息，避免发送空文本块。
            blocks = [b for b in kept[0].blocks
                      if not (isinstance(b, TextBlock) and not b.text)]
            merged = Message("user", [*summary_blocks(summary), *blocks])
            new_history = [merged, *kept[1:]]
        else:
            new_history = [Message("user", [*summary_blocks(summary)]), *kept]

        if self.session is not None:
            self.session.record_compact(new_history)
        self.messages = new_history
        self.events.emit(
            "compact_end", old=len(old), kept=len(kept), summary_tokens=resp.usage.output_tokens
        )
        return True

    def _append(self, msg: Message) -> None:
        self.messages.append(msg)
        if self.session is not None:
            self.session.append(msg)

    def _system_prompt(self, structured: bool = False) -> str:
        """用户 system + 环境段 + skill 清单（静态前缀）。放尾部：用户前缀稳定，缓存友好。"""
        parts = []
        if self.system:
            parts.append(self.system.strip())
        parts.append(
            "# Environment\n"
            f"- 工作目录: {self.workdir}\n"
            "- 日期: "
            f"{date.today().isoformat()}"
        )
        if self._memory_index:
            parts.append(self._memory_index)
        if structured:
            parts.append(
                "# 输出约定\n完成任务所需的全部工作后，必须调用 final_answer 工具提交"
                "最终结构化结果（arguments 按其 JSON Schema 给出），不要用纯文本给出最终结论。"
            )
        if self._deferred:
            lines = "\n".join(
                f"- {name}: {(t.description.splitlines() or [''])[0][:60]}"
                for name, t in sorted(self._deferred.items())
            )
            parts.append(
                "# 延迟工具\n以下工具的参数定义尚未载入；需要用时先调用 load_tools 载入：\n" + lines
            )
        skills_section = self.skills.prompt_section()
        if skills_section:
            parts.append(skills_section)
        return "\n\n".join(parts)

    def _dynamic_system(self) -> str | None:
        """动态系统尾段（每次模型请求求值）：宿主注入的当次上下文（当前时间/
        操作者身份等）。与静态前缀分块下发——Anthropic 线静态块独占
        cache_control 断点，动态变化不打穿前缀缓存。

        求值失败按 None 收敛（记警告不炸轮次）：动态段是增强信息，宿主
        provider 抛错不应中断对话；异常每次都记，便于宿主排查。"""
        if self.dynamic_system is None:
            return None
        try:
            value = (self.dynamic_system() if callable(self.dynamic_system)
                     else self.dynamic_system)
        except Exception as e:
            _logger.warning("dynamic_system 求值失败，本轮省略", exc_info=e)
            return None
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    async def _execute(self, calls: list[ToolCall], *, batch: list[ToolCall] | None = None,
                       recorded: dict[str, ToolResult] | None = None) -> list[ToolResult]:
        """执行一批工具调用。parallel_safe 的并行，其余串行；结果按调用顺序回喂。

        批内任一调用触发 Suspend：取消其余（未完成的）调用，同批其余调用
        按调用顺序补齐结果（已完成的真实结果 + 未完成的合成取消结果）随
        挂起现场一并回填历史，保持 tool_use/tool_result 严格配对；挂起的
        那一个不带结果——由 resume 负责回喂。
        """
        results: dict[int, ToolResult] = {}

        batch = batch or calls
        positions = {c.id: i for i, c in enumerate(batch)}
        started: set[int] = set()
        # 可选扩展必须由后端显式实现，避免通过 __getattr__ 绕过宿主写入边界。
        checkpoint = getattr(type(self.session), "record_tool_progress", None)

        record = getattr(type(self.session), "record_tool_state", None)
        if record is not None and len(batch) > 1:
            record(self.session, None)

        async def one(i: int, call: ToolCall) -> None:
            def mark_started():
                if record is not None:
                    record(self.session, call.id)
                started.add(i)

            try:
                if recorded and call.id in recorded:
                    result = recorded[call.id]
                else:
                    result = await self._dispatch(call, mark_started)
            except RunSuspended:
                raise
            except ExecutionDenied:
                raise   # 执行授权拒绝必须中止整个 run，不得收敛为工具错误回喂
            except Exception as e:
                _logger.debug("工具派发期间发生异常", exc_info=e)
                # 权限钩子等调用方代码抛出的意外异常也收敛为 is_error 结果回喂，
                # 而不是炸掉整个 run 并留下悬空 tool_use
                result = await self._finish(
                    call,
                    ToolResult(call.id, f"工具执行异常: {type(e).__name__}: {e}", is_error=True),
                )

            results[i] = result
            if len(batch) > 1 and checkpoint is not None:
                checkpoint(self.session, positions[call.id], Message.tool_results([result]))

        def interrupted(i: int, reason: str) -> ToolResult:
            result = results.get(i)
            if result is not None:
                return result
            if i in started:
                return _unknown_result(calls[i].id, reason)
            return _not_started(calls[i].id, reason)

        parallel_idx = {
            i
            for i, c in enumerate(calls)
            if (t := self.registry.get(c.name)) is not None and t.parallel_safe
        }
        background: list[asyncio.Task] = []
        try:
            async with TaskScope(name="tool-batch") as scope:
                try:
                    for i in sorted(parallel_idx):
                        background.append(scope.spawn(one(i, calls[i])))
                    for i, call in enumerate(calls):
                        if i not in parallel_idx:
                            await one(i, call)
                    for task in background:
                        await asyncio.shield(task)
                except RunSuspended:
                    if await scope.cancel_and_drain():
                        raise asyncio.CancelledError from None
                    raise
        except RunSuspended as pending:
            pending.sibling_results.extend(
                interrupted(i, "权限审批挂起") for i, call in enumerate(calls)
                if call.id != pending.call.id
            )
            raise
        except BaseException as exc:
            # 等待后台任务清理结束后再取结果，避免遗漏取消期间完成的调用。
            # 单个悬空调用沿用 CLI / run 入口的补配接口。
            if len(batch) > 1 or results or not started:
                by_id = {c.id: interrupted(i, "批次中断") for i, c in enumerate(calls)}
                partial = [by_id.get(c.id) or _not_started(c.id, "批次中断") for c in batch]
                try:
                    self._append(Message.tool_results(partial))
                except Exception as storage_error:
                    _logger.debug("记录中断批次的工具结果失败", exc_info=storage_error)
                    exc.add_note(f"批次中断结果写入失败: {storage_error}")
            raise
        return [results[i] for i in range(len(calls))]

    def _stall_exempted(self, name: str) -> bool:
        """失速豁免判定（fnmatch 模式表）。豁免调用完全不触碰检测器：不计数、
        也不重置其他工具的 streak——否则模型穿插豁免调用即可把熔断线永远
        洗回提醒区（与 stall.py「首中即断防绕过」同一纪律）。"""
        if not self._stall_exempt:
            return False
        from fnmatch import fnmatch as _fnmatch

        return any(_fnmatch(name, pat) for pat in self._stall_exempt)

    async def _skip_adjusted(self, call: ToolCall) -> ToolResult:
        return await self._finish(call, ToolResult(
            call.id, "用户已调整要求，本调用未执行。请按新要求重新规划。", is_error=True))

    async def _dispatch(self, call: ToolCall, before_run: Callable[[], None]) -> ToolResult:
        # 先发事件再裁决：未知工具的调用也要在轨迹里可见（否则诊断会漏掉幻觉工具名）
        self.events.emit("tool_call", name=call.name, input=call.input, call_id=call.id)

        if self._adjusting:
            return await self._skip_adjusted(call)

        # 0. 失速检测（放在校验前：带着错误参数反复「自纠」同样算失速——
        #    hillclimb round-2 实证的烧预算形态，正是 schema 歧义导致的同参重试）
        if (self.stall_detection and not self._stall_exempted(call.name)
                and self._stall.observe(call) == "deny"):
            streak, reason = self._stall.denial(call.name)
            self.events.emit("tool_stall", tool=call.name, streak=streak, action="deny")
            return await self._finish(call, ToolResult(call.id, reason, is_error=True))

        # 1. 查找
        tool = self.registry.get(call.name)
        if tool is None:
            known = ", ".join(self.registry.names())
            return await self._finish(
                call,
                ToolResult(
                    call.id,
                    f"未知工具: {call.name}。可用工具: {known}",
                    is_error=True,
                ),
            )

        # 1.5 委派深度护栏：task 工具嵌套超过 max_delegate_depth 直接拒绝
        # （as_tool 可无限套娃，没有这层防线 fan-out 深链会指数烧预算）
        if tool.source == "task" and self._depth + 1 > self.max_delegate_depth:
            return await self._finish(
                call,
                ToolResult(
                    call.id,
                    f"已拒绝：子代理委派深度超限（当前层级 {self._depth}，再委派将达到 "
                    f"{self._depth + 1}，上限 max_delegate_depth={self.max_delegate_depth}）。",
                    is_error=True,
                ),
            )

        # 2. schema 校验（错误信息附预期 schema——弱模型对字段名歧义的自纠明显变快）
        try:
            validated = tool.validate(call.input)
            args = dict(validated)
        except ToolError as e:
            hint = _schema_hint(tool)
            extra = f"\n预期参数 schema: {hint}" if hint else ""
            return await self._finish(
                call, ToolResult(call.id, f"参数错误: {e}{extra}", is_error=True)
            )

        # 3. 权限裁决
        verdict = self.permission_hook(tool, args)
        if hasattr(verdict, "__await__"):
            verdict = await verdict
        if self._adjusting:
            return await self._skip_adjusted(call)
        if not isinstance(verdict, (Allow, Deny, Ask, Suspend)):
            # 非裁决值一律拒绝（决策 D3，B-3）：此前三个 isinstance 都不中
            # 就落到执行——钩子分支漏写 return（None）、漏写括号（类对象）、
            # 返回 False/"deny" 全部静默放行 dangerous 工具（实测六种非法
            # 值全部放行）。异常由上方守卫收敛为 is_error 结果回喂。
            raise ToolError(
                f"权限钩子返回值非法: {verdict!r}；须返回 Allow()/Deny()/Ask()/Suspend() 实例"
            )
        if isinstance(verdict, Deny):
            return await self._finish(
                call,
                ToolResult(call.id, f"工具调用被拒绝: {verdict.reason}", is_error=True),
            )
        if isinstance(verdict, Ask):
            allowed = await self._resolve_ask(tool, args)
            if not allowed:
                return await self._finish(
                    call,
                    ToolResult(call.id, "工具调用被用户拒绝。请换一种方式完成任务。", is_error=True),
                )
        if isinstance(verdict, Suspend):
            # 平台审批挂起：立即上抛，由 run 循环落盘现场（不执行工具）。
            # preview 随 verdict 携带（鸭子类型 verdict 无此属性按 None）
            raise RunSuspended(call, reason=verdict.reason,
                               approval_input=_ARGUMENTS.dump_python(args, mode="json"),
                               preview=getattr(verdict, "preview", None))

        # TG：user_input 工具不执行——挂起等待人工 resume(Answer)，与审批同
        # 一条管线（问题载荷即工具入参，rides in run_suspended.input）。
        # 无交互通道走到这里（绕过清单过滤的自定义装配）：降级为错误回喂，
        # 模型换路或把疑问写进最终回答，run 不卡死。
        if tool.user_input:
            if not self._user_input_available():
                return await self._finish(call, ToolResult(
                    call.id,
                    "当前环境没有可对话的用户（子代理/无人值守），无法提问；"
                    "请基于现有信息自行决策，或在最终回答中列出待确认项。",
                    is_error=True,
                ))
            raise RunSuspended(call, reason="ask_user", kind="question")

        # 钩子可修改参数。未改动时复用校验得到的嵌套对象。
        selected = validated if _same_argument(args, dict(validated)) else args
        return await self._run_tool(tool, selected, call, before_run)

    async def _run_tool(self, tool: Tool, args: dict, call: ToolCall,
                        before_run: Callable[[], None]) -> ToolResult:
        """执行已获批的工具（超时保护 + 截断 + 发事件回喂）。"""
        call_id = call.id
        if self._adjusting:
            return await self._skip_adjusted(call)
        if self._execution_authority is not None:
            await self._execution_authority.authorize("tool", tool.name)
            if self._adjusting:
                return await self._skip_adjusted(call)

        dispatched = False

        def mark_started():
            nonlocal dispatched
            before_run()
            dispatched = True

        async def execute():
            async with asyncio.timeout(tool.timeout):
                parent_bus = getattr(tool, "_parent_bus_context", None)
                token = parent_bus.set(self.events) if parent_bus is not None else None
                try:
                    if isinstance(tool, GuardedTool):
                        return await tool.run(args, before_run=mark_started)
                    mark_started()
                    return await tool.run(args)
                finally:
                    if parent_bus is not None and token is not None:
                        parent_bus.reset(token)

        # 仅取消明确承诺可中断的只读操作。
        try:
            if tool.cancel_safe and tool.risk == "read_only":
                result = await self._until_adjustment(execute)
                if result is None:
                    result = ToolResult(call_id, "按用户要求取消只读操作，请重新规划。", is_error=True)
            else:
                result = await execute()
        except ExecutionDenied:
            raise   # 执行授权拒绝不可收敛为工具错误回喂（不得继续派发）
        except TimeoutError:
            if not dispatched:
                raise
            # 即使入口是协程，内部也可能正在等线程或远端提交。只有明确承诺
            # 取消时完成清理的异步只读工具，才能在此确认工作已经停止。
            if not (tool.cancel_safe and tool.risk == "read_only"
                    and inspect.iscoroutinefunction(getattr(tool, "func", tool.run))):
                return await self._finish(call, _unknown_result(
                    call_id, f"工具超时（>{tool.timeout:g}s），操作可能仍在进行"
                ), limit=tool.result_limit)
            result = ToolResult(call_id, f"工具执行超时（>{tool.timeout:g}s）已中止", is_error=True)
        except ToolError as e:
            if not dispatched:
                raise
            result = ToolResult(call_id, str(e), is_error=True)
        except Exception as e:
            if not dispatched:
                raise
            result = ToolResult(call_id, f"{type(e).__name__}: {e}", is_error=True)

        result.execution = "executed" if dispatched else "not_started"
        return await self._finish(call, result, limit=tool.result_limit)

    async def _execute_approved(self, call: ToolCall, approved: dict | None,
                                before_run: Callable[[], None]) -> ToolResult:
        """执行已获批准的调用（resume(Allow) 路径：跳过权限钩子，本次决定即审批）。

        延迟工具在跨进程恢复时会被按 deferred_tools 名单重建回 _deferred，而
        挂起现场的待批调用仍指向它——审批放行时先按名回载再执行，否则延迟
        加载会把在途审批的续跑打断（报未知工具）。
        """
        tool = self.registry.get(call.name)
        if tool is None and call.name in self._deferred:
            tool = self._deferred.pop(call.name)
            self.registry.add(tool)
        if tool is None:
            known = ", ".join(self.registry.names())
            return await self._finish(
                call, ToolResult(call.id, f"未知工具: {call.name}。可用工具: {known}", is_error=True)
            )
        try:
            args = tool.validate(call.input)
        except ToolError as e:
            hint = _schema_hint(tool)
            extra = f"\n预期参数 schema: {hint}" if hint else ""
            return await self._finish(
                call, ToolResult(call.id, f"参数错误: {e}{extra}", is_error=True)
            )
        # 使用即将交给工具的同一份参数，区分 JSON 中的布尔值和数字。
        actual = _ARGUMENTS.dump_python(args, mode="json")
        if json.dumps(actual, sort_keys=True) != json.dumps(approved, sort_keys=True):
            raise RunSuspended(call, reason="工具参数已变化，请重新确认", approval_input=actual)
        return await self._run_tool(tool, args, call, before_run)

    async def _finish(self, call: ToolCall, result: ToolResult, *, limit: int | None = None) -> ToolResult:
        result.call_id = call.id
        result.execution = result.execution or "not_started"
        if limit is None:
            limit = getattr(self.registry.get(call.name), "result_limit", None)
        original = result.content
        if limit is not None:
            limit = max(0, limit)
            _limit_content(result, original, limit)
        # 只比较模型可见的正文，截掉的变化和提醒本身都不代表工具取得进展。
        if self._stall.record_result(call, result):
            streak = self._stall.streak
            self.events.emit("tool_stall", tool=call.name, streak=streak, action="remind")
            warning = "\n" + StallDetector.warning_text(call.name, streak)
            if limit is not None:
                if len(warning) + 2 > limit:
                    warning = "\n勿重复" if limit >= 6 else ""
                _limit_content(result, original, limit - len(warning))
            result.content += warning
        self.events.emit("tool_result", result=result)
        return result

    async def _resolve_ask(self, tool: Tool, args: dict) -> bool:
        """Ask 裁决：交给 harness 的人机确认；串行加锁避免并发询问。"""
        if self.ask_handler is None:
            return False
        async with self._ask_lock:
            r = self.ask_handler(tool, args)
            if hasattr(r, "__await__"):
                r = await r
            return bool(r)
