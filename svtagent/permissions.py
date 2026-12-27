"""权限钩子：每次工具调用执行前裁决 Allow / Deny / Ask / Suspend。

三档 permission_mode（构造 Agent 时选择）：
- "default":   本地操作放行（read_only + write——内置写工具已把写入范围锁死在工作
               目录/记忆目录内）；network 与 dangerous（shell、外部请求）走 Ask
               （没有 ask_handler 时等于拒绝）
- "allow_all": 全部放行（开发者自担风险，即 --yolo）
- "read_only": 只读放行，其余一律拒绝

也可以完全自定义：传入 permission_hook(tool, args) -> Allow|Deny|Ask|Suspend，
Ask 的裁决交给 ask_handler(tool, args) -> bool（由 harness 实现人机确认）。
Suspend 供平台场景使用：run 挂起返回，人工审批后 agent.resume(Allow|Deny) 续跑
（审批可跨任意时长；default_hook 永不返回 Suspend）。
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from .tools.base import Tool


@dataclass
class Deny:
    reason: str


class Allow:
    def __repr__(self) -> str:  # pragma: no cover
        return "Allow"


class Ask:
    def __repr__(self) -> str:  # pragma: no cover
        return "Ask"


@dataclass
class Suspend:
    """权限裁决：挂起 run，等待外部审批（agent.resume(Allow|Deny) 续跑）。

    与 Ask 的区别：Ask 在同一事件循环内同步等 ask_handler；Suspend 立即
    把 run 返回给调用方（stop_reason="suspended"），审批可以花任意长
    时间、由平台任意方式完成，再调 resume 继续。

    preview（可选）：挂起动作的人类可读业务摘要（结构化 dict，如金额/
    单号/影响说明），随 run_suspended 事件与 suspend_snapshot 原样携带，
    供审批界面直接渲染——审批人不必从原始 JSON 参数反推动作影响。
    """

    reason: str = ""
    preview: dict | None = None


ALLOW = Allow()
ASK = Ask()

Verdict = Allow | Deny | Ask | Suspend
Hook = Callable[[Tool, dict], Verdict | Awaitable[Verdict]]
AskHandler = Callable[[Tool, dict], bool | Awaitable[bool]]


# ---------------------------------------------------------------- 规则式 DSL


def rule_hook(rules: Sequence[tuple], *, base_mode: str = "default") -> Hook:
    """规则式权限钩子：按序首中即断，未命中回落内置 base_mode 策略（default_hook）。

    rules 为 (action, pattern) 或 (action, pattern, when) 列表：
    - action: "allow" | "deny" | "ask" | "suspend"
      （suspend 挂起待审批——无人值守场景请勿使用，改用 deny/allow）
    - pattern: 工具名 fnmatch 通配（"bash"、"mcp__fs__*"、"read_*"），
      或 "risk:<级别>" 匹配工具风险档（"risk:dangerous"）
    - when（可选）：参数级谓词——pattern 命中后仍须谓词放行才算命中。
      两种形态：
      - dict[str, str | list[str]]：参数等值/枚举匹配，如
        {"action": ["settle", "cancel"]}（args["action"] ∈ 列表才算），
        单字符串即等值 {"mode": "live"}；
      - Callable[[dict], bool]：自定义谓词，args 为校验后的工具入参。
      构造期即校验形态（dict 键须为 str、值须 str/str 列表，或可调用），
      配置笔误快速失败。
    - "*" 匹配一切（一般作末条兜底）

    典型用法（bash 放行、资金实付挂起、其余走 default 模式）::

        hook = rule_hook([
            ("allow", "bash"),
            ("suspend", "pay", {"action": ["settle", "cancel"]}),
        ])
        Agent(model, permission_hook=hook)

    ask 未配 ask_handler 时行为与 default 模式一致（Ask 视为拒绝）。
    """
    from fnmatch import fnmatch

    def _compile_when(when, pattern):
        if when is None:
            return None
        if callable(when):
            return when
        if isinstance(when, dict):
            invalid_key = next((repr(key) for key in when if not isinstance(key, str)), None)
            if invalid_key is not None:
                raise ValueError(f"规则 {pattern!r} 的参数谓词键须为 str: {invalid_key}")
            for v in when.values():
                if not (isinstance(v, str)
                        or (isinstance(v, list) and v
                            and all(isinstance(x, str) for x in v))):
                    raise ValueError(
                        f"规则 {pattern!r} 的参数谓词值须为 str 或非空 str 列表: {v!r}")
            return lambda args: all(
                (args.get(k) == v if isinstance(v, str) else args.get(k) in v)
                for k, v in when.items()
            )
        raise ValueError(
            f"规则 {pattern!r} 的参数谓词非法: {when!r}"
            "（只允许 dict[str, str|list[str]] 或 Callable[[dict], bool]）")

    parsed: list[tuple[str, str, Callable[[dict], bool] | None]] = []
    for rule in rules:
        if len(rule) == 2:
            action, pattern = rule
            when = None
        elif len(rule) == 3:
            action, pattern, when = rule
        else:
            raise ValueError(
                f"规则形状非法: {rule!r}（须 (action, pattern) 或 (action, pattern, when)）")
        if action not in ("allow", "deny", "ask", "suspend"):
            raise ValueError(f"规则 action 非法: {action!r}（只允许 allow/deny/ask/suspend）")
        parsed.append((action, pattern, _compile_when(when, pattern)))
    fallback = default_hook(base_mode)

    def hook(tool: Tool, args: dict) -> Verdict:
        for action, pattern, when in parsed:
            matched = (
                fnmatch(tool.risk, pattern[5:])
                if pattern.startswith("risk:")
                else fnmatch(tool.name, pattern)
            )
            if not matched:
                continue
            if when is not None and not when(args):
                continue   # pattern 命中但参数谓词不放行：继续向后匹配
            if action == "allow":
                return ALLOW
            if action == "deny":
                return Deny(f"被权限规则拒绝（匹配 {pattern}）")
            if action == "ask":
                return ASK
            return Suspend(reason=f"匹配权限规则（{pattern}），挂起待审批")
        return fallback(tool, args)

    return hook


def default_hook(mode: str) -> Callable[[Tool, dict], Verdict]:
    """内置三档策略。未知模式构造即报错（B-3）：此前拼写错误静默落成
    default——"readonly"/"read-only" 照常放行写工具（已实测）。"""
    if mode not in ("default", "allow_all", "read_only"):
        raise ValueError(
            f"permission_mode 非法: {mode!r}（只允许 default / allow_all / read_only）")

    def hook(tool: Tool, args: dict) -> Verdict:
        if mode == "allow_all":
            return ALLOW
        if mode == "read_only":
            # 模式判断必须先于风险档放行（审查 R2-1 行为修正）：此前
            # read_only/write 两档风险先返回 ALLOW，"read_only" 模式形同虚设
            # ——write_file / memory_write 在 --read-only 下照样落盘（已实测）
            if tool.risk == "read_only":
                return ALLOW
            return Deny(f"当前权限模式为 read_only，已拒绝调用 {tool.name}")
        # "default"：本地读/写放行（写入范围由工具自身约束在工作目录内），其余交给 ask_handler
        if tool.risk in ("read_only", "write"):
            return ALLOW
        return ASK  # "default" 模式下 network / dangerous 交给 ask_handler

    return hook
