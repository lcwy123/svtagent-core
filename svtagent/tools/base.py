"""工具定义与注册表：@tool 装饰器、schema 自动生成、ToolRegistry。

设计原则（与整体方案一致）：
- 工具作者只写 Python 函数：JSON Schema 从类型注解 + docstring 自动派生；
- 结果出错不抛异常：ToolError / 任何异常都被转成 is_error 的 ToolResult 回喂模型；
- parallel_safe 是工具作者对"只读无副作用"的承诺，循环据此并行执行；
- 持有常驻资源的工具可选提供 aclose（无参，同步或 async）：Agent.close() 时调用。
"""
from __future__ import annotations

import asyncio
import inspect
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, get_type_hints

from pydantic import BaseModel, Field, ValidationError, create_model

from ..authority import ExecutionGuard
from ..types import ToolResult

_NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")

# 风险等级：权限钩子（permissions.default_hook）按此裁决 Allow / Deny / Ask。
# 用 Literal 收紧类型 → 写错值在定义处即有 IDE 提示；注册时再二次拦截兜底。
RiskLevel = Literal["read_only", "write", "network", "dangerous"]
_RISK_LEVELS = ("read_only", "write", "network", "dangerous")


class ToolError(Exception):
    """工具内部主动抛出 → 转成 is_error 的 ToolResult 回喂模型，不打断循环。"""


# ---------------------------------------------------------------- schema 生成


def _parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """从 docstring 提取（summary 首行, Args 参数描述表），Google 风格。"""
    if not doc:
        return "", {}
    lines = doc.strip().splitlines()
    summary = lines[0].strip()
    args: dict[str, str] = {}
    in_args = False
    current: str | None = None
    for raw in lines[1:]:
        stripped = raw.strip()
        if stripped.lower() in ("args:", "arguments:", "parameters:"):
            in_args, current = True, None
            continue
        if in_args and stripped and not raw[0].isspace():
            break  # 顶格内容 → Args 段结束（如 Returns:）
        if in_args:
            if not stripped:
                current = None
                continue
            m = re.match(r"^(\*{0,2}\w+)\s*:\s*(.+)$", stripped)
            if m:
                current = m.group(1).lstrip("*")
                args[current] = m.group(2).strip()
            elif current:
                args[current] += " " + stripped
    return summary, args


def _make_validator(fn: Callable, param_docs: dict[str, str]) -> type[BaseModel]:
    """根据函数签名动态构造 pydantic 模型，用于校验模型给出的参数。"""
    sig = inspect.signature(fn)
    hints = None

    def _hints():
        nonlocal hints
        if hints is None:
            hints = get_type_hints(fn, include_extras=True)
        return hints

    fields: dict[str, Any] = {}
    for name, param in sig.parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        try:
            ann = _hints()[name]
        except KeyError:
            raise ValueError(f"工具参数 {name!r} 缺少类型注解（schema 无法生成）") from None
        default: Any = ... if param.default is param.empty else param.default
        desc = param_docs.get(name)
        if desc:
            fields[name] = (ann, Field(default, description=desc))
        else:
            fields[name] = (ann, default)
    return create_model("Params", **fields)


# ---------------------------------------------------------------- Tool


def _same_argument(left: Any, right: Any) -> bool:
    """权限钩子可修改参数。1、1.0 与 True 相等，但联合类型会区分它们。"""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same_argument(v, right[k]) for k, v in left.items())
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(_same_argument(a, b) for a, b in zip(left, right))
    return left == right


class _ValidatedArgs(dict):
    """对外保持已展开的参数字典，另存本次校验得到的原始类型值。"""

    def __init__(self, params: BaseModel) -> None:
        super().__init__(params.model_dump())
        self.params = params


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema
    func: Callable
    parallel_safe: bool = False
    risk: RiskLevel = "dangerous"   # B-9（决策 D2）：未声明 = 副作用未知，先询问
    timeout: float = 60.0
    result_limit: int = 20_000  # content 超长截断（上下文第一道防线）
    source: str = "local"  # local | mcp | task
    # TG（问答工具标记，公开协议的一部分，见 docs/extending.md 接入点一）：
    # True = 工具结果来自用户——dispatch 不执行而是挂起等待 resume(Answer)。
    # 无交互通道的环境（子代理 / interactive=False）不进请求工具清单。
    user_input: bool = False
    _validator: type[BaseModel] | None = None
    # 可选的资源释放钩子（无参，同步或 async）：Agent.close() 时调用——持有
    # 常驻进程/连接/临时文件的工具据此确定性释放。须可重复调用，资源在下次
    # 使用时惰性重建（内置 bash 的 aclose 结束常驻 shell，下次调用自动重启）。
    # Tool 协议的可选部分（见 docs/extending.md 接入点一）。
    aclose: Callable[[], Any] | None = None

    cancel_safe: bool = False  # 只读工具显式承诺取消时释放在途资源

    def validate(self, args: dict[str, Any]) -> dict[str, Any]:
        """装饰器工具校验参数。手工 Tool 只有参数描述时，需自行实现校验。"""
        if self._validator is None:
            return dict(args)
        try:
            return _ValidatedArgs(self._validator.model_validate(args or {}))
        except ValidationError as e:
            details = "; ".join(
                "{}: {}".format(".".join(str(x) for x in err["loc"]) or "(root)", err["msg"])
                for err in e.errors()
            )
            raise ToolError(details) from e

    async def _invoke(self, args: dict[str, Any]) -> object:
        """第三方校验器与工具可抛出任意普通异常，在此统一转换为工具错误。"""
        try:
            if self._validator is not None:
                # 直接 run 或权限钩子改过参数时需要校验。正常派发和批准恢复均
                # 复用同一次校验的结果，避免对嵌套模型再次运行自定义校验器。
                if (isinstance(args, _ValidatedArgs) and isinstance(args.params, self._validator)
                        and _same_argument(dict(args), args.params.model_dump())):
                    params = args.params
                else:
                    params = self._validator.model_validate(args)
                args = dict(params)
            # 阻塞式工具交给线程池，事件循环可继续处理超时、取消及其他任务。
            if inspect.iscoroutinefunction(self.func):
                result = self.func(**args)
            else:
                result = await asyncio.to_thread(self.func, **args)
            if inspect.isawaitable(result):
                result = await result
            return result
        except ToolError:
            raise
        except Exception as e:
            raise ToolError(f"{type(e).__name__}: {e}") from e

    async def run(self, args: dict[str, Any]) -> ToolResult:
        """执行同步或异步工具，将工具错误收敛为 ToolResult，保留外部取消。"""
        try:
            result = await self._invoke(args)
        except ToolError as e:
            return ToolResult(call_id="", content=str(e), is_error=True)
        if isinstance(result, ToolResult):
            return result
        content = str(result)
        return ToolResult(call_id="", content=content or "(空结果)")   # C-3：空文本嵌套层 Anthropic 400

    def api_schema(self) -> dict[str, Any]:
        """provider 无关的工具描述（各适配器再按需包装）。"""
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


# ---------------------------------------------------------------- 装饰器


def tool(
    fn: Callable | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    parallel_safe: bool = False,
    risk: RiskLevel = "dangerous",   # B-9（决策 D2）：自定义工具不写 risk 即视为 dangerous
    timeout: float = 60.0,
    result_limit: int = 20_000,
    cancel_safe: bool = False,
    user_input: bool = False,   # TG：结果来自用户（挂起等 resume(Answer)，见 docs/extending.md）
):
    """把一个函数变成工具。

    用法::

        @tool(description="读取文件", parallel_safe=True, risk="read_only")
        async def read_file(path: str, offset: int = 0) -> str:
            '''读取文件内容。

            Args:
                path: 文件路径。
                offset: 起始行。
            '''
            ...

    也可不带括号：@tool（description 取 docstring 首行）。
    函数返回 str 或 ToolResult（需要 display 通道时用后者）。

    risk 缺省为 "dangerous"（0.7.0 起破坏性变更，决策 D2）：自定义工具的
    副作用内核无从判断，default 权限模式下先询问——与「MCP 工具默认
    network、先询问」同一逻辑。确属只读的工具请显式声明 risk="read_only"。
    """

    def wrap(f: Callable) -> Tool:
        summary, param_docs = _parse_docstring(inspect.getdoc(f))
        validator = _make_validator(f, param_docs)
        schema = validator.model_json_schema()
        schema.pop("title", None)
        t = Tool(
            name=name or f.__name__,
            description=description or summary or f.__name__,
            parameters=schema,
            func=f,
            parallel_safe=parallel_safe,
            risk=risk,
            timeout=timeout,
            result_limit=result_limit,
            user_input=user_input,
            cancel_safe=cancel_safe,
            _validator=validator,
        )
        return t

    if fn is not None and callable(fn):
        return wrap(fn)
    return wrap


# ---------------------------------------------------------------- 注册表


class GuardedTool(Tool):
    """受执行授权保护的 Tool 代理（R01 第五轮 A2）。

    所有工具元信息与 ``validate``/``api_schema`` 透传给内层；``run`` 在真正
    产生外部副作用前要求执行授权（拒绝抛 ``ExecutionDenied``，不会落入内层
    ``run`` 的异常收敛）。``aclose`` 属于清理权限，不要求执行授权（O46）。
    附加属性的读取和写入均转发给内层对象。
    """

    _inner: Tool
    _guard: ExecutionGuard
    # 同一工具绑定不同授权时仍是独立代理，按对象身份比较和散列。
    __eq__ = object.__eq__
    __hash__ = object.__hash__

    def __init__(self, inner: Tool, guard: ExecutionGuard) -> None:
        object.__setattr__(self, "_inner", inner._inner if isinstance(inner, GuardedTool) else inner)
        object.__setattr__(self, "_guard", guard)

    async def run(self, args: dict[str, Any], *, before_run: Callable[[], None] | None = None) -> ToolResult:
        await self._guard.authorize("tool", self._inner.name)
        from ..authority import execution_scope
        with execution_scope(self._guard):
            if before_run is not None:
                before_run()
            return await self._inner.run(args)

    def __getattribute__(self, name: str) -> object:
        # Tool 是数据类，__getattr__ 无法拦截 timeout 等已有类默认值的字段。
        # 只有授权入口和代理自身的状态保留在这里，其余成员均从原工具读取。
        if name in ("_inner", "_guard", "run") or name.startswith("__"):
            return object.__getattribute__(self, name)
        return getattr(self._inner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_inner", "_guard"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._inner, name, value)


class ToolRegistry:
    """本地 @tool、MCP 工具、子代理共用一张表、一条执行管线。"""

    def __init__(self, guard: ExecutionGuard | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        self._guard = guard

    def set_guard(self, guard: ExecutionGuard | None) -> None:
        """为后续注册与既有工具启用执行授权（Agent 构造期一次性设置）。"""
        self._guard = guard
        if guard is not None:
            for name, tool in list(self._tools.items()):
                if not isinstance(tool, GuardedTool) or tool._guard is not guard:
                    self._tools[name] = GuardedTool(tool, guard)

    def add(self, t: Tool) -> None:
        if self._guard is not None and (not isinstance(t, GuardedTool) or t._guard is not self._guard):
            t = GuardedTool(t, self._guard)
        if not _NAME_RE.fullmatch(t.name):
            raise ValueError(f"工具名非法: {t.name!r}（只允许 1-64 位字母数字下划线连字符）")
        if t.risk not in _RISK_LEVELS:
            raise ValueError(
                f"工具 {t.name!r} 的 risk 非法: {t.risk!r}（只允许 {' / '.join(_RISK_LEVELS)}）"
            )
        if t.name in self._tools:
            raise ValueError(f"工具重名: {t.name}")
        # task 工具豁免：它的 parallel_safe 语义是「每次调用派生隔离实例」（fan-out），
        # 与「只读无副作用」不同源，不该触发下面的警告
        if t.parallel_safe and t.risk != "read_only" and t.source != "task":
            warnings.warn(
                f"工具 {t.name!r} 声明 parallel_safe=True 但 risk={t.risk!r}："
                "parallel_safe 是「只读无副作用」的承诺，请确认该工具并发执行确实无副作用",
                stacklevel=2,
            )
        self._tools[t.name] = t

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def remove(self, name: str) -> bool:
        """移除工具（不存在返回 False）。MCP server 热更新工具清单时用于替换。"""
        return self._tools.pop(name, None) is not None

    def names(self) -> list[str]:
        return sorted(self._tools)

    def all(self) -> list[Tool]:
        """按名字排序返回（顺序稳定 → provider 请求前缀稳定 → 缓存友好）。"""
        return [self._tools[n] for n in sorted(self._tools)]

    def __len__(self) -> int:
        return len(self._tools)
