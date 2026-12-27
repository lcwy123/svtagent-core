"""grep 工具：正则内容搜索（匹配在独立子进程执行，见 _grep_worker.py）。"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path

from ..base import Tool, ToolError, tool
from .fs import _guard_secret_reads, _resolve, resolve_inside

_WORKER = Path(__file__).with_name("_grep_worker.py")


def grep_tool(workdir: Path, *, confine_reads: bool = False) -> Tool:
    @tool(
        name="grep",
        parallel_safe=True,
        risk="read_only",
        cancel_safe=os.name != "nt",
        timeout=90.0,   # ≥ 内层 timeout 上限（60s）+ 子进程启动余量
        description="在工作目录内按正则搜索文件内容，输出 path:line: 匹配行。"
        "单文件上限 1000000 字节，自动跳过 .git/.venv/node_modules 等目录与二进制文件。查找文件名用 glob。",
    )
    async def grep(
        pattern: str,
        path: str = ".",
        include: str = "*",
        case_insensitive: bool = False,
        max_results: int = 50,
        timeout: float = 10.0,
    ) -> str:
        """按正则搜索文件内容。

        Args:
            pattern: 正则表达式。
            path: 搜索根目录或单个文件（默认工作目录）。
            include: 文件名 glob 过滤，如 "*.py"。
            case_insensitive: 是否忽略大小写。
            max_results: 最多返回的匹配行数（1–1000）。
            timeout: 匹配超时秒数；超时强制终止（疑似灾难性回溯时请简化正则）。
        """
        try:
            max_results = max(1, min(int(max_results), 1000))
        except (TypeError, ValueError):
            max_results = 50
        try:
            timeout = max(1.0, min(float(timeout), 60.0))
        except (TypeError, ValueError):
            timeout = 10.0

        req = {
            "pattern": pattern, "path": path, "include": include,
            "max_results": max_results, "ignorecase": bool(case_insensitive),
            "confine": bool(confine_reads), "workdir": str(workdir),
        }
        # base 计算统一提到分支之前（PMA）：两个执行分支共用同一个判界结果
        base = resolve_inside(workdir, path) if confine_reads else _resolve(workdir, path)
        if confine_reads:
            # 密钥文件与平台内部目录不进搜索（PMA）：worker 遍历根目录时
            # 不过滤 .svtagent（SKIP_DIRS 只作用于下钻层级），把 path 直接指到
            # .svtagent 或密钥文件会把内容带回上下文
            _guard_secret_reads(workdir, path)
            if (base.name.lower() == ".svtagent" and base.parent == Path(workdir).resolve()
                    and base.is_dir()):
                raise ToolError("平台内部目录不提供搜索；记忆请用 memory_read / memory_list，"
                                "或把 path 指到 .svtagent/memory")

        if os.name == "nt":   # Windows：同逻辑进程内执行（无可靠子进程 IO）
            from . import _grep_worker

            try:
                resp = _grep_worker._search({**req, "base": str(base)})
            except re.error as e:
                raise ToolError(f"正则无效: {e}") from None
            if not resp.get("ok"):
                raise ToolError(str(resp.get("error", "grep 失败")))
            return str(resp.get("out", ""))

        req["base"] = str(base)
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-I", str(_WORKER), json.dumps(req, ensure_ascii=False),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except (TimeoutError, asyncio.CancelledError) as exc:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            # 管道可能已满，继续读至 EOF，避免只等 wait 时卡在管道背压。
            await proc.communicate()
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise ToolError(
                f"正则匹配超过 {timeout:g}s 未结束（疑似灾难性回溯），已强制终止；"
                "请简化正则（避免嵌套量词），或缩小 path 范围") from None
        if proc.returncode != 0:
            raise ToolError(f"grep 工作进程异常退出（{proc.returncode}）: "
                            f"{err.decode('utf-8', errors='replace')[:200]}")
        try:
            resp = json.loads(out)
        except ValueError:
            raise ToolError("grep 工作进程输出无法解析") from None
        if not resp.get("ok"):
            raise ToolError(str(resp.get("error", "grep 失败")))
        return str(resp.get("out", ""))

    return grep
