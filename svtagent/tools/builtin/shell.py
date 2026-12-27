"""bash 工具：常驻 shell 会话（M2）。

每次调用复用同一个 bash 进程——cwd、export 的环境变量跨调用生效（Claude Code 同款体验）：
- 输出边界用一次性哨兵行标记；超时结束会话，下次调用自动重启；
- stderr 由后台任务持续收集，随结果一并返回；
- Windows（无 bash）退回无状态执行。

进程组与收尾（2026-11-26 审查 R4-1）：bash 以独立会话/进程组启动
（start_new_session=True），结束会话时整组清理——会话里 `cmd &` 起的
后台任务、超时的前台命令一并终止，不再留孤儿（此前只杀 bash 本体，
子进程全部存活，已实测）。stdout/stderr 在内存中都有上限（此前无上限
累积，一条 `cat 大文件` 就能吃满进程内存）。本工具挂 aclose 钩子：
Agent.close() 时确定性释放；被丢弃的 shell 由 __del__ 兜底——stderr 泵
任务刻意不引用 shell 本体（pending 任务会把它钉在内存里，兜底跑不到）。
"""
from __future__ import annotations

import asyncio
import os
import shlex
import signal
import weakref
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

from ...types import ToolResult
from ..base import Tool, ToolError, tool

# 输出在内存中的上限（字符）。工具结果本身还会被 Tool.result_limit 截断，
# 这里的上限管的是「截断之前」的累积过程——不受控的话一条 `yes` 就能把
# 进程内存吃满。
HEAD_CHARS = 150_000      # stdout 头部保留量
TAIL_CHARS = 50_000       # 头部写满后只保留的尾部量（中间以省略标记代替）
LINE_CHARS = 20_000       # 单行保留量（超出截断并标注原始长度）
STDERR_CHARS = 50_000     # stderr 缓冲上限
STREAM_LIMIT = 1 << 20    # 流读取缓冲上限（字节）：单行超过它只留截断标记


# 仅记录本进程以新会话创建的进程对象，避免长期保存可复用的裸 PID。
_sessions: weakref.WeakSet = weakref.WeakSet()


def terminate_shell_groups() -> None:
    """独占宿主最终退出时兜底，正常运行仍由各 Shell 的 kill 回收。"""
    for proc in tuple(_sessions):
        if proc.returncode is not None:
            continue
        try:
            if os.getsid(proc.pid) == proc.pid and os.getpgid(proc.pid) == proc.pid:
                os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            continue  # 已退出或无处置权，不扩大信号范围


class _StderrBuffer:
    """stderr 行缓冲（字符上限 STDERR_CHARS）。

    由泵任务与 PersistentShell 共享：泵任务只持有本对象与流，不反向引用
    shell——否则 pending 任务会把 shell 钉在内存里，__del__ 兜底永远跑不到。
    """

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.chars = 0
        self.dropped = 0

    def reset(self) -> None:
        self.parts.clear()
        self.chars = 0
        self.dropped = 0

    def append(self, text: str) -> None:
        if self.chars >= STDERR_CHARS:
            self.dropped += 1
            return
        room = STDERR_CHARS - self.chars
        if len(text) > room:
            text = text[:room]
            self.dropped += 1
        self.parts.append(text)
        self.chars += len(text)

    def text(self) -> str:
        out = "".join(self.parts)
        if self.dropped:
            out += f"\n[stderr 过长，已省略 {self.dropped} 段]"
        return out


class PersistentShell:
    """一个常驻 bash 进程。非线程安全，单事件循环内使用。

    launcher（2026-12-18 沙箱方案 A）：bash 前置的启动器 argv 前缀（如
    ``sandbox-exec -p <profile>`` 或 Landlock helper），机制由
    tools.builtin.sandbox 提供，策略由宿主推导——不传即不启用（裸 bash，
    与 confine_reads 同款可选语义）。env 非 None 时 bash 子进程用该环境
    （宿主白名单制：服务进程环境不整体继承）；None = 继承（现状）。二者
    只改进程启动面，常驻语义/进程组清理/超时杀组全部不变——launcher 与
    helper 都是 exec bash（同 pid），进程组 == bash 进程组照旧成立。
    """

    def __init__(self, cwd: Path, launcher: Sequence[str] | None = None,
                 env: dict[str, str] | None = None) -> None:
        self.cwd = cwd
        self._launcher = [str(a) for a in launcher] if launcher else None
        self._env = env
        self._proc: asyncio.subprocess.Process | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stderr = _StderrBuffer()
        self._stderr_task: asyncio.Task[None] | None = None
        # 最近一次命令的输出统计：chars=留在内存的字符数、total=实际输出字符数、
        # omitted_lines=被省略的行数（测试与诊断用）
        self.last_capture: dict = {}

    # ---- 生命周期 ----

    async def _ensure(self) -> None:
        current = asyncio.get_running_loop()
        if self._proc is not None and self._proc.returncode is None:
            if self._loop is current:
                return
            # 换了事件循环（罕见：同一工具实例被多次 asyncio.run 使用）→ 重启
            await self.kill()
        self._loop = current
        argv = [*(self._launcher or []), "/bin/bash", "--noprofile", "--norc"]
        self._proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(self.cwd),
            env=self._env,               # None = 继承服务进程环境（现状）
            start_new_session=True,      # 自成会话/进程组：结束时整组清理
            limit=STREAM_LIMIT,          # 单行读取缓冲上限（字节）
        )
        _sessions.add(self._proc)
        self._stderr.reset()
        self._stderr_task = asyncio.create_task(
            self._supervise(self._proc, self._stderr))

    @staticmethod
    async def _supervise(proc: asyncio.subprocess.Process, buf: _StderrBuffer) -> None:
        # 不持有 shell，保留 __del__ 兜底。即使命令提前关闭 stderr，也要守到进程退出。
        try:
            if proc.stderr is not None:
                await PersistentShell._pump_stderr(proc.stderr, buf)
            await proc.wait()
        except asyncio.CancelledError:
            # asyncio.run 关闭所属循环前取消后台任务。此时仍能排空管道并回收进程。
            if proc.returncode is None:
                PersistentShell._signal_group(proc.pid, signal.SIGKILL)
            if proc.stdin is not None:
                proc.stdin.close()
            await proc.communicate()
            raise

    @staticmethod
    async def _pump_stderr(stream: asyncio.StreamReader, buf: _StderrBuffer) -> None:
        overlong = False
        try:
            while True:
                try:
                    line = await stream.readline()
                except ValueError:
                    # 单行超过流缓冲上限：内容无法完整读出，只留一条截断标记
                    if not overlong:
                        overlong = True
                        buf.append("[stderr 单行超过流缓冲上限，已截断]\n")
                    continue
                tail_of_overlong, overlong = overlong, False
                if not line:
                    break
                if tail_of_overlong:
                    continue    # 超长行被读出的最后一段：丢弃
                buf.append(line.decode("utf-8", errors="replace"))
        except (OSError, RuntimeError):
            return  # 进程被杀或管道关闭，取消照常上抛

    @staticmethod
    def _signal_group(pgid: int, sig: int) -> None:
        """给进程组发信号；组已不存在时静默（killpg 不可用时退回单进程）。"""
        if hasattr(os, "killpg"):
            try:
                os.killpg(pgid, sig)
                return
            except ProcessLookupError:
                return
            except PermissionError:
                pass
        try:
            os.kill(pgid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    async def kill(self, grace: float = 0.5) -> None:
        """结束整个常驻会话并回收：先给进程组 SIGTERM 留 grace 秒善后，再 SIGKILL 兜底。

        start_new_session=True 使 bash 自成进程组组长（pgid == pid），两个信号
        都发给整组——会话里的后台任务、前台命令及其后代一并结束（自行 setsid
        脱组的守护进程除外）。发信号是同步动作：即使随后的等待被外部取消
        打断，进程也已终止。可重复调用（无会话时直接返回）。

        进程属于另一个（通常已关闭的）事件循环时只发信号、不等待——旧循环的
        Future 无法在当前循环上等待，回收交给系统（同一工具实例被多次
        asyncio.run 使用时会走到这里）。
        """
        proc, self._proc = self._proc, None
        self._stderr_task = None  # 让 stderr 泵读到 EOF，保留正常停止的宽限期
        if proc is None:
            return
        pgid = proc.pid
        same_loop = self._loop is asyncio.get_running_loop()
        if proc.returncode is None:
            self._signal_group(pgid, signal.SIGTERM)
            if grace > 0 and same_loop:
                try:
                    await asyncio.wait_for(asyncio.shield(proc.wait()), grace)
                except TimeoutError:
                    pass
                except asyncio.CancelledError:
                    self._signal_group(pgid, signal.SIGKILL)   # 等待被打断：直接强杀再交还取消
                    raise
        self._signal_group(pgid, signal.SIGKILL)
        if same_loop:
            await asyncio.shield(proc.wait())   # 回收 bash 本体

    def __del__(self) -> None:  # 兜底：shell 被丢弃时不留孤儿进程（确定性释放请走 aclose）
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.returncode is None:
            self._signal_group(proc.pid, signal.SIGKILL)

    # ---- 执行 ----

    async def _read_until(self, stdout: asyncio.StreamReader, sentinel: str, timeout: float):
        """读 stdout 直到哨兵行。返回 (行列表, rc, 是否超时)；rc=None 表示进程退出。

        行列表已按内存上限裁剪：头部保留 HEAD_CHARS 字符，其后只留尾部
        TAIL_CHARS 字符，中间以省略标记代替；单行超过 LINE_CHARS 截断。
        本次捕获统计记在 last_capture。
        """
        out: list[str] = []
        tail: deque[str] = deque()
        state = {"kept": 0, "tail": 0, "dropped": 0, "total": 0}

        def keep(text: str) -> None:
            state["total"] += len(text) + 1
            if len(text) > LINE_CHARS:
                text = text[:LINE_CHARS] + f"…[单行截断，原始 {len(text)} 字符]"
            if state["kept"] < HEAD_CHARS:
                out.append(text)
                state["kept"] += len(text) + 1
            else:
                tail.append(text)
                state["tail"] += len(text) + 1
                state["dropped"] += 1
                while state["tail"] > TAIL_CHARS and len(tail) > 1:
                    state["tail"] -= len(tail.popleft()) + 1

        def finish(rc, timed_out: bool = False):
            omitted = state["dropped"] - len(tail)
            if omitted > 0:
                marker = (f"... [输出过大：已省略中间 {omitted} 行"
                          f"（命令共输出约 {state['total']} 字符，仅保留开头与结尾）] ...")
                return [*out, marker, *tail], rc, timed_out
            return [*out, *tail], rc, timed_out

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        overlong = False
        try:
            while True:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    return finish(None, timed_out=True)
                try:
                    line = await asyncio.wait_for(stdout.readline(), remaining)
                except TimeoutError:
                    return finish(None, timed_out=True)
                except ValueError:
                    # 单行超过流缓冲上限：该行剩余部分会分多次到达，
                    # 直到换行符出现才结束——只留一条截断标记
                    if not overlong:
                        overlong = True
                        keep(f"[单行输出超过 {STREAM_LIMIT // 1024}KB 流缓冲上限，已截断]")
                    continue
                tail_of_overlong, overlong = overlong, False
                if not line:
                    return finish(None)     # EOF：进程退出
                if tail_of_overlong:
                    continue                 # 超长行被读出的最后一段：丢弃
                text = line.decode("utf-8", errors="replace").rstrip("\n")
                if text.startswith(sentinel):
                    rc_part = text[len(sentinel):].lstrip(":")
                    try:
                        rc = int(rc_part)
                    except ValueError:
                        rc = -1
                    # 哨兵由「前导换行 + printf」发出：命令输出本身以换行结尾
                    # 时会多出一个空行，弹掉恰好的那一个（A-6）
                    if tail and tail[-1] == "":
                        tail.pop()
                        state["tail"] -= 1
                    elif out and out[-1] == "":
                        out.pop()
                        state["kept"] -= 1
                    return finish(rc)
                keep(text)
        finally:
            self.last_capture = {
                "chars": state["kept"] + state["tail"],
                "total": state["total"],
                "omitted_lines": max(0, state["dropped"] - len(tail)),
            }

    async def run(self, command: str, timeout: float, cwd: str | None = None):
        """执行命令。返回 (stdout行列表, rc, stderr文本)。失败抛 ToolError。"""
        await self._ensure()

        if cwd:
            # 相对路径由常驻 shell 解析。先确认切换成功，再发送完整命令，
            # 避免 cd 失败后多行命令仍在原目录执行，或重启时复用无效目录。
            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout
            target = shlex.quote(str(Path(cwd).expanduser()))
            # cd - 自身也会打印路径，只保留 pwd -P 的输出作为重启目录。
            out, rc, err = await self._send(
                f"CDPATH= builtin cd -- {target} > /dev/null && builtin pwd -P", timeout
            )
            if rc != 0:
                return [], rc, f"无法切换工作目录，命令未执行：{cwd}\n{err}"
            actual = Path("\n".join(out))
            if not actual.is_absolute():
                raise ToolError("无法确认工作目录，命令未执行")
            self.cwd = actual
            timeout = deadline - loop.time()
            if timeout <= 0:
                raise ToolError("切换工作目录超时，命令未执行")
        return await self._send(command, timeout)

    async def _send(self, command: str, timeout: float):
        sentinel = f"__SVT_DONE_{uuid4().hex[:8]}__"
        # 哨兵必须满足三个条件（A-6）：
        # 1. 前导换行——命令输出不以换行结尾（printf/curl 的 JSON）时哨兵
        #    仍独占一行，不会被输出粘行（此前 echo 拼接，粘行即等到超时）；
        # 2. builtin printf——会话里定义过名为 echo/printf 的函数也劫持不了；
        # 3. 随机 hex——命令输出里出现哨兵字样的概率忽略不计。
        payload = command + "\n\n" + \
            f"builtin printf '\\n%s:%s\\n' {sentinel} $?\n"

        self._stderr.reset()
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            await self.kill(grace=0.0)
            raise ToolError("shell 管道不可用，命令未执行")
        try:
            proc.stdin.write(payload.encode("utf-8"))
            await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError, RuntimeError):
            await self.kill(grace=0.0)  # 回收残留（会话里可能还有活着的子进程）
            raise ToolError("shell 会话已断开，已安排重启（请重试该命令）")

        out, rc, timed_out = await self._read_until(proc.stdout, sentinel, timeout)
        if timed_out:
            await self.kill(grace=0.0)
            raise ToolError(f"命令超时（>{timeout:g}s）已终止，shell 已重启")

        # 哨兵行与最后一段 stderr 几乎同时产生，稍候 stderr 泵收尾（通常 1-2 个调度片）
        for _ in range(5):
            n = len(self._stderr.parts)
            await asyncio.sleep(0.01)
            if len(self._stderr.parts) == n:
                break
        if rc is None:
            code = proc.returncode
            tail = " ".join(out)[-300:]
            await self.kill()   # 回收 bash 本体，并结束会话里可能残留的子进程
            raise ToolError(f"shell 进程退出（code={code}），将自动重启。输出片段: {tail}")
        return out, rc, self._stderr.text()

    async def _run_oneshot(self, command: str, timeout: float, cwd: str | None):
        """Windows 回退：无状态执行。返回与 run() 同形状。"""
        import subprocess as _sp

        d = Path(cwd).expanduser() if cwd and Path(cwd).is_absolute() else (self.cwd / cwd if cwd else self.cwd)
        proc = await asyncio.create_subprocess_exec(
            "cmd", "/c", command, cwd=str(d),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout)
        except TimeoutError:
            try:   # 整树结束（cmd 会派生子进程），taskkill 不可用再退 kill
                await asyncio.to_thread(
                    _sp.run, ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True, timeout=10, check=True,
                )
            except (OSError, _sp.SubprocessError):
                if proc.returncode is None:
                    proc.kill()
            raise ToolError(f"命令超时（>{timeout:g}s）已终止")

        def cap(text: str, head: int = HEAD_CHARS, tail: int = TAIL_CHARS) -> str:
            """Windows 回退路径同样封顶（A-6）：无上限输出会吃满内存。"""
            if len(text) <= head + tail:
                return text
            return (text[:head]
                    + f"\n... [输出过大，已省略 {len(text) - head - tail} 字符] ...\n"
                    + text[-tail:])

        return (
            cap(out.decode("utf-8", errors="replace")).splitlines(),
            proc.returncode or 0,
            cap(err.decode("utf-8", errors="replace")),
        )


def bash_tool(workdir: Path, launcher: Sequence[str] | None = None,
              env: dict[str, str] | None = None) -> Tool:
    shell = PersistentShell(workdir, launcher=launcher, env=env)

    @tool(
        risk="dangerous",
        timeout=300.0,
        result_limit=30_000,
        description="在常驻 shell 中执行命令：cwd 与 export 的环境变量跨调用生效。"
        "适合装包、跑测试、git、curl 等文件工具覆盖不了的场景。"
        "输出过长时保留开头与结尾。已知限制：从 stdin 读取多于脚本提供内容"
        "的命令（如交互式 read）、或存在未闭合语法时，本调用会等到超时——"
        "请改用 heredoc 提供输入、补全语法。"
        + ("命令在操作系统沙箱内执行：平台数据目录整体不可读写，"
           "工作目录之外的写入被拒绝（系统临时目录除外）。"
           if launcher else ""),
    )
    async def bash(command: str, timeout: float = 60.0, cwd: str | None = None) -> ToolResult:
        """执行 shell 命令。

        Args:
            command: 要执行的命令。
            timeout: 超时秒数，超时命令将被终止（shell 会重启）。
            cwd: 工作目录（相对路径基于当前 shell 所在目录，切换成功后持久生效，失败则不执行命令）。
        """
        if os.name == "nt":
            out_lines, rc, stderr_text = await shell._run_oneshot(command, timeout, cwd)
        else:
            timeout = max(1.0, min(timeout, 280.0))
            try:
                out_lines, rc, stderr_text = await shell.run(command, timeout, cwd)
            except asyncio.CancelledError:
                # 被取消（用户中止/停机/外层超时）：这条命令不能留在常驻会话里
                # 污染下一条——整组结束，下次调用自动重启
                await shell.kill(grace=0.0)
                raise

        stdout = "\n".join(out_lines)
        parts = []
        if stdout.strip():
            parts.append(stdout)
        if stderr_text.strip():
            parts.append("[stderr]\n" + stderr_text.strip())
        content = "\n".join(parts) or "(无输出)"
        if rc != 0:
            content += f"\n[exit code: {rc}]"
        return ToolResult(call_id="", content=content, is_error=(rc != 0), display=stdout or None)

    bash.aclose = shell.kill   # Agent.close() 时确定性释放常驻 shell
    return bash
