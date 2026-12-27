"""常驻 bash 的进程组、输出上限与工具生命周期钩子（审查 R4-1）。

此前：超时/收尾只杀 bash 本体——会话里的后台任务、前台命令的子进程全部
存活成孤儿（实测）；stdout/stderr 无上限累积；被丢弃的 shell 永远不会被
回收（stderr 泵任务把 shell 钉在内存里，__del__ 兜底跑不到）。

与 test_persistent_shell.py 同理：子进程 transport 绑定事件循环，每个测试
在单个 asyncio.run 内连续调用。
"""
import asyncio
import gc
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from svtagent import Agent, FakeModel, text_response, tool_call_response
from svtagent.tools.base import ToolError
from svtagent.tools.builtin import default_tools
from svtagent.tools.builtin.shell import (
    HEAD_CHARS,
    LINE_CHARS,
    STDERR_CHARS,
    TAIL_CHARS,
    PersistentShell,
)

pytestmark = pytest.mark.skipif(
    os.name == "nt" or not Path("/bin/bash").exists(), reason="需要 /bin/bash")


def _alive(marker: str) -> list[str]:
    """精确匹配本测试实例启动的 sleep，避免并行测试相互干扰。"""
    r = subprocess.run(["pgrep", "-fx", marker.replace(".", "[.]")], check=False, capture_output=True, text=True)
    return r.stdout.split()


def _cleanup(*markers: str) -> None:
    for marker in markers:
        subprocess.run(["pkill", "-fx", marker.replace(".", "[.]")], check=False, capture_output=True)


# ---------------------------------------------------------------- 进程组：不留孤儿


def test_background_child_killed_on_agent_close(tmp_path):
    """`cmd &` 起的后台任务在 Agent.close() 后整组结束（此前只杀 bash 本体）。"""

    marker = f"sleep 97.31{os.getpid()}"

    async def main():
        model = FakeModel([
            tool_call_response(("bash", {"command": f"{marker} & echo started"})),
            text_response("done"),
        ])
        agent = Agent(model, workdir=tmp_path, permission_mode="allow_all")
        await agent.run("起个后台任务")
        assert _alive(marker), "后台任务应当确实在跑"
        await agent.close()
        await asyncio.sleep(0.3)
        assert not _alive(marker), "close 后后台任务仍在运行（孤儿）"

    try:
        asyncio.run(main())
    finally:
        _cleanup(marker)


def test_timeout_kills_foreground_child(tmp_path):
    """前台命令超时：命令本身连同 shell 一并结束，下次调用自动重启。"""

    marker = f"sleep 97.32{os.getpid()}"

    async def main():
        shell = PersistentShell(tmp_path)
        with pytest.raises(ToolError, match="超时"):
            await shell.run(marker, timeout=0.5)
        await asyncio.sleep(0.3)
        assert not _alive(marker), "超时后前台命令仍在运行（孤儿）"
        out, rc, _ = await shell.run("echo recovered", timeout=5)
        assert rc == 0 and "recovered" in out
        await shell.kill()

    try:
        asyncio.run(main())
    finally:
        _cleanup(marker)


def test_cancel_mid_command_resets_shell(tmp_path):
    """工具执行中被取消：这条命令整组结束，下一条命令拿到干净结果。"""

    marker = f"sleep 97.33{os.getpid()}"

    async def main():
        bash = next(t for t in default_tools(workdir=tmp_path) if t.name == "bash")
        task = asyncio.ensure_future(bash.run({"command": f"{marker}; echo leftover"}))
        await asyncio.sleep(0.5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.3)
        assert not _alive(marker), "被取消的命令仍在运行"
        r = await bash.run({"command": "echo ok"})
        assert not r.is_error and r.content.strip() == "ok"
        assert bash.aclose is not None
        await bash.aclose()

    try:
        asyncio.run(main())
    finally:
        _cleanup(marker)


def test_dropped_shell_is_collected_and_killed(tmp_path):
    """被丢弃的 shell：__del__ 兜底可达（stderr 泵任务不再把 shell 钉在内存里）。"""

    marker = f"sleep 97.34{os.getpid()}"

    async def main():
        shell = PersistentShell(tmp_path)
        await shell.run(f"{marker} & echo started", timeout=5)
        assert _alive(marker)
        del shell
        gc.collect()
        await asyncio.sleep(0.3)
        assert not _alive(marker), "shell 被丢弃后后台任务成了孤儿"

    try:
        asyncio.run(main())
    finally:
        _cleanup(marker)


def test_same_tool_across_event_loops(tmp_path):
    """旧循环退出时完成回收，同一实例在新循环里自动重启。"""

    marker = f"sleep 97.36{os.getpid()}"

    async def start():
        await shell.run(f"{marker} & echo first", timeout=5)

    async def again():
        out, rc, _ = await shell.run("echo second", timeout=5)
        return rc, out

    shell = PersistentShell(tmp_path)
    try:
        asyncio.run(start())
        proc = shell._proc
        assert proc is not None and proc.returncode is not None
        assert proc.stdin is not None and proc.stdin.is_closing()
        assert proc.stdout is not None and proc.stdout.at_eof()
        assert proc.stderr is not None and proc.stderr.at_eof()
        assert not _alive(marker)
        rc, out = asyncio.run(again())
        assert rc == 0 and "second" in out
        asyncio.run(shell.kill())
    finally:
        _cleanup(marker)


# ---------------------------------------------------------------- 输出在内存中有上限


def test_stdout_capped_keeps_head_and_tail(tmp_path):
    """30 万字符的输出：留在内存的不超过 上限，开头与结尾都保留。"""

    async def main():
        shell = PersistentShell(tmp_path)
        out, rc, _ = await shell.run(
            'for i in $(seq 1 30000); do echo "line $i"; done', timeout=60)
        assert rc == 0
        assert shell.last_capture["chars"] <= HEAD_CHARS + TAIL_CHARS
        assert shell.last_capture["omitted_lines"] > 0
        assert out[0] == "line 1" and out[-1] == "line 30000"
        assert any("输出过大" in line for line in out)
        await shell.kill()

    asyncio.run(main())


def test_single_long_line_truncated_not_error(tmp_path):
    """超长单行：保留开头并标注原始长度；超过流缓冲上限的单行只留截断标记，
    之后的输出与哨兵照常处理（此前直接抛 ValueError，shell 状态被打乱）。"""
    py = shlex.quote(sys.executable)

    async def main():
        shell = PersistentShell(tmp_path)
        out, rc, _ = await shell.run(f"{py} -c \"print('x' * 50000)\"", timeout=30)
        assert rc == 0 and len(out) == 1
        assert out[0].startswith("x" * LINE_CHARS) and "单行截断，原始 50000 字符" in out[0]

        out2, rc2, _ = await shell.run(
            f"{py} -c \"print('y' * 3000000); print('after')\"", timeout=60)
        assert rc2 == 0
        assert any("流缓冲上限" in line for line in out2)
        assert out2[-1] == "after"          # 超长行之后的输出不受影响
        await shell.kill()

    asyncio.run(main())


def test_stderr_capped(tmp_path):
    py = shlex.quote(sys.executable)

    async def main():
        shell = PersistentShell(tmp_path)
        _, rc, err = await shell.run(
            f"{py} -c \"import sys; sys.stderr.write('e' * 300000 + chr(10))\"", timeout=30)
        assert rc == 0
        assert len(err) <= STDERR_CHARS + 100
        assert "已省略" in err
        await shell.kill()

    asyncio.run(main())


# ---------------------------------------------------------------- A-6：哨兵协议与 cwd

def test_no_trailing_newline_is_not_a_timeout(tmp_path):
    """输出无尾换行（printf / curl JSON 常见形态）：不再粘行误报超时，
    shell 不重启（export 状态保留）。"""
    wd = tmp_path / "wd"
    wd.mkdir()
    (wd / "nonl.txt").write_text("最后一行没有换行", encoding="utf-8")
    tools = {t.name: t for t in default_tools(wd)}
    bash = tools["bash"]

    async def go():
        runs = []
        for cmd, needle in [
            ("printf 'abc'", "abc"),
            ("echo -n hi", "hi"),
            ("cat nonl.txt", "最后一行没有换行"),
            ("printf '{\"ok\":true}'", '"ok":true'),
        ]:
            t0 = asyncio.get_running_loop().time()
            r = await bash.run({"command": cmd, "timeout": 2})
            dt = asyncio.get_running_loop().time() - t0
            runs.append((cmd, r, dt))
        return runs

    runs = asyncio.run(go())
    for cmd, r, dt in runs:
        assert not r.is_error, f"{cmd}: {r.content}"
        assert dt < 1.8, f"{cmd} 耗时 {dt:.1f}s（粘行会等到超时）"

    async def export_check():
        await bash.run({"command": "export K3_MARK=alive", "timeout": 5})
        r = await bash.run({"command": "printf 'no-newline-$K3_MARK'", "timeout": 2})
        assert not r.is_error
        r2 = await bash.run({"command": "echo K3_MARK=$K3_MARK", "timeout": 2})
        return r, r2

    _r, r2 = asyncio.run(export_check())
    assert "K3_MARK=alive" in r2.content, "shell 被误重启，export 状态丢失"


def test_sentinel_survives_echo_and_printf_functions(tmp_path):
    """会话里定义了名为 echo / printf 的函数，哨兵仍由 builtin 发出，不被劫持。"""
    wd = tmp_path / "wd"
    wd.mkdir()
    tools = {t.name: t for t in default_tools(wd)}

    async def go():
        return await tools["bash"].run({
            "command":
                "echo() { builtin echo 'hijacked-echo'; }\n"
                "printf() { builtin echo 'hijacked-printf'; }\n"
                "printf 'x' && echo tail",
            "timeout": 3,
        })

    r = asyncio.run(go())
    assert not r.is_error, r.content          # 哨兵未被函数劫持，正常收口
    assert "__SVT_DONE_" not in r.content     # 哨兵行不出现在输出里
    assert "hijacked" in r.content            # 命令自己的 echo/printf 照常被函数接管


def test_cwd_relative_resolves_in_shell(tmp_path):
    """相对 cwd 由 shell 按当前目录解析：cd 过一次之后 cwd='..' 回到工作目录，
    而不是落到工作目录的上一级（此前基于过期的 self.cwd）。"""
    wd = tmp_path / "wd"
    wd.mkdir()
    (wd / "sub").mkdir()
    tools = {t.name: t for t in default_tools(wd)}

    async def go():
        r0 = await tools["bash"].run({"command": "cd sub", "timeout": 5})
        r1 = await tools["bash"].run({"command": "pwd", "cwd": "..", "timeout": 5})
        return r0, r1

    _r0, r1 = asyncio.run(go())
    assert not r1.is_error, r1.content
    assert r1.content.strip() == str(wd)   # pwd 是 wd 本身，不是上一级
