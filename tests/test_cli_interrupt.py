"""CLI 中断当前任务（审查 R4-5）：SIGINT 取消 run、REPL 存活。

Python 3.11+ 的 asyncio.run 把 SIGINT 转成对主任务的取消（不是
KeyboardInterrupt）——cli.py 旧的 except KeyboardInterrupt 是死代码，
第一次 Ctrl-C 直接退出 REPL（实测复现）。本测试以独立子进程复刻 cli.py
修复后的处理形态：run 进行中收到 SIGINT → 取消当前任务、修复历史配对、
主协程存活；进程自然退出（退出码 0）。
"""
import subprocess
import sys
import textwrap

FLOW = textwrap.dedent("""
    import asyncio, os, signal, sys, threading
    from pathlib import Path
    from svtagent import Agent, FakeModel

    class Slow(FakeModel):
        async def complete(self, *a, **k):
            await asyncio.sleep(30)
            raise AssertionError("不应到达")

    async def amain():
        agent = Agent(Slow([]), tools=[], workdir=Path("__WORKDIR__"))
        run_task = asyncio.ensure_future(agent.run("长任务"))
        try:
            await run_task
        except asyncio.CancelledError:
            # 与 cli.py REPL 修复后相同的处理形态（R4-5）
            run_task.cancel()
            await asyncio.gather(run_task, return_exceptions=True)
            cur = asyncio.current_task()
            if cur is not None and hasattr(cur, "uncancel"):
                cur.uncancel()
            n = agent.repair_dangling_tool_calls("用户中断")
            print(f"INTERRUPTED repaired={n}", flush=True)
            return
        print("NOT-CANCELLED", flush=True)

    def fire():
        os.kill(os.getpid(), signal.SIGINT)

    # 父 shell 后台启动时可能忽略 SIGINT，恢复普通前台 Python 进程的初始状态。
    signal.signal(signal.SIGINT, signal.default_int_handler)
    threading.Timer(0.5, fire).start()
    asyncio.run(amain())
    print("REPL-SURVIVED", flush=True)
""")


def test_sigint_cancels_run_and_repl_survives(tmp_path):
    """SIGINT 打在 run 进行中：当前任务被取消、主协程（REPL）存活、干净退出。"""
    script = tmp_path / "flow.py"
    script.write_text(FLOW.replace("__WORKDIR__", str(tmp_path / "ws")), encoding="utf-8")
    r = subprocess.run([sys.executable, str(script)],
                       check=False, capture_output=True, text=True, timeout=30)
    out = r.stdout + r.stderr
    assert r.returncode == 0, f"进程异常退出（{r.returncode}）：\n{out[-1500:]}"
    assert "INTERRUPTED repaired=0" in out   # SIGINT → 主任务取消（死代码修复生效）
    assert "REPL-SURVIVED" in out            # REPL 存活
    assert "NOT-CANCELLED" not in out
