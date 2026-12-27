"""用真实 CLI 入口验证运行中和等待输入时的 SIGINT 行为。"""
import os
import subprocess
import sys
import textwrap

import pytest


def _run_cli(tmp_path, body, commands=""):
    script = tmp_path / "repl.py"
    script.write_text(textwrap.dedent("""
        import asyncio
        import os
        import signal
        import sys

        from svtagent import FakeModel
        import svtagent.cli as cli

        class Model(FakeModel):
            model = "fake"
    """) + textwrap.indent(textwrap.dedent(body), "    ") + textwrap.dedent("""
        cli._build_model = lambda *args: Model([])
        cli.main(["--workdir", sys.argv[1], "--no-project-env"])
        print("CLI-RETURNED")
    """), encoding="utf-8")
    result = subprocess.run([sys.executable, str(script), str(tmp_path)], check=False, input=commands,
                            capture_output=True, text=True, timeout=10)
    output = result.stdout + result.stderr
    assert result.returncode == 0 and "CLI-RETURNED" in output, output
    assert "Task was destroyed" not in output
    return output


def test_three_interrupts_each_return_to_prompt(tmp_path):
    # 在模型确实收到请求后中断。挂起点若未被取消，子进程会超时。
    output = _run_cli(tmp_path, """
        async def complete(self, *args, **kwargs):
            os.kill(os.getpid(), signal.SIGINT)
            await asyncio.Event().wait()
    """, "任务1\n任务2\n任务3\n/exit\n")
    assert output.count("已中断当前任务") == 3
    assert "会话已保存" in output


def test_ctrl_c_during_question_keeps_next_command(tmp_path):
    # 问题等待期间中断，再等新命令提示符出现才输入，不能额外按一次回车。
    output = _run_cli(tmp_path, """
        import builtins
        import threading
        ready = threading.Event()

        def __init__(self, _):
            from svtagent import tool_call_response, text_response
            super().__init__([
                tool_call_response(("ask_user", {"question": "选一个", "options": ["甲", "乙"]})),
                text_response("新任务已执行"),
            ])

        def display(*args, original=builtins.print, **kwargs):
            original(*args, **kwargs)
            if args and "你>" in str(args[0]):
                Model.ready.set()

        def read(prompt, original=builtins.input):
            if "选项编号" in prompt:
                Model.ready.clear()
                os.kill(os.getpid(), signal.SIGINT)
                if not Model.ready.wait(3):
                    return "/exit"
            return original(prompt)

        builtins.print = display
        builtins.input = read
    """, "任务1\n任务2\n/exit\n")
    assert output.count("已中断当前任务") == 1
    assert "新任务已执行" in output


def test_ctrl_c_at_idle_prompt_exits(tmp_path):
    # 替身只模拟阻塞的终端输入，避免 stdin 直接 EOF 或未导入入口就收到信号。
    output = _run_cli(tmp_path, """
        import builtins

        def idle(prompt):
            print("WAITING", flush=True)
            os.kill(os.getpid(), signal.SIGINT)
            import threading
            threading.Event().wait()

        builtins.input = idle
    """)
    assert "WAITING" in output
    assert "会话已保存" not in output


@pytest.mark.parametrize(("scenario", "prompt", "code"), [
    ("success", "job", 0),
    ("failure", "job", 1),
    ("empty", "", 2),
    ("blank", " \t", 2),
    ("interrupt_model", "job", 2),
    ("interrupt_tool", "job", 2),
])
def test_one_shot_exit_and_cleanup(tmp_path, scenario, prompt, code):
    if os.name == "nt" and scenario.startswith("interrupt"):
        pytest.skip("本测试向本进程发送 POSIX SIGINT")
    script = textwrap.dedent("""
        import asyncio
        import os
        import signal
        import sys

        from svtagent import Agent, FakeModel, cli, text_response, tool, tool_call_response

        scenario = sys.argv[1]

        async def interrupt():
            os.kill(os.getpid(), signal.SIGINT)
            await asyncio.Event().wait()

        @tool(risk="read_only")
        async def wait_for_input() -> str:
            try:
                await interrupt()
            finally:
                print("TOOL-CLEANUP")

        class Model(FakeModel):
            model = "fake"

            async def complete(self, *args, **kwargs):
                if scenario == "interrupt_model":
                    await interrupt()
                if scenario == "interrupt_tool":
                    return tool_call_response(("wait_for_input", {}))
                if scenario == "failure":
                    raise ValueError("model failed")
                return text_response("DONE")

            async def aclose(self):
                print("MODEL-CLOSED")

        cli.Agent = lambda *args, **kw: Agent(*args, tools=[wait_for_input], **kw)
        cli._build_model = lambda *args: Model([])
        cli.main(["--workdir", sys.argv[2], "--no-project-env", "-p", sys.argv[3]])
    """)
    result = subprocess.run(
        [sys.executable, "-c", script, scenario, str(tmp_path), prompt],
        check=False, input="", capture_output=True, text=True, timeout=10,
        env={**os.environ, "HOME": str(tmp_path)},
    )
    output = result.stdout + result.stderr
    assert result.returncode == code, output
    assert "你>" not in output
    assert ("DONE" in output) == (scenario == "success")
    assert output.count("MODEL-CLOSED") == int(bool(prompt.strip()))
    assert ("TOOL-CLEANUP" in output) == (scenario == "interrupt_tool")
    if scenario.startswith("interrupt"):
        assert "已中断" in result.stderr
