"""MCP 连接惰性重建（审查 R3-4）：挂起→同进程 resume 后 MCP 工具照常可用。

Agent.close()（挂起时释放活连接）此后再调用 MCP 工具应自动重建连接——
此前恒报 AttributeError: NoneType，被批准的那次调用本身就失败（审查实测）。

连带修复：Agent.close() 曾清空 _mcp 列表——连环审批（挂起→resume→再挂起）
的第二次 close() 遍历空列表，第二条连接成孤儿（server 子进程不退、session
未释放、测试进程退出阶段挂死）。

形态说明：全流程放独立子进程跑（pytest 的输出捕获管道会被 stdio server
子进程继承，进程内多轮 start/teardown 会干扰 pytest 自身退出；独立进程
实测 ~1s 干净跑完并自然退出）。本测试断言子进程退出码与流程输出。
"""
import subprocess
import sys
import textwrap
from pathlib import Path

FIXTURE = str(Path(__file__).parent / "fixtures" / "mcp_echo_server.py")

FLOW = textwrap.dedent("""
    import asyncio, sys
    from pathlib import Path
    from svtagent import Agent, FakeModel, text_response, tool_call_response
    from svtagent.permissions import Allow, rule_hook
    from svtagent.types import ToolResultBlock

    async def main():
        script = [
            tool_call_response(("mcp__echo__echo", {"text": "a"})),
            tool_call_response(("mcp__echo__echo", {"text": "b"})),
            text_response("done"),
        ]
        agent = Agent(FakeModel(script), workdir=Path("__WORKDIR__"),
                      permission_hook=rule_hook([("suspend", "mcp__echo__*"), ("allow", "*")]))
        await agent.connect_mcp("echo", command=sys.executable, args=["__FIXTURE__"])
        r1 = await asyncio.wait_for(agent.run("任务"), 30)
        r2 = await asyncio.wait_for(agent.resume(Allow()), 30)   # 批准 call_1（惰性重建后真实执行）
        r3 = await asyncio.wait_for(agent.resume(Allow()), 30)   # 批准 call_2，模型收尾
        print("结果:", r1.stop_reason, r2.stop_reason, r3.stop_reason, r3.text, flush=True)
        for m in agent.messages:
            if m.role == "user" and not isinstance(m.content, str):
                for b in m.blocks:
                    if isinstance(b, ToolResultBlock):
                        print("result", b.call_id, b.is_error, b.content[:60], flush=True)
        await agent.close()

    asyncio.run(main())
""")


def test_mcp_tool_works_after_suspend_resume(tmp_path):
    """两次挂起两次批准：被批准的调用经惰性重建真实执行，进程干净退出。"""
    script = tmp_path / "flow.py"
    script.write_text(FLOW.replace("__WORKDIR__", str(tmp_path / "ws")).replace("__FIXTURE__", FIXTURE),
                      encoding="utf-8")
    r = subprocess.run(
        [sys.executable, str(script)],
        check=False, capture_output=True, text=True, timeout=120,
    )
    out = r.stdout + r.stderr
    assert r.returncode == 0, f"流程子进程未干净退出（{r.returncode}）：\n{out[-2000:]}"
    assert "结果: suspended suspended end_turn done" in out
    assert "False echo: a" in out and "False echo: b" in out   # id 不再断言字面值（D-6 唯一 id）
