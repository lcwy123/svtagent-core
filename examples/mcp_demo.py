"""本地 MCP stdio 自检。依赖源码树内的测试服务，无需模型密钥。"""
import asyncio
import sys
from pathlib import Path

from svtagent import Agent, FakeModel, text_response, tool_call_response
from svtagent.permissions import rule_hook
from svtagent.types import ToolResultBlock


async def main() -> None:
    server = Path(__file__).resolve().parents[1] / "tests/fixtures/mcp_echo_server.py"
    name = "mcp__echo__echo"
    model = FakeModel([tool_call_response((name, {"text": "ping"})), text_response("OK")])
    agent = Agent(model, tools=[], skills_dirs=[],
                  permission_hook=rule_hook([("allow", name)], base_mode="read_only"))
    try:
        await agent.connect_mcp("echo", command=sys.executable, args=[str(server)],
                                allowed_tools=[name])
        await agent.run("测试本地回显")
        reply = agent.messages[2].blocks[0]
        assert isinstance(reply, ToolResultBlock)
        assert not reply.is_error and "echo: ping" in reply.content
        print(reply.content)
    finally:
        await agent.close()


if __name__ == "__main__":
    asyncio.run(main())
