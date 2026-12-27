"""离线自检。把子代理注册成 task 工具，检查父代理收到的结果。"""
import asyncio

from svtagent import Agent, FakeModel, text_response, tool_call_response
from svtagent.permissions import rule_hook
from svtagent.types import ToolResultBlock


async def main() -> None:
    child = Agent(FakeModel([text_response("pong")]), tools=[], skills_dirs=[])
    model = FakeModel([tool_call_response(("task", {"prompt": "ping"})), text_response("OK")])
    parent = Agent(model, tools=[child.as_tool()], skills_dirs=[],
                   permission_hook=rule_hook([("allow", "task")]))
    try:
        await parent.run("测试单次委派")
        reply = parent.messages[2].blocks[0]
        assert isinstance(reply, ToolResultBlock)
        assert not reply.is_error and reply.content == "pong"
        print(reply.content)
    finally:
        await parent.close()


if __name__ == "__main__":
    asyncio.run(main())
