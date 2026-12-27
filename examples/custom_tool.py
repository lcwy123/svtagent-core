"""用离线模型自检只读工具、写入确认与拒绝。仅操作内存。"""
import asyncio

from svtagent import Agent, FakeModel, text_response, tool, tool_call_response
from svtagent.permissions import rule_hook


@tool(parallel_safe=True, risk="read_only")
async def length(value: str) -> str:
    """返回字符数。"""
    return str(len(value))


async def main() -> None:
    writes = []

    @tool(risk="write")
    async def append_marker(value: str) -> str:
        """追加测试标记。"""
        writes.append(value)
        return "OK"

    async def confirm(operation, args) -> bool:
        # 用固定回答验证两条路径。接入时由宿主展示操作和参数并取得决定。
        return operation.name == "append_marker" and args["value"] == "allow"

    model = FakeModel([
        tool_call_response(("length", {"value": "abc"})),
        tool_call_response(("append_marker", {"value": "deny"})),
        tool_call_response(("append_marker", {"value": "allow"})),
        text_response("OK"),
    ])
    # default 模式直接允许 write，需显式设置 ask 规则才会调用 confirm。
    agent = Agent(model, tools=[length, append_marker], skills_dirs=[],
                  permission_hook=rule_hook([("ask", "risk:write")]), ask_handler=confirm)
    results = []
    agent.on("tool_result", lambda event: results.append(event.data["result"]))
    try:
        await agent.run("测试工具权限")
        assert [r.is_error for r in results] == [False, True, False]
        assert results[0].content == "3" and writes == ["allow"]
        print("只读、拒绝、允许三次调用符合预期")
    finally:
        await agent.close()


if __name__ == "__main__":
    asyncio.run(main())
