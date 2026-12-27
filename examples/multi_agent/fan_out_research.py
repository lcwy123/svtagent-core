"""离线自检。并行委派多个固定输入，检查结果与子代理事件。"""
import asyncio

from svtagent import Agent, FakeModel, text_response, tool_call_response
from svtagent.permissions import rule_hook
from svtagent.types import ToolResultBlock


async def main() -> None:
    inputs = ["a", "b", "c"]
    child_model = FakeModel([text_response("pong") for _ in inputs])
    child = Agent(child_model, tools=[], skills_dirs=[])
    task = child.as_tool(parallel_safe=True, max_parallel=2, max_turns=2,
                         max_budget_tokens=1000)
    model = FakeModel([
        tool_call_response(*[("task", {"prompt": value}) for value in inputs]),
        text_response("OK"),
    ])
    parent = Agent(model, tools=[task], skills_dirs=[],
                   permission_hook=rule_hook([("allow", "task")]))
    events = []
    parent.on("subagent_event", lambda event: events.append(event.data["event"].type))
    try:
        await parent.run("测试并行委派")
        replies = parent.messages[2].blocks
        assert len(replies) == events.count("run_end") == len(inputs)
        assert all(isinstance(r, ToolResultBlock) and not r.is_error and r.content == "pong" for r in replies)
        assert all(len(call["messages"]) == 1 for call in child_model.calls)
        print(f"收到 {len(replies)} 个结果，子代理历史相互独立")
    finally:
        await parent.close()


if __name__ == "__main__":
    asyncio.run(main())
