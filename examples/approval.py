"""离线审批自检。观察同一进程内的列表和临时会话文件。"""
import asyncio
from tempfile import TemporaryDirectory

from svtagent import (
    Agent,
    Allow,
    FakeModel,
    Session,
    Suspend,
    text_response,
    tool,
    tool_call_response,
)


async def main():
    markers = []

    @tool(risk="write")
    async def append_marker(marker: str) -> str:
        """追加测试标记。"""
        markers.append(marker)
        return "已写入"

    with TemporaryDirectory() as workdir:
        model = FakeModel([tool_call_response(("append_marker", {"marker": "check-1"})),
                           text_response("完成")])
        session = Session.create(workdir)
        agent = Agent(model, tools=[append_marker], workdir=workdir, session=session,
                      permission_hook=lambda *_: Suspend(reason="需要审批"))
        try:
            first = await agent.run("写入 check-1")
            assert first.stop_reason == "suspended" and not markers
            print("等待审批，写入 0 次")
            final = await agent.resume(Allow())
            assert final.stop_reason == "end_turn" and markers == ["check-1"]
            assert Session.resume(session.path).load()
            print("模拟批准，写入 1 次")
        finally:
            await agent.close()


if __name__ == "__main__":
    asyncio.run(main())
