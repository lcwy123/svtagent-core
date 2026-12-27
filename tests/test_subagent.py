"""子代理即工具测试：委派、结果回传、max_turns 提示、事件转发。"""
import asyncio

from svtagent import Agent, FakeModel, text_response, tool_call_response
from svtagent.events import Event
from svtagent.tools.builtin import default_tools
from svtagent.types import ToolResultBlock


def test_task_tool_delegates(tmp_path):
    sub_model = FakeModel([text_response("子任务完成：已处理")])
    sub = Agent(sub_model, tools=[], permission_mode="allow_all", workdir=tmp_path)

    parent_model = FakeModel([
        tool_call_response(("task", {"prompt": "帮我处理数据"})),
        text_response("收到子结果"),
    ])
    parent = Agent(
        parent_model, tools=[sub.as_tool()], permission_mode="allow_all", workdir=tmp_path
    )
    result = asyncio.run(parent.run("推进项目"))

    tr = parent.messages[2].blocks[0]
    assert isinstance(tr, ToolResultBlock)
    assert not tr.is_error and "子任务完成" in tr.content
    assert result.text == "收到子结果"
    # prompt 原样到达子代理
    assert sub_model.calls[0]["messages"][0].text == "帮我处理数据"


def test_task_tool_reports_max_turns(tmp_path):
    sub = Agent(
        FakeModel([
            tool_call_response(("glob", {"pattern": "*"})),
            tool_call_response(("glob", {"pattern": "*"})),
        ]),
        tools=default_tools(workdir=tmp_path),
        permission_mode="allow_all",
        workdir=tmp_path,
        max_turns=2,
    )
    parent = Agent(
        FakeModel([
            tool_call_response(("task", {"prompt": "x"})),
            text_response("ok"),
        ]),
        tools=[sub.as_tool()],
        permission_mode="allow_all",
        workdir=tmp_path,
    )
    asyncio.run(parent.run("x"))

    tr = parent.messages[2].blocks[0]
    assert isinstance(tr, ToolResultBlock)
    assert "轮数上限" in tr.content


def test_task_tool_reports_budget_and_suspension(tmp_path):
    """预算耗尽带前缀回喂（父知道是部分结果）；审批挂起按 is_error 回喂
    ——此前挂起的空输出被父模型当正常结论消费（审查 R2-5）。"""
    from svtagent import tool
    from svtagent.permissions import Suspend

    @tool(name="deploy", risk="dangerous")
    async def deploy(target: str) -> str:
        """部署。

        Args:
            target: 目标。
        """
        return "已部署"

    sub_budget = Agent(
        FakeModel([tool_call_response(("glob", {"pattern": "*"}), input_tokens=10_000)]),
        tools=default_tools(workdir=tmp_path), permission_mode="allow_all",
        workdir=tmp_path, max_budget_tokens=1_000,
    )
    parent1 = Agent(
        FakeModel([tool_call_response(("task", {"prompt": "x"})), text_response("ok")]),
        tools=[sub_budget.as_tool()], permission_mode="allow_all", workdir=tmp_path,
    )
    asyncio.run(parent1.run("x"))
    tr1 = parent1.messages[2].blocks[0]
    assert isinstance(tr1, ToolResultBlock)
    assert not tr1.is_error and "token 预算用尽" in tr1.content

    sub_susp = Agent(
        FakeModel([tool_call_response(("deploy", {"target": "prod"}))]),
        tools=[deploy], workdir=tmp_path,
        permission_hook=lambda t, a: Suspend(reason="审批"),
    )
    parent2 = Agent(
        FakeModel([tool_call_response(("task", {"prompt": "x"})),
                   text_response("子代理没完成，我自己来")]),
        tools=[sub_susp.as_tool()], permission_mode="allow_all", workdir=tmp_path,
    )
    result = asyncio.run(parent2.run("x"))
    tr2 = parent2.messages[2].blocks[0]
    assert isinstance(tr2, ToolResultBlock)
    assert tr2.is_error and "审批挂起" in tr2.content
    assert result.stop_reason == "end_turn"


def test_task_tool_failure_is_error_not_crash(tmp_path):
    sub = Agent(FakeModel([]), tools=[], permission_mode="allow_all", workdir=tmp_path)
    parent = Agent(
        FakeModel([
            tool_call_response(("task", {"prompt": "x"})),  # 子代理脚本为空 → AssertionError
            text_response("子任务失败了，我自己来"),
        ]),
        tools=[sub.as_tool()],
        permission_mode="allow_all",
        workdir=tmp_path,
    )
    result = asyncio.run(parent.run("x"))

    tr = parent.messages[2].blocks[0]
    assert isinstance(tr, ToolResultBlock)
    assert tr.is_error
    assert result.text == "子任务失败了，我自己来"


def test_subagent_events_propagate_to_parent(tmp_path):
    """默认转发：子代理事件以 subagent_event 包装出现在父总线上。"""
    sub = Agent(
        FakeModel([tool_call_response(("glob", {"pattern": "*"})), text_response("子完成")]),
        tools=default_tools(workdir=tmp_path),
        permission_mode="allow_all",
        workdir=tmp_path,
    )
    parent = Agent(
        FakeModel([
            tool_call_response(("task", {"prompt": "x"})),
            text_response("ok"),
        ]),
        tools=[sub.as_tool(name="task")],
        permission_mode="allow_all",
        workdir=tmp_path,
    )
    seen: list[Event] = []
    parent.on("subagent_event", lambda ev: seen.append(ev))

    asyncio.run(parent.run("x"))

    types = [e.data["event"].type for e in seen]
    assert "run_start" in types and "tool_call" in types and "run_end" in types
    assert all(e.data["name"] == "task" for e in seen)
    assert all(e.type == "subagent_event" for e in seen)


def test_subagent_events_can_be_disabled(tmp_path):
    sub = Agent(FakeModel([text_response("子完成")]), tools=[],
                permission_mode="allow_all", workdir=tmp_path)
    parent = Agent(
        FakeModel([
            tool_call_response(("task", {"prompt": "x"})),
            text_response("ok"),
        ]),
        tools=[sub.as_tool(propagate_events=False)],
        permission_mode="allow_all",
        workdir=tmp_path,
    )
    seen: list = []
    parent.on("subagent_event", lambda ev: seen.append(ev))

    asyncio.run(parent.run("x"))

    assert seen == []


def test_subagent_events_survive_suspend_resume(tmp_path):
    """FX-1（2026-11-29 E2E 计划）：父代理挂起再续跑之后，子代理的事件转发仍然在。

    0.8.0 的 _suspend 走 close(close_tools=False)，close() 会解绑并清空
    _forward_unbinds（B-12），resume 不重新绑定——续跑段触发的子代理事件
    就不再转发到父总线。本用例的子代理委派全部发生在续跑段。"""
    from svtagent.permissions import Allow, Suspend
    from svtagent.tools.base import tool

    @tool(name="deploy", risk="dangerous")
    def deploy(env: str) -> str:
        """部署到指定环境。

        Args:
            env: 目标环境名。
        """
        return f"已部署到 {env}"

    sub = Agent(
        FakeModel([tool_call_response(("glob", {"pattern": "*"})), text_response("子完成")]),
        tools=default_tools(workdir=tmp_path),
        permission_mode="allow_all",
        workdir=tmp_path,
    )
    parent = Agent(
        FakeModel([
            tool_call_response(("deploy", {"env": "prod"})),    # 第 1 轮：触发挂起
            tool_call_response(("task", {"prompt": "x"})),      # 续跑段：委派子代理
            text_response("父完成"),
        ]),
        tools=[deploy, sub.as_tool(name="task")],
        permission_mode="allow_all",
        permission_hook=lambda t, a: (Suspend(reason="需审批") if t.name == "deploy" else Allow()),
        workdir=tmp_path,
    )
    seen: list[Event] = []
    parent.on("subagent_event", lambda ev: seen.append(ev))

    assert asyncio.run(parent.run("部署并委派")).stop_reason == "suspended"
    assert seen == []   # 挂起前没有子代理事件
    result = asyncio.run(parent.resume(Allow()))
    assert result.stop_reason == "end_turn"
    assert result.text == "父完成"

    types = [e.data["event"].type for e in seen]
    assert "run_start" in types and "tool_call" in types and "run_end" in types
    assert all(e.type == "subagent_event" for e in seen)


def test_task_tool_does_not_report_incomplete_output_as_success(tmp_path):
    for reason in ("max_tokens", "content_filter", "incomplete", "provider_failure"):
        response = text_response("partial")
        response.stop_reason = reason
        sub = Agent(FakeModel([response]), tools=[], workdir=tmp_path)
        parent = Agent(FakeModel([tool_call_response(("task", {"prompt": "go"})), text_response("ok")]),
                       tools=[sub.as_tool()], permission_mode="allow_all", workdir=tmp_path)
        asyncio.run(parent.run("start"))
        result = parent.messages[2].blocks[0]
        assert isinstance(result, ToolResultBlock)
        assert result.is_error and reason in result.content and "partial" in result.content
