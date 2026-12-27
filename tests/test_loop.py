"""智能体循环测试：用 FakeModel 离线回放，覆盖循环、错误回喂、权限、并行。"""
import asyncio

import pytest

from svtagent import Agent, AgentBusyError, FakeModel, text_response, tool_call_response
from svtagent.tools.builtin import default_tools


def make_agent(model, tmp_path, **kw):
    tools = kw.pop("tools", None) or default_tools(workdir=tmp_path)
    kw.setdefault("permission_mode", "allow_all")
    return Agent(model, tools, workdir=tmp_path, **kw)


def test_basic_loop(tmp_path):
    (tmp_path / "note.txt").write_text("hi", encoding="utf-8")
    model = FakeModel([
        tool_call_response(("read_file", {"path": "note.txt"})),
        text_response("完成：读到 hi"),
    ])
    agent = make_agent(model, tmp_path)

    result = asyncio.run(agent.run("读一下 note.txt"))

    assert result.text == "完成：读到 hi"
    assert result.stop_reason == "end_turn"
    assert result.turns == 2
    assert [m.role for m in agent.messages] == ["user", "assistant", "user", "assistant"]

    tr_block = agent.messages[2].blocks[0]
    assert tr_block.call_id
    assert not tr_block.is_error
    assert "hi" in tr_block.content

    # 第二轮请求里模型能看到工具结果（append-only 历史）
    assert len(model.calls[1]["messages"]) == 3


def test_system_prompt_contains_env(tmp_path):
    model = FakeModel([text_response("ok")])
    agent = make_agent(model, tmp_path, system="你是文件助手。")
    asyncio.run(agent.run("x"))
    sys_prompt = model.calls[0]["system"]
    assert "你是文件助手。" in sys_prompt
    assert str(tmp_path) in sys_prompt  # 工作目录注入
    assert "memory" in sys_prompt


def test_unknown_tool_self_heals(tmp_path):
    model = FakeModel([
        tool_call_response(("nope", {})),
        text_response("好的，不用工具了"),
    ])
    agent = make_agent(model, tmp_path)
    result = asyncio.run(agent.run("试试未知工具"))

    tr = agent.messages[2].blocks[0]
    assert tr.is_error and "未知工具" in tr.content
    assert result.text == "好的，不用工具了"


def test_tool_error_feeds_back_not_crashes(tmp_path):
    model = FakeModel([
        tool_call_response(("read_file", {"path": "ghost.txt"})),
        text_response("文件不存在，任务结束"),
    ])
    agent = make_agent(model, tmp_path)
    result = asyncio.run(agent.run("读一个不存在的文件"))

    tr = agent.messages[2].blocks[0]
    assert tr.is_error and "不存在" in tr.content
    assert result.stop_reason == "end_turn"


def test_max_turns(tmp_path):
    model = FakeModel([
        tool_call_response(("read_file", {"path": "a.txt"})),
        tool_call_response(("read_file", {"path": "a.txt"})),
    ])
    agent = make_agent(model, tmp_path, max_turns=2)
    result = asyncio.run(agent.run("永远读文件"))
    assert result.stop_reason == "max_turns"
    assert result.turns == 2


def test_read_only_permission_mode(tmp_path):
    model = FakeModel([
        tool_call_response(("bash", {"command": "echo x"})),
        text_response("好，不执行了"),
    ])
    agent = make_agent(model, tmp_path, permission_mode="read_only")
    result = asyncio.run(agent.run("跑个命令"))
    assert result.text == "好，不执行了"

    tr = agent.messages[2].blocks[0]
    assert tr.is_error and "read_only" in tr.content


def test_read_only_denies_all_write_tools(tmp_path):
    """read_only 模式必须拒绝一切带副作用的工具（审查 R2-1 行为修正）。

    此前 default_hook 先按风险档放行（read_only/write 两档直接 ALLOW，排在
    模式判断之前），--read-only 下 write_file / edit_file / memory_write /
    todo_write 照样落盘，只有 bash 被拒——文档承诺的「只读放行，其余拒绝」
    形同虚设。修正后：read_only 模式只放行 read_only 风险档。
    """
    model = FakeModel([
        tool_call_response(("write_file", {"path": "a.txt", "content": "写了"})),
        tool_call_response(("edit_file", {"path": "a.txt", "old_string": "写", "new_string": "改"})),
        tool_call_response(("memory_write", {"name": "note", "content": "记"})),
        tool_call_response(("todo_write", {"todos": [{"content": "x", "status": "pending"}]})),
        tool_call_response(("bash", {"command": "echo hi"})),
        tool_call_response(("web_fetch", {"url": "http://127.0.0.1:9/"})),  # network 档
        text_response("好，都不执行"),
    ])
    agent = make_agent(model, tmp_path, permission_mode="read_only")
    result = asyncio.run(agent.run("把结果写下来"))

    assert result.stop_reason == "end_turn"
    results = [b for m in agent.messages if m.role == "user" and not isinstance(m.content, str)
               for b in m.blocks if isinstance(b, type(agent.messages[2].blocks[0]))]
    assert len(results) == 6
    assert all(r.is_error and "read_only" in r.content for r in results)
    # 任何副作用都没发生：无新文件、无记忆库、无 todo 落盘
    assert not (tmp_path / "a.txt").exists()
    assert not (tmp_path / ".svtagent" / "memory" / "note.md").exists()
    assert not (tmp_path / ".svtagent" / "todos.json").exists()


def test_ask_handler_decides(tmp_path):
    asked: list[str] = []

    async def ask(tool, args):
        asked.append(tool.name)
        return False  # 用户拒绝

    model = FakeModel([
        tool_call_response(("bash", {"command": "echo x"})),
        text_response("明白，不执行"),
    ])
    agent = make_agent(model, tmp_path, permission_mode="default", ask_handler=ask)  # bash 需询问
    asyncio.run(agent.run("跑个命令"))

    assert asked == ["bash"]
    tr = agent.messages[2].blocks[0]
    assert tr.is_error and "被用户拒绝" in tr.content


def test_parallel_safe_calls_run_and_ordered(tmp_path):
    (tmp_path / "a.txt").write_text("AAA", encoding="utf-8")
    (tmp_path / "b.txt").write_text("BBB", encoding="utf-8")
    model = FakeModel([
        tool_call_response(
            ("read_file", {"path": "a.txt"}),
            ("read_file", {"path": "b.txt"}),
        ),
        text_response("读完了"),
    ])
    agent = make_agent(model, tmp_path)
    asyncio.run(agent.run("读两个文件"))

    blocks = agent.messages[2].blocks
    assert len(blocks) == 2
    assert blocks[0].call_id and "AAA" in blocks[0].content
    assert blocks[1].call_id and "BBB" in blocks[1].content


def test_events_emitted(tmp_path):
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    model = FakeModel([
        tool_call_response(("read_file", {"path": "a.txt"})),
        text_response("done"),
    ])
    agent = make_agent(model, tmp_path)
    seen: list[str] = []
    agent.on("*", lambda e: seen.append(e.type))
    asyncio.run(agent.run("x"))

    for expected in ("run_start", "tool_call", "tool_result", "turn_end", "run_end"):
        assert expected in seen, expected


def test_concurrent_run_rejected(tmp_path):
    """同一 Agent 实例并发 run 直接拒绝：消息历史共享，并发必然互相污染。

    库用户没有 harness 的会话托管，内核自己挡住这一 footgun；run 结束
    （含异常路径）后守卫释放，实例可继续复用。
    """
    gate, release = asyncio.Event(), asyncio.Event()

    class BlockingModel(FakeModel):
        # 第一次补全挂住 run1（制造并发窗口）；后续补全快速返回，
        # 保证无守卫时测试以 DID NOT RAISE 快速失败而非死锁
        def __init__(self, responses):
            super().__init__(responses)
            self.seen = 0

        async def complete(self, messages, tools, *, system=None, on_delta=None,
                           on_thinking=None, opts=None, dynamic_system=None):
            self.seen += 1
            if self.seen == 1:
                gate.set()  # 通知外层：run1 已进入循环
                await release.wait()
            return await super().complete(messages, tools, system=system,
                                          on_delta=on_delta, on_thinking=on_thinking,
                                          opts=opts, dynamic_system=dynamic_system)

    agent = Agent(
        BlockingModel([text_response("一"), text_response("二"), text_response("三")]),
        tools=[], workdir=tmp_path, permission_mode="allow_all",
    )

    async def scenario():
        run1 = asyncio.create_task(agent.run("任务一"))
        await gate.wait()
        with pytest.raises(AgentBusyError, match="已有 run 在进行中"):
            await agent.run("任务二")
        release.set()
        assert (await run1).stop_reason == "end_turn"
        # 结束后守卫释放：实例继续可用
        assert (await agent.run("任务三")).stop_reason == "end_turn"

    asyncio.run(scenario())
