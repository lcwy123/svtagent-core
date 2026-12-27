"""上下文编辑（旧工具结果清除）测试：清除规则、存档取回、session 重放、诊断。"""
import asyncio

from svtagent import (
    Agent,
    FakeModel,
    Message,
    Session,
    text_response,
    tool_call_response,
)
from svtagent.compaction import CLEAR_MARKER, clear_tool_results
from svtagent.tools.base import ToolError, tool
from svtagent.trajectory import diagnose
from svtagent.types import ImageBlock, TextBlock, ToolResultBlock

# ---------------------------------------------------------------- 单元


def _result(message: Message, index: int = 0) -> ToolResultBlock:
    block = message.blocks[index]
    assert isinstance(block, ToolResultBlock)
    return block


def test_clear_rules_marker_error_short_and_images():
    msgs = [
        Message.user("任务"),
        Message("assistant", []),
        Message("user", [TextBlock("说明"), ToolResultBlock("c1", "长结果" * 200)]),
        Message("user", [
            ToolResultBlock("c2", "短结果"),
            ToolResultBlock("c3", "错误" * 300, is_error=True),
            ToolResultBlock("c1", CLEAR_MARKER + "：原 600 字符]"),  # 已清除占位符
        ]),
        Message("user", [
            ToolResultBlock("c4", "带图结果" * 100),
            ImageBlock("/tmp/x.png"),
        ]),
    ]
    cleared, freed = clear_tool_results(msgs, keep_from=4)  # 最后一条（c4）在窗口内不动
    assert cleared == 1 and freed == 600
    b = _result(msgs[2], 1)
    assert b.content.startswith(CLEAR_MARKER) and "原 600 字符" in b.content
    assert _result(msgs[3], 1).content.startswith("错误")  # is_error 保留
    assert _result(msgs[3], 2).content.startswith(CLEAR_MARKER)  # 占位符幂等（不清第二次）
    assert any(isinstance(x, ImageBlock) for x in msgs[4].blocks)  # 窗口内配图保留


def test_clear_spill_writes_archive(tmp_path):
    spill = tmp_path / "cleared"
    msgs = [Message("user", [ToolResultBlock("call_9", "原文内容" * 100)])]
    cleared, _ = clear_tool_results(msgs, keep_from=1, spill_dir=spill)
    assert cleared == 1
    files = list(spill.glob("call_9-*.txt"))
    assert len(files) == 1
    assert files[0].read_text(encoding="utf-8") == "原文内容" * 100
    assert str(files[0]) in _result(msgs[0]).content  # 占位符带取回路径


def test_clear_no_spill_placeholder_without_path():
    msgs = [Message("user", [ToolResultBlock("c1", "原文" * 200)])]
    clear_tool_results(msgs, keep_from=1, spill_dir=None)
    content = _result(msgs[0]).content
    assert content.startswith(CLEAR_MARKER) and "存档" not in content


def test_clear_default_note_keeps_read_file_hint(tmp_path):
    # 不传 retrieval_note = 内置文案
    spill = tmp_path / "cleared"
    msgs = [Message("user", [ToolResultBlock("c1", "原文" * 200)])]
    clear_tool_results(msgs, keep_from=1, spill_dir=spill)
    assert "需要时用 read_file 取回" in _result(msgs[0]).content


def test_clear_retrieval_note_param_overrides_text(tmp_path):
    # 中性 note：无文件工具的 agent 拿到的是事实陈述，不含死路指令
    spill = tmp_path / "cleared"
    msgs = [Message("user", [ToolResultBlock("c1", "原文" * 200)])]
    clear_tool_results(
        msgs, keep_from=1, spill_dir=spill,
        retrieval_note="内容已省略，本会话没有可取回原文的工具",
    )
    content = _result(msgs[0]).content
    assert "read_file" not in content
    assert "本会话没有可取回原文的工具" in content
    assert str(spill) in content  # 存档路径仍写出（人可审计）


# ---------------------------------------------------------------- 集成


def _big_tool():
    @tool(name="big", description="返回长文本", parallel_safe=True, risk="read_only")
    def big() -> str:
        """返回一段长文本。"""
        return "R" * 500

    return big


def test_auto_clear_flow(tmp_path):
    model = FakeModel([
        tool_call_response(("big", {}), input_tokens=100),
        tool_call_response(("big", {}), input_tokens=100),
        # 第 3 轮 usage 1500 ≥ 1000（clear 阈值 2000*0.5）且 < 1600（compact 阈值）→ 只清不压
        tool_call_response(("big", {}), input_tokens=1500),
        text_response("done"),
    ])
    agent = Agent(model, [_big_tool()], workdir=tmp_path, keep_recent=2,
                  context_limit=2000, permission_mode="allow_all")
    clears = []
    agent.on("context_clear", lambda e: clears.append(e.data))
    events = []
    agent.on("*", lambda e: events.append({"type": e.type}))
    result = asyncio.run(agent.run("任务"))

    assert result.text == "done"
    assert len(clears) == 1 and clears[0]["cleared"] == 1
    # tr1（窗口外）被清成占位符；tr2（窗口内）原文保留
    tr1 = _result(agent.messages[2])
    tr2 = _result(agent.messages[4])
    # 本 agent 工具面只有 big（无 read_file）：占位符给中性说明，不给死路指令
    assert tr1.content.startswith(CLEAR_MARKER) and "read_file" not in tr1.content
    assert "本会话没有可取回原文的工具" in tr1.content
    assert tr2.content == "R" * 500
    assert not any("compact_start" in r["type"] for r in events)  # 未触发压缩
    # 存档可取回
    spills = list((tmp_path / ".svtagent" / "cleared").glob("*-*.txt"))
    assert len(spills) == 1 and spills[0].read_text(encoding="utf-8") == "R" * 500


def test_auto_clear_hint_adapts_to_toolset(tmp_path):
    """占位取回提示随工具面自适应（F4）：注册了 read_file 的 agent 保持现文案。"""

    @tool(name="read_file", description="读取文件", parallel_safe=True, risk="read_only")
    def read_file_stub(path: str) -> str:
        """占位工具：只验证注册表探测，不被调用。

        Args:
            path: 文件路径。
        """
        return "ok"

    model = FakeModel([
        tool_call_response(("big", {}), input_tokens=100),
        tool_call_response(("big", {}), input_tokens=100),
        tool_call_response(("big", {}), input_tokens=1500),
        text_response("done"),
    ])
    agent = Agent(model, [_big_tool(), read_file_stub], workdir=tmp_path,
                  keep_recent=2, context_limit=2000, permission_mode="allow_all")
    asyncio.run(agent.run("任务"))
    tr1 = _result(agent.messages[2])
    assert tr1.content.startswith(CLEAR_MARKER)
    assert "需要时用 read_file 取回" in tr1.content  # 与现行为逐字一致


def test_auto_clear_disabled(tmp_path):
    model = FakeModel([
        tool_call_response(("big", {}), input_tokens=100),
        tool_call_response(("big", {}), input_tokens=1500),
        text_response("done"),
    ])
    agent = Agent(model, [_big_tool()], workdir=tmp_path, keep_recent=1,
                  context_limit=2000, context_editing=False, permission_mode="allow_all")
    asyncio.run(agent.run("任务"))
    assert _result(agent.messages[2]).content == "R" * 500  # 原文未动


def test_auto_clear_session_replay(tmp_path):
    sess = Session.create(tmp_path / "sessions")
    model = FakeModel([
        tool_call_response(("big", {}), input_tokens=100),
        tool_call_response(("big", {}), input_tokens=1500),
        text_response("done"),
    ])
    agent = Agent(model, [_big_tool()], workdir=tmp_path, keep_recent=1,
                  context_limit=2000, session=sess, permission_mode="allow_all")
    asyncio.run(agent.run("任务"))

    reloaded = Session.resume(sess.path).load()
    assert len(reloaded) == len(agent.messages)
    tr1 = _result(reloaded[2])
    assert tr1.content.startswith(CLEAR_MARKER)
    # append-only 审计：原始原文仍在文件前段
    raw = sess.path.read_text(encoding="utf-8")
    assert "R" * 500 in raw


def test_error_results_survive_clear(tmp_path):
    @tool(name="boom", description="总是失败", parallel_safe=True, risk="read_only")
    def boom() -> str:
        """总是抛错。"""
        raise ToolError("E" * 300)

    model = FakeModel([
        tool_call_response(("boom", {}), input_tokens=100),
        tool_call_response(("boom", {}), input_tokens=1500),
        text_response("done"),
    ])
    agent = Agent(model, [boom], workdir=tmp_path, keep_recent=1,
                  context_limit=2000, permission_mode="allow_all")
    asyncio.run(agent.run("任务"))
    err = _result(agent.messages[2])
    assert err.is_error and err.content.startswith("E")  # 失败信息保持可见


def test_diagnostics_counts_context_clears():
    d = diagnose([{"type": "context_clear", "data": {"cleared": 3, "freed_chars": 1200}}])
    assert d.context_clears == 1
    assert any("旧工具结果清除" in tip for tip in d.red_flags())
