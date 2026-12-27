"""失速检测测试：提醒、熔断、参数变化归零、开关与诊断。"""
import asyncio

from svtagent import Agent, FakeModel, text_response, tool_call_response
from svtagent.stall import (
    STALL_DENY_AT,
    STALL_MAX_CALLS,
    STALL_REMIND_AT,
    StallDetector,
    call_signature,
)
from svtagent.tools.base import tool
from svtagent.trajectory import Diagnostics, diagnose
from svtagent.types import ToolCall, ToolResult

# ---------------------------------------------------------------- 单元


def test_call_signature_normalizes_args():
    a = ToolCall("c1", "read_file", {"path": "x", "offset": 1})
    b = ToolCall("c2", "read_file", {"offset": 1, "path": "x"})  # 键序不同
    assert call_signature(a) == call_signature(b)
    assert call_signature(a) != call_signature(ToolCall("c3", "read_file", {"path": "y"}))
    assert call_signature(a) != call_signature(ToolCall("c4", "glob", {"path": "x"}))


def test_stall_detector_streak_lifecycle():
    d = StallDetector()
    call = ToolCall("c", "echo", {"x": "same"})
    results = [d.observe(call) for _ in range(STALL_DENY_AT)]
    assert results[: STALL_REMIND_AT - 1] == [None] * (STALL_REMIND_AT - 1)
    assert results[STALL_REMIND_AT - 1 : STALL_DENY_AT - 1] == ["remind"] * (
        STALL_DENY_AT - STALL_REMIND_AT
    )
    assert results[-1] == "deny"
    # 熔断线之后继续计数（防止模型改一个字符绕回提醒区）
    assert d.observe(call) == "deny"
    # 换签名即归零
    assert d.observe(ToolCall("c2", "echo", {"x": "diff"})) is None
    assert d.streak == 1
    # reset
    d.reset()
    assert d.streak == 0 and d.last_sig is None


# ---------------------------------------------------------------- 集成


def _echo_tool(counter):
    @tool(name="echo", description="回声", parallel_safe=True, risk="read_only")
    def echo(x: str) -> str:
        """原样返回输入。

        Args:
            x: 任意文本。
        """
        counter["n"] += 1
        return f"echo:{x}"

    return echo


def _agent(model, tmp_path, counter, **kw):
    kw.setdefault("permission_mode", "allow_all")
    return Agent(model, [_echo_tool(counter)], workdir=tmp_path, **kw)


def test_stall_remind_then_deny(tmp_path):
    counter = {"n": 0}
    same = ("echo", {"x": "same"})
    model = FakeModel(
        [tool_call_response(same) for _ in range(STALL_DENY_AT - 1)]
        + [tool_call_response(same)]  # 第 STALL_DENY_AT 次 → 熔断
        + [text_response("done")]
    )
    agent = _agent(model, tmp_path, counter)
    stalls = []
    agent.on("tool_stall", lambda e: stalls.append(e.data))
    result = asyncio.run(agent.run("任务"))

    assert result.text == "done"
    assert counter["n"] == STALL_DENY_AT - 1  # 熔断那次没有执行
    actions = [s["action"] for s in stalls]
    assert actions == ["remind"] * (STALL_REMIND_AT - 1) + ["deny"]
    # 提醒出现在成功执行的结果尾部；熔断是 is_error 结果
    notices, denied = [], []
    for m in agent.messages:
        if m.role != "user" or isinstance(m.content, str):
            continue
        for b in m.blocks:
            if hasattr(b, "content") and hasattr(b, "is_error"):
                if "system-reminder" in b.content:
                    notices.append(b.content)
                if "失速熔断" in b.content:
                    denied.append(b)
    assert len(notices) == STALL_DENY_AT - STALL_REMIND_AT
    assert len(denied) == 1 and denied[0].is_error


def test_stall_resets_on_different_args(tmp_path):
    counter = {"n": 0}
    alt = [("echo", {"x": "a"}), ("echo", {"x": "b"})]
    model = FakeModel(
        [tool_call_response(alt[i % 2]) for i in range(STALL_DENY_AT + 2)]
        + [text_response("done")]
    )
    agent = _agent(model, tmp_path, counter)
    stalls = []
    agent.on("tool_stall", lambda e: stalls.append(e.data))
    result = asyncio.run(agent.run("任务"))

    assert result.text == "done"
    assert counter["n"] == STALL_DENY_AT + 2  # 全部执行，从未熔断
    assert stalls == []  # 参数在变 = 在换思路，不算失速


def test_stall_detection_disabled(tmp_path):
    counter = {"n": 0}
    same = ("echo", {"x": "same"})
    model = FakeModel(
        [tool_call_response(same) for _ in range(STALL_DENY_AT + 1)] + [text_response("done")]
    )
    agent = _agent(model, tmp_path, counter, stall_detection=False)
    asyncio.run(agent.run("任务"))
    assert counter["n"] == STALL_DENY_AT + 1  # 关闭后全部照常执行


def test_stall_resets_between_runs(tmp_path):
    counter = {"n": 0}
    same = ("echo", {"x": "same"})
    model = FakeModel(
        [tool_call_response(same) for _ in range(STALL_REMIND_AT - 1)]
        + [text_response("first")]  # run 1 结束时 streak = REMIND-1
        + [tool_call_response(same)]  # run 2 第一次调用：归零后 streak=1，不提醒
        + [text_response("second")]
    )
    agent = _agent(model, tmp_path, counter)
    stalls = []
    agent.on("tool_stall", lambda e: stalls.append(e.data))
    asyncio.run(agent.run("任务一"))
    asyncio.run(agent.run("任务二"))
    assert stalls == []


# ---------------------------------------------------------------- 豁免（EA-2，F5）


def _poll_tool(counter):
    @tool(name="mcp__biz__poll", description="轮询任务状态", parallel_safe=True, risk="read_only")
    def poll(job: str) -> str:
        """查询任务状态（合法业务轮询形态：同参重复，结果可能随时间变化）。

        Args:
            job: 任务 id。
        """
        counter["poll"] += 1
        return "pending"

    return poll


def _two_tool_agent(model, tmp_path, counter, **kw):
    kw.setdefault("permission_mode", "allow_all")
    return Agent(model, [_echo_tool(counter), _poll_tool(counter)], workdir=tmp_path, **kw)


def test_stall_exempt_tool_full_passthrough(tmp_path):
    counter = {"n": 0}
    same = ("echo", {"x": "same"})
    model = FakeModel(
        [tool_call_response(same) for _ in range(STALL_MAX_CALLS + 1)] + [text_response("done")]
    )
    agent = _agent(model, tmp_path, counter, stall_exempt=["echo"])
    stalls = []
    agent.on("tool_stall", lambda e: stalls.append(e.data))
    asyncio.run(agent.run("任务"))
    assert counter["n"] == STALL_MAX_CALLS + 1  # 全部执行：合法轮询/重试不被熔断
    assert stalls == []  # 不提醒、不熔断、也不发 tool_stall 事件


def test_stall_exempt_wildcard_scopes_by_name(tmp_path):
    counter = {"n": 0, "poll": 0}
    poll = ("mcp__biz__poll", {"job": "j1"})
    echo = ("echo", {"x": "same"})
    model = FakeModel(
        [tool_call_response(poll) for _ in range(7)]
        + [tool_call_response(echo) for _ in range(STALL_DENY_AT)]
        + [text_response("done")]
    )
    agent = _two_tool_agent(model, tmp_path, counter, stall_exempt=["mcp__biz__*"])
    asyncio.run(agent.run("任务"))
    assert counter["poll"] == 7  # 通配命中的豁免工具全部执行
    assert counter["n"] == STALL_DENY_AT - 1  # echo 未豁免：第 5 次照常熔断


def test_stall_exempt_does_not_reset_other_streak(tmp_path):
    # 防绕过关键语义：豁免调用完全不触碰检测器——被轮询穿插的 echo 仍在它
    # 自己的第 5 次熔断（streak 不被豁免调用洗回提醒区）
    counter = {"n": 0, "poll": 0}
    echo = ("echo", {"x": "same"})
    poll = ("mcp__biz__poll", {"job": "j1"})
    model = FakeModel(
        [tool_call_response(echo) for _ in range(2)]
        + [tool_call_response(poll) for _ in range(3)]
        + [tool_call_response(echo) for _ in range(3)]
        + [text_response("done")]
    )
    agent = _two_tool_agent(model, tmp_path, counter, stall_exempt=["mcp__biz__*"])
    stalls = []
    agent.on("tool_stall", lambda e: stalls.append(e.data))
    asyncio.run(agent.run("任务"))
    assert counter["poll"] == 3
    assert counter["n"] == 4  # 第 5 次 echo 被拒：2+3 连续计数，穿插不重置
    assert [s["action"] for s in stalls] == ["remind", "remind", "deny"]


def test_stall_exempt_noop_when_detection_disabled(tmp_path):
    counter = {"n": 0}
    same = ("echo", {"x": "same"})
    model = FakeModel(
        [tool_call_response(same) for _ in range(STALL_DENY_AT + 1)] + [text_response("done")]
    )
    agent = _agent(model, tmp_path, counter, stall_detection=False, stall_exempt=["echo"])
    asyncio.run(agent.run("任务"))
    assert counter["n"] == STALL_DENY_AT + 1  # 整体关闭语义不受豁免参数影响


def test_schema_error_includes_schema_hint(tmp_path):
    counter = {"n": 0}
    model = FakeModel(
        [
            tool_call_response(("echo", {"wrong_name": "x"})),  # 参数名错误 → 校验失败
            text_response("done"),
        ]
    )
    agent = _agent(model, tmp_path, counter)
    result = asyncio.run(agent.run("任务"))
    assert result.text == "done"
    err_blocks = [
        b
        for m in agent.messages
        if m.role == "user" and not isinstance(m.content, str)
        for b in m.blocks
        if getattr(b, "is_error", False)
    ]
    assert any("参数错误" in b.content and "预期参数 schema" in b.content for b in err_blocks)


def test_diagnostics_counts_stalls():
    rows = [
        {"type": "tool_stall", "data": {"tool": "echo", "streak": 3, "action": "remind"}},
        {"type": "tool_stall", "data": {"tool": "echo", "streak": 5, "action": "deny"}},
    ]
    d = diagnose(rows)
    assert d.stalls == 2
    assert any("失速重复调用" in tip for tip in Diagnostics().red_flags()) is False  # 零失速不提示
    assert any("失速重复调用" in tip for tip in d.red_flags())


def _poll_sequence(tmp_path, values, *, fail=False):
    executed: list[str] = []
    stalls, results = [], []

    @tool(name="status", description="读取进度", parallel_safe=True, risk="read_only")
    def status() -> str:
        value = values[len(executed)]
        executed.append(value)
        if fail:
            raise ValueError(value)
        return value

    model = FakeModel([tool_call_response(("status", {})) for _ in values] + [text_response("完成")])
    agent = Agent(model, [status], workdir=tmp_path, permission_mode="allow_all")
    agent.on("tool_stall", lambda e: stalls.append((e.data["action"], e.data["streak"])))
    agent.on("tool_result", lambda e: results.append(e.data["result"]))
    asyncio.run(agent.run("任务"))
    return executed, stalls, results


def test_progress_then_stagnation(tmp_path):
    values = ["1", "1", "2", "3", "4"] + ["5"] * 5
    executed, stalls, results = _poll_sequence(tmp_path, values)
    assert executed == values[:-1]
    assert stalls == [("remind", 3), ("remind", 4), ("deny", 5)]
    assert [r.content for r in results[:7]] == values[:7]
    assert results[-1].is_error


def test_timestamp_changes_still_hit_limit(tmp_path):
    values = [f"pending, timestamp={i}" for i in range(22)]
    executed, stalls, results = _poll_sequence(tmp_path, values)
    assert executed == values[:20]
    assert stalls == [("deny", 21), ("deny", 22)]
    assert all(r.is_error and "上限" in r.content for r in results[-2:])


def test_varying_errors_are_not_progress(tmp_path):
    executed, stalls, _ = _poll_sequence(tmp_path, list("abcde"), fail=True)
    assert executed == list("abcd")
    assert stalls == [("remind", 3), ("remind", 4), ("deny", 5)]


def test_parallel_results_preserve_dispatch_count_and_ignore_late_updates():
    detector = StallDetector()
    calls = [ToolCall(str(i), "status", {}) for i in range(5)]
    for call in calls[:3]:
        detector.observe(call)
    assert detector.record_result(calls[2], ToolResult("2", "pending"))
    assert not detector.record_result(calls[0], ToolResult("0", "old"))
    assert detector.observe(calls[3]) == "remind"
    assert detector.record_result(calls[3], ToolResult("3", "pending", display="new"))
    assert detector.observe(calls[4]) == "deny"
    assert not detector.record_result(calls[1], ToolResult("1", "late"))
    assert detector.streak == 5


def test_first_success_after_errors_resets_once():
    detector = StallDetector()
    for i, failed in enumerate([True, True, False, True, False]):
        call = ToolCall(str(i), "status", {})
        assert detector.observe(call) != "deny"
        reminder = detector.record_result(call, ToolResult(call.id, "pending", is_error=failed))
        assert reminder == (i == 4)
    assert detector.streak == 3
