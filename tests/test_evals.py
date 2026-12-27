"""E1 评测骨架测试：轨迹记录、红信号诊断、Runner、报告落盘、case 发现。"""
import asyncio
import json
from pathlib import Path

import pytest

from svtagent import Agent, FakeModel, text_response, tool_call_response
from svtagent.authority import ExecutionDenied
from svtagent.evals import (
    EvalCase,
    EvalRunner,
    GradeContext,
    all_of,
    file_contains,
    final_text_contains,
    load_cases,
)
from svtagent.tools.base import tool
from svtagent.trajectory import TrajectoryRecorder, diagnose
from svtagent.types import RunResult, ToolResultBlock

REPO_ROOT = __file__.rsplit("/tests/", 1)[0]


def _grade_context(agent, trajectory):
    return GradeContext(agent=agent, trajectory=trajectory, workdir=Path.cwd(),
                        result=RunResult(), diagnostics=diagnose(trajectory))


def _agent(tmp_path, responses, **kw):
    tools = kw.pop("tools", None)
    kw.setdefault("permission_mode", "allow_all")
    return Agent(FakeModel(responses), tools, workdir=tmp_path, **kw)


# ---------------------------------------------------------------- 轨迹记录


def test_recorder_writes_trace_and_folds_deltas(tmp_path):
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    agent = _agent(tmp_path, [
        tool_call_response(("read_file", {"path": "a.txt"})),
        text_response("完成"),
    ])
    rec = TrajectoryRecorder(tmp_path / "trace.jsonl")
    rec.attach(agent)
    asyncio.run(agent.run("读文件"))
    rec.close()

    types = [r["type"] for r in rec.rows]
    assert "text_delta" not in types
    for expected in ("run_start", "tool_call", "tool_result", "turn_end", "run_end"):
        assert expected in types
    loaded = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["type"] for r in loaded] == types  # 落盘与内存一致


def test_recorder_truncates_long_strings(tmp_path):
    agent = Agent(FakeModel([tool_call_response(("read_file", {"path": "big.txt"})),
                             text_response("ok")]),
                  tools=None, workdir=tmp_path, permission_mode="allow_all")
    rec = TrajectoryRecorder(tmp_path / "trace.jsonl")
    rec.attach(agent)
    big = tmp_path / "big.txt"
    big.write_text("x" * 50_000, encoding="utf-8")  # 单行 50k，读回超 result_limit → agent 截断
    asyncio.run(agent.run("读"))
    rec.close()
    tr_row = next(r for r in rec.rows if r["type"] == "tool_result")
    content = tr_row["data"]["result"]["content"]
    assert len(content) < 5000 and "截断" in content


def test_disk_only_recorder_unsubscribes_on_close(tmp_path):
    from svtagent.events import EventBus

    bus = EventBus()
    path = tmp_path / "trace.jsonl"
    recorder = TrajectoryRecorder(path, keep_rows=False)
    recorder.attach(bus)
    for turn in range(1000):
        bus.emit("turn_start", turn=turn)
    recorder.close()
    recorder.close()
    bus.emit("turn_start", turn=1001)
    assert not recorder.rows and not recorder.error
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1000


@pytest.mark.parametrize("fail_at", ["write", "close"])
def test_trace_disk_full_retains_grading_rows_and_reports_once(tmp_path, monkeypatch, caplog, fail_at):
    from pathlib import Path

    from svtagent.events import EventBus

    class FullDisk:
        def write(self, row):
            if fail_at == "write":
                raise OSError("disk full")

        def close(self):
            raise OSError("disk full")

    path = tmp_path / "trace.jsonl"
    original = Path.open
    monkeypatch.setattr(Path, "open", lambda self, *a, **k: (
        FullDisk() if self == path else original(self, *a, **k)))
    bus = EventBus()
    recorder = TrajectoryRecorder(path)
    recorder.attach(bus)
    bus.emit("turn_start", turn=1)
    bus.emit("turn_start", turn=2)
    recorder.close()
    recorder.close()
    bus.emit("turn_start", turn=3)
    assert len(recorder.rows) == 2
    assert "disk full" in recorder.error
    assert caplog.text.count("轨迹写入失败") == 1


def test_missing_trace_does_not_mislead_manifest(tmp_path, caplog):
    case = _case("missing", lambda ctx: bool(ctx.trajectory))
    case.setup = lambda w: (w / "trace.jsonl").mkdir()
    report = asyncio.run(EvalRunner(tmp_path).run([case]))
    saved = json.loads(report.save().read_text(encoding="utf-8"))["cases"][0]
    assert saved["passed"] and saved["trace_path"] == ""
    assert saved["trace_error"] and caplog.text.count("轨迹写入失败") == 1


# ---------------------------------------------------------------- 诊断


def test_diagnose_counts_and_red_flags(tmp_path):
    agent = _agent(tmp_path, [
        tool_call_response(("nope", {})),                       # 未知工具
        tool_call_response(("bash", {"command": "echo"})),      # default 模式下被拒
        text_response("结束"),
    ], permission_mode="default")
    rec = TrajectoryRecorder(tmp_path / "t.jsonl")
    rec.attach(agent)
    asyncio.run(agent.run("x"))
    rec.close()

    d = diagnose(rec.rows)
    assert d.unknown_tool_count == 1
    assert d.denied_count == 1
    assert d.tool_call_count == 2
    tips = d.red_flags()
    assert any("幻觉工具名" in t for t in tips)
    assert any("权限拒绝" in t for t in tips)


def test_diagnose_empty():
    from svtagent.trajectory import Diagnostics
    assert diagnose([]) == Diagnostics()


# ---------------------------------------------------------------- Runner 与报告


def _case(cid, grade, **kw):
    def setup(workdir):
        (workdir / "note.txt").write_text("hello", encoding="utf-8")

    return EvalCase(
        id=cid,
        task="读文件并回答",
        model_factory=lambda: FakeModel([
            tool_call_response(("read_file", {"path": "note.txt"})),
            text_response("笔记内容是 hello"),
        ]),
        setup=setup,
        grade=grade,
        **kw,
    )


def test_runner_pass_and_fail_with_reason(tmp_path):
    runner = EvalRunner(out_dir=tmp_path / "evals")
    report = asyncio.run(runner.run([
        _case("pass_case", all_of(file_contains("note.txt", "hello"),
                                  final_text_contains("hello"))),
        _case("fail_case", lambda ctx: "工件里没有目标字符串"),
    ], workdir_prefix=tmp_path / "run"))
    by_id = {c.id: c for c in report.cases}
    assert by_id["pass_case"].passed and by_id["pass_case"].detail == ""
    assert not by_id["fail_case"].passed
    assert "没有目标字符串" in by_id["fail_case"].detail
    assert by_id["pass_case"].trace_path and (tmp_path / "run" / "pass_case" / "trace.jsonl").is_file()


def test_runner_records_exception_as_failure(tmp_path):
    runner = EvalRunner(out_dir=tmp_path / "evals")

    def boom_factory():
        raise RuntimeError("模型不可用")

    case = EvalCase(id="boom", task="x", model_factory=boom_factory, grade=lambda ctx: True)
    report = asyncio.run(runner.run([case], workdir_prefix=tmp_path / "run"))
    assert not report.cases[0].passed
    assert "模型不可用" in report.cases[0].detail


def test_same_second_runs_keep_separate_workdirs(tmp_path, monkeypatch):
    monkeypatch.setattr("svtagent.evals.time.strftime", lambda *args: "20261226-120000")
    runner = EvalRunner(out_dir=tmp_path)
    case = _case("repeat", lambda ctx: True)
    case.setup = lambda workdir: (workdir / "fixture").mkdir()
    first = asyncio.run(runner.run([case]))
    second = asyncio.run(runner.run([case]))
    assert first.passed_count == second.passed_count == 1
    assert first.meta["run_id"] != second.meta["run_id"]
    for report in (first, second):
        trace = tmp_path / report.meta["run_id"] / "repeat" / "trace.jsonl"
        assert trace.is_file() and report.cases[0].trace_path == str(trace)


def test_setup_failure_is_reported_and_next_case_runs(tmp_path):
    def fail_setup(workdir):
        raise ValueError("fixture unavailable")

    broken = _case("broken", lambda ctx: True)
    broken.setup = fail_setup
    report = asyncio.run(EvalRunner(tmp_path).run([broken, _case("ok", lambda ctx: True)]))
    failed, passed = report.cases
    assert not failed.passed and failed.stop_reason == "error"
    assert "fixture unavailable" in failed.detail and failed.trace_path == ""
    assert passed.passed
    assert json.loads(report.save().read_text())["summary"]["passed"] == 1


def test_setup_denial_stops_batch(tmp_path):
    def deny(workdir):
        raise ExecutionDenied("denied")

    blocked = _case("blocked", lambda ctx: True)
    blocked.setup = deny
    with pytest.raises(ExecutionDenied, match="denied"):
        asyncio.run(EvalRunner(tmp_path).run([blocked, _case("next", lambda ctx: True)]))
    assert not list(tmp_path.glob("*/next"))


def test_runner_skips_real_cases_by_default(tmp_path):
    runner = EvalRunner(out_dir=tmp_path / "evals")
    real_case = EvalCase(id="needs_key", task="x",
                         model_factory=lambda: FakeModel([text_response("ok")]),
                         grade=lambda ctx: True, real=True)
    report = asyncio.run(runner.run([real_case], workdir_prefix=tmp_path / "run"))
    assert report.cases == [] and report.skipped == ["needs_key"]


def test_report_save_manifest(tmp_path):
    runner = EvalRunner(out_dir=tmp_path / "evals")
    report = asyncio.run(runner.run([_case("c1", lambda ctx: True)], workdir_prefix=tmp_path / "run"))
    path = report.save(tmp_path / "out")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["summary"]["passed"] == 1 and data["cases"][0]["id"] == "c1"
    assert "framework_version" in data["meta"]


# ---------------------------------------------------------------- 示例 case 集端到端


def test_example_cases_all_pass_offline(tmp_path):
    """examples/evals 全量离线 case（real 跳过）一把跑过——评测即回归的活样例。"""
    cases = load_cases(f"{REPO_ROOT}/examples/evals")
    assert len([c for c in cases if not c.real]) >= 8
    runner = EvalRunner(out_dir=tmp_path / "evals")
    report = asyncio.run(runner.run(cases, workdir_prefix=tmp_path / "run"))
    failed = [(c.id, c.detail) for c in report.cases if not c.passed]
    assert not failed, f"失败的 case: {failed}"
    assert report.skipped  # real 冒烟被跳过


def test_subagent_case_can_be_reused_sequentially_and_concurrently(tmp_path):
    cases = [c for c in load_cases(f"{REPO_ROOT}/examples/evals") if c.id == "subagent_delegates"]
    runner = EvalRunner(tmp_path)

    async def exercise():
        first = await runner.run(cases)
        second = await runner.run(cases)
        concurrent = await asyncio.gather(runner.run(cases), runner.run(cases))
        return [first, second, *concurrent]

    assert all(report.passed_count == 1 for report in asyncio.run(exercise()))


def test_case_rejects_both_tools_and_factory_before_model_setup(tmp_path):
    case = EvalCase("ambiguous", "job", lambda: pytest.fail("model setup was called"),
                    lambda ctx: True, tools=[], tools_factory=list)
    result = asyncio.run(EvalRunner(tmp_path).run([case])).cases[0]
    assert not result.passed and "tools_factory" in result.detail


# ---- 有界并发（max_concurrency）----


def _overlap_cases() -> list:
    """两个 case 的判分互等对方进入：串行必超时失败，并发即通过（确定性的重叠证明）。"""
    from svtagent.evals import EvalCase

    entered = [asyncio.Event(), asyncio.Event()]

    def make_grade(i):
        async def grade(ctx):
            entered[i].set()
            await asyncio.wait_for(entered[1 - i].wait(), timeout=5)
            return True
        return grade

    return [
        EvalCase(id=f"par_{i}", task="x",
                 model_factory=lambda: FakeModel([text_response("ok")]),
                 grade=make_grade(i))
        for i in range(2)
    ]


def test_eval_runner_concurrency_actually_overlaps(tmp_path):
    from svtagent.evals import EvalRunner

    runner = EvalRunner(out_dir=tmp_path / "evals")
    report = asyncio.run(runner.run(
        _overlap_cases(), workdir_prefix=tmp_path / "run", max_concurrency=2))
    assert report.passed_count == 2  # 两个判分真正并行了


def test_eval_runner_concurrency_preserves_input_order(tmp_path):
    from svtagent.evals import EvalRunner

    runner = EvalRunner(out_dir=tmp_path / "evals")
    report = asyncio.run(runner.run(
        _overlap_cases(), workdir_prefix=tmp_path / "run", max_concurrency=2))
    assert [c.id for c in report.cases] == ["par_0", "par_1"]  # 报告可复现


def test_eval_runner_serial_default_unchanged(tmp_path):
    """默认 max_concurrency=1 保持串行语义（行为不变）。"""
    from svtagent.evals import EvalRunner

    runner = EvalRunner(out_dir=tmp_path / "evals")
    report = asyncio.run(runner.run(
        _overlap_cases(), workdir_prefix=tmp_path / "run"))  # 不传并发参数
    # 串行下 par_0 先跑：等不到 par_1 的 event，判分超时失败；par_1 随后通过
    by_id = {c.id: c for c in report.cases}
    assert not by_id["par_0"].passed and "TimeoutError" in by_id["par_0"].detail
    assert by_id["par_1"].passed


def test_evals_main_accepts_multiple_dirs_and_concurrency_flag(tmp_path):
    """CLI：多目录合并加载；--concurrency 进入 runner。"""
    import json as _json

    from svtagent.evals import main

    def write_case_dir(d, cid):
        d.mkdir(parents=True)
        (d / "cases.py").write_text(
            "from svtagent.evals import EvalCase\nfrom svtagent import FakeModel, text_response\n"
            "CASES = [EvalCase(id=" + repr(cid) + ", task='x',\n"
            "         model_factory=lambda: FakeModel([text_response('ok')]),\n"
            "         grade=lambda ctx: True)]\n",
            encoding="utf-8",
        )

    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    write_case_dir(d1, "alpha")
    write_case_dir(d2, "beta")
    out = tmp_path / "out"
    rc = main([str(d1), str(d2), "--out", str(out), "--concurrency", "2"])
    assert rc == 0
    manifest = _json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert {c["id"] for c in manifest["cases"]} == {"alpha", "beta"}
    archived = out / manifest["meta"]["run_id"] / "manifest.json"
    assert _json.loads(archived.read_text(encoding="utf-8")) == manifest


@pytest.mark.parametrize("failed", [False, True])
def test_tool_grade_rejects_unrelated_and_failed_results(tmp_path, failed):
    from svtagent.evals import tool_succeeded

    @tool
    def beta():
        if failed:
            raise ValueError("marker")
        return "marker"

    def grade(ctx):
        assert tool_succeeded("alpha")(ctx) is not True
        assert tool_succeeded("alpha", contains="marker")(ctx) is not True
        assert (tool_succeeded("beta")(ctx) is True) == (not failed)
        ctx.agent.messages.clear()  # 压缩后只剩轨迹
        assert (tool_succeeded("beta", contains="marker")(ctx) is True) == (not failed)
        return True

    case = EvalCase("only_beta", "test", lambda: FakeModel([
        tool_call_response(("beta", {})), text_response("ok")]), grade, tools=[beta])
    result = asyncio.run(EvalRunner(tmp_path).run_case(case, tmp_path))
    assert result.passed, result.detail


def test_tool_grade_matches_by_turn_and_counts_each_result_once():
    from types import SimpleNamespace

    from svtagent.evals import tool_failed, tool_succeeded
    from svtagent.types import Message, ToolCall, ToolResult

    rows = []
    messages = []
    for name, content, error in [("other", "wrong", False), ("wanted", "fail", True),
                                 ("wanted", "one", False), ("wanted", "two", False)]:
        messages.append(tool_call_response(ToolCall("same", name, {})).message)
        messages.append(Message.tool_results([ToolResult("same", content, is_error=error)]))
        rows.extend([
            {"type": "turn_start", "data": {}},
            {"type": "tool_call", "data": {"name": name, "call_id": "same"}},
            {"type": "tool_result", "data": {"result": {
                "call_id": "same", "content": content, "is_error": error}}},
        ])
        rows.append(rows[-1])  # 重复事件不应重复计分
    for history, trace in [(messages, []), (messages, rows), ([], rows)]:
        ctx = _grade_context(agent=SimpleNamespace(messages=history), trajectory=trace)
        assert tool_succeeded("wanted", contains="wrong")(ctx) is not True
        assert tool_succeeded("wanted", contains="fail")(ctx) is not True
        assert tool_succeeded("wanted", times=2)(ctx) is True
        assert tool_succeeded("wanted", times=3)(ctx) is not True
        assert tool_failed("wanted", contains="fail")(ctx) is True


def test_tool_grade_requires_an_explicit_paired_success():
    from types import SimpleNamespace

    from svtagent.evals import tool_succeeded

    call = {"type": "tool_call", "data": {"name": "wanted", "call_id": "c"}}
    reply = {"type": "tool_result", "data": {"result": {
        "call_id": "c", "is_error": False, "content": "ok"}}}
    for rows in ([reply], [call, {"type": "turn_start"}, reply],
                 [call, {"type": "tool_result", "data": {"result": {"call_id": "c"}}}]):
        ctx = _grade_context(agent=SimpleNamespace(messages=[]), trajectory=rows)
        assert tool_succeeded("wanted")(ctx) is not True


def test_tool_grade_ignores_ambiguous_ids_within_one_turn():
    from types import SimpleNamespace

    from svtagent.evals import tool_succeeded
    from svtagent.types import Message, ToolCall, ToolResult

    messages = [tool_call_response(ToolCall("c", "other", {}), ToolCall("c", "wanted", {})).message,
                Message.tool_results([ToolResult("c", "ok")])]
    rows = [{"type": "tool_call", "data": {"name": name, "call_id": "c"}}
            for name in ("other", "wanted")]
    rows.append({"type": "tool_result", "data": {"result": {
        "call_id": "c", "is_error": False, "content": "ok"}}})
    ctx = _grade_context(agent=SimpleNamespace(messages=messages), trajectory=rows)
    assert tool_succeeded("wanted")(ctx) is not True
    ctx.trajectory = rows[1:] * 2
    assert tool_succeeded("wanted", times=2)(ctx) is not True


def test_grade_ignores_preloaded_success(tmp_path):
    from svtagent import Session
    from svtagent.evals import tool_succeeded

    @tool
    def ping():
        return "previous"

    session = Session.create(tmp_path)
    a = Agent(FakeModel([tool_call_response(("ping", {})), text_response("old")]),
              [ping], session=session, workdir=tmp_path, permission_mode="allow_all")
    asyncio.run(a.run("old"))
    case = EvalCase("fresh", "new", lambda: FakeModel([text_response("new")]),
                    tool_succeeded("ping"), agent_kwargs={"session": session})
    report = asyncio.run(EvalRunner(tmp_path).run_case(case, tmp_path / "fresh"))
    assert report.diagnostics.tool_call_count == 0
    assert not report.passed


@pytest.mark.parametrize("payload", [{}, {"is_error": False}, {"content": "ok"}])
def test_grade_requires_explicit_history_fields(payload):
    from types import SimpleNamespace

    from svtagent.evals import tool_succeeded
    from svtagent.types import ToolCall, message_from_dict

    m = message_from_dict({"role": "user", "content": [
        {"type": "tool_result", "call_id": "c", **payload}]})
    messages = [tool_call_response(ToolCall("c", "ping", {})).message, m]
    ctx = _grade_context(agent=SimpleNamespace(messages=messages), trajectory=[])
    assert tool_succeeded("ping")(ctx) is not True


@pytest.mark.parametrize("error", [True, False])
def test_grade_rejects_conflicting_status(error):
    from types import SimpleNamespace

    from svtagent.evals import tool_failed, tool_succeeded
    from svtagent.types import Message, ToolCall, ToolResult

    messages = [tool_call_response(ToolCall("c", "ping", {})).message,
                Message.tool_results([ToolResult("c", "history", error)])]
    rows = [{"type": "tool_call", "data": {"name": "ping", "call_id": "c"}},
            {"type": "tool_result", "data": {"result": {
                "call_id": "c", "is_error": not error, "content": "trace"}}}]
    ctx = _grade_context(agent=SimpleNamespace(messages=messages), trajectory=rows)
    assert tool_succeeded("ping")(ctx) is not True
    assert tool_failed("ping")(ctx) is not True


def test_grade_merges_compacted_history_and_trace_without_matching_marker(tmp_path):

    from svtagent.evals import tool_succeeded
    from svtagent.types import ToolCall

    @tool
    def ping(n: int):
        return ("x" * 4500 if n == 2 else "") + "TARGET"

    a = Agent(FakeModel([tool_call_response(ToolCall("same", "ping", {"n": n}))
                         for n in (1, 2)] + [text_response("done"), text_response("summary")]),
              [ping], permission_mode="allow_all", keep_recent=4, workdir=tmp_path)
    rec = TrajectoryRecorder(tmp_path / "trace.jsonl")
    rec.attach(a)
    try:
        asyncio.run(a.run("go"))
        assert asyncio.run(a.compact(force=True))
    finally:
        rec.close()
    ctx = _grade_context(agent=a, trajectory=rec.rows)
    assert tool_succeeded("ping", contains="TARGET", times=2)(ctx) is True
    assert tool_succeeded("ping", times=3)(ctx) is not True
    assert tool_succeeded("ping", contains="截断，原始")(ctx) is not True
    assert tool_succeeded("ping", contains="x" * 300)(ctx) is True


@pytest.mark.parametrize("literal", [False, True])
def test_actual_tool_truncation_marker_is_not_evidence(tmp_path, literal):
    from svtagent.evals import tool_succeeded

    @tool(result_limit=1000)
    def ping():
        return ("截断，原始" if literal else "") + "x" * 2000 + "TAIL"

    def grade(ctx):
        for _ in range(2):
            assert (tool_succeeded("ping", contains="截断，原始")(ctx) is True) == literal
            assert tool_succeeded("ping", contains="TAIL")(ctx) is True
            ctx.agent.messages.clear()
        return True

    case = EvalCase("trunc", "go", lambda: FakeModel([tool_call_response(("ping", {})),
                    text_response("ok")]), grade, tools=[ping])
    result = asyncio.run(EvalRunner(tmp_path).run_case(case, tmp_path))
    assert result.passed, result.detail


@pytest.mark.parametrize("error", [False, True])
def test_literal_clear_marker_in_tool_output_is_valid_evidence(tmp_path, error):
    from svtagent.evals import tool_failed, tool_succeeded
    from svtagent.types import ToolResult

    @tool
    def ping():
        return ToolResult("", "[工具结果已清除] 日志包含 TARGET", is_error=error)

    def grade(ctx):
        check = (tool_failed if error else tool_succeeded)("ping", contains="TARGET")
        assert check(ctx) is True
        ctx.agent.messages.clear()
        assert check(ctx) is True
        return True

    case = EvalCase("literal", "go", lambda: FakeModel([tool_call_response(("ping", {})),
                    text_response("ok")]), grade, tools=[ping])
    result = asyncio.run(EvalRunner(tmp_path).run_case(case, tmp_path))
    assert result.passed, result.detail


def test_generated_clear_placeholder_is_not_tool_evidence(tmp_path):
    from types import SimpleNamespace

    from svtagent import Session
    from svtagent.compaction import clear_tool_results_with_edits
    from svtagent.evals import tool_succeeded
    from svtagent.types import Message, ToolCall, ToolResult

    s = Session.create(tmp_path)
    s.append(tool_call_response(ToolCall("c", "ping", {})).message)
    s.append(Message.tool_results([ToolResult("c", "data" * 200)]))
    messages = s.load()
    _, _, edits = clear_tool_results_with_edits(messages, keep_from=2)
    s.record_clear(edits)
    incremental = s.load()
    s.record_compact(incremental)
    for history in (messages, incremental, s.load()):
        ctx = _grade_context(agent=SimpleNamespace(messages=history), trajectory=[])
        result = history[1].blocks[0]
        assert isinstance(result, ToolResultBlock) and result.cleared
        assert tool_succeeded("ping")(ctx) is True
        assert tool_succeeded("ping", contains="工具结果已清除")(ctx) is not True


@pytest.mark.parametrize("width", [1, 3])
@pytest.mark.parametrize("second", ["artifact", "./artifact", "ARTIFACT"])
def test_duplicate_case_dirs_rejected_before_setup(tmp_path, width, second):
    called: list[Path] = []
    cases = [_case(cid, lambda ctx: True) for cid in ("artifact", second)]
    for case in cases:
        case.setup = called.append
    with pytest.raises(ValueError, match="artifact"):
        asyncio.run(EvalRunner(tmp_path).run(cases, max_concurrency=width))
    assert not called and not list(tmp_path.iterdir())


def test_cli_duplicate_case_reports_both_sources(tmp_path, capsys):
    from svtagent.evals import main

    dirs = [tmp_path / name for name in ("left", "right")]
    for d in dirs:
        d.mkdir()
        (d / "suite.py").write_text(
            "from svtagent.evals import EvalCase\n"
            "CASES = [EvalCase('duplicate', 'go', lambda: None, lambda ctx: True)]\n")
    out = tmp_path / "results"
    assert main([*map(str, dirs), "--out", str(out)]) == 2
    detail = capsys.readouterr().err
    assert "duplicate" in detail and all(str(d) in detail for d in dirs)
    assert not out.exists()


def test_eval_trust_flag_requires_explicit_real_run(tmp_path, monkeypatch):
    from svtagent.envfile import is_trusted
    from svtagent.evals import main

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("SVTAGENT_TRUST_WORKDIR", raising=False)
    monkeypatch.setenv("SVT_EVAL_TEST", "initial")
    monkeypatch.delenv("SVT_EVAL_TEST")
    cases = tmp_path / "cases"
    env = cases / ".svtagent"
    env.mkdir(parents=True)
    (env / ".env").write_text("SVT_EVAL_TEST=loaded\n")
    (cases / "suite.py").write_text(
        "import os\nfrom svtagent.evals import EvalCase\n"
        "from svtagent import FakeModel, text_response\n"
        "CASES = [EvalCase('local', 'go', lambda: FakeModel([text_response('ok')]),\n"
        "         lambda ctx: os.getenv('SVT_EVAL_TEST') == 'loaded', real=True)]\n")
    argv = [str(cases), "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="--trust"):
        main([*argv, "--real"])
    assert not is_trusted(cases)
    assert main([*argv, "--trust"]) == 2
    assert not is_trusted(cases)
    assert main([*argv, "--real", "--trust"]) == 0
    assert is_trusted(cases)
    assert main([*argv, "--real"]) == 0
