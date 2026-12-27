"""E2 评测测试：成本核算（cache 拆分）、llm_judge（异步判分三态）、from_session 回放。"""
import asyncio
import json
from pathlib import Path

import pytest

from svtagent import Agent, FakeModel, text_response, tool_call_response
from svtagent.evals import (
    CostTable,
    EvalCase,
    EvalRunner,
    Rubric,
    all_of,
    from_session,
    llm_judge,
)
from svtagent.session import Session
from svtagent.trajectory import Diagnostics
from svtagent.types import Message, RunResult, Usage

# ---------------------------------------------------------------- 成本核算


def test_cost_table_splits_cache_from_raw_input():
    prices = CostTable(input_per_mtok=1.0, output_per_mtok=3.0,
                       cache_read_per_mtok=0.1, cache_write_per_mtok=1.25)
    usage = Usage(input_tokens=1000, output_tokens=50,
                  cache_read_tokens=800, cache_write_tokens=100)  # 未命中 raw = 100
    # (100*1 + 50*3 + 800*0.1 + 100*1.25) / 1e6 = 455/1e6
    assert prices.cost_of(usage) == pytest.approx(455 / 1_000_000)


def _simple_case(cid, grade, **kw):
    def setup(w):
        (w / "note.txt").write_text("hello", encoding="utf-8")

    return EvalCase(
        id=cid, task="读 note.txt 并总结",
        model_factory=lambda: FakeModel([
            tool_call_response(("read_file", {"path": "note.txt"}),
                               input_tokens=2000, output_tokens=20),
            text_response("笔记内容是 hello"),
        ]),
        setup=setup,
        grade=grade,
        **kw,
    )


def test_runner_wires_pricing_into_result_and_manifest(tmp_path):
    prices = CostTable(input_per_mtok=1.0, output_per_mtok=3.0)
    runner = EvalRunner(out_dir=tmp_path / "evals")
    report = asyncio.run(runner.run(
        [_simple_case("priced", lambda ctx: True, pricing=prices)],
        workdir_prefix=tmp_path / "run",
    ))
    assert report.cases[0].cost is not None and report.cases[0].cost > 0
    path = report.save(tmp_path / "out")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["summary"]["cost_usd"] == pytest.approx(report.total_cost, abs=1e-9)


def test_failure_keeps_usage_and_turns_from_terminal_event(tmp_path):
    prices = CostTable(input_per_mtok=1, output_per_mtok=3)
    # 仅提供第一轮工具调用，下一次请求抛错。
    failure = EvalCase("fails", "任务", lambda: FakeModel([
        tool_call_response(("read_file", {"path": "missing"}), input_tokens=100,
                           output_tokens=20),
    ]), lambda ctx: True, pricing=prices)
    zero = EvalCase("zero", "任务", lambda: FakeModel([text_response("ok")]),
                    lambda ctx: True, pricing=prices)

    def fail_before_run(agent):
        raise ValueError("setup failed")

    missing = _simple_case("no_run", lambda ctx: True, pricing=prices, setup_agent=fail_before_run)
    report = asyncio.run(EvalRunner(tmp_path).run([failure, zero, missing]))
    failed, normal, unknown = report.cases
    assert not failed.passed and failed.stop_reason == "error"
    assert failed.turns == failed.diagnostics.turn_count == 2
    assert failed.usage == Usage(100, 20)
    assert failed.cost == pytest.approx(160 / 1_000_000)
    assert normal.turns == normal.diagnostics.turn_count == 1 and normal.cost == 0
    assert not unknown.passed and unknown.cost is None
    manifest = json.loads(report.save().read_text(encoding="utf-8"))
    assert manifest["summary"]["cost_usd"] == pytest.approx(failed.cost)
    for saved in manifest["cases"][:2]:
        rows = Path(saved["trace_path"]).read_text(encoding="utf-8").splitlines()
        end, = [e["data"]["result"] for e in map(json.loads, rows) if e["type"] == "run_end"]
        assert saved["usage"] == end["usage"]
        assert saved["turns"] == end["turns"]


# ---------------------------------------------------------------- llm_judge


def test_llm_judge_pass_fail_and_garbage(tmp_path):
    passing_judge = FakeModel([text_response('{"score": 9, "reasons": ["按约完成"]}')])
    low_judge = FakeModel([text_response('{"score": 3, "reasons": ["漏了要求"]}')])
    garbage_judge = FakeModel([text_response("我觉得还行吧（忘记输出 JSON）")])

    rubric = Rubric(criteria=["完成了任务", "答复包含关键内容"], pass_threshold=7.0)

    report = asyncio.run(EvalRunner(out_dir=tmp_path / "e").run([
        _simple_case("judge_pass", llm_judge(passing_judge, rubric)),
        _simple_case("judge_low", llm_judge(low_judge, rubric)),
        _simple_case("judge_garbage", llm_judge(garbage_judge, rubric)),
    ], workdir_prefix=tmp_path / "run"))
    by_id = {c.id: c for c in report.cases}
    assert by_id["judge_pass"].passed
    assert not by_id["judge_low"].passed and "judge 打分 3" in by_id["judge_low"].detail
    assert not by_id["judge_garbage"].passed and "无法解析" in by_id["judge_garbage"].detail

    # judge≠worker：judge 收到的是评审提示（任务+轨迹+评分标准），而非工作提示
    assert len(passing_judge.calls) == 1
    sent = passing_judge.calls[0]["messages"][0].text
    assert "用户任务" in sent and "评分标准" in sent and "执行轨迹" in sent


def test_all_of_preserves_sync_contract_and_requires_true():
    assert all_of(lambda _: True, lambda _: True)(None) is True
    assert all_of(lambda _: False, lambda _: pytest.fail("not short-circuited"))(None) is False
    assert all_of(lambda _: "reason")(None) == "reason"
    from unittest.mock import Mock

    from svtagent.evals import GradeContext

    ctx = GradeContext(None, RunResult(), Path.cwd(), [], Diagnostics())
    for malformed in (None, 1):
        grader = Mock(return_value=malformed)
        assert all_of(grader)(ctx) is False
        grader.assert_called_once_with(ctx)


def test_all_of_awaits_judge_and_short_circuits_in_order(tmp_path):
    judge = FakeModel([text_response('{"score": 0}'), text_response('{"score": 10}')])
    grade = llm_judge(judge, Rubric(["ok"]))
    seen = []

    async def first(ctx):
        seen.append("first")
        return True

    def last(ctx):
        seen.append("last")
        return "final check"

    combined = all_of(lambda ctx: True, first, grade, last)
    cases = [_simple_case(name, combined) for name in ("below", "above")]
    first_result, second_result = asyncio.run(EvalRunner(tmp_path).run(cases)).cases
    assert not first_result.passed and "judge 打分 0" in first_result.detail
    assert not second_result.passed and second_result.detail == "final check"
    assert seen == ["first", "first", "last"]
    assert len(judge.calls) == 2


@pytest.mark.parametrize(("score", "passed"), [
    ("-1", False), ("99", False), ("NaN", False), ("Infinity", False),
    ("-Infinity", False), ("true", False), ("0", True), ("10", True),
])
def test_judge_requires_finite_score_in_range(tmp_path, score, passed):
    judge = FakeModel([text_response('{"score": ' + score + '}')])
    grade = llm_judge(judge, Rubric(["ok"], pass_threshold=0))
    report = asyncio.run(EvalRunner(tmp_path).run([_simple_case("bounds", grade)]))
    assert report.cases[0].passed is passed


@pytest.mark.parametrize("reason", ["max_tokens", "incomplete", "content_filter", "tool_use"])
def test_judge_rejects_unfinished_verdict_even_with_valid_json(tmp_path, reason):
    response = text_response('{"score": 10}')
    response.stop_reason = reason
    grade = all_of(lambda ctx: True, llm_judge(FakeModel([response]), Rubric(["ok"])))
    result = asyncio.run(EvalRunner(tmp_path).run([_simple_case("partial", grade)])).cases[0]
    assert not result.passed and reason in result.detail


def test_judge_rejects_tool_blocks_and_handles_null_reasons(tmp_path):
    response = tool_call_response(("unexpected", {}), text='{"score": 10}')
    response.stop_reason = "end_turn"
    response.tool_calls.clear()  # 工具块仍保留在消息中
    judge = FakeModel([response, text_response('{"score": 2, "reasons": null}')])
    grade = llm_judge(judge, Rubric(["ok"]))
    cases = [_simple_case(name, grade) for name in ("tool", "null")]
    tool, low = asyncio.run(EvalRunner(tmp_path).run(cases)).cases
    assert not tool.passed and "工具" in tool.detail
    assert not low.passed and "judge 打分 2" in low.detail and "未给出理由" in low.detail


# ---------------------------------------------------------------- from_session


def test_from_session_replay_regresses_a_real_run(tmp_path):
    """真实跑出的会话 -> 转评测集 -> ReplayModel 离线回归通过。"""
    session = Session.create(tmp_path / "sessions")
    (tmp_path / "note.txt").write_text("hello", encoding="utf-8")
    agent = Agent(
        FakeModel([
            tool_call_response(("read_file", {"path": "note.txt"})),
            text_response("笔记内容是 hello，总结完毕"),
        ]),
        tools=None, workdir=tmp_path, permission_mode="allow_all", session=session,
    )
    asyncio.run(agent.run("读 note.txt 并总结"))

    case = from_session(
        session.path,
        grade=lambda ctx: "总结完毕" in ctx.result.text,
        setup=lambda w: (w / "note.txt").write_text("hello", encoding="utf-8"),
    )
    assert case.id.startswith("session_")
    assert "读 note.txt" in case.task

    runner = EvalRunner(out_dir=tmp_path / "evals")
    report = asyncio.run(runner.run([case], workdir_prefix=tmp_path / "run"))
    assert report.cases[0].passed, report.cases[0].detail


def test_from_session_requires_task_and_allows_custom_factory(tmp_path):
    empty = Session.create(tmp_path / "s2")
    with pytest.raises(ValueError, match="没有可用的 user 任务"):
        from_session(empty.path, grade=lambda ctx: True)

    session = Session.create(tmp_path / "s3")
    session.append(Message.user("自定义任务"))
    case = from_session(
        session.path,
        grade=lambda ctx: True,
        model_factory=lambda: FakeModel([text_response("真实模型会在这里")]),
    )
    assert case.task == "自定义任务"

    runner = EvalRunner(out_dir=tmp_path / "evals")
    report = asyncio.run(runner.run([case], workdir_prefix=tmp_path / "run"))
    assert report.cases[0].passed


def test_real_case_sets_structure():
    """E3 真 case 集结构健全性（离线可测；real=True 在常规跑批中被跳过）。"""
    from svtagent.evals import load_cases

    root = Path(__file__).resolve().parents[1]
    dev = load_cases(root / "examples/evals/real_dev")
    test = load_cases(root / "examples/evals/real_test")
    assert len(dev) == 26 and len(test) == 16
    assert all(c.real for c in dev + test)
    ids = [c.id for c in dev + test]
    assert len(ids) == len(set(ids))


def test_red_flags_distinguish_unknown_and_denied(tmp_path):
    """D-9：未知工具与权限拒绝不再归类为「工具执行错误」；bash 的
    「连接被拒绝」不再误判为权限拒绝。"""
    from svtagent.trajectory import diagnose

    rows = [
        {"type": "tool_call", "data": {"name": "hallucinated", "call_id": "c1"}},
        {"type": "tool_result", "data": {"result": {"call_id": "c1", "content": "未知工具: hallucinated。可用工具: a",
                                                    "is_error": True}}},
        {"type": "tool_call", "data": {"name": "bash", "call_id": "c2"}},
        {"type": "tool_result", "data": {"result": {"call_id": "c2", "content": "工具调用被拒绝: 被权限规则拒绝",
                                                    "is_error": True}}},
        {"type": "tool_call", "data": {"name": "bash", "call_id": "c3"}},
        {"type": "tool_result", "data": {"result": {"call_id": "c3", "content": "connect: 连接被拒绝",
                                                    "is_error": True}}},
    ]
    d = diagnose(rows)
    assert d.unknown_tool_count == 1
    assert d.denied_count == 1            # 只有权限文案算拒绝；连接拒绝归工具错误
    assert d.tool_error_count == 1
    tips = " | ".join(d.red_flags())
    assert "幻觉工具名" in tips and "修工具实现" in tips


def test_hillclimb_each_candidate_has_manifest(tmp_path):
    """D-9：hillclimb 每个候选目录落 manifest.json（docstring 承诺此前未兑现）。"""
    import asyncio
    import json

    from svtagent import FakeModel, text_response
    from svtagent.evals import EvalCase
    from svtagent.hillclimb import Candidate, HillClimb

    def case(seed):
        return EvalCase(
            id=f"c{seed}",
            task=f"任务{seed}",
            model_factory=lambda: FakeModel([text_response("magic-ok")]),
            grade=lambda ctx: ctx.result.text == "magic-ok",
        )

    class Proposer(FakeModel):
        async def complete(self, messages, tools, **kw):
            from svtagent.types import Message, ModelResponse, Usage
            return ModelResponse(
                message=Message.assistant('{"system": "magic"}'), text='{"system": "magic"}',
                stop_reason="end_turn", usage=Usage(1, 1))

    hc = HillClimb(
        [case(1), case(2)],
        proposer=Proposer([text_response('{"system": "magic"}')] * 20),
        out_dir=tmp_path / "hc", max_iterations=1,
    )
    result = asyncio.run(hc.run(Candidate(system="plain")))
    assert len(result.dev_report.cases) == 2
    manifests = list((tmp_path / "hc").rglob("manifest.json"))
    assert manifests, "候选目录没有 manifest.json"
    for mf in manifests:
        assert json.loads(mf.read_text(encoding="utf-8")).get("cases") is not None


def test_judge_reasons_as_string_and_transient_retried(tmp_path):
    """D-7：judge reasons 为字符串时整体保留（此前 "; ".join 逐字拆散）；
    judge 瞬时错误退避重试（此前限流被当成能力失败计入通过率）。"""
    import asyncio
    import json as _json

    from svtagent import FakeModel, text_response
    from svtagent.evals import GradeContext, Rubric, llm_judge
    from svtagent.types import Message, ModelResponse, Usage

    class OnceFailJudge(FakeModel):
        async def complete(self, messages, tools, *, system=None, on_delta=None,
                           on_thinking=None, opts=None, **kw):
            n = len(self.calls)
            if n == 0:
                self.calls.append({})
                raise ConnectionError("judge 限流")
            payload = _json.dumps({"score": 8, "reasons": "结构清晰、结果正确"})
            return ModelResponse(message=Message.assistant(payload), text=payload,
                                 stop_reason="end_turn", usage=Usage(1, 1))

    rubric = Rubric(criteria=["正确"], pass_threshold=5)
    judge = OnceFailJudge([text_response("占位")] * 3)
    grade = llm_judge(judge, rubric)
    wd = tmp_path / "wd"
    wd.mkdir()
    res = RunResult(text="任务结果")
    ctx = GradeContext(agent=Agent(FakeModel([]), [], workdir=wd), result=res, workdir=wd,
                       trajectory=[], diagnostics=Diagnostics())
    r = asyncio.run(grade(ctx))
    assert r is True, r


@pytest.mark.parametrize("kind", ["legacy", "denied", "budget", "dangling", "unknown"])
def test_verified_replay_does_not_execute_unconfirmed_calls(tmp_path, kind):
    from svtagent import tool
    from svtagent.permissions import Deny
    from svtagent.types import ToolResult

    calls = []

    @tool
    def ping():
        calls.append(1)
        return "ok"

    s = Session.create(tmp_path)
    resp = tool_call_response(("ping", {}), input_tokens=30)
    if kind in ("budget", "denied"):
        a = Agent(FakeModel([resp, text_response("end")]), [ping], session=s,
                  permission_hook=lambda *_: Deny(reason="refused"),
                  max_budget_tokens=1 if kind == "budget" else None, workdir=tmp_path)
        asyncio.run(a.run("go"))
    else:
        s.append(Message.user("go"))
        s.append(resp.message)
        if kind != "dangling":
            detail = ("模型输出被 max_tokens 截断，工具参数可能不完整，未执行；请重试"
                      if kind == "legacy" else "[中断，执行结果未知]")
            s.append(Message.tool_results([ToolResult(resp.tool_calls[0].id, detail, True)]))
        s.append(Message.assistant("end"))
    assert not calls
    def grade(ctx):
        if kind == "legacy":
            assert ctx.agent.messages[2].blocks[0].content == detail
        return True

    case = from_session(s.path, grade=grade, tools=[ping])
    r = asyncio.run(EvalRunner(tmp_path).run_case(case, tmp_path / "run"))
    assert not calls
    assert r.diagnostics.tool_call_count == 0
    assert r.passed, r.detail


@pytest.mark.parametrize("mode,expected", [("recorded", []), ("verified", [1]), ("live", [1, 2])])
def test_replay_modes_mixed_batch(tmp_path, mode, expected):
    from svtagent import tool
    from svtagent.evals import tool_succeeded
    from svtagent.permissions import Allow, Deny
    from svtagent.types import ToolResult, ToolResultBlock

    calls = []

    @tool
    def ping(n: int):
        calls.append(n)
        return ToolResult("", "fresh" if replay else "old", images=["image.png"])

    replay = False
    s = Session.create(tmp_path)
    a = Agent(FakeModel([tool_call_response(("ping", {"n": 1}), ("ping", {"n": 2})),
                         text_response("ok")]), [ping], session=s, workdir=tmp_path,
              permission_hook=lambda t, args: Allow() if args["n"] == 1 else Deny(reason="no"))
    asyncio.run(a.run("go"))
    assert calls == [1]
    calls.clear()
    replay = True

    def grade(ctx):
        blocks = [b for b in ctx.agent.messages[2].blocks if isinstance(b, ToolResultBlock)]
        assert len(blocks) == 2 and blocks[1].is_error == (mode != "live")
        assert blocks[0].content == ("old" if mode == "recorded" else "fresh")
        assert ctx.agent.messages[2].blocks[1].path == "image.png"
        assert (tool_succeeded("ping")(ctx) is True) == bool(expected)
        return True

    case = from_session(s.path, grade=grade, tools=[ping], replay_mode=mode,
                        agent_kwargs={"permission_mode": "allow_all"})
    result = asyncio.run(EvalRunner(tmp_path).run_case(case, tmp_path / "replay"))
    assert result.passed, result.detail
    assert calls == expected and result.diagnostics.tool_call_count == len(expected)


def test_live_replay_enforces_current_permissions(tmp_path):
    from svtagent import tool
    from svtagent.permissions import Deny

    seen = []

    @tool
    def ping():
        seen.append(1)
        return "x"

    session = Session.create(tmp_path)
    session.append(Message.user("go"))
    session.append(tool_call_response(("ping", {})).message)
    session.append(Message.assistant("done"))
    case = from_session(session.path, grade=lambda ctx: True, replay_mode="live",
                        tools=[ping], agent_kwargs={"permission_hook": lambda *_: Deny(reason="no")})
    r = asyncio.run(EvalRunner(tmp_path).run_case(case, tmp_path / "live"))
    assert r.passed and not seen


@pytest.mark.parametrize("mode", ["recorded", "verified", "live"])
def test_replay_never_infers_truncation_from_tool_error_prefix(tmp_path, mode):
    from svtagent import tool
    from svtagent.types import ToolResult

    calls = []
    error = "模型输出被 max_tokens 截断，日志解析失败"

    @tool
    def ping(n: int):
        calls.append(n)
        return ToolResult("", error if n == 1 else "success", is_error=n == 1)

    s = Session.create(tmp_path)
    a = Agent(FakeModel([tool_call_response(("ping", {"n": 1}), ("ping", {"n": 2})),
                         text_response("ok")]), [ping], session=s, workdir=tmp_path,
              permission_mode="allow_all")
    asyncio.run(a.run("go"))
    calls.clear()

    def grade(ctx):
        return [b.content for b in ctx.agent.messages[2].blocks] == [error, "success"]

    case = from_session(s.path, grade=grade, tools=[ping], replay_mode=mode,
                        agent_kwargs={"permission_mode": "allow_all"})
    r = asyncio.run(EvalRunner(tmp_path).run_case(case, tmp_path / "replay"))
    assert calls == ([] if mode == "recorded" else [1, 2])
    assert r.passed, r.detail
