"""hillclimb 加固测试（审查 R6-6）：max_concurrency 透传、proposer 瞬时错误重试。"""
import asyncio
import json
from pathlib import Path

from svtagent.evals import EvalCase, EvalRunner, file_contains
from svtagent.hillclimb import Candidate, HillClimb
from svtagent.testing import FakeModel, text_response, tool_call_response


def _dev_cases():
    """含一个必失败 case 的最小 dev 集——_propose 只在有失败时才调 proposer。"""
    return [EvalCase(id="f1", task="x",
                     model_factory=lambda: FakeModel([text_response("x")]),
                     grade=lambda ctx: False)]


def _proposer_responses():
    return [FakeModel([text_response('{"system": "优化后的提示"}')])]


def test_max_concurrency_passed_to_runner(tmp_path, monkeypatch):
    from svtagent.hillclimb import Candidate

    seen = {}
    orig_run = EvalRunner.run

    async def spy(self, cases, **kw):
        seen["max_concurrency"] = kw.get("max_concurrency")
        return await orig_run(self, cases, **kw)

    monkeypatch.setattr(EvalRunner, "run", spy)
    hc = HillClimb(_dev_cases(), proposer=FakeModel([]),
                   out_dir=tmp_path, max_iterations=1, max_concurrency=4)
    asyncio.run(hc.run(Candidate(system="基线")))
    assert seen["max_concurrency"] == 4


def test_proposer_transient_error_retried(tmp_path):
    """proposer 第一次抛瞬时错误、第二次成功：爬山继续而不是中止整轮。"""
    from svtagent.hillclimb import Candidate

    class FlakyProposer(FakeModel):
        def __init__(self):
            super().__init__([])
            self.n = 0

        async def complete(self, messages, tools, *, system=None, on_delta=None,
                           on_thinking=None, opts=None, dynamic_system=None):
            self.n += 1
            if self.n == 1:
                raise ConnectionError("网络抖动")
            return text_response('{"system": "优化后的提示"}')

    hc = HillClimb(_dev_cases(), proposer=FlakyProposer(), out_dir=tmp_path,
                   max_iterations=1)
    result = asyncio.run(hc.run(Candidate(system="基线")))
    assert result.best.system == "基线"          # 提案与基线同分不采纳，但流程完整
    audits = [json.loads(l) for l in (tmp_path / "state.jsonl").read_text(encoding="utf-8").splitlines()]
    assert not any(a.get("event") == "propose_failed" for a in audits)
    decisions = [row for row in audits if row["event"] == "evaluate" and row["tag"] == "iter1"]
    assert len(decisions) == 1 and decisions[0]["adopted"] is False
    archives = [row for row in audits if row["event"] == "archive"]
    assert [row["tag"] for row in archives] == ["base", "iter1"]
    assert archives[1]["climb_id"] == decisions[0]["climb_id"]
    assert (tmp_path / archives[1]["manifest"]).is_file()


def test_proposer_rejects_unfinished_json_and_tool_calls(tmp_path):
    incomplete = text_response('{"system": "新提案"}')
    incomplete.stop_reason = "incomplete"
    unexpected = tool_call_response(("unexpected", {}), text='{"system": "新提案"}')
    unexpected.stop_reason = "end_turn"
    for response in (incomplete, unexpected):
        hc = HillClimb(_dev_cases(), proposer=FakeModel([response]),
                       out_dir=tmp_path, max_iterations=1)
        result = asyncio.run(hc.run(Candidate(system="基线")))
        assert result.history[1].proposal is None
    audits = [json.loads(line) for line in (tmp_path / "state.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(row["event"] == "propose_failed" for row in audits) == 2
    assert not any(row["event"] == "evaluate" for row in audits)


def test_proposer_persistent_failure_records_and_continues(tmp_path):
    """瞬时错误重试耗尽：记 propose_failed 并返回 None，保留已有进度而非崩掉。"""
    from svtagent.hillclimb import Candidate

    class AlwaysTransient(FakeModel):
        async def complete(self, messages, tools, *, system=None, on_delta=None,
                           on_thinking=None, opts=None, dynamic_system=None):
            raise ConnectionError("一直抖")

    hc = HillClimb(_dev_cases(), proposer=AlwaysTransient([]), out_dir=tmp_path,
                   max_iterations=1)
    result = asyncio.run(hc.run(Candidate(system="基线")))
    assert result.best.system == "基线"          # 进度保留，基线即最优
    audits = [json.loads(l) for l in (tmp_path / "state.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(a.get("event") == "propose_failed" for a in audits)


def test_repeat_and_parallel_climbs_isolate_artifacts(tmp_path):
    # 同样的候选标签和 case ID，未写入的轮次不得读取前一轮的产物。
    async def run(write):
        def factory():
            responses = [text_response("done")]
            if write:
                responses.insert(0, tool_call_response(
                    ("write_file", {"path": "result.txt", "content": "ok"})))
            return FakeModel(responses)

        case = EvalCase("same", "job", factory, file_contains("result.txt", "ok"))
        climb = HillClimb([case], proposer=FakeModel([]), out_dir=tmp_path, max_iterations=0)
        return (await climb.run(Candidate("base"))).dev_report

    async def exercise():
        first = await run(True)
        second = await run(False)
        concurrent = await asyncio.gather(run(True), run(False))
        return [first, second, *concurrent]

    reports = asyncio.run(exercise())
    assert [r.pass_rate for r in reports] == [1, 0, 1, 0]
    traces = {Path(r.cases[0].trace_path) for r in reports}
    assert len(traces) == len(reports)
    for path in traces:
        events = [json.loads(row)["type"] for row in path.read_text(encoding="utf-8").splitlines()]
        assert events.count("run_start") == 1

    audit = (tmp_path / "state.jsonl").read_text(encoding="utf-8").splitlines()
    entries = [row for row in map(json.loads, audit) if row["event"] == "archive"]
    assert len({row["climb_id"] for row in entries}) == len(reports)
    manifests = {r.meta["run_id"]: r for r in reports}
    for entry in entries:
        report = manifests[entry["run_id"]]
        saved = json.loads((tmp_path / entry["manifest"]).read_text(encoding="utf-8"))
        assert saved["meta"]["run_id"] == entry["run_id"]
        assert saved["cases"][0]["trace_path"] == report.cases[0].trace_path
    latest = json.loads((tmp_path / "base" / "manifest.json").read_text(encoding="utf-8"))
    assert latest["meta"]["run_id"] in {r.meta["run_id"] for r in reports[2:]}
