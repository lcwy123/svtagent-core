"""E3 hill-climb 测试：prompt 敏感模型验证爬山机制（变异/择优/dev-test 分离）。"""
import asyncio
import dataclasses

from svtagent import text_response, tool_call_response
from svtagent.evals import EvalCase
from svtagent.hillclimb import Candidate, HillClimb
from svtagent.model.base import Model
from svtagent.testing import FakeModel


class PromptSensitiveModel(Model):
    """system prompt 含 MAGIC 子串时走好脚本，否则走坏脚本——模拟真模型对 prompt 的响应。"""

    name = "sensitive"

    def __init__(self, magic: str, good: list, bad: list) -> None:
        self.magic = magic
        self._good = list(good)
        self._bad = list(bad)

    async def complete(self, messages, tools, *, system=None, on_delta=None,
                       on_thinking=None, opts=None, dynamic_system=None):
        script = self._good if (system or "").find(self.magic) >= 0 else self._bad
        if not script:
            raise AssertionError("脚本用尽")
        return script.pop(0)


def make_cases(count: int = 3) -> list[EvalCase]:
    cases = []
    for i in range(count):
        def factory(magic="MAGIC-TOOL-RULES", good=None, bad=None, i=i):
            return PromptSensitiveModel(
                magic,
                good=[tool_call_response(("read_file", {"path": f"note{i}.txt"})),
                      text_response(f"内容{i} 总结完成")],
                bad=[tool_call_response(("不存在的工具", {"path": f"note{i}.txt"})),
                     text_response(f"随便说说{i}")],
            )

        def setup(w, i=i):
            (w / f"note{i}.txt").write_text(f"内容{i}", encoding="utf-8")

        def grade(ctx, i=i):
            return f"内容{i}" in ctx.result.text and "总结完成" in ctx.result.text

        cases.append(EvalCase(
            id=f"case{i}", task=f"读 note{i}.txt 并总结",
            model_factory=factory,
            setup=setup, grade=grade,
        ))
    return cases


def test_hillclimb_improves_and_respects_test_split(tmp_path):
    dev = make_cases(3)
    test = make_cases(2)

    # proposer 第一轮给出含 MAGIC 的重写，第二轮不再给出（提前收敛）
    proposer = FakeModel([
        text_response('{"system": "你是认真的助手。MAGIC-TOOL-RULES：先读文件再总结。"}'),
    ])

    hc = HillClimb(dev, test, proposer=proposer, out_dir=tmp_path / "hc", max_iterations=3)
    result = asyncio.run(hc.run(Candidate(system="你是助手。")))

    # 爬上去了：base 0/3 -> best 3/3
    assert result.history[0].score.pass_rate == 0.0
    assert result.history[1].adopted and result.history[1].score.pass_rate == 1.0
    assert "MAGIC-TOOL-RULES" in result.best.system
    assert result.dev_report.pass_rate == 1.0
    # test 集同样受益（best 的 system 让 test case 也走好脚本）
    assert result.test_report is not None and result.test_report.pass_rate == 1.0
    # 收敛：proposer 只被调用了一次（第二轮无新提案即停）
    assert len(proposer.calls) == 1


def test_hillclimb_keeps_base_when_variant_is_worse(tmp_path):
    dev = make_cases(2)
    # proposer 提出一个不含 MAGIC 的变体（不会更好）
    proposer = FakeModel([text_response('{"system": "换个说法的 prompt"}')])

    hc = HillClimb(dev, proposer=proposer, out_dir=tmp_path / "hc", max_iterations=2)
    result = asyncio.run(hc.run(Candidate(system="你是助手。MAGIC-TOOL-RULES 已内置")))

    # base 本来就满分：变体没有更好 -> 不采纳
    assert result.best.system == "你是助手。MAGIC-TOOL-RULES 已内置"
    assert all(not it.adopted for it in result.history)


def test_hillclimb_cost_tiebreak():
    """同通过率取更便宜，缺少成本数据时不比较价格。"""
    from svtagent.hillclimb import EvalScore, _better

    assert _better(EvalScore(1.0, avg_cost=0.5), EvalScore(1.0, avg_cost=1.0))
    assert not _better(EvalScore(1.0, avg_cost=1.0), EvalScore(1.0, avg_cost=0.5))
    assert _better(EvalScore(0.9, avg_cost=0.1), EvalScore(0.8, avg_cost=0.05))
    assert not _better(EvalScore(1.0, None), EvalScore(1.0, 0.5))  # 无成本数据不比较成本


def test_proposer_garbage_output_stops_climb(tmp_path):
    dev = make_cases(2)
    proposer = FakeModel([text_response("我不是 JSON")])
    hc = HillClimb(dev, proposer=proposer, out_dir=tmp_path / "hc", max_iterations=3)
    result = asyncio.run(hc.run(Candidate(system="你是助手。")))
    # history[0]=基线(0/2)，proposer 输出无法解析 -> 无提案 -> 提前收敛
    assert result.history[0].score.pass_rate == 0.0 and result.history[0].proposal is None
    assert len(result.history) == 2 and result.history[1].proposal is None


def test_test_final_evaluates_test_cases_not_dev(tmp_path):
    """回归：test-final 必须评 test 集而非 dev 集（曾串集导致 test 数字失真）。"""
    dev = make_cases(2)
    test = make_cases(1)
    test[0] = dataclasses.replace(test[0], id="test_only_case")

    proposer = FakeModel([text_response('{"system": "x MAGIC-TOOL-RULES y"}')])
    hc = HillClimb(dev, test, proposer=proposer, out_dir=tmp_path / "hc", max_iterations=2)
    result = asyncio.run(hc.run(Candidate(system="你是助手。MAGIC-TOOL-RULES 已内置")))

    assert result.test_report is not None
    assert [c.id for c in result.test_report.cases] == ["test_only_case"]


def test_holdout_cannot_influence_proposals_or_selection(tmp_path, monkeypatch):
    """留出集刻意偏爱落选方案。只在定案后评一次，失败详情不能进入变异输入。"""
    from svtagent.hillclimb import EvalScore

    calls = []
    dev, holdout = make_cases(1), make_cases(1)
    holdout[0] = dataclasses.replace(holdout[0], id="holdout_only")
    hc = HillClimb(dev, holdout, proposer=FakeModel([]), out_dir=tmp_path, max_iterations=2)

    async def evaluate(candidate, *, tag, climb_id, cases_override=None):
        split = "dev" if cases_override is None else "holdout"
        calls.append((split, candidate.system))
        if cases_override is not None:
            assert list(cases_override) == holdout
        score = {"a": 0.2, "b": 0.8, "c": 0.4}[candidate.system]
        return EvalScore(score if split == "dev" else 1 - score, None), (split, candidate.system)

    async def propose(candidate, report):
        assert report == ("dev", candidate.system)
        calls.append(("propose", candidate.system))
        return Candidate({"a": "b", "b": "c"}[candidate.system])

    monkeypatch.setattr(hc, "_evaluate", evaluate)
    monkeypatch.setattr(hc, "_propose", propose)
    result = asyncio.run(hc.run(Candidate("a")))
    assert calls == [("dev", "a"), ("propose", "a"), ("dev", "b"),
                     ("propose", "b"), ("dev", "c"), ("holdout", "b")]
    assert result.best.system == "b"
    assert result.dev_report == ("dev", "b")
    assert result.test_report == ("holdout", "b")
