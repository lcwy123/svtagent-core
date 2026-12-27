"""E3 hill-climb：prompt/参数的自动优化循环（变异 -> 评估 -> 择优）。

爬山法在 agent 语境的落地：
- 「位置」= 一份 agent 配置（system prompt + agent_kwargs），Candidate；
- 「相邻一步」= proposer 模型读失败轨迹（E1 红信号 + 判分 detail）后重写 system；
- 「山坡高度」= dev set 通过率为主、平均成本为次（E2 CostTable）；
- **纪律红线**：变异与择优只看 dev set；test set 在结束跑一次，报告真实泛化
  数字——在评测集上优化又在它身上报告，等于让自己给自己打分（过拟合）。

真模型使用前提：dev/test 是有区分度的真实 case 集（各 ~20-50 个），且
proposer 与 agent 自身都是真模型（每轮迭代有真实 API 成本——E2 成本表即预算表）。
离线的 FakeModel case 对 prompt 不敏感，只能用于机制验证。
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from .evals import CaseResult, EvalCase, EvalReport, EvalRunner, _text_response_error
from .lifecycle import DiagnosticLogger
from .model.base import Model
from .model.retry import is_transient_model_error
from .types import Message

_logger = DiagnosticLogger(__name__)

PROPOSER_SYSTEM = "你是 agent 配置优化器（proposer）。针对失败原因重写配置，只输出 JSON，不要输出其他内容。"


@dataclass
class Candidate:
    """一份 agent 配置变体：system prompt + 透传 Agent 构造器的 kwargs。"""

    system: str
    kwargs: dict = field(default_factory=dict)

    def label(self) -> str:
        return f"sys[{len(self.system)}字符]{'+'.join(f'{k}={v}' for k, v in self.kwargs.items())}"


@dataclass
class EvalScore:
    pass_rate: float
    avg_cost: float | None = None   # 仅定价过的 case 参与均值；无定价为 None


def _better(a: EvalScore, b: EvalScore) -> bool:
    """a 是否优于 b：通过率优先，同率取更便宜。"""
    if a.pass_rate != b.pass_rate:
        return a.pass_rate > b.pass_rate
    if a.avg_cost is not None and b.avg_cost is not None:
        return a.avg_cost < b.avg_cost
    return False


@dataclass
class Iteration:
    index: int
    proposal: Candidate | None       # None = proposer 没能给出可用变体
    score: EvalScore
    adopted: bool


@dataclass
class HillClimbResult:
    best: Candidate
    dev_report: EvalReport
    test_report: EvalReport | None   # 给了 test_cases 才有——唯一一次动用 test 集
    history: list[Iteration]


class HillClimb:
    """在 dev set 上爬山优化 agent 配置，结束后在 test set 上报告一次。

    proposer 是一个 Model（真模型生产用；测试可用 FakeModel 脚本化）。
    每次运行的候选产物归档到 out_dir/runs/<climb_id>/<tag>/，
    out_dir/<tag>/manifest.json 保留该标签最近完成的一份清单。
    """

    def __init__(
        self,
        dev_cases: Sequence[EvalCase],
        test_cases: Sequence[EvalCase] | None = None,
        *,
        proposer: Model,
        out_dir: str | Path = ".svtagent/hillclimb",
        max_iterations: int = 5,
        real: bool = False,               # dev/test 里的 real case 是否参与
        max_concurrency: int = 1,         # 评估并发（透传 EvalRunner，审查 R6-6）
    ) -> None:
        self.dev_cases = list(dev_cases)
        self.test_cases = list(test_cases or [])
        self.proposer = proposer
        self.out_dir = Path(out_dir)
        self.max_iterations = max_iterations
        self.real = real
        self.max_concurrency = max_concurrency

    def _audit(self, record: dict) -> None:
        """状态审计落盘（state.jsonl）：进程被杀后每步仍可回溯。"""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        rec = {"ts": round(time.time(), 3), **record}
        with (self.out_dir / "state.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    async def run(self, base: Candidate) -> HillClimbResult:
        # ID 随本次调用传递，同一个 HillClimb 实例并发运行也不共享工作目录。
        climb_id = uuid4().hex
        self._audit({"event": "start", "climb_id": climb_id, "base_system": base.system,
                     "max_iterations": self.max_iterations})
        best = base
        best_score, best_report = await self._evaluate(best, tag="base", climb_id=climb_id)

        # history[0] = 基线（审计时能看到爬山的起点）
        history: list[Iteration] = [Iteration(index=0, proposal=None, score=best_score, adopted=False)]
        for i in range(1, self.max_iterations + 1):
            proposal = await self._propose(best, best_report)
            if proposal is not None:
                self._audit({"event": "proposal", "climb_id": climb_id, "iteration": i,
                             "system": proposal.system})
            if proposal is None or proposal.system == best.system:
                history.append(Iteration(index=i, proposal=proposal,
                                         score=best_score, adopted=False))
                break
            score, report = await self._evaluate(proposal, tag=f"iter{i}", climb_id=climb_id)
            adopted = _better(score, best_score)
            history.append(Iteration(index=i, proposal=proposal, score=score, adopted=adopted))
            self._audit({"event": "evaluate", "climb_id": climb_id, "tag": f"iter{i}",
                         "pass_rate": round(score.pass_rate, 4), "adopted": adopted})
            if adopted:
                best, best_score, best_report = proposal, score, report

        test_report = None
        if self.test_cases:
            # 唯一一次动用 test 集：评的是 test_cases（绝不能串到 dev 集）
            _, test_report = await self._evaluate(best, tag="test-final", climb_id=climb_id,
                                                  cases_override=self.test_cases)
        return HillClimbResult(best=best, dev_report=best_report,
                               test_report=test_report, history=history)

    # ---- 内部 ----

    async def _evaluate(self, cand: Candidate, *, tag: str, climb_id: str,
                        cases_override: Sequence[EvalCase] | None = None) -> tuple[EvalScore, EvalReport]:
        cases = [
            dataclasses.replace(
                c, system=cand.system,
                agent_kwargs={**c.agent_kwargs, **cand.kwargs} if cand.kwargs else c.agent_kwargs,
            )
            for c in (cases_override if cases_override is not None else self.dev_cases)
        ]
        root = self.out_dir / "runs" / climb_id / tag
        runner = EvalRunner(out_dir=root)

        def _on_case(r: CaseResult) -> None:
            print(f"    [{tag}] {'✓' if r.passed else '✗'} {r.id}"
                  f"（{r.turns}轮 {r.stop_reason}）", flush=True)

        report = await runner.run(cases, real=self.real, on_case=_on_case,
                                  max_concurrency=self.max_concurrency)
        report.meta["climb_id"] = climb_id
        manifest = report.save()
        report.save(self.out_dir / tag)
        self._audit({"event": "archive", "tag": tag, "climb_id": climb_id,
                     "run_id": report.meta["run_id"],
                     "manifest": str(manifest.relative_to(self.out_dir)),
                     "pass_rate": round(report.pass_rate, 4)})
        costs = [c.cost for c in report.cases if c.cost is not None]
        avg_cost = sum(costs) / len(costs) if costs else None
        return EvalScore(pass_rate=report.pass_rate, avg_cost=avg_cost), report

    async def _propose(self, best: Candidate, report: EvalReport) -> Candidate | None:
        failed = [c for c in report.cases if not c.passed]
        lines = []
        for c in failed[:8]:
            flags = "；红信号: " + ",".join(c.diagnostics.red_flags()) if c.diagnostics.red_flags() else ""
            lines.append(f"- {c.id}（{c.stop_reason}）: {c.detail or '判分未通过'}{flags}")
        if not lines:
            return None  # dev 全过，没有可学的失败
        prompt = (
            "# 当前 system prompt\n" + best.system + "\n\n"
            "# dev 集失败情况\n" + "\n".join(lines) + "\n\n"
            "请重写 system prompt（整体替换），针对失败原因提升通过率。"
            "不要改变任务目标本身，只调整对 agent 的指导方式。\n"
            '只输出 JSON：{"system": "新 prompt 全文"}'
        )
        # proposer 瞬时错误退避重试（审查 R6-6）：此前任何异常直接中止整轮，
        # 一次网络抖动就作废已有进度（audit 里的 state.jsonl 只是记录，无法续跑）
        resp = None
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = await self.proposer.complete(
                    [Message.user(prompt)], [], system=PROPOSER_SYSTEM
                )
                break
            except Exception as e:
                _logger.debug("候选提案请求失败", exc_info=e)
                last_err = e
                if not is_transient_model_error(e) or attempt == 2:
                    break
                await asyncio.sleep(2 ** attempt)
        if resp is None:
            self._audit({"event": "propose_failed", "climb_id": report.meta["climb_id"],
                         "error": f"{type(last_err).__name__}: {last_err}" if last_err else "无响应"})
            return None
        if error := _text_response_error(resp):
            self._audit({"event": "propose_failed", "climb_id": report.meta["climb_id"],
                         "error": error})
            return None
        m = re.search(r"\{.*\}", resp.text, re.DOTALL)
        if m is None:
            return None
        try:
            parsed = json.loads(m.group(0))
            system = parsed["system"]
            if not isinstance(system, str) or not system.strip():
                return None
        except (ValueError, KeyError, TypeError, RecursionError):
            return None
        return Candidate(system=system, kwargs=dict(best.kwargs))
