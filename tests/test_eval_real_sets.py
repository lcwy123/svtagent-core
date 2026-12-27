"""real case 集结构校验（离线，不调 API）：防判分假阳性与集合管理事故。

- id 唯一、dev/test 不串（hill-climb 串集是 round-1 出过的事故）；
- **空场判分必须为 False**：setup 造完 fixture、agent 还没跑时，grade 若为
  True 说明判分形同虚设；
- 孪生对（test id = dev id + "_t"）预算必须对齐（round-1 教训：预算不一致
  会把方差误读成泛化差异）。
真 case 本身仍只在线跑（real=True 默认跳过）。
"""
import asyncio
import importlib.util
import inspect
from pathlib import Path

from svtagent.evals import GradeContext
from svtagent.trajectory import Diagnostics
from svtagent.types import RunResult

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    path = ROOT / "examples" / "evals" / name / "cases.py"
    spec = importlib.util.spec_from_file_location(f"evals_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEV = _load("real_dev")
TEST = _load("real_test")


def test_ids_unique_within_each_set():
    for mod in (DEV, TEST):
        ids = [c.id for c in mod.CASES]
        assert len(ids) == len(set(ids)), f"{mod.__name__} 有重复 id"


def test_dev_and_test_ids_disjoint():
    dev, test = {c.id for c in DEV.CASES}, {c.id for c in TEST.CASES}
    assert not dev & test, f"dev/test 串 id: {dev & test}"


def test_all_cases_are_real():
    for mod in (DEV, TEST):
        assert all(c.real for c in mod.CASES), f"{mod.__name__} 混入非 real case"


def test_twin_budgets_aligned():
    dev = {c.id: c for c in DEV.CASES}
    for c in TEST.CASES:
        if c.id.endswith("_t") and c.id[:-2] in dev:
            assert c.max_budget_tokens == dev[c.id[:-2]].max_budget_tokens, (
                f"孪生预算不对齐: {c.id}"
            )


def test_large_file_grade_requires_only_the_correct_line_identifier(tmp_path):
    for mod, name, answer in [(DEV, "grep_over_big_file", "L2048"),
                              (TEST, "grep_over_big_file_t", "R1777")]:
        case = next(c for c in mod.CASES if c.id == name)
        assert answer not in case.task
        for text in ("", case.task, answer + "0", answer + " extra", answer + "\n"):
            ctx = GradeContext(None, RunResult(text=text), tmp_path, [], Diagnostics())
            assert case.grade(ctx) is (text.strip() == answer)


def test_grades_fail_on_untouched_workdir(tmp_path):
    for mod in (DEV, TEST):
        for case in mod.CASES:
            workdir = tmp_path / case.id
            workdir.mkdir()
            if case.setup is not None:
                case.setup(workdir)
            ctx = GradeContext(
                agent=None,
                result=RunResult(),
                workdir=workdir,
                trajectory=[],
                diagnostics=Diagnostics(),
            )
            verdict = case.grade(ctx)
            if inspect.isawaitable(verdict):
                async def resolve(pending):
                    return await pending

                verdict = asyncio.run(resolve(verdict))
            assert not verdict, (
                f"{mod.__name__}:{case.id} 空场判分为真——判分器有假阳性"
            )
