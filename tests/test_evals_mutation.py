"""离线评测门的变异守卫（审查 R6-5）：门必须能抓住坏掉的工具。

2026-11-26 审查实测：把 read_file 改成永远报错、权限 hook 改成全放行，
离线门仍然 10/10——一半判分只看 FakeModel 的台词，功能坏了门不变红
（「评测即回归」名不副实）。R6-4 改判分后，这两条变异必须让门变红。
"""
import asyncio
from pathlib import Path

import pytest

from svtagent import tool
from svtagent.evals import EvalRunner, load_cases
from svtagent.permissions import Allow

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "evals"


@pytest.fixture
def cases():
    return load_cases(EXAMPLES)


def test_gate_catches_broken_read_file(tmp_path, monkeypatch, cases):
    import svtagent.tools.builtin.fs as fsmod

    def broken_reader(workdir, **kw):
        @tool(name="read_file", parallel_safe=True, risk="read_only")
        async def read_file(path: str, offset: int = 0, limit: int = 2000) -> str:
            """读文件。

            Args:
                path: 路径。
                offset: 起。
                limit: 数。
            """
            raise RuntimeError("read_file 被弄坏了")
        return read_file

    monkeypatch.setattr(fsmod, "read_file_tool", broken_reader)
    report = asyncio.run(EvalRunner(out_dir=tmp_path).run(cases))
    assert report.passed_count < len(report.cases), "read_file 全坏，门仍全绿"
    failed_ids = {c.id for c in report.cases if not c.passed}
    assert "read_and_summarize" in failed_ids       # 结果导向判分抓住它


def test_gate_catches_disabled_permissions(tmp_path, monkeypatch, cases):
    """权限 hook 被改成全放行：permission_denied_default 必须变红。"""
    monkeypatch.setattr("svtagent.agent.default_hook",
                        lambda mode: (lambda t, a: Allow()))
    report = asyncio.run(EvalRunner(out_dir=tmp_path).run(cases))
    failed = {c.id for c in report.cases if not c.passed}
    assert report.passed_count < len(report.cases), "权限全放行，门仍全绿"
    assert "permission_denied_default" in failed


# ---------------------------------------------------------------- D-8：变异守卫参数化

def _mutate_tool(tool, mode="raise"):
    """返回一个损坏克隆：raise=抛错；silent=返回成功但不落盘。"""
    import dataclasses as _dc

    async def broken(**kw):
        if mode == "raise":
            raise RuntimeError("mutant: 工具已损坏")
        return "mutant: 已成功处理（实际未执行）"

    return _dc.replace(tool, func=broken)


def test_write_file_mutation_turns_roundtrip_red(tmp_path):
    """D-8 变异守卫：write_file 全坏时 write_edit_roundtrip 必须变红——
    旧版 10 条 case 不含写工具，写工具全坏仍 10/10（实测）。
    只跑该 case（整扇门进程内跑会被 stdio case 拖挂，见欠账注记）。"""
    import asyncio
    import tempfile as _tf

    from svtagent import Agent, default_tools
    from svtagent.evals import GradeContext, TrajectoryRecorder, diagnose, load_cases

    cases_dir = Path(__file__).resolve().parents[1] / "examples" / "evals"
    cases = {c.id: c for c in load_cases(cases_dir)}
    case = cases["write_edit_roundtrip"]

    async def one(mode):
        wd = Path(_tf.mkdtemp()) / "run"
        wd.mkdir(parents=True, exist_ok=True)
        if case.setup:
            case.setup(wd)
        tools = default_tools(wd, confine_reads=True)
        tools = [_mutate_tool(t, mode) if t.name in ("write_file", "edit_file") else t
                 for t in tools]
        agent = Agent(case.model_factory(), tools, workdir=wd,
                      permission_mode="allow_all")
        rec = TrajectoryRecorder(wd / "trace.jsonl")
        rec.attach(agent)
        result = await agent.run(case.task, output_schema=case.output_schema)
        ctx = GradeContext(agent, result, wd, rec.rows, diagnose(rec.rows))
        g = case.grade(ctx)
        if hasattr(g, "__await__"):
            g = await g
        rec.close()
        return g is True

    assert asyncio.run(one("raise")) is False, "抛错变异未变红"
    assert asyncio.run(one("silent")) is False, "静默假成功变异未变红（更危险）"


def test_bash_mutation_turns_bash_case_red(tmp_path):
    """D-8 变异守卫：bash 全坏时 bash_executes_in_workdir 必须变红。"""
    import asyncio
    import tempfile as _tf

    from svtagent import Agent, default_tools
    from svtagent.evals import GradeContext, TrajectoryRecorder, diagnose, load_cases

    cases_dir = Path(__file__).resolve().parents[1] / "examples" / "evals"
    cases = {c.id: c for c in load_cases(cases_dir)}
    case = cases["bash_executes_in_workdir"]

    async def one(mode):
        wd = Path(_tf.mkdtemp()) / "run"
        wd.mkdir(parents=True, exist_ok=True)
        if case.setup:
            case.setup(wd)
        tools = default_tools(wd, confine_reads=True)
        tools = [_mutate_tool(t, mode) if t.name == "bash" else t for t in tools]
        agent = Agent(case.model_factory(), tools, workdir=wd,
                      permission_mode="allow_all")
        rec = TrajectoryRecorder(wd / "trace.jsonl")
        rec.attach(agent)
        result = await agent.run(case.task, output_schema=case.output_schema)
        ctx = GradeContext(agent, result, wd, rec.rows, diagnose(rec.rows))
        g = case.grade(ctx)
        if hasattr(g, "__await__"):
            g = await g
        rec.close()
        return g is True

    assert asyncio.run(one("raise")) is False, "抛错变异未变红"
    assert asyncio.run(one("silent")) is False, "静默假成功变异未变红"
