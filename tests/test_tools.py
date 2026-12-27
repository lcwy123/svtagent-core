"""工具层测试：schema 生成、内置工具行为、错误回喂。"""
import asyncio
import os
from pathlib import Path

import pytest

from svtagent import ToolError, tool
from svtagent.tools.builtin import MemoryScope, default_tools
from svtagent.types import ToolResultBlock


def run(coro):
    return asyncio.run(coro)


def make_tools(tmp_path: Path):
    return {t.name: t for t in default_tools(workdir=tmp_path, memory_scopes=[MemoryScope(name="memory", path=tmp_path / "mem", label="长期记忆")])}


# ---------------------------------------------------------------- schema 生成


def test_tool_schema_from_annotations():
    @tool(parallel_safe=True, risk="read_only")
    async def sample(path: str, limit: int = 10) -> str:
        """读取样本。

        Args:
            path: 样本路径。
            limit: 数量上限。
        """
        return path

    assert sample.name == "sample"
    assert sample.parallel_safe is True
    assert sample.description == "读取样本。"
    schema = sample.parameters
    assert schema["type"] == "object"
    assert schema["properties"]["path"]["type"] == "string"
    assert schema["properties"]["path"]["description"] == "样本路径。"
    assert schema["properties"]["limit"]["default"] == 10
    assert schema["required"] == ["path"]


def test_tool_annotated_constraints_and_docstring():
    from typing import Annotated

    from pydantic import Field

    calls = []

    @tool
    async def sample(limit: Annotated[int, Field(ge=1, le=5)] = 2) -> str:
        """读取样本。

        Args:
            limit: 数量上限。
        """
        calls.append(limit)
        return str(limit)

    field = sample.parameters["properties"]["limit"]
    assert (field["minimum"], field["maximum"]) == (1, 5)
    assert field["description"] == "数量上限。" and field["default"] == 2
    with pytest.raises(ToolError):
        sample.validate({"limit": 0})
    assert run(sample.run({"limit": 6})).is_error
    assert run(sample.run({})).content == "2"
    assert run(sample.run({"limit": 5})).content == "5"
    assert calls == [2, 5]


def test_tool_bare_decorator():
    @tool
    async def bare(x: int) -> str:
        """加一。"""
        return str(x + 1)

    assert bare.description == "加一。"
    assert run(bare.run({"x": 1})).content == "2"


def test_tool_missing_annotation_raises():
    with pytest.raises(ValueError):

        @tool
        async def bad(x) -> str:
            """无注解。"""
            return str(x)


def test_validate_rejects_bad_args():
    @tool
    async def needs_path(path: str) -> str:
        """需要 path。"""
        return path

    with pytest.raises(ToolError):
        needs_path.validate({"wrong": 1})
    assert needs_path.validate({"path": "a", "extra": 1}) == {"path": "a"}  # 多余参数被忽略


@pytest.mark.parametrize("suspend", [False, True])
def test_typed_tool_keeps_plain_approval_and_nested_arguments(tmp_path, suspend):
    import json
    from datetime import date

    from pydantic import BaseModel, field_validator

    from svtagent import (
        Agent,
        Allow,
        FakeModel,
        Suspend,
        text_response,
        tool_call_response,
    )

    checked, invoked, approvals = [], [], []

    class Item(BaseModel):
        name: str

        @field_validator("name")
        @classmethod
        def record(cls, name):
            checked.append(name)
            return name

    @tool(risk="write")
    def schedule(item: Item, others: list[Item], day: date, count: int = 1):
        invoked.append((item.name, others[0].name, day, count))
        return "ok"

    def approve(t, args):
        approvals.append(args)
        return Suspend() if suspend else Allow()

    payload = {"item": {"name": "a"}, "others": [{"name": "b"}], "day": "2026-01-01"}
    model = FakeModel([tool_call_response(("schedule", payload)), text_response("done")])
    agent = Agent(model, [schedule], workdir=tmp_path, permission_hook=approve)
    result = run(agent.run("schedule"))
    assert len(approvals) == 1 and type(approvals[0]) is dict
    assert approvals[0] == {**payload, "day": date(2026, 1, 1), "count": 1}
    if suspend:
        assert result.stop_reason == "suspended" and not invoked
        snapshot = json.loads(json.dumps(agent.suspend_snapshot()))
        assert snapshot["approval_input"] == {**payload, "count": 1}
        agent = Agent(FakeModel([text_response("done")]), [schedule], workdir=tmp_path)
        agent.restore_from_snapshot(snapshot)
        result = run(agent.resume(Allow()))
    assert result.stop_reason == "end_turn"
    assert invoked == [("a", "b", date(2026, 1, 1), 1)]
    assert checked == ["a", "b"] * (2 if suspend else 1)


def test_tool_preserves_equal_values_with_different_types(tmp_path):
    from svtagent import Agent, Allow, FakeModel, text_response, tool_call_response

    seen = []

    Number = int | float

    @tool
    async def record(value: Number, items: list[Number]):
        seen.append((type(value), type(items[0])))
        return "ok"

    def modify(_, args):
        args["value"] = 1.0
        args["items"][0] = 1.0
        return Allow()

    args = record.validate({"value": 1, "items": [1]})
    modify(record, args)
    assert not run(record.run(args)).is_error
    model = FakeModel([tool_call_response(("record", {"value": 1, "items": [1]})), text_response("done")])
    run(Agent(model, [record], workdir=tmp_path, permission_hook=modify).run("record"))
    assert seen == [(float, float), (float, float)]


def test_tool_rechecks_changed_args_and_rejects_invalid_input(tmp_path):
    from pydantic import BaseModel

    from svtagent import Agent, Allow, FakeModel, text_response, tool_call_response

    calls = []

    class Item(BaseModel):
        name: str

    @tool(risk="write")
    async def record(item: Item, count: int):
        calls.append((item.name, count))
        return "ok"

    def adjust(t, args):
        args["item"]["name"] = "changed"
        args["count"] = 2
        return Allow()

    model = FakeModel([
        tool_call_response(("record", {"item": {}, "count": 1})),
        tool_call_response(("record", {"item": {"name": "original"}, "count": 1})),
        text_response("done"),
    ])
    agent = Agent(model, [record], workdir=tmp_path, permission_hook=adjust)
    assert run(agent.run("record")).stop_reason == "end_turn"
    assert model.calls[1]["messages"][-1].blocks[0].is_error
    assert calls == [("changed", 2)]


# ---------------------------------------------------------------- 内置工具


def test_read_file_line_numbers(tmp_path):
    tools = make_tools(tmp_path)
    (tmp_path / "a.txt").write_text("第一行\n第二行\n第三行\n第四行\n第五行\n", encoding="utf-8")

    r = run(tools["read_file"].run({"path": "a.txt"}))
    assert not r.is_error
    assert "     1\t第一行" in r.content

    r2 = run(tools["read_file"].run({"path": "a.txt", "offset": 2, "limit": 2}))
    assert "第三行" in r2.content and "第一行" not in r2.content
    assert "还有" in r2.content  # 截断提示


def test_read_file_missing(tmp_path):
    r = run(make_tools(tmp_path)["read_file"].run({"path": "ghost.txt"}))
    assert r.is_error and "不存在" in r.content


def test_write_then_edit(tmp_path):
    tools = make_tools(tmp_path)
    r = run(tools["write_file"].run({"path": "sub/x.txt", "content": "hello world"}))
    assert not r.is_error
    assert (tmp_path / "sub" / "x.txt").read_text(encoding="utf-8") == "hello world"

    r2 = run(tools["edit_file"].run({"path": "sub/x.txt", "old_string": "world", "new_string": "svt"}))
    assert not r2.is_error
    assert (tmp_path / "sub" / "x.txt").read_text(encoding="utf-8") == "hello svt"
    assert r2.display and "-hello world" in r2.display  # display 是 diff


def test_edit_requires_unique_match(tmp_path):
    tools = make_tools(tmp_path)
    f = tmp_path / "dup.txt"
    f.write_text("dup\ndup\n", encoding="utf-8")
    e = tools["edit_file"]

    r = run(e.run({"path": "dup.txt", "old_string": "dup", "new_string": "x"}))
    assert r.is_error and "2 次" in r.content

    r2 = run(e.run({"path": "dup.txt", "old_string": "dup", "new_string": "x", "replace_all": True}))
    assert not r2.is_error
    assert f.read_text(encoding="utf-8") == "x\nx\n"

    r3 = run(e.run({"path": "dup.txt", "old_string": "not-there", "new_string": "x"}))
    assert r3.is_error and "未在文件中找到" in r3.content


@pytest.mark.parametrize("replace_all", [False, True])
def test_edit_empty_match_preserves_nonempty_file(tmp_path, replace_all):
    edit = make_tools(tmp_path)["edit_file"]
    target = tmp_path / "note.txt"
    original = "甲 乙\r\n".encode()
    target.write_bytes(original)
    args = {"path": target.name, "old_string": "", "new_string": "X", "replace_all": replace_all}
    result = run(edit.run(args))
    assert target.read_bytes() == original
    assert result.is_error and "不得为空" in result.content
    assert "replace_all" not in result.content

    assert not run(edit.run({**args, "old_string": " "})).is_error
    assert target.read_bytes() == "甲X乙\r\n".encode()
    target.write_bytes(b"")
    assert not run(edit.run(args)).is_error
    assert target.read_bytes() == b"X"


def test_glob(tmp_path):
    tools = make_tools(tmp_path)
    (tmp_path / "a.py").write_text("x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.py").write_text("y")
    (tmp_path / "c.txt").write_text("z")

    r = run(tools["glob"].run({"pattern": "**/*.py"}))
    assert "a.py" in r.content and "b.py" in r.content and "c.txt" not in r.content


def test_bash(tmp_path):
    tools = make_tools(tmp_path)

    r = run(tools["bash"].run({"command": "echo hello"}))
    assert not r.is_error and "hello" in r.content

    # 子 shell 退出码：非零 → is_error，且不影响常驻会话
    r2 = run(tools["bash"].run({"command": "sh -c 'exit 3'"}))
    assert r2.is_error and "exit code: 3" in r2.content

    r3 = run(tools["bash"].run({"command": "echo out; echo err 1>&2"}))
    assert "[stderr]" in r3.content and "err" in r3.content

    r4 = run(tools["bash"].run({"command": "pwd", "cwd": str(tmp_path)}))
    assert str(tmp_path) in r4.content


def test_memory_roundtrip(tmp_path):
    tools = make_tools(tmp_path)

    run(tools["memory_write"].run({"name": "偏好", "content": "用户喜欢简洁回复"}))
    assert (tmp_path / "mem" / "偏好.md").exists()

    r = run(tools["memory_read"].run({"name": "偏好"}))
    assert "用户喜欢简洁回复" in r.content

    lst = run(tools["memory_list"].run({}))
    assert "偏好" in lst.content

    r2 = run(tools["memory_write"].run({"name": "偏好", "content": "覆盖后的内容"}))
    assert not r2.is_error
    r3 = run(tools["memory_read"].run({"name": "偏好"}))
    assert "覆盖后的内容" in r3.content


def test_memory_rejects_path_traversal(tmp_path):
    tools = make_tools(tmp_path)
    for bad in ("../evil", "a/b", "a\\b", "..", ".hidden"):
        r = run(tools["memory_write"].run({"name": bad, "content": "x"}))
        assert r.is_error and "非法记忆名" in r.content, bad


def test_write_confined_to_workdir(tmp_path):
    tools = make_tools(tmp_path)
    outside = tmp_path.parent / "svt_outside_probe.txt"

    r = run(tools["write_file"].run({"path": str(outside), "content": "x"}))
    assert r.is_error and "工作目录之外" in r.content
    assert not outside.exists()

    r2 = run(tools["edit_file"].run({"path": str(outside), "old_string": "a", "new_string": "b"}))
    assert r2.is_error and ("工作目录之外" in r2.content or "不存在" in r2.content)


def test_read_file_io_runs_off_event_loop(tmp_path, monkeypatch):
    """磁盘 IO 放线程执行：不阻塞事件循环，parallel_safe 批次才能真并行。"""
    import threading

    f = tmp_path / "a.txt"
    f.write_text("内容", encoding="utf-8")
    real = os.open
    seen = []

    def rec(path, flags, mode=0o777, **kw):
        seen.append(threading.get_ident())
        return real(path, flags, mode, **kw)

    monkeypatch.setattr(os, "open", rec)
    # 读本体走 FileIO（C 层直接 read()，不经 os.read 模块函数）；_read 整体
    # （含 os.open）都在 to_thread 工作线程执行，以 open 的线程归属作证

    from svtagent.tools.builtin.fs import read_file_tool

    tool = read_file_tool(tmp_path)
    res = asyncio.run(tool.run({"path": "a.txt"}))
    assert res.is_error is False
    assert seen and all(t != threading.get_ident() for t in seen)  # 主线程=事件循环线程


def test_web_search_sync_backend_runs_off_event_loop(monkeypatch):
    """同步搜索后端（阻塞 urlopen）放线程；同步壳返回协程的写法仍被 await。"""

    from svtagent.tools.builtin.search import web_search_tool

    def sync_backend(query, limit):
        return [{"title": "t", "url": "https://x", "snippet": "s"}]

    tool = web_search_tool(backend=sync_backend)
    res = asyncio.run(tool.run({"query": "测试"}))
    assert res.is_error is False
    assert "测试" in res.content


def test_web_search_async_backend_still_supported():
    from svtagent.tools.builtin.search import web_search_tool

    async def async_backend(query, limit):
        return [{"title": "t", "url": "https://x", "snippet": ""}]

    tool = web_search_tool(backend=async_backend)
    res = asyncio.run(tool.run({"query": "q"}))
    assert res.is_error is False


# ---------------------------------------------------------------- A-3 / A-4 / A-6 / A-7

@pytest.mark.parametrize("confined", [False, True])
def test_read_file_empty_window_closes_fd(tmp_path, monkeypatch, confined):
    from svtagent.tools.builtin.fs import read_file_tool

    path = tmp_path / "empty-window.txt"
    path.write_bytes(b"text")
    read = read_file_tool(tmp_path, confine_reads=confined)
    opened = []
    original_open = os.open

    def track_open(file, *args, **kwargs):
        fd = original_open(file, *args, **kwargs)
        if Path(file).name == path.name:
            opened.append(fd)
        return fd

    monkeypatch.setattr(os, "open", track_open)
    for limit in (0, -1):
        result = run(read.run({"path": path.name, "limit": limit}))
        assert not result.is_error and "无内容" in result.content
        with pytest.raises(OSError):
            os.fstat(opened.pop())


@pytest.mark.parametrize("step", ["write", "replace"])
def test_atomic_write_failure_keeps_original_only(tmp_path, monkeypatch, step):
    from svtagent.tools.builtin.fs import atomic_write_confined

    target = tmp_path / "sample"
    target.write_bytes(b"original")
    other = tmp_path / ".unrelated.tmp"
    other.write_bytes(b"keep")

    def fail(*args, **kwargs):
        raise OSError(f"{step} failed")

    with monkeypatch.context() as fault:
        if step == "replace":
            fault.setattr(os, "replace", fail)
        else:
            # 保持入参合法，在临时文件真正打开后模拟磁盘写入失败。
            open_stream = Path.open if os.name == "nt" else os.fdopen

            def broken_stream(*args, **kwargs):
                stream = open_stream(*args, **kwargs)
                fault.setattr(stream, "write", fail)
                return stream

            if os.name == "nt":
                fault.setattr(Path, "open", broken_stream)
            else:
                fault.setattr(os, "fdopen", broken_stream)
        with pytest.raises(OSError, match=f"{step} failed"):
            atomic_write_confined(tmp_path, target.name, b"new")
    assert target.read_bytes() == b"original"
    assert other.read_bytes() == b"keep"
    assert set(tmp_path.iterdir()) == {target, other}


def test_read_file_window_cap_errors_cleanly(tmp_path):
    """窗口凑齐前扫描量超 2MB → 报「文件过大」并给分段读取指引（A-3）。"""
    wd = tmp_path / "wd"
    wd.mkdir()
    line = "x" * 700_000
    (wd / "wide.txt").write_text("\n".join([line] * 4), encoding="utf-8")
    tools = {t.name: t for t in default_tools(wd, confine_reads=True)}
    r = asyncio.run(tools["read_file"].run({"path": "wide.txt", "limit": 2000}))
    assert r.is_error and "文件过大" in r.content and "limit" in r.content
    assert "grep" not in r.content
    # 小窗口照常可读：前两行恰好凑齐窗口，不误伤
    r2 = asyncio.run(tools["read_file"].run({"path": "wide.txt", "limit": 2}))
    assert not r2.is_error and "1\t" in r2.content and "2\t" in r2.content


def test_read_file_huge_file_streams_small_window(tmp_path):
    """200MB 文件 limit=10：只保留窗口行，读取过程不整体进内存（A-3）。
    在子进程里测 ru_maxrss 的**读取前后增量**——绝对峰值阈值会测到
    环境基线：GH runner 上 venv 子进程导入 svtagent 即 ~405MB（本地/容器
    导入基线 ~26MB），三轮 CI 里修扫描前后数字几乎不动（408/405/405）
    即此。增量才反映读取行为：readlines 式回归会 +200MB 以上，流式/
    早退增量是个位数 MB。"""
    import subprocess
    import sys
    import textwrap

    wd = tmp_path / "wd"
    wd.mkdir()
    big = wd / "big.txt"
    with open(big, "wb") as f:
        line = b"0123456789" * 19 + b"\n"   # 200B/行（含换行）× 100 万行 ≈ 200MB
        f.writelines(line for _ in range(1_000_000))
    code = textwrap.dedent("""
        import asyncio, platform, resource, sys
        from pathlib import Path
        from svtagent.tools.builtin.fs import read_file_tool

        def _mb():
            # macOS 报字节、Linux 报 KB；统一换算成 MB
            raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return raw / 1e6 if platform.system() == "Darwin" else raw / 1e3

        t = read_file_tool(Path(sys.argv[1]), confine_reads=True)
        base = _mb()   # 导入基线（环境差异大，只作增量参照）
        r = asyncio.run(t.run({"path": "big.txt", "limit": 10}))
        assert not r.is_error, r.content[:200]
        after = _mb()
        print(f"BASE_MB={base:.0f} AFTER_MB={after:.0f} DELTA_MB={after - base:.0f}")
    """)
    out = subprocess.run([sys.executable, "-c", textwrap.dedent(code), str(wd)],
                         capture_output=True, text=True, timeout=180, check=True)
    metric = out.stdout.strip().splitlines()[-1]
    delta_mb = float(metric.split("DELTA_MB=")[-1])
    big.unlink()
    assert delta_mb < 50, (
        f"读取增量 {delta_mb:.0f}MB——大文件被整体读入了（{metric}）")


def test_edit_file_rejects_fifo_fast(tmp_path):
    """edit_file 对 FIFO 快速拒绝（O_NONBLOCK + fstat），不挂住线程（A-4）。"""
    import os as _os

    wd = tmp_path / "wd"
    wd.mkdir()
    fifo = wd / "pipe"
    _os.mkfifo(fifo)
    tools = {t.name: t for t in default_tools(wd, confine_reads=True)}

    async def go():
        return await asyncio.wait_for(
            tools["edit_file"].run({"path": "pipe", "old_string": "a", "new_string": "b"}),
            timeout=2)

    r = asyncio.run(go())
    assert r.is_error


def test_bash_result_keeps_tail_for_model(tmp_path):
    """结果截断保留首尾（A-6）：测试失败的汇总（尾部）对模型可见。
    走 Agent 全链路——截断发生在 agent._run_tool，直接调 Tool.run 看不到。"""
    from svtagent import Agent, FakeModel, text_response, tool_call_response

    wd = tmp_path / "wd"
    wd.mkdir()
    tools = default_tools(wd)
    cmd = "for i in $(seq 1 4000); do echo line-$i; done; echo FAILED-AT-END"
    model = FakeModel([tool_call_response(("bash", {"command": cmd, "timeout": 30})),
                       text_response("done")])
    agent = Agent(model, tools=tools, workdir=wd, permission_mode="allow_all")
    got = []
    agent.on("tool_result", lambda ev: got.append(ev.data))
    asyncio.run(agent.run("跑测试"))
    res = got[0].get("result")
    content = res.content if hasattr(res, "content") else str((res or {}).get("content"))
    assert "FAILED-AT-END" in content, "尾部被整体截掉，模型看不到汇总"
    assert "中段省略" in content
    assert len(content) < 40_000        # 仍在 result_limit 量级


def test_edit_file_preserves_crlf(tmp_path):
    """CRLF 文件编辑后行尾保持（A-7）：改一个词不重写整个文件的行尾。"""
    wd = tmp_path / "wd"
    wd.mkdir()
    f = wd / "crlf.bat"
    f.write_bytes(b"@echo off\r\necho one\r\necho two\r\n")
    tools = {t.name: t for t in default_tools(wd)}
    r = asyncio.run(tools["edit_file"].run(
        {"path": "crlf.bat", "old_string": "echo one", "new_string": "echo ONE"}))
    assert not r.is_error, r.content
    data = f.read_bytes()
    assert data.count(b"\r\n") == 3 and b"echo ONE\r\n" in data


def test_edit_file_preserves_cr_only(tmp_path):
    """CR-only 文件：old_string 按文件的行尾参与匹配，写回仍是 CR。"""
    wd = tmp_path / "wd"
    wd.mkdir()
    f = wd / "classic.txt"
    f.write_bytes(b"line one\rline two\rline three\r")
    tools = {t.name: t for t in default_tools(wd)}
    r = asyncio.run(tools["edit_file"].run(
        {"path": "classic.txt", "old_string": "line two", "new_string": "line TWO"}))
    assert not r.is_error, r.content
    data = f.read_bytes()
    assert b"\n" not in data
    assert b"line TWO\r" in data and data.count(b"\r") == 3


def test_edit_file_mixed_eol_only_target_changes(tmp_path):
    """混合行尾文件：除目标片段外字节原样不动（A-7）。"""
    wd = tmp_path / "wd"
    wd.mkdir()
    raw = b"aaa\r\nbbb\nccc\r\nddd"
    f = wd / "mixed.txt"
    f.write_bytes(raw)
    tools = {t.name: t for t in default_tools(wd)}
    r = asyncio.run(tools["edit_file"].run(
        {"path": "mixed.txt", "old_string": "bbb", "new_string": "BBB"}))
    assert not r.is_error, r.content
    assert f.read_bytes() == raw.replace(b"bbb", b"BBB")


# ---------------------------------------------------------------- B-9：risk 默认

def test_tool_default_risk_is_dangerous():
    """未声明 risk = dangerous（B-9 / 决策 D2）：自定义工具副作用未知，
    default 模式下先询问——不再静默拿到内置写工具的免检待遇。"""
    from svtagent import tool as _tool

    @_tool(name="no_risk_declared")
    async def no_risk_declared(x: str) -> str:
        """未声明 risk 的自定义工具。"""
        return x

    assert no_risk_declared.risk == "dangerous"


def test_builtin_write_tools_are_write():
    """内置写工具显式声明 write（B-9）：默认值收紧后不得连带变更。"""
    import tempfile

    from svtagent import default_tools

    wd = Path(tempfile.mkdtemp())
    risks = {t.name: t.risk for t in default_tools(wd)}
    assert risks["write_file"] == "write"
    assert risks["edit_file"] == "write"
    assert risks["todo_write"] == "write"
    assert risks["memory_write"] == "write"
    assert risks["read_file"] == "read_only"
    assert risks["bash"] == "dangerous"


def test_default_mode_asks_for_undeclared_custom_tool(tmp_path):
    """default 模式 + 无 ask_handler：未声明 risk 的自定义工具被拒（视为
    Ask，Ask 无处理器即拒绝）——此前 risk 默认 write 直接免审批执行。"""
    import asyncio

    from svtagent import Agent, FakeModel, text_response, tool_call_response
    from svtagent.tools.base import tool as _tool

    @_tool(name="drop_table")
    async def drop_table(x: str) -> str:
        """危险自定义工具（未声明 risk）。"""
        return f"dropped {x}"

    model = FakeModel([tool_call_response(("drop_table", {"x": "orders"})),
                       text_response("done")])
    agent = Agent(model, tools=[drop_table], workdir=str(tmp_path),
                  permission_mode="default")
    r = asyncio.run(agent.run("删表"))
    assert r.text == "done"
    tr = next(b for m in agent.messages for b in m.blocks
              if isinstance(b, ToolResultBlock) and b.call_id)
    assert tr.is_error and "拒绝" in tr.content


def test_builtin_names_match_default_registry(tmp_path):
    from svtagent.tools.builtin import builtin_tool_names

    actual = [tool.name for tool in default_tools(tmp_path)]
    assert len(set(actual)) == len(actual)
    assert sorted(actual) == sorted(builtin_tool_names())


def test_blocking_tool_timeout_keeps_event_loop_responsive(tmp_path):
    import threading

    from svtagent import Agent, FakeModel, text_response, tool_call_response

    release = threading.Event()
    finished = threading.Event()

    @tool(timeout=0.05)
    def blocking():
        release.wait(1)
        finished.set()
        return "late"

    async def scenario():
        model = FakeModel([tool_call_response(("blocking", {})), text_response("done")])
        agent = Agent(model, [blocking], workdir=tmp_path, permission_mode="allow_all")
        try:
            await agent.run("go")
            block = agent.messages[2].blocks[0]
            assert not finished.is_set()
            assert isinstance(block, ToolResultBlock)
            assert block.is_error and block.execution == "unknown"
            assert "超时" in block.content and "已中止" not in block.content
        finally:
            release.set()

    run(scenario())
    assert finished.is_set()


@pytest.mark.parametrize("limit", [0, 1, 10, 35, 50, 200, 600, 601, 5000])
def test_tool_output_bound_includes_marker(tmp_path, limit):
    from svtagent import Agent, FakeModel, text_response, tool_call_response

    @tool(result_limit=limit)
    def big():
        return "头" + "文" * 4998 + "尾"

    model = FakeModel([tool_call_response(("big", {})), text_response("ok")])
    agent = Agent(model, [big], workdir=tmp_path, permission_mode="allow_all")
    results = []
    agent.on("tool_result", lambda event: results.append(event.data["result"]))
    run(agent.run("go"))
    result = results[0]
    assert len(result.content) <= limit
    assert result.truncated == (limit < 5000)
    saved = agent.messages[2].blocks[0]
    assert isinstance(saved, ToolResultBlock) and saved.content == result.content
    if limit >= 50:
        assert result.content.startswith("头") and result.content.endswith("尾")
    if result.marker_span:
        start, end = result.marker_span
        assert 0 <= start < end <= limit


@pytest.mark.parametrize("limit", [10, 1000])
def test_stall_compares_visible_results_and_bounds_reminders(tmp_path, limit):
    from svtagent import Agent, FakeModel, text_response, tool_call_response

    calls = []

    @tool(result_limit=limit)
    def ping():
        calls.append(1)
        return "A" * 2000 + str(len(calls)) + "B" * 2000

    model = FakeModel([tool_call_response(("ping", {})) for _ in range(6)] + [text_response("ok")])
    agent = Agent(model, [ping], workdir=tmp_path, permission_mode="allow_all")
    results = []
    agent.on("tool_result", lambda ev: results.append(ev.data["result"]))
    run(agent.run("go"))
    assert len(calls) == 4
    assert all(len(r.content) <= limit for r in results)
    assert "重复" in results[2].content or "system-reminder" in results[2].content
    assert results[4].is_error and "熔断" in results[4].content
