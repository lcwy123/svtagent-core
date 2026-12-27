"""CLI 会话列表、事件渲染与脚本模型交互测试。"""
import json
import os

import pytest

from svtagent.cli import list_sessions, render_event
from svtagent.events import Event
from svtagent.types import RunResult, ToolResult, Usage


@pytest.mark.parametrize("api", ["responses", "chat", "messages"])
def test_cli_selects_protocol_independently_of_model(monkeypatch, api):
    from svtagent.cli import _build_model, _parse_args
    from svtagent.model.anthropic import AnthropicModel
    from svtagent.model.openai_compat import OpenAICompatModel

    monkeypatch.setattr("openai.AsyncOpenAI", dict)
    monkeypatch.setattr("anthropic.AsyncAnthropic", dict)
    for field in ("API", "MODEL", "BASE_URL", "API_KEY"):
        monkeypatch.setenv(f"SVTAGENT_{field}", "unused")
    args = _parse_args(["--api", api, "--base-url", "https://example.org/v1",
                        "--model", "any-model", "--api-key", "test-key"])
    model = _build_model(args)
    assert isinstance(model, AnthropicModel if api == "messages" else OpenAICompatModel)
    assert model.api == api and model.model == "any-model"
    assert model.client["api_key"] == "test-key"
    assert model.client["base_url"] == "https://example.org/v1"
    if api == "messages":
        assert model.thinking is None
    else:
        assert model.reasoning_effort is None


def test_cli_resolves_each_field_by_precedence(monkeypatch):
    from svtagent.cli import _build_model, _parse_args

    monkeypatch.setattr("openai.AsyncOpenAI", dict)
    args = _parse_args(["--model", "cli-model"])
    args._shell_keys = {"SVTAGENT_API_KEY"}
    monkeypatch.setenv("SVTAGENT_API_KEY", "shell-key")
    monkeypatch.setenv("SVTAGENT_BASE_URL", "https://global.invalid/v1")
    monkeypatch.setenv("SVTAGENT_API", "messages")
    project = {"SVTAGENT_API": "chat", "SVTAGENT_API_KEY": "project-key",
               "SVTAGENT_MODEL": "project-model"}
    model = _build_model(args, project)
    assert model.api == "chat" and model.model == "cli-model"
    assert model.client["api_key"] == "shell-key"
    assert model.client["base_url"] == "https://global.invalid/v1"


@pytest.mark.parametrize("missing", ["API", "MODEL", "BASE_URL", "API_KEY"])
def test_model_requires_all_four_settings(monkeypatch, missing):
    from svtagent import create_model

    for field, value in {"API": "chat", "MODEL": "m", "BASE_URL": "https://example.org",
                         "API_KEY": "key"}.items():
        monkeypatch.setenv(f"SVTAGENT_{field}", value)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://other.invalid")
    monkeypatch.setenv(f"SVTAGENT_{missing}", "  ")
    with pytest.raises(ValueError, match=f"SVTAGENT_{missing}"):
        create_model()


def test_cli_rejects_unknown_protocol_and_provider(monkeypatch):
    from svtagent.cli import _build_model, _parse_args

    for args in (["--api", "invalid"], ["--provider", "openai"]):
        with pytest.raises(SystemExit) as exc:
            _parse_args(args)
        assert exc.value.code == 2
    monkeypatch.setenv("SVTAGENT_API", "unknown")
    with pytest.raises(ValueError, match="responses、chat、messages"):
        _build_model(_parse_args(["--model", "m", "--base-url", "https://example.org",
                                  "--api-key", "test"]))


def test_list_sessions_orders_new_first_and_previews(tmp_path):
    old = tmp_path / "20260101-000000-0001.jsonl"
    new = tmp_path / "20260102-000000-0002.jsonl"
    old.write_text(json.dumps({"role": "user", "content": "帮我查天气"}, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    new.write_text(json.dumps({
        "role": "user",
        "content": [{"type": "text", "text": "读一下这个文件然后总结要点"}, {"type": "tool_use", "id": "x", "name": "read_file", "input": {}}],
    }, ensure_ascii=False) + "\n", encoding="utf-8")
    os.utime(old, (1000, 1000))
    os.utime(new, (2000, 2000))

    rows = list_sessions(tmp_path)
    assert [r[0] for r in rows] == [new.stem, old.stem]  # 新→旧
    assert "帮我查天气" in rows[1][1]
    assert "读一下这个文件" in rows[0][1]  # 块状 content 取 text 块

    assert list_sessions(tmp_path / "不存在") == []


def test_render_model_retry_distinguishes_source(capsys):
    render_event(Event("model_retry", {
        "attempt": 1, "max_retries": 4, "delay": 7.0,
        "error": "RateLimitError: x", "via": "retry_after",
    }))
    assert "按服务端指示" in capsys.readouterr().out

    render_event(Event("model_retry", {
        "attempt": 2, "max_retries": 4, "delay": 1.5,
        "error": "InternalServerError: x", "via": "backoff",
    }))
    assert "指数退避" in capsys.readouterr().out


def test_render_run_end_shows_cache_hits(capsys):
    render_event(Event("run_end", {"result": RunResult(
        text="ok", turns=2,
        usage=Usage(1200, 80, cache_read_tokens=980),
    )}))
    out = capsys.readouterr().out
    assert "缓存命中 980" in out and "1200" in out


def test_render_subagent_events_prefixed(capsys):
    render_event(Event("subagent_event", {"name": "task", "event": Event("run_start", {})}))
    render_event(Event("subagent_event", {
        "name": "task",
        "event": Event("tool_call", {"name": "grep", "input": {"pattern": "x"}, "call_id": "c1"}),
    }))
    render_event(Event("subagent_event", {
        "name": "task",
        "event": Event("tool_result", {"result": ToolResult("c1", "找到 3 处")}),
    }))
    out = capsys.readouterr().out
    assert "[task] 子任务开始" in out
    assert "[task]" in out and "grep" in out
    assert "找到 3 处" in out


def test_attach_renderer_wires_previously_silent_events(capsys):
    """回归：渲染分支必须真的接到总线上（model_retry / subagent_event /
    run_suspended 曾因漏订阅而在真实 CLI 里静默，尽管渲染函数本身有测试）。"""
    from svtagent.cli import attach_renderer
    from svtagent.events import EventBus

    bus = EventBus()
    attach_renderer(bus)  # 与 agent.on 同签名，可直接挂总线验证接线
    bus.emit("model_retry", attempt=1, max_retries=4, delay=1.5,
             error="RateLimitError: x", via="backoff")
    bus.emit("subagent_event", name="task", event=Event("run_start", {}))
    bus.emit("run_suspended", call_id="c1", tool="bash", input={}, reason="需人工审批")
    bus.emit("turn_end", turn=1, usage=Usage())  # 渲染器无此分支：不渲染也不报错
    out = capsys.readouterr().out
    assert "指数退避" in out
    assert "[task] 子任务开始" in out
    assert "已挂起待审批" in out


# ---- 脚本可用性：无 stdin 时 Ask 按拒绝处理（不再异常穿透崩掉整个 run）----


def test_cli_ask_eof_denies_gracefully(monkeypatch):
    import asyncio

    from svtagent.cli import cli_ask
    from svtagent.tools.base import tool

    @tool(parallel_safe=True, risk="read_only")
    async def probe() -> str:
        """探针。"""
        return "ok"

    def no_stdin(prompt=""):
        raise EOFError  # 模拟 -p 管道模式：没有 stdin 可读

    monkeypatch.setattr("builtins.input", no_stdin)
    assert asyncio.run(cli_ask(probe, {})) is False


# ---- --yolo 与 --allow/--deny 同用的冲突提示 ----


def test_rule_conflict_warning_only_when_both_present():
    from svtagent.cli import _parse_args, _rule_conflict_warning

    args = _parse_args(["--yolo", "--allow", "bash"])
    assert _rule_conflict_warning(args) is not None
    args = _parse_args(["--yolo", "--deny", "bash"])
    assert _rule_conflict_warning(args) is not None
    assert _rule_conflict_warning(_parse_args(["--yolo"])) is None
    assert _rule_conflict_warning(_parse_args(["--allow", "bash"])) is None


@pytest.mark.parametrize(("options", "calls", "asks"), [
    (["--yolo"], 1, 0),
    (["--allow", "counter"], 1, 0),
    (["--deny", "counter"], 0, 0),
    (["--yolo", "--allow", "counter"], 1, 0),
    (["--yolo", "--deny", "counter", "--allow", "*"], 0, 0),
    (["--yolo", "--allow", "unrelated"], 0, 1),
])
def test_cli_rule_priority_matches_warning(tmp_path, monkeypatch, capsys, options, calls, asks):
    from svtagent import Agent, FakeModel, cli, text_response, tool, tool_call_response

    seen = []

    @tool(risk="dangerous")
    async def counter() -> str:
        seen.append("call")
        return "ok"

    async def decline(*args):
        seen.append("ask")
        return False

    model = FakeModel([tool_call_response(("counter", {})), text_response("done")])
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(cli, "_build_model", lambda *args: model)
    monkeypatch.setattr(cli, "cli_ask", decline)
    def counter_agent(model, **options):
        return Agent(model, tools=[counter], **options)

    monkeypatch.setattr(cli, "Agent", counter_agent)
    cli.main(["--workdir", str(tmp_path), *options, "-p", "job"])
    assert seen.count("call") == calls and seen.count("ask") == asks
    stderr = capsys.readouterr().err
    if "--yolo" in options and len(options) > 1:
        assert "--yolo 不生效" in stderr and "default" in stderr
    else:
        assert not stderr


def test_cli_trace_directory_warns_once_and_does_not_retain_rows(tmp_path, monkeypatch, caplog):
    from svtagent import FakeModel, cli, text_response, trajectory

    created = []
    original = trajectory.TrajectoryRecorder

    def capture(*args, **kwargs):
        recorder = original(*args, **kwargs)
        created.append(recorder)
        return recorder

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(trajectory, "TrajectoryRecorder", capture)
    monkeypatch.setattr(cli, "_build_model", lambda *args: FakeModel([text_response("done")]))
    cli.main(["--workdir", str(tmp_path), "--trace", str(tmp_path), "-p", "job"])
    assert caplog.text.count("轨迹写入失败") == 1
    assert created[0].error and not created[0].rows


@pytest.mark.parametrize("content", ["{", "[]", '{"mcpServers": ["invalid"]}'])
def test_mcp_config_error_closes_model_without_running(tmp_path, monkeypatch, content):
    from svtagent import FakeModel, cli

    cfg = tmp_path / "mcp.json"
    cfg.write_text(content, encoding="utf-8")
    model = FakeModel([], closable=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(cli, "_build_model", lambda *args: model)
    with pytest.raises(SystemExit, match="--mcp-config"):
        cli.main(["--workdir", str(tmp_path), "--mcp-config", str(cfg), "-p", "job"])
    assert model.closed and not model.calls


def test_mcp_connect_cancel_closes_model_and_recorder(tmp_path, monkeypatch):
    import asyncio

    from svtagent import FakeModel, cli, trajectory

    model = FakeModel([], closable=True)
    cfg = tmp_path / "mcp.json"
    cfg.write_text('{"mcpServers": {"offline": {}, "cancel": {}}}', encoding="utf-8")
    seen = []

    async def connect(self, name, **kwargs):
        seen.append(name)
        if name == "offline":
            raise ConnectionError("offline")
        raise asyncio.CancelledError

    close = trajectory.TrajectoryRecorder.close

    def record_close(self):
        seen.append("closed")
        close(self)

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(cli, "_build_model", lambda *args: model)
    monkeypatch.setattr(cli.Agent, "connect_mcp", connect)
    monkeypatch.setattr(trajectory.TrajectoryRecorder, "close", record_close)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(cli._amain(["--workdir", str(tmp_path), "--mcp-config", str(cfg),
                                "--trace", str(tmp_path / "trace.jsonl"), "-p", "job"]))
    assert model.closed and not model.calls
    assert seen == ["offline", "cancel", "closed"]


# ---- sessions 目录锚定 workdir + --version ----


def test_sessions_dir_defaults_to_workdir_layout(tmp_path):
    """默认 <workdir>/.svtagent/sessions（与 .env/skills/memory 一致）；显式指定优先。"""
    from svtagent.cli import _parse_args, _resolve_sessions_dir

    args = _parse_args(["--workdir", str(tmp_path)])
    resolved = _resolve_sessions_dir(args)
    assert resolved == str(tmp_path / ".svtagent" / "sessions")

    args = _parse_args(["--workdir", str(tmp_path), "--sessions-dir", "/tmp/自定义"])
    assert _resolve_sessions_dir(args) == "/tmp/自定义"


def test_version_flag_exits_zero(capsys):
    import pytest

    from svtagent.cli import _parse_args

    with pytest.raises(SystemExit) as e:
        _parse_args(["--version"])
    assert e.value.code == 0
    assert "svtagent" in capsys.readouterr().out


# ---------------------------------------------------------------- D-4：模式冲突

def test_yolo_and_read_only_rejected(tmp_path, capsys):
    """--yolo 与 --read-only 同用：构造即报错退出码 2（此前只读被静默忽略，
    写工具照常落盘，实测 proof.txt 落盘且无任何提示）。"""
    from svtagent.cli import main

    with pytest.raises(SystemExit) as ei:
        main(["-p", "写", "--yolo", "--read-only", "--workdir", str(tmp_path)])
    assert ei.value.code == 2
    assert "不能同用" in capsys.readouterr().err

def test_render_run_resume_and_run_input(capsys):
    """C-3：CLI 显示续跑开始（批准/驳回措辞区分）与插话送达。"""
    render_event(Event("run_resume", {"decision": "allow", "call_id": "c1", "tool": "deploy"}))
    out = capsys.readouterr().out
    assert "已批准，继续执行" in out and "deploy" in out

    render_event(Event("run_resume", {"decision": "deny", "call_id": "c1", "tool": "deploy"}))
    assert "已驳回" in capsys.readouterr().out

    render_event(Event("run_input", {"text": "先别删文件"}))
    out = capsys.readouterr().out
    assert "插话已送达" in out and "先别删文件" in out


@pytest.mark.parametrize("stream", [True, False])
def test_one_shot_prints_once_and_flushes_trace(tmp_path, monkeypatch, capsys, stream):
    from svtagent import FakeModel, cli, text_response

    model = FakeModel([text_response("仅输出一次")], stream_text=stream, closable=True)
    monkeypatch.setattr(cli, "_build_model", lambda *args: model)
    trace = tmp_path / "run.jsonl"
    cli.main(["-p", "你好", "--workdir", str(tmp_path), "--trace", str(trace)])
    output = capsys.readouterr()
    assert output.out.count("仅输出一次") == 1
    assert str(trace) in output.err
    assert model.closed
    assert json.loads(trace.read_bytes().splitlines()[-1])["type"] == "run_end"


def test_resume_answers_and_usage_across_tasks(tmp_path, monkeypatch, capsys):
    from svtagent import FakeModel, cli, text_response, tool_call_response

    model = FakeModel([
        text_response("开始", input_tokens=1),
        tool_call_response(("ask_user", {"question": "选一个", "options": ["甲", "乙"],
                                         "allow_freeform": False}), input_tokens=5),
        tool_call_response(("ask_user", {"question": "说明", "options": ["丙", "丁"]}),
                           input_tokens=7),
        text_response("收到", input_tokens=11, output_tokens=3),
    ])
    monkeypatch.setattr(model, "model", "fake", raising=False)
    monkeypatch.setattr(cli, "_build_model", lambda *args: model)
    commands = iter(["第一条", "第二条", "无此选项", "2", "0", "补充说明", "/usage", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))
    cli.main(["--workdir", str(tmp_path)])
    output = capsys.readouterr()
    assert "轨迹记录" not in output.err
    assert "已驳回" not in output.out and output.out.count("已回答") == 2
    assert "本会话累计: in 24 / out 3" in output.out
    history = str(model.calls[-1]["messages"])
    assert "乙" in history and "补充说明" in history and "无此选项" not in history


@pytest.mark.parametrize("commands", [[], ["未完成\\"]])
def test_repl_eof_exits_without_running_partial_input(tmp_path, monkeypatch, commands):
    from svtagent import FakeModel, cli

    model = FakeModel([])
    monkeypatch.setattr(model, "model", "fake", raising=False)
    monkeypatch.setattr(cli, "_build_model", lambda *args: model)
    lines = iter([*commands, None])

    async def read_line(prompt, *, repl):
        assert repl
        return next(lines)

    monkeypatch.setattr(cli, "_read_line", read_line)
    cli.main(["--workdir", str(tmp_path)])
    assert not model.calls


def test_repl_preserves_trusted_protocol_on_model_switch(tmp_path, monkeypatch, capsys):
    from svtagent import cli

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in ("API", "BASE_URL", "MODEL", "API_KEY"):
        monkeypatch.delenv(f"SVTAGENT_{name}", raising=False)
    config = tmp_path / ".svtagent" / ".env"
    config.parent.mkdir()
    config.write_text("SVTAGENT_API=messages\nSVTAGENT_BASE_URL=https://example.org/custom\n"
                      "SVTAGENT_MODEL=first\nSVTAGENT_API_KEY=project-key\n", encoding="utf-8")
    commands = iter(["/model", "/model second", "/model", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))
    cli.main(["--workdir", str(tmp_path), "--trust"])
    output = capsys.readouterr()
    assert "first（api=messages）" in output.out and "second（api=messages）" in output.out
    assert "project-key" not in output.out + output.err
    assert "SVTAGENT_API_KEY" not in os.environ


def test_stdin_reader_completes_future_after_host_input_error(monkeypatch):
    import asyncio
    from unittest.mock import Mock

    from svtagent.cli import _stdin_reader

    async def check():
        future = asyncio.get_running_loop().create_future()
        requests = Mock()
        requests.get.side_effect = [("", future), StopIteration]
        monkeypatch.setattr("builtins.input", Mock(side_effect=TypeError("host input failed")))
        with pytest.raises(StopIteration):
            _stdin_reader(requests)
        assert await asyncio.wait_for(future, 1) is None

    asyncio.run(check())
