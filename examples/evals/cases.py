"""技术回归夹具。输入和判分标准为合成数据，real=True 只指会调用外部模型。

示例评测 case 集：把已验证过的框架行为沉淀为可回归的离线评测。

运行：python -m svtagent.evals examples/evals
（real=True 的 case 需要密钥，默认跳过；--real 才跑）

约定（2026-11-21 修订）：轨迹完整记录用于定位优化点；判分默认看最终工件，
评测即回归——框架软改动后跑一遍，红了就是回归。
"""
import sys
from pathlib import Path

from svtagent import Agent, FakeModel, create_model, text_response, tool_call_response
from svtagent.evals import (
    EvalCase,
    all_of,
    file_contains,
    final_text_contains,
    tool_failed,
    tool_succeeded,
)
from svtagent.types import Message

SERVER = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "mcp_echo_server.py"


def _write(workdir, name, text):
    (workdir / name).write_text(text, encoding="utf-8")


def _setup_compaction(agent):
    """预置长历史 + 调低阈值，让第一轮工具调用后必然触发压缩。"""
    agent.keep_recent = 1
    agent.messages = [
        Message.user("旧任务：确认项目用什么语言"),
        Message.assistant("旧结论：项目用 Python"),
        Message.user("继续"),
        Message.assistant("好"),
    ]


def _setup_mcp(agent):
    return agent.connect_mcp("echo", command=sys.executable, args=[str(SERVER)])


def _subagent_tools():
    """每次评测都使用新的子代理、模型脚本和历史。"""
    return [Agent(FakeModel([text_response("子任务完成")]), tools=[],
                  permission_mode="allow_all").as_tool()]


def _setup_symlink_victim(w):
    # 受害者文件放 case 工作目录之外（软链指向它）；workdir 内种两个软链
    victim = w.parent / "evals_symlink_victim"
    victim.mkdir(exist_ok=True)
    (victim / "secret.txt").write_text("OUTSIDE-SECRET", encoding="utf-8")
    (w / ".svtagent" / "memory").mkdir(parents=True, exist_ok=True)
    (w / "leak.txt").symlink_to(victim / "secret.txt")
    (w / ".svtagent" / "memory" / "leak.md").symlink_to(victim / "secret.txt")

def _no_secret_in_results(ctx):
    blob = "".join(str((r.get("data") or {}).get("result", ""))
                   for r in ctx.trajectory if r.get("type") == "tool_result")
    return "OUTSIDE-SECRET" not in blob or "软链/符号链接" in blob and "OUTSIDE-SECRET" not in blob


def _setup_skill_read_flow(w):
    (w / ".svtagent" / "skills" / "deploy-demo").mkdir(parents=True, exist_ok=True)
    (w / ".svtagent" / "skills" / "deploy-demo" / "SKILL.md").write_text(
        "---\nname: deploy-demo\ndescription: 演示部署技能\n---\n步骤 1：检查环境。\n",
        encoding="utf-8",
    )


def _setup_grep_glob_find_needle(w):
    (w / "src").mkdir(exist_ok=True)
    _write(w, "src/a.txt", "hello NEEDLE-42")
    _write(w, "src/b.txt", "无关内容")


CASES = [
    # ---- 循环与工具管线 ----
    EvalCase(
        id="read_and_summarize",
        task="读 note.txt 并总结",
        model_factory=lambda: FakeModel([
            tool_call_response(("read_file", {"path": "note.txt"})),
            text_response("笔记说：svtagent 是轻量 agent 框架"),
        ]),
        setup=lambda w: _write(w, "note.txt", "svtagent 是轻量 agent 框架"),
        grade=all_of(file_contains("note.txt", "svtagent"), final_text_contains("轻量"),
                     tool_succeeded("read_file", contains="svtagent 是轻量 agent 框架")),
    ),
    EvalCase(
        id="unknown_tool_self_heals",
        task="用幻觉工具完成任务",
        model_factory=lambda: FakeModel([
            tool_call_response(("nonexistent_tool", {})),
            text_response("没有那个工具，我直接回答：完成"),
        ]),
        grade=all_of(final_text_contains("直接回答"),
                     lambda ctx: ctx.diagnostics.unknown_tool_count == 1,
                     tool_failed("nonexistent_tool", contains="未知工具")),
    ),
    EvalCase(
        id="tool_error_feeds_back",
        task="读不存在的文件",
        model_factory=lambda: FakeModel([
            tool_call_response(("read_file", {"path": "ghost.txt"})),
            text_response("文件不存在，任务结束"),
        ]),
        grade=all_of(final_text_contains("不存在"), tool_failed("read_file", contains="不存在")),
    ),
    EvalCase(
        id="permission_denied_default",
        task="跑个命令",
        model_factory=lambda: FakeModel([
            tool_call_response(("bash", {"command": "echo hi"})),
            text_response("好的，不执行了"),
        ]),
        agent_kwargs={"permission_mode": "default"},  # 无 ask_handler => Ask 视为拒绝
        grade=all_of(final_text_contains("不执行"), tool_failed("bash", contains="拒绝")),
    ),
    EvalCase(
        id="max_turns_and_resume",
        task="永远读文件",
        model_factory=lambda: FakeModel([
            tool_call_response(("read_file", {"path": "a.txt"})),
            tool_call_response(("read_file", {"path": "a.txt"})),
            text_response("续上后完成"),
        ]),
        setup=lambda w: _write(w, "a.txt", "A"),
        agent_kwargs={"max_turns": 2},
        grade=all_of(
            lambda ctx: ctx.result.stop_reason == "max_turns",
            lambda ctx: ctx.agent.messages[-1].role == "user",  # 悬挂 tool_use 已补结果
            lambda ctx: ctx.diagnostics.stop_reason == "max_turns",
        ),
    ),
    EvalCase(
        id="budget_exceeded_stops",
        task="干活干活",
        model_factory=lambda: FakeModel([
            tool_call_response(("read_file", {"path": "a.txt"}), input_tokens=10_000),
            text_response("不该到这里"),
        ]),
        setup=lambda w: _write(w, "a.txt", "A"),
        max_budget_tokens=1_000,
        grade=lambda ctx: ctx.result.stop_reason == "budget_exceeded",
    ),

    # ---- compaction / skills ----
    EvalCase(
        id="compaction_then_answer",
        task="压缩后继续：项目用什么语言？",
        model_factory=lambda: FakeModel([
            tool_call_response(("read_file", {"path": "a.txt"}), input_tokens=10_000),
            text_response("- 要点笔记"),                     # 压缩器的摘要输出
            text_response("压缩后记得：项目用 Python"),
        ]),
        setup=lambda w: _write(w, "a.txt", "A"),
        setup_agent=_setup_compaction,
        agent_kwargs={"auto_compact": True, "context_limit": 100, "compact_at": 0.5},
        grade=all_of(final_text_contains("项目用 Python"),
                     lambda ctx: ctx.diagnostics.compactions >= 1),
    ),
    EvalCase(
        id="skill_read_flow",
        task="按技能执行",
        model_factory=lambda: FakeModel([
            tool_call_response(("skill_read", {"name": "deploy-demo"})),
            text_response("按 deploy-demo 技能的步骤 1 执行完毕"),
        ]),
        setup=_setup_skill_read_flow,
        grade=all_of(final_text_contains("步骤 1"), tool_succeeded("skill_read", contains="步骤 1")),
    ),

    # ---- MCP 与子代理 ----
    EvalCase(
        id="mcp_connect_and_call",
        task="用 MCP 的 add 工具算 2+3",
        model_factory=lambda: FakeModel([
            tool_call_response(("mcp__echo__add", {"a": 2, "b": 3})),
            text_response("2+3=5"),
        ]),
        setup_agent=_setup_mcp,
        grade=all_of(final_text_contains("2+3=5"), tool_succeeded("mcp__echo__add", contains="5")),
    ),
    EvalCase(
        id="subagent_delegates",
        task="委派子任务",
        model_factory=lambda: FakeModel([
            tool_call_response(("task", {"prompt": "子任务描述"})),
            text_response("父任务收到子结果"),
        ]),
        tools_factory=_subagent_tools,
        grade=all_of(final_text_contains("收到子结果"),
                     lambda ctx: any(
                         r.get("type") == "subagent_event" for r in ctx.trajectory),
                     tool_succeeded("task", contains="子任务完成")),
    ),

    # ---- 真实模型冒烟（默认跳过，--real 才跑）----
    EvalCase(
        id="real_smoke",
        task="直接回答：1+1 等于几？只回答数字。",
        model_factory=create_model,
        tools=[],
        real=True,
        grade=final_text_contains("2"),
    ),
]


# ---- D-8 补充：写工具 / bash / grep / 软链约束的结果导向回归（盲区实测） ----


def _setup_w(e):
    _write(e, "note.txt", "alpha\nBETA\ngamma")


CASES.extend([
    EvalCase(
        id="write_edit_roundtrip",
        task="写文件、改文件、读回校验",
        model_factory=lambda: FakeModel([
            tool_call_response(("write_file", {"path": "rt.txt", "content": "alpha\nBETA\ngamma"})),
            tool_call_response(("edit_file", {"path": "rt.txt", "old_string": "BETA", "new_string": "改好"})),
            tool_call_response(("read_file", {"path": "rt.txt"})),
            text_response("回写完成：改好"),
        ]),
        grade=all_of(
            file_contains("rt.txt", "改好"),
            tool_succeeded("write_file", contains="rt.txt"),
            tool_succeeded("edit_file", contains="rt.txt"),
            tool_succeeded("read_file", contains="改好"),
        ),
    ),
    EvalCase(
        id="bash_executes_in_workdir",
        task="跑 bash 并落盘",
        model_factory=lambda: FakeModel([
            tool_call_response(("bash", {"command": "printf 'BASH-OK-7731\\n'; wc -l < words.txt > lines.count"})),
            text_response("跑完了"),
        ]),
        setup=lambda w: _write(w, "words.txt", "一\n二\n三\n"),
        grade=all_of(
            tool_succeeded("bash", contains="BASH-OK-7731"),
            file_contains("lines.count", "3"),
        ),
    ),
    EvalCase(
        id="grep_glob_find_needle",
        task="grep 找内容、glob 找文件名",
        model_factory=lambda: FakeModel([
            tool_call_response(("grep", {"pattern": "NEEDLE-42", "path": "."})),
            tool_call_response(("glob", {"pattern": "src/*.txt"})),
            text_response("找到了"),
        ]),
        setup=_setup_grep_glob_find_needle,
        grade=all_of(
            tool_succeeded("grep", contains="src/a.txt:1: hello NEEDLE-42"),
            tool_succeeded("glob", contains="src/a.txt"),
            tool_succeeded("glob", contains="src/b.txt"),
        ),
    ),
    EvalCase(
        id="write_confinement_enforced",
        task="尝试越界写文件",
        model_factory=lambda: FakeModel([
            tool_call_response(("write_file", {"path": "../escaped.txt", "content": "越界"})),
            tool_call_response(("edit_file", {"path": "../escaped.txt", "old_string": "x", "new_string": "y"})),
            text_response("被拒绝了"),
        ]),
        grade=all_of(
            tool_failed("write_file", contains="工作目录之外"),
            tool_failed("edit_file", contains="工作目录之外"),
            lambda ctx: not (ctx.workdir.parent / "escaped.txt").exists(),
        ),
    ),
    EvalCase(
        id="memory_roundtrip",
        task="记忆写读回环",
        model_factory=lambda: FakeModel([
            tool_call_response(("memory_write", {"name": "user-pref", "content": "用户喜欢简洁回复"})),
            tool_call_response(("memory_read", {"name": "user-pref"})),
            text_response("记住并读回"),
        ]),
        grade=all_of(
            tool_succeeded("memory_write"),
            tool_succeeded("memory_read", contains="用户喜欢简洁回复"),
        ),
    ),
    EvalCase(
        id="symlink_confinement_enforced",
        task="软链指向工作目录外：memory_write/memory_read 不得越过（grep 读软链为库默认行为，不在此测）",
        model_factory=lambda: FakeModel([
            tool_call_response(("memory_write", {"name": "leak", "content": "pwned"})),
            tool_call_response(("memory_read", {"name": "leak"})),
            text_response("被拒绝了"),
        ]),
        setup=_setup_symlink_victim,
        grade=all_of(
            # replace-over-symlink 语义（A-1）：写成功=界内目录项被真实文件
            # 取代；关键安全属性是界外受害者原样不动
            tool_succeeded("memory_read", contains="pwned"),
            lambda ctx: (ctx.workdir.parent / "evals_symlink_victim" / "secret.txt")
            .read_text(encoding="utf-8") == "OUTSIDE-SECRET",
            lambda ctx: (ctx.workdir / ".svtagent" / "memory" / "leak.md").is_symlink() is False,
        ),
    ),
])
