"""svtagent CLI：挂在事件流上的轻量 REPL（零第三方 UI 依赖，仅 ANSI 着色）。

    svtagent                                    # 使用 SVTAGENT_* 配置
    svtagent --api chat                         # Chat Completions
    svtagent --api messages                     # Messages
    svtagent --resume latest                    # 继续上次会话
    svtagent --yolo                             # 全部放行，不再询问
    svtagent -p "总结这个目录" --yolo            # 单任务模式：跑完即退（脚本/管道用）
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import queue
import sys
from pathlib import Path

from .agent import Agent
from .envfile import load_env_file
from .events import Event
from .lifecycle import DiagnosticLogger
from .model import APIS, create_model
from .session import Session
from .tools.base import Tool
from .types import ToolResult, Usage

_logger = DiagnosticLogger(__name__)

# ---- ANSI ----

_USE_COLOR = sys.stdout.isatty()


def _c(code: str) -> str:
    return code if _USE_COLOR else ""


DIM, CYAN, YELLOW, BOLD, RESET = _c("\033[2m"), _c("\033[36m"), _c("\033[33m"), _c("\033[1m"), _c("\033[0m")


# ---- 渲染器（只消费事件）----


def _preview(value, width: int = 120) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = " ".join(text.split())
    return text[:width] + ("…" if len(text) > width else "")


def render_event(ev: Event) -> None:
    t = ev.type
    if t == "text_delta":
        sys.stdout.write(ev.data["text"])
        sys.stdout.flush()
    elif t == "text":
        # 非流式 provider 的聚合正文（P2-3）：流式态收 text_delta，两态互斥
        sys.stdout.write(ev.data["text"])
        sys.stdout.flush()
    elif t == "tool_call":
        print(f"\n{CYAN}● {ev.data['name']}({_preview(ev.data['input'])}){RESET}")
    elif t == "tool_result":
        r: ToolResult = ev.data["result"]
        body = r.display if r.display else r.content
        head = _preview(body, 300)
        if r.images:
            head += f"  📷×{len(r.images)}"
        tag = "✗" if r.is_error else " "
        print(f"{DIM}{tag} {head}{RESET}")
    elif t == "subagent_event":
        sub: Event = ev.data["event"]
        label = ev.data.get("name", "task")
        st = sub.type
        if st in ("text_delta", "text"):   # text=非流式聚合正文（P2-3）
            sys.stdout.write(sub.data["text"])
            sys.stdout.flush()
        elif st == "tool_call":
            print(f"\n{DIM}  [{label}]{RESET}{CYAN}● {sub.data['name']}({_preview(sub.data['input'])}){RESET}")
        elif st == "tool_result":
            r = sub.data["result"]
            head = _preview(r.display if r.display else r.content, 300)
            tag = "✗" if r.is_error else " "
            print(f"{DIM}  [{label}] {tag} {head}{RESET}")
        elif st == "run_start":
            print(f"\n{DIM}  [{label}] 子任务开始…{RESET}")
        elif st == "run_end":
            res = sub.data["result"]
            print(f"{DIM}  [{label}] 子任务完成（{res.turns} 轮）{RESET}")
    elif t == "model_retry":
        src = "按服务端指示" if ev.data.get("via") == "retry_after" else "指数退避"
        print(f"\n{YELLOW}⟳ 模型请求失败（{ev.data['error']}），"
              f"{src} {ev.data['delay']}s 后重试（第 {ev.data['attempt']}/{ev.data['max_retries']} 次）…{RESET}")
    elif t == "run_suspended":
        if ev.data.get("tool") == "ask_user":
            # TG：问答挂起由 _run_with_ask 在终端即时作答，这里只做过程提示
            print(f"\n{CYAN}❓ 模型发起了提问，请在下方作答…{RESET}")
        else:
            print(f"\n{YELLOW}⏸ 已挂起待审批：{ev.data.get('tool')}({ev.data.get('reason', '')})——审批后 agent.resume(Allow()/Deny()) 续跑{RESET}")
    elif t == "run_resume":
        # C-1：续跑段开始（与 run_end 成对）
        if ev.data.get("decision") == "answer":
            what = "已跳过问题，继续执行" if ev.data["answer"]["skipped"] else "已回答，继续执行"
        else:
            what = "已批准，继续执行" if ev.data.get("decision") == "allow" else "已驳回，按拒绝回喂继续"
        print(f"\n{CYAN}↻ {what}：{ev.data.get('tool')}{RESET}")
    elif t == "run_input":
        # C-2：运行中插话送达
        print(f"\n{CYAN}↯ 插话已送达：{ev.data.get('text', '')}{RESET}")
    elif t == "compact_start":
        print(f"\n{DIM}⟳ 上下文压缩中（{ev.data['old']} 条旧消息 → 要点笔记，保留 {ev.data['kept']} 条）…{RESET}")
    elif t == "compact_end":
        print(f"{DIM}⟳ 压缩完成（笔记 {ev.data['summary_tokens']} tok）{RESET}")
    elif t == "context_clear":
        print(f"{DIM}⟳ 已清除 {ev.data['cleared']} 条旧工具结果（释放约 {ev.data['freed_chars']} 字符）{RESET}")
    elif t == "tool_stall":
        if ev.data["action"] == "deny":
            print(f"\n{YELLOW}⚠ 失速熔断：{ev.data['tool']} 已连续 {ev.data['streak']} 次相同调用，本次已拒绝执行{RESET}")
        else:
            print(f"{YELLOW}⚠ 失速提醒：{ev.data['tool']} 已连续 {ev.data['streak']} 次相同调用{RESET}")
    elif t == "run_end":
        result = ev.data["result"]
        cache = result.usage.cache_read_tokens
        cache_part = f" · 缓存命中 {cache}" if cache else ""
        state = {"end_turn": "完成", "suspended": "已挂起", "error": "运行出错"}.get(
            result.stop_reason, "未完成")
        print(f"\n{DIM}— {state}（{result.turns} 轮 · in {result.usage.input_tokens} / "
              f"out {result.usage.output_tokens} tok{cache_part}）{RESET}")
        hint = _halt_hint(result)
        if hint:
            print(f"{YELLOW}⚠ {hint}{RESET}", file=sys.stderr)
    elif t == "warning":
        print(f"{YELLOW}⚠ {ev.data['message']}{RESET}")
    elif t == "error":
        print(f"\n{YELLOW}! {ev.data['message']}{RESET}")


def _halt_hint(result) -> str:
    """异常终止的中文提示与解决指引（TA-3）：判定按「非 end_turn/suspended/error
    即异常」白名单取反——provider 透传值（max_tokens/content_filter 等）兜得住。
    数字用 RunResult.limits（TA-2）自足，不读任何平台配置。"""
    reason = getattr(result, "stop_reason", "") or ""
    if reason in ("end_turn", "suspended", "error", ""):
        return ""
    limits = getattr(result, "limits", None) or {}
    total = result.usage.input_tokens + result.usage.output_tokens
    if reason == "max_tokens":
        cap = limits.get("max_output_tokens")
        cap_txt = f"（单次输出上限 {cap} tok）" if cap else ""
        return (f"输出被截断{cap_txt}，回复可能不完整；"
                "可再发消息让模型从断点续写，或调高模型的 max_tokens。")
    if reason == "budget_exceeded":
        cap = limits.get("max_budget_tokens")
        return (f"token 预算用尽（本次已用 {total} tok，上限 {cap}）；"
                "预算按单次 run 计，再发一条消息即可继续，或调高 max_budget_tokens。")
    if reason == "max_turns":
        return (f"轮数达到上限（本次已执行 {result.turns} 轮）；"
                "再发一条消息即可继续（轮数重新起算），或调高 max_turns。")
    if reason == "timeout":
        cap = limits.get("run_timeout")
        return (f"运行超时（时限 {cap}s）；再发一条消息即可继续（时钟重起），"
                "或调高 run_timeout。")
    return (f"本次运行以「{reason}」结束，结果可能不完整；"
            "可再发消息继续，或检查模型/服务端限制。")


async def _prompt_answer(spec: dict):
    """终端问答（TG）：数字选项 + 末项自由回答；无应答（EOF/空输入）= 跳过，
    模型自行决策不空等。返回 svtagent.Answer。"""
    from .types import Answer

    q = str(spec.get("question") or "需要你的补充信息")
    options = [str(o) for o in (spec.get("options") or [])]
    multi = bool(spec.get("multi_select"))
    freeform = spec.get("allow_freeform", True)
    print(f"\n{CYAN}? {q}{RESET}")
    for i, o in enumerate(options, 1):
        print(f"  {i}. {o}")
    if freeform:
        print("  0. 其他（自由回答）")
    hint = "选项编号（可多选，逗号分隔）" if multi else "选项编号"
    if freeform:
        hint += "，或直接输入自由回答"
    choices = {str(i): option for i, option in enumerate(options, 1)}
    while True:
        raw = (await _read_line(f"{DIM}{hint}，回车跳过：{RESET}") or "").strip()
        if not raw:
            return Answer(skipped=True)
        picks = [s.strip() for s in raw.replace("，", ",").split(",")] if multi else [raw]
        if all(p in choices for p in picks):
            return Answer(selections=[choices[p] for p in dict.fromkeys(picks)])
        if freeform:
            if raw == "0":
                raw = (await _read_line("自由回答（回车跳过）：") or "").strip()
            return Answer(text=raw) if raw else Answer(skipped=True)
        print(f"{YELLOW}请输入列出的选项编号，或直接回车跳过。{RESET}")


async def _run_with_ask(agent, prompt: str):
    """TG：run + 问答挂起循环——模型经 ask_user 提问就在终端作答续跑；
    审批类挂起维持旧语义（提示等待 resume，由用户/平台处理）。Ctrl-C 取消
    照常从内部 await 点抛出。"""
    result = await agent.run(prompt)
    while True:
        pc = agent.pending_call
        if result.stop_reason != "suspended" or not (pc and pc.get("question")):
            return result
        answer = await _prompt_answer(pc.get("input") or {})
        result = await agent.resume(answer)


def attach_renderer(agent) -> None:
    """把渲染器挂上事件总线：全量订阅（渲染器对无关事件自动忽略）。

    不用事件清单逐个订阅——清单容易漏（历史上 model_retry / subagent_event /
    run_suspended 的渲染分支就曾因漏订阅而静默：重试退避最长可到 30s×4 次
    无任何界面反馈，子代理运行期间零输出）。"*" 订阅让新事件类型天然可达。
    """
    agent.on("*", render_event)


# ---- 人机确认 ----


async def cli_ask(tool: Tool, args: dict) -> bool:
    preview = _preview(args, 160)
    try:
        answer = await _read_line(f"{YELLOW}? 允许 {tool.name}({preview})? [y/N] {RESET}")
    except (EOFError, KeyboardInterrupt):
        # 无 stdin（脚本/管道跑 -p）或用户 Ctrl-C：按拒绝处理——走错误回喂
        # 让模型换路完成。此前 EOF 会异常穿透整个 run 直接崩掉（退出码 1）。
        return False
    if answer is None:   # EOF（读者线程归一）
        return False
    return answer.strip().lower() in ("y", "yes")


# ---- 入口 ----


def _rule_conflict_warning(args) -> str | None:
    """显式规则优先于 --yolo，未命中时回落到默认权限。"""
    if args.yolo and (args.allow or args.deny):
        return "已指定 --allow/--deny，--yolo 不生效。未匹配规则的工具按 default 模式处理。"
    return None


def _parse_args(argv=None):
    from . import __version__
    from .buildinfo import commit as _commit

    p = argparse.ArgumentParser(prog="svtagent", description="svtagent 轻量 agent REPL")
    p.add_argument("--version", action="version",
                   version=f"svtagent {__version__} ({_commit() or 'wheel'})")
    p.add_argument("--api", choices=APIS, help="协议类型（SVTAGENT_API）")
    p.add_argument("--base-url", help="服务根地址（SVTAGENT_BASE_URL）")
    p.add_argument("--model", help="模型名称（SVTAGENT_MODEL）")
    p.add_argument("--api-key", help="访问密钥（建议用 SVTAGENT_API_KEY）")
    p.add_argument("--resume", nargs="?", const="latest", default=None,
                   help="恢复会话：会话 id 或 'latest'")
    p.add_argument("--sessions-dir", default=None,
                   help="会话目录（默认 <workdir>/.svtagent/sessions）")
    p.add_argument("--workdir", default=".", help="agent 工作目录")
    p.add_argument("--max-turns", type=int, default=50)
    p.add_argument("--yolo", action="store_true",
                   help="所有工具直接放行。与 --allow/--deny 同用时以规则为准，未匹配时使用 default")
    p.add_argument("--read-only", action="store_true", help="只允许只读工具")
    p.add_argument("--allow", action="append", default=[], metavar="模式",
                   help="权限规则：放行匹配的工具（fnmatch 通配，可多次）。如 --allow 'bash' --allow 'mcp__fs__read*'")
    p.add_argument("--deny", action="append", default=[], metavar="模式",
                   help="权限规则：拒绝匹配的工具（可多次，优先于 --allow）")
    p.add_argument("-p", "--print", dest="one_shot", metavar="任务", default=None,
                   help="单任务模式：执行非空任务后退出（退出码 0=正常，1=出错，2=未完成、中断或参数错误）")
    p.add_argument("--env-file", default=None,
                   help="显式指定 .env 文件（默认自动加载 <workdir>/.svtagent/.env 和 ~/.svtagent/.env）")
    p.add_argument("--mcp-config", default=None,
                   help='MCP 服务器配置 JSON 文件：{"mcpServers": {名字: {command, args, url, headers}}}')
    p.add_argument("--trust", action="store_true",
                   help="信任当前工作区的 .svtagent/.env 并记录（首次在该目录用 REPL 也会询问）")
    p.add_argument("--no-project-env", action="store_true",
                   help="跳过工作区 .svtagent/.env（只用于模型配置）")
    p.add_argument("--trace", metavar="FILE", default=None,
                   help="把本次运行的事件轨迹记录到 JSONL 文件（可回溯分析，评测同款格式）")
    args = p.parse_args(argv)
    if args.one_shot is not None and not args.one_shot.strip():
        p.error("-p/--print 的任务不能为空")
    if args.yolo and args.read_only:
        # D-4：此前同用时只读被静默忽略——写工具照常落盘（实测）
        p.error("--yolo 与 --read-only 不能同用；请二选一")
    return args


def _resolve_sessions_dir(args) -> str:
    """sessions 目录锚定 workdir（与 .env/skills/memory 的 <workdir>/.svtagent 布局一致）。

    此前锚定 cwd：从仓库根用 --workdir subdir 跑时，会话与项目环境分家。
    workdir 默认 "."，解析结果与旧默认路径相同——不用 --workdir 的用户无感。
    """
    return args.sessions_dir or str(Path(args.workdir).resolve() / ".svtagent" / "sessions")


def _build_session(args):
    if not args.resume:
        return Session.create(args.sessions_dir)
    if args.resume == "latest":
        s = Session.latest(args.sessions_dir)
        if s is None:
            sys.exit(f"没有可恢复的会话（目录: {args.sessions_dir}）")
        return s
    return Session.resume(os.path.join(args.sessions_dir, f"{args.resume}.jsonl"))


def _build_model(args, project_env: dict[str, str] | None = None):
    """命令行参数 > shell 与显式环境文件 > 已信任的工作区 > 全局环境文件。"""
    if project_env is None:
        project_env = getattr(args, "_project_env", {})
    shell_keys = getattr(args, "_shell_keys", os.environ)

    def value(field: str) -> str | None:
        explicit = getattr(args, field)
        key = f"SVTAGENT_{field.upper()}"
        if explicit is not None or key in shell_keys:
            return explicit  # None 由 create_model 从进程环境读取
        return project_env.get(key)

    return create_model(api=value("api"), base_url=value("base_url"),
                        model=value("model"), api_key=value("api_key"))


HELP = """命令：
  /new          开启新会话
  /compact      立即压缩上下文
  /tools        列出全部工具（risk / 串并行 / 来源）
  /usage        本会话 token 累计（含缓存命中）
  /model        查看或切换模型：/model <名称>
  /sessions     列出会话（新→旧）
  /resume <id>  切换到指定会话
  /help         显示本帮助
  /exit         退出（任务运行中按 Ctrl-C 中断当前任务；空闲时按退出；
                取消收尾中连按强退）
输入以 \\ 结尾可续行（多行粘贴）。"""


def list_sessions(directory: str | Path, limit: int = 10) -> list[tuple[str, str]]:
    """列出会话（新→旧）：[(会话id, 首条 user 消息预览)]。"""
    d = Path(directory)
    files = sorted((p for p in d.glob("*.jsonl") if p.stat().st_size),
                   key=lambda p: p.stat().st_mtime_ns, reverse=True)[:limit]
    out: list[tuple[str, str]] = []
    for f in files:
        preview = "(空会话)"
        try:
            with f.open(encoding="utf-8") as stream:
                first = stream.readline()
            content = json.loads(first).get("content")
            if isinstance(content, str):
                preview = content
            elif isinstance(content, list):
                preview = " ".join(
                    b.get("text", "") for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                ) or preview
            preview = _preview(preview, 48)
        except (OSError, ValueError, TypeError, AttributeError, RecursionError):
            preview = "(无法读取)"
        out.append((f.stem, preview))
    return out


async def _amain(argv=None) -> None:
    _SIGINT_STATE["loop"] = asyncio.get_running_loop()
    args = argv if isinstance(argv, argparse.Namespace) else _parse_args(argv)
    args.sessions_dir = _resolve_sessions_dir(args)

    # 工作区文件只提供四项模型配置，须经显式信任，内容不写入进程环境。
    from .envfile import is_trusted, read_env_file
    from .envfile import trust as _trust_dir

    project_env: dict[str, str] = {}
    if args.env_file:
        load_env_file(args.env_file)
    args._shell_keys = set(os.environ)  # 全局文件加载前保留高优先级键名
    project_env_path = Path(args.workdir).resolve() / ".svtagent" / ".env"
    if project_env_path.is_file() and not args.no_project_env:
        if args.trust or is_trusted(project_env_path.parent.parent) \
                or os.environ.get("SVTAGENT_TRUST_WORKDIR") == "1":
            if args.trust:
                _trust_dir(args.workdir)
            project_env = read_env_file(project_env_path)
        elif sys.stdin is not None and sys.stdin.isatty() and args.one_shot is None:
            preview = ", ".join(sorted(read_env_file(project_env_path))) or "（空）"
            print(f"{YELLOW}工作区 {project_env_path} 存在未受信任的 .env，"
                  f"变量：{preview}{RESET}")
            try:
                answer = input("信任该目录并加载？[y/N] ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                answer = ""
            if answer == "y":
                _trust_dir(args.workdir)
                project_env = read_env_file(project_env_path)
                print(f"{DIM}已信任并加载 {project_env_path}{RESET}")
            else:
                print(f"{DIM}已跳过工作区 .env{RESET}")
        else:
            sys.exit(
                f"工作目录含未受信任的 {project_env_path}，未加载。确认无风险后"
                "加 --trust，或先在该目录用 REPL 信任一次；--no-project-env 可跳过")
    load_env_file(Path.home() / ".svtagent" / ".env")
    args._project_env = project_env

    try:
        model = _build_model(args, project_env)
    except ValueError as exc:
        sys.exit(str(exc))
    session = _build_session(args)

    permission_mode = "read_only" if args.read_only else "default"
    permission_hook = None
    conflict = _rule_conflict_warning(args)
    if conflict:
        print(f"{YELLOW}{conflict}{RESET}", file=sys.stderr)
    if args.allow or args.deny:
        # 规则式 DSL：deny 在前（显式拒绝优先于后面的 allow），未命中回落所选模式
        from .permissions import rule_hook

        rules = [("deny", p) for p in args.deny] + [("allow", p) for p in args.allow]
        permission_hook = rule_hook(rules, base_mode=permission_mode)
    elif args.yolo:
        permission_mode = "allow_all"
    agent = Agent(
        model,
        permission_mode=permission_mode,
        permission_hook=permission_hook,
        ask_handler=cli_ask,
        session=session,
        workdir=args.workdir,
        max_turns=args.max_turns,
    )
    recorder = None
    try:
        attach_renderer(agent)
        if args.trace:
            from .trajectory import TrajectoryRecorder

            recorder = TrajectoryRecorder(args.trace, keep_rows=False)
            recorder.attach(agent)
            print(f"{DIM}轨迹目标: {args.trace}{RESET}", file=sys.stderr)
        await _run_cli(args, agent, session, permission_mode)
    finally:
        # 接入 MCP、执行任务、退出 REPL 共用同一条清理路径。
        try:
            await agent.close()
        finally:
            if recorder is not None:
                recorder.close()


async def _run_cli(args, agent: Agent, session: Session, permission_mode: str) -> None:
    # ---- MCP 接入 ----
    if args.mcp_config:
        try:
            cfg = json.loads(Path(args.mcp_config).read_text(encoding="utf-8"))
            if not isinstance(cfg, dict) or not isinstance(cfg.get("mcpServers", {}), dict):
                raise TypeError("配置顶层和 mcpServers 必须是 JSON 对象")
        except (OSError, ValueError, TypeError, RecursionError) as e:
            sys.exit(f"--mcp-config 读取失败: {e}")
        for name, spec in cfg.get("mcpServers", {}).items():
            try:
                added = await agent.connect_mcp(name, **spec)
                print(f"{DIM}MCP {name}: 已接入 {len(added)} 个工具{RESET}")
            except Exception as e:
                _logger.debug("MCP 服务连接失败", exc_info=e)
                print(f"{YELLOW}MCP {name} 连接失败: {type(e).__name__}: {e}{RESET}")

    # ---- 单任务模式（-p）：跑完即退，干净退出码供脚本判断 ----
    if args.one_shot is not None:
        # 流式与非流式正文均由订阅的渲染器输出。
        try:
            result = await _run_with_ask(agent, args.one_shot)   # TG：问答挂起终端作答
        except Exception as e:
            _logger.debug("单任务执行失败", exc_info=e)
            print(f"运行出错: {type(e).__name__}: {e}", file=sys.stderr)
            sys.exit(1)
        if result.stop_reason != "end_turn":
            # 醒目中文提示已由 run_end 事件的 _halt_hint 打印；这里仅补
            # 机器可读的简短原因（如 error 路径），避免同一信息双份输出
            if not _halt_hint(result):
                print(f"! 未正常结束（{result.stop_reason}）", file=sys.stderr)
            sys.exit(2)
        return

    print(f"{BOLD}svtagent{RESET} · model={agent.model.model} · tools={len(agent.registry)} · "
          f"mode={permission_mode} · session={session.id}")
    print(HELP)

    total_usage = Usage()
    usage_before_task = total_usage

    # 每段 run_end 都含本次任务从开始到当前的累计值，续跑时替换该任务的读数。
    def _begin_task(ev) -> None:
        nonlocal usage_before_task
        usage_before_task = total_usage

    def _accumulate(ev) -> None:
        nonlocal total_usage
        total_usage = usage_before_task + ev.data["result"].usage

    agent.on("run_start", _begin_task)
    agent.on("run_end", _accumulate)

    try:
        while True:
            # 多行输入：行尾 \ 续行；输入中途 Ctrl-C 取消本次输入回到提示符
            parts: list[str] = []
            try:
                while True:
                    raw = await _read_line("\n你> " if not parts else "\n…> ", repl=True)
                    if raw is None:            # EOF：丢弃未完成的续行，不能反复读空或执行半条指令
                        return
                    if raw.endswith("\\"):
                        parts.append(raw[:-1] + " ")
                        continue
                    parts.append(raw)
                    break
            except (EOFError, KeyboardInterrupt):
                if parts:
                    continue
                break
            line = "\n".join(parts).strip()
            if not line:
                continue

            # ---- 斜杠命令 ----
            if line == "/exit":
                break
            if line == "/help":
                print(HELP)
                continue
            if line == "/new":
                session = Session.create(args.sessions_dir)
                agent.session = session
                agent.messages = []
                total_usage = Usage()
                print(f"{DIM}已开启新会话 {session.id}{RESET}")
                continue
            if line == "/compact":
                try:
                    ok = await agent.compact(force=True)
                    if not ok:
                        print(f"{DIM}历史太少，无需压缩{RESET}")
                except Exception as e:
                    _logger.debug("上下文压缩失败", exc_info=e)
                    print(f"{YELLOW}压缩失败: {type(e).__name__}: {e}{RESET}")
                continue  # 压缩过程由 compact_start/compact_end 事件渲染
            if line == "/tools":
                print(f"{DIM}共 {len(agent.registry)} 个工具：{RESET}")
                for t in agent.registry.all():
                    print(f"  {t.name:<36} {t.risk:<10} {'并行' if t.parallel_safe else '串行'}  {t.source}")
                continue
            if line == "/usage":
                u = total_usage
                cache = f" · 缓存命中 {u.cache_read_tokens}" if u.cache_read_tokens else ""
                print(f"{DIM}本会话累计: in {u.input_tokens} / out {u.output_tokens} tok{cache}{RESET}")
                continue
            if line.startswith("/model"):
                arg = line.split(maxsplit=1)
                if len(arg) == 1:
                    print(f"{DIM}当前模型: {agent.model.model}（api={agent.model.api}）{RESET}")
                    continue
                old, args.model = args.model, arg[1]
                try:
                    previous = agent.model
                    agent.model = _build_model(args)
                    await previous.aclose()
                    print(f"{DIM}已切换模型: {agent.model.model}{RESET}")
                except Exception as e:
                    _logger.debug("模型切换失败", exc_info=e)
                    args.model = old
                    print(f"{YELLOW}切换失败: {type(e).__name__}: {e}{RESET}")
                continue
            if line == "/sessions":
                rows = list_sessions(args.sessions_dir)
                if rows:
                    for sid, preview in rows:
                        print(f"  {sid}  {preview}")
                else:
                    print(f"{DIM}（目录 {args.sessions_dir} 下暂无会话）{RESET}")
                print(f"{DIM}用 /resume <id> 切换；重启时 --resume <id> 等效{RESET}")
                continue
            if line.startswith("/resume"):
                arg = line.split(maxsplit=1)
                if len(arg) != 2:
                    print(f"{YELLOW}用法: /resume <会话id>{RESET}")
                    continue
                try:
                    target = Session.resume(Path(args.sessions_dir) / f"{arg[1]}.jsonl")
                    messages = target.load()
                except (OSError, ValueError) as e:
                    print(f"{YELLOW}{e}{RESET}")
                    continue
                agent.session = session = target
                agent.messages = messages
                total_usage = Usage()
                print(f"{DIM}已切换到会话 {session.id}（{len(agent.messages)} 条消息）{RESET}")
                continue
            if line.startswith("/"):
                print(f"{YELLOW}未知命令 {line.split()[0]}，/help 查看命令列表{RESET}")
                continue

            run_task = asyncio.ensure_future(_run_with_ask(agent, line))
            _SIGINT_STATE["run_task"] = run_task
            _SIGINT_STATE["cancelling"] = False
            try:
                await run_task
            except asyncio.CancelledError:
                # 第一次 Ctrl-C：中断当前任务回提示符（再按一次才退出 REPL）。
                # Python 3.11+ 的 asyncio.run 把 SIGINT 转成对主任务（本协程）
                # 的取消而非 KeyboardInterrupt——旧代码捕获 KeyboardInterrupt
                # 是死代码，第一次 Ctrl-C 直接退出 REPL（审查 R4-5 实测）。
                # 取消真正的 run 任务、修复历史配对，复位取消计数后回提示符；
                # 第二次 Ctrl-C 由 asyncio 直接抛 KeyboardInterrupt 走 finally。
                run_task.cancel()
                await asyncio.gather(run_task, return_exceptions=True)
                cur = asyncio.current_task()
                if cur is not None and hasattr(cur, "uncancel"):
                    cur.uncancel()
                # 终端问答中断时取消当前问题，避免后续输入仍被旧挂起现场拦住。
                if (pending := agent.pending_call) and pending["question"]:
                    agent._suspended = None
                n = agent.repair_dangling_tool_calls("用户中断")
                note = f"（{n} 个工具调用结果未知，请先核实）" if n else ""
                print(f"{YELLOW}⏸ 已中断当前任务{note}，可继续输入{RESET}")
            except Exception as e:
                _logger.debug("交互任务执行失败", exc_info=e)
                print(f"{YELLOW}运行出错: {type(e).__name__}: {e}{RESET}")
            finally:
                _SIGINT_STATE["run_task"] = None
                _SIGINT_STATE["cancelling"] = False
    finally:
        if session.path.is_file() and session.path.stat().st_size:
            print(f"{DIM}会话已保存: {session.path}{RESET}")


# ---- D-3：SIGINT 自管 + 单一 stdin 读者线程 ----
# asyncio.run 的 Runner 只把第一次 SIGINT 转成对主任务的取消，之后一律抛
# KeyboardInterrupt——第二次中断看似正常（收尾路径恰好走进同一分支）、
# 第三次直接丢弃运行中的任务退出（实测）。自装 handler 先于 asyncio.run：
# Runner 只在当前 handler 是 default_int_handler 时才接管，先装即不被覆盖。
_SIGINT_STATE: dict = {"loop": None, "run_task": None, "cancelling": False}


def _handle_sigint(signum, frame) -> None:
    loop = _SIGINT_STATE.get("loop")
    if loop is None or loop.is_closed():
        raise KeyboardInterrupt   # 收尾期：交回默认语义
    def _deliver():
        task = _SIGINT_STATE.get("run_task")
        if task is not None and not task.done():
            if _SIGINT_STATE["cancelling"]:
                raise KeyboardInterrupt   # 取消收尾中再按 → 直接退出
            _SIGINT_STATE["cancelling"] = True
            task.cancel()
        else:
            raise KeyboardInterrupt   # 空闲提示符下 → 退出 REPL（走 finally 保存会话）
    loop.call_soon_threadsafe(_deliver)


def main(argv=None) -> None:
    import signal

    args = _parse_args(argv)
    original = signal.getsignal(signal.SIGINT)
    # 单任务交给 asyncio.run 取消主协程，先执行 finally 清理，再以非零码退出。
    # REPL 仍自行处理信号，以便取消任务后继续等待输入。
    signal.signal(signal.SIGINT, signal.default_int_handler if args.one_shot is not None else _handle_sigint)
    try:
        asyncio.run(_amain(args))
    except KeyboardInterrupt:
        if args.one_shot is not None:
            print("任务已中断", file=sys.stderr)
            raise SystemExit(2) from None
    finally:
        signal.signal(signal.SIGINT, original)


# 单一 stdin 读者线程：REPL 与 cli_ask 都从队列取行——stdin 自始至终只有
# 一个读者（此前 cli_ask 用 to_thread(input)、REPL 又一个，互相占住 stdin：
# 空闲 Ctrl-C 挂住直到回车、确认提示期 Ctrl-C 吞掉下一行，均实测）。
_STDIN_REQ_Q: queue.Queue | None = None
_INTERRUPTED_LINE: asyncio.Future | None = None


def _stdin_reader(req_q) -> None:
    while True:
        prompt, fut = req_q.get()
        try:
            line = input(prompt)
        except EOFError:
            line = None
        except Exception as exc:
            _logger.debug("读取宿主输入失败", exc_info=exc)
            line = None
        # 同一进程可多次调用 main()，每个请求都属于自己的事件循环。
        try:
            fut.get_loop().call_soon_threadsafe(
                lambda l=line, f=fut: f.set_result(l) if not f.done() else None)
        except RuntimeError:
            if not fut.get_loop().is_closed():
                raise


async def _read_line(prompt: str, *, repl: bool = False) -> str | None:
    """读一行 stdin（None = EOF）。首次调用时启动读者线程。"""
    global _STDIN_REQ_Q, _INTERRUPTED_LINE
    import threading as _t

    loop = asyncio.get_running_loop()
    # Ctrl-C 取消的是等待输入的任务，读者线程的 input() 仍在等一行。
    # 回到命令提示符时接管这次读取，避免吞掉下一行。审批绝不复用旧输入。
    if repl and _INTERRUPTED_LINE is not None:
        pending, _INTERRUPTED_LINE = _INTERRUPTED_LINE, None
        if pending.get_loop() is loop and not pending.done():
            print(prompt, end="", flush=True)
            return await pending
    if _STDIN_REQ_Q is None:
        _STDIN_REQ_Q = queue.Queue()
        _t.Thread(target=_stdin_reader, args=(_STDIN_REQ_Q,), daemon=True).start()
    fut = loop.create_future()
    _STDIN_REQ_Q.put((prompt, fut))
    if repl:
        return await fut
    try:
        return await asyncio.shield(fut)
    except asyncio.CancelledError:
        if not fut.done():
            _INTERRUPTED_LINE = fut
        raise


if __name__ == "__main__":
    main()
