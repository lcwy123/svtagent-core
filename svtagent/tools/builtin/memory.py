"""长期记忆工具，按范围管理 Markdown 文件。

宿主通过 MemoryScope 指定各范围的名称、目录、显示标签和用途。
memory_list 默认列出全部范围，memory_read、memory_write 和 memory_delete
省略 ``scope`` 时使用第一个范围。空列表表示不注册记忆工具。

会话启动时，memory_index_section 将条目名、首行摘要和大小放进系统提示，
不附加宿主目录路径。条目名仅允许纯文件名，打开文件时不跟随符号链接。
"""
from __future__ import annotations

import asyncio
import os
import stat as _stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..base import Tool, ToolError, tool
from .fs import atomic_write_confined, open_confined


@dataclass(frozen=True)
class MemoryScope:
    """一个记忆挂载范围（纯数据；组装与策略由宿主推导）。"""

    name: str          # 工具参数取值："project" / "user" / …
    path: Path         # 落盘目录（宿主决定，在数据根内）
    label: str         # 给模型看：「项目记忆·测试项目（项目成员共享）」
    brief: str = ""    # 一句话：该放什么

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))


def _safe_name(name: str) -> str:
    bad = (
        not name.strip()
        or "/" in name
        or "\\" in name
        or ".." in name
        or name.startswith(".")
    )
    if bad:
        raise ToolError(f"非法记忆名: {name!r}（只允许纯文件名，不含路径分隔符或 ..）")
    return name


def _safe_path(scope: MemoryScope, name: str) -> Path:
    return scope.path / f"{_safe_name(name)}.md"


def memory_index_section(scopes: Sequence[MemoryScope], *,
                         max_lines: int = 200, max_bytes: int = 25 * 1024) -> str:
    """生成系统提示的记忆索引段（纯函数，读目录；入口传会话启动时的快照）。

    各范围分组列出条目（名称 + 首行摘要 + 大小），总行数 ≤ max_lines、
    总字节 ≤ max_bytes（超限截断并提示用 memory_list 看全部）。
    读取失败时跳过该范围，保留其余范围的索引。
    """
    if not scopes:
        return ""
    lines: list[str] = [
        ("# 记忆（长期记忆，会话启动时注入的索引；用 memory_list / memory_read / "
         "memory_write / memory_delete 管理）"),
        "回答引用记忆时须说明来源范围，不得凭会话历史或文件系统猜测。",
    ]
    total_bytes = 0
    budget_bytes = max_bytes
    truncated = False
    n_lines = 0
    for scope in scopes:
        if n_lines >= max_lines or total_bytes >= budget_bytes:
            truncated = True
            break
        head = f"## {scope.label}（scope={scope.name}）" + (
            f"\n{scope.brief}" if scope.brief else "")
        lines.append(head)
        n_lines += 1
        try:
            entries = []
            if scope.path.is_dir():
                for p in sorted(scope.path.glob("*.md")):
                    try:
                        st = p.lstat()
                    except OSError:
                        continue
                    if not _stat.S_ISREG(st.st_mode):
                        continue
                    entries.append((p, st))
        except OSError:
            entries = []
        if not entries:
            lines.append("（暂无条目）")
            n_lines += 1
            continue
        for p, st in entries:
            if n_lines >= max_lines or total_bytes >= budget_bytes:
                truncated = True
                break
            try:
                with open(p, "r", encoding="utf-8", errors="replace") as f:
                    first = (f.readline() or "").strip()
            except OSError:
                first = ""
            if len(first) > 80:
                first = first[:80] + "…"
            line = f"- {p.stem}（{st.st_size} 字节）" + (f"：{first}" if first else "")
            total_bytes += len(line.encode("utf-8")) + 1
            if total_bytes > budget_bytes:
                truncated = True
                break
            lines.append(line)
            n_lines += 1
    if truncated:
        lines.append("…（索引超过 200 行 / 25KB 上限，已截断；用 memory_list 查看全部条目）")
    return "\n".join(lines)


def memory_tools(memory_scopes: Sequence[MemoryScope]) -> list[Tool]:
    """按挂载范围装配记忆四件套；scopes 为空返回 []（不挂记忆的会话）。"""
    scopes = list(memory_scopes or [])
    if not scopes:
        return []
    primary = scopes[0]
    by_name = {s.name: s for s in scopes}

    def _resolve(scope: str | None) -> MemoryScope:
        if scope is None or scope == "":
            return primary
        s = by_name.get(scope)
        if s is None:
            avail = " / ".join(f"{x.name}（{x.label}）" for x in scopes)
            raise ToolError(f"未知记忆范围: {scope!r}（可用: {avail}）")
        return s

    def _scope_lines() -> str:
        return "\n".join(
            f"- {s.name}：{s.label}" + (f" —— {s.brief}" if s.brief else "")
            for s in scopes)

    @tool(parallel_safe=True, risk="read_only",
          description="列出长期记忆条目（跨会话持久）。缺省列出当前挂载的全部记忆范围"
          "并分组显示；给了 scope 只列该范围。可用范围：\n" + _scope_lines())
    async def memory_list(scope: str | None = None) -> str:
        """列出长期记忆条目。

        Args:
            scope: 记忆范围名（缺省 = 全部范围分组列出）。
        """
        targets = [_resolve(scope)] if scope else scopes

        def _list() -> str:
            blocks: list[str] = []
            for s in targets:
                lines = [f"【{s.label}】"]
                entries: list[tuple[Path, os.stat_result]] = []
                if s.path.is_dir():
                    for p in sorted(s.path.glob("*.md")):
                        try:
                            st = p.lstat()
                        except OSError:
                            continue
                        if not _stat.S_ISREG(st.st_mode):
                            continue   # 符号链接/非常规文件不列（A-1）
                        entries.append((p, st))
                if not entries:
                    lines.append("（暂无条目）")
                else:
                    entries.sort(key=lambda t: t[1].st_mtime, reverse=True)
                    lines.extend(f"{p.stem}（{st.st_size} 字节）" for p, st in entries)
                blocks.append("\n".join(lines))
            return "\n\n".join(blocks)

        return await asyncio.to_thread(_list)

    @tool(parallel_safe=True, risk="read_only")
    async def memory_read(name: str, scope: str | None = None) -> str:
        """读取一条长期记忆的内容（返回值首行标明来源范围）。

        Args:
            name: 记忆条目名（不含 .md 后缀）。
            scope: 记忆范围名（缺省 = 主范围）。
        """
        s = _resolve(scope)
        _safe_path(s, name)   # 名字校验（不含路径分隔符 / ..）

        def _read() -> str:
            try:
                fd = open_confined(s.path, f"{name}.md", os.O_RDONLY)
            except FileNotFoundError:
                raise ToolError(f"记忆不存在: {name}（可用 memory_list 查看全部条目）") from None
            except ToolError as e:
                if "不存在" in str(e):
                    raise ToolError(f"记忆不存在: {name}（可用 memory_list 查看全部条目）") from None
                raise
            with os.fdopen(fd, "rb") as f:
                if not _stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                    raise ToolError(f"记忆 {name} 不是常规文件，拒绝读取")
                body = f.read().decode("utf-8", errors="replace")
            return f"【{s.label}】{name}\n\n{body}"

        return await asyncio.to_thread(_read)

    @tool(
        risk="write",
        description="写入或更新一条长期记忆（markdown，跨会话持久），同名条目整体覆盖。"
        "scope 缺省 = 主范围（项目会话里是项目记忆）。可用范围：\n" + _scope_lines() +
        "\n\n写入卫生规则：\n"
        "1. 与项目有关的事实（需求、决策、踩坑、项目内约定、在项目里的角色）一律写项目记忆；\n"
        "2. 只有用户明确表达「以后都」「跨项目」「我个人」且内容确实与具体项目无关，才写个人记忆；\n"
        "3. 可从代码/文档推导的不记；一次性进度用 todo；不记密钥、口令、令牌。",
    )
    async def memory_write(name: str, content: str, scope: str | None = None) -> str:
        """写一条长期记忆。

        Args:
            name: 记忆条目名（纯文件名，自动加 .md 后缀）。
            content: markdown 内容（整体覆盖同名条目）。
            scope: 记忆范围名（缺省 = 主范围）。
        """
        s = _resolve(scope)

        def _write() -> str:
            _safe_path(s, name)
            s.path.mkdir(parents=True, exist_ok=True)   # 首次写入建库
            text = content if content.endswith("\n") else content + "\n"
            atomic_write_confined(s.path, f"{name}.md", text.encode("utf-8"))
            return f"已保存到【{s.label}】：{name}"

        return await asyncio.to_thread(_write)

    @tool(risk="write")
    async def memory_delete(name: str, scope: str | None = None) -> str:
        """删除一条长期记忆（不可恢复）。

        Args:
            name: 记忆条目名（不含 .md 后缀）。
            scope: 记忆范围名（缺省 = 主范围）。
        """
        s = _resolve(scope)
        p = _safe_path(s, name)

        def _delete() -> str:
            try:
                st = p.lstat()
            except FileNotFoundError:
                raise ToolError(f"记忆不存在: {name}（可用 memory_list 查看全部条目）") from None
            if not _stat.S_ISREG(st.st_mode):
                raise ToolError(f"记忆 {name} 不是常规文件，拒绝删除")
            os.unlink(p)   # 路径已校验纯文件名 + 目录内；符号链接绝不跟随
            return f"已从【{s.label}】删除：{name}"

        return await asyncio.to_thread(_delete)

    return [memory_list, memory_read, memory_write, memory_delete]
