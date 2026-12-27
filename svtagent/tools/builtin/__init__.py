"""内置工具集。Agent(tools=None) 时自动装配 default_tools()。"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ..base import Tool
from .ask import make_ask_user_tool
from .fs import file_tools
from .grep import grep_tool
from .image import read_image_tool
from .memory import MemoryScope, memory_tools
from .search import web_search_tool
from .shell import bash_tool
from .todo import todo_tool
from .web import web_fetch_tool

__all__ = [
    "MemoryScope",
    "ask_user_tool",
    "bash_tool",
    "builtin_tool_names",
    "default_tools",
    "file_tools",
    "grep_tool",
    "memory_tools",
    "read_image_tool",
    "todo_tool",
    "web_fetch_tool",
    "web_search_tool",
]

# 内置工具名单（审查 R8-4）：白名单校验只需名字，用常量避免为取名字而
# 物化整组工具（临时目录 + 实例化）。
_BUILTIN_NAMES = (
    "read_file", "write_file", "edit_file", "glob", "grep", "bash",
    "web_fetch", "read_image", "web_search", "todo_write",
    "memory_list", "memory_read", "memory_write", "memory_delete", "ask_user",
)


def builtin_tool_names() -> list[str]:
    """内置工具名字名单（无副作用）。"""
    return list(_BUILTIN_NAMES)


def ask_user_tool() -> Tool:
    """TG 问答工具单独构造入口（default_tools 已含；harness 需要显式控制时用）。"""
    return make_ask_user_tool()


def default_tools(workdir: Path, memory_scopes: Sequence[MemoryScope] | None = None, *,
                  confine_reads: bool = False,
                  web_allow_private: bool = True,
                  runtime_dir: Path | None = None,
                  bash_launcher: Sequence[str] | None = None,
                  bash_env: dict[str, str] | None = None) -> list[Tool]:
    """标配记忆三件套 + 删除：文件四件 + grep + bash（常驻会话）+ web_fetch + read_image + web_search + todo + 记忆四件套 + ask_user 问答。

    memory_scopes（2026-12-18 记忆分层，取代旧的 memory_dir 单目录形态）：
    挂载的记忆范围列表（权限分层见 tools.builtin.memory）。None = 内核默认
    单范围（name="memory"、<workdir>/.svtagent/memory、label="长期记忆"）；
    空列表 = 显式不挂记忆工具（如无项目的定时任务会话）；非空 = 按序挂载，
    第一个是主范围（scope 参数缺省值）。
    confine_reads：读类文件工具（read_file / glob / grep / read_image）是否与写
    工具一样锁在工作目录内——多租户 harness 恒开（审查 R1，决策 D1）；库默认
    False 保持既有行为。
    web_allow_private：web_fetch 是否允许抓取私网/回环地址；False = SSRF 防护
    （仅公网，重定向同检）。多租户 harness 恒传 False，管理员可按租户放开。
    runtime_dir：内核运行态目录（RS-2）——给了就落到 <runtime_dir>/todos.json，
    None = <workdir>/.svtagent/todos.json（现状）。
    bash_launcher / bash_env（2026-12-18 沙箱方案 A）：bash 的沙箱启动器 argv
    前缀与环境白名单（tools.builtin.sandbox 提供机制、宿主推导策略）；不传即
    不启用（裸 bash + 继承环境，库默认行为不变）。
    """
    workdir = Path(workdir)
    scopes = default_memory_scopes(workdir) if memory_scopes is None else list(memory_scopes)
    return [
        *file_tools(workdir, confine_reads=confine_reads),
        grep_tool(workdir, confine_reads=confine_reads),
        bash_tool(workdir, launcher=bash_launcher, env=bash_env),
        web_fetch_tool(allow_private=web_allow_private),
        read_image_tool(workdir, confine_reads=confine_reads),
        web_search_tool(),
        todo_tool(workdir, runtime_dir=runtime_dir),
        *memory_tools(scopes),
        make_ask_user_tool(),   # TG：结构化提问（子代理/无人值守由 Agent 侧过滤）
    ]


def default_memory_scopes(workdir: Path) -> list[MemoryScope]:
    """内核默认记忆范围（库默认行为：<workdir>/.svtagent/memory 单范围）。"""
    return [MemoryScope(
        name="memory", path=Path(workdir) / ".svtagent" / "memory",
        label="长期记忆", brief="长期有效的结论与偏好；可从代码/文档推导的不记、不记密钥口令")]
