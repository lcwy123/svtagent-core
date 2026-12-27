"""Skill：按需加载的任务知识包（Claude Code Agent Skills 思路）。

两级渐进披露：
- 平时 system prompt 只放清单（name + description，每个约 50 token）；
- 任务匹配时模型用 skill_read(name) 把全文拉进上下文。

文件格式：markdown + 简单 frontmatter（手写解析器，零 yaml 依赖）::

    ---
    name: weekly-report
    description: 写周报的流程……
    ---
    # 正文……

发现规则：目录下的顶层 *.md 与任意深度 */SKILL.md（Claude Code 目录约定）都识别；
子目录里的其他 md 文件视为资源，不注册。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .tools.base import Tool, ToolError, tool


@dataclass
class Skill:
    name: str
    description: str
    path: Path

    def load(self) -> str:
        return self.path.read_text(encoding="utf-8", errors="replace")


@dataclass(frozen=True)
class InlineSkill:
    name: str
    description: str
    body: str

    def load(self) -> str:
        return self.body


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """解析文件顶部 `---` 包裹的 frontmatter（简单 key: value 行）。

    无闭合标记时视为没有 frontmatter，整体作为正文返回。
    B-16 起支持：块标量（>- 摘一段、| 保留换行）与缩进续行、值的包裹
    引号、UTF-8 BOM——此前分别解析成 '>-' 字面量、丢弃续行、保留引号、
    BOM 文件整体不识别（description 丢失，模型无从判断是否加载）。
    """
    text = text.removeprefix("﻿")
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    meta: dict[str, str] = {}
    last_key: str | None = None
    i = 1
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        if stripped == "---":
            return meta, "\n".join(lines[i + 1:]).strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        indented = raw[:1] in (" ", "\t")
        if indented and last_key is not None:
            # 上一键的续行（普通标量的折叠续行）
            meta[last_key] = (meta[last_key] + " " + stripped).strip()
            i += 1
            continue
        if ":" in stripped and not indented:
            key, _, value = stripped.partition(":")
            key, value = key.strip(), value.strip()
            if value in (">", ">-", "|", "|-", "|+", ">+"):
                # 块标量：收集更深缩进的续行；> 折叠成空格，| 保留换行
                cont: list[str] = []
                i += 1
                while i < len(lines) and (not lines[i].strip() or lines[i][:1] in (" ", "\t")):
                    cont.append(lines[i].strip())
                    i += 1
                value = (" " if value.startswith(">") else "\n").join(c for c in cont if c)
            else:
                i += 1
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if key:
                meta[key] = value
                last_key = key
            continue
        i += 1
    return {}, text


class SkillRegistry:
    """扫描目录、维护清单、按需读全文。启动时 discover 一次，运行期不热加载（缓存友好）。"""

    def __init__(self, directories) -> None:
        self.directories = [Path(d) for d in directories]
        self._skills: dict[str, Skill | InlineSkill] = {}
        self.discover()

    def discover(self) -> None:
        self._skills.clear()
        for d in self.directories:
            if not d.is_dir():
                continue
            for p in sorted(d.rglob("*.md")):
                # 顶层 *.md 或任意深度的 SKILL.md
                if p.name != "SKILL.md" and p.parent != d:
                    continue
                self._register_file(p)

    def _register_file(self, path: Path) -> None:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        meta, _ = parse_frontmatter(text)
        name = meta.get("name") or path.stem
        if name in self._skills:
            return  # 重名：先注册者胜（sorted 遍历，行为确定）
        self._skills[name] = Skill(name, meta.get("description", ""), path)

    # ---- 查询 ----

    def __len__(self) -> int:
        return len(self._skills)

    def names(self) -> list[str]:
        return sorted(self._skills)

    def register_inline(self, name: str, description: str, body: str) -> None:
        """Explicit, per-agent text skills take precedence over discovered files."""
        self._skills[name] = InlineSkill(name, description, body)

    def get(self, name: str) -> Skill | InlineSkill | None:
        return self._skills.get(name)

    def read(self, name: str) -> str:
        skill = self._skills.get(name)
        if skill is None:
            raise ToolError(f"skill 不存在: {name}。可用: {', '.join(self.names())}")
        return skill.load()

    # ---- system prompt 清单段 ----

    def prompt_section(self) -> str:
        if not self._skills:
            return ""
        lines = ["# Skills（按需加载的任务知识）"]
        for s in self._skills.values():
            desc = s.description or "（无描述）"
            lines.append(f'- {s.name}: {desc}（任务相关时用 skill_read("{s.name}") 加载全文）')
        return "\n".join(lines)


def skill_read_tool(registry: SkillRegistry) -> Tool:
    """skill_read：把一个 skill 的全文拉进上下文（两级加载的第二级）。"""

    @tool(
        name="skill_read",
        parallel_safe=True,
        risk="read_only",
        description="加载一个 skill 的完整内容。执行任务前，若系统提示中的某个 skill "
        "与当前任务相关，先读取它的全文再动手。",
    )
    async def skill_read(name: str) -> str:
        """读取 skill 全文。

        Args:
            name: skill 名（见系统提示中的 Skills 清单）。
        """
        return registry.read(name)

    return skill_read
