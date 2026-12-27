"""Skill 系统测试：解析、发现、两级加载、agent 集成。"""
import asyncio

import pytest

from svtagent import Agent, FakeModel, SkillRegistry, text_response, tool_call_response
from svtagent.skills import parse_frontmatter
from svtagent.tools.base import ToolError
from svtagent.types import ToolResultBlock


def test_parse_valid():
    meta, body = parse_frontmatter("---\nname: a\ndescription: b\n---\nbody text")
    assert meta == {"name": "a", "description": "b"}
    assert body == "body text"


def test_parse_no_frontmatter():
    meta, body = parse_frontmatter("plain body")
    assert meta == {}
    assert body == "plain body"


def test_parse_unclosed():
    meta, body = parse_frontmatter("---\nname: x\nno closing marker")
    assert meta == {}
    assert "no closing marker" in body


def test_discover(tmp_path):
    (tmp_path / "alpha.md").write_text(
        "---\nname: alpha\ndescription: d1\n---\nALPHA 全文", encoding="utf-8"
    )
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "SKILL.md").write_text(
        "---\nname: beta\ndescription: d2\n---\nBETA 全文", encoding="utf-8"
    )
    (sub / "resource.md").write_text("resource not a skill", encoding="utf-8")

    reg = SkillRegistry([tmp_path])
    assert reg.names() == ["alpha", "beta"]
    alpha = reg.get("alpha")
    assert alpha is not None and alpha.description == "d1"
    assert "ALPHA 全文" in reg.read("alpha")
    assert "BETA 全文" in reg.read("beta")
    with pytest.raises(ToolError):
        reg.read("resource")


def test_name_fallback(tmp_path):
    (tmp_path / "gamma.md").write_text("plain", encoding="utf-8")
    reg = SkillRegistry([tmp_path])
    assert "gamma" in reg.names()


def test_prompt_section(tmp_path):
    (tmp_path / "alpha.md").write_text(
        "---\nname: alpha\ndescription: d1\n---\nALPHA 全文", encoding="utf-8"
    )
    reg = SkillRegistry([tmp_path])
    section = reg.prompt_section()
    assert "# Skills" in section
    assert "alpha" in section
    assert "d1" in section
    assert "ALPHA 全文" not in section  # 全文不进 prompt

    empty = SkillRegistry([tmp_path / "no-such-dir"])
    assert empty.prompt_section() == ""


def test_agent_integration(tmp_path):
    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "demo.md").write_text(
        "---\nname: demo\ndescription: 演示流程\n---\nDEMO 步骤全文", encoding="utf-8"
    )

    model = FakeModel([text_response("ok")])
    agent = Agent(model, tools=[], workdir=tmp_path, skills_dirs=[skills], permission_mode="allow_all")
    assert "skill_read" in agent.registry.names()

    asyncio.run(agent.run("x"))
    sys_prompt = model.calls[0]["system"]
    assert "# Skills" in sys_prompt
    assert "demo" in sys_prompt
    assert "DEMO 步骤全文" not in sys_prompt  # 全文不进 system prompt


def test_agent_no_skills_no_tool(tmp_path):
    agent = Agent(FakeModel([text_response("ok")]), tools=[], workdir=tmp_path, permission_mode="allow_all")
    assert "skill_read" not in agent.registry.names()


def test_skill_read_in_loop(tmp_path):
    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "demo.md").write_text(
        "---\nname: demo\ndescription: 演示\n---\nDEMO 步骤全文", encoding="utf-8"
    )

    model = FakeModel([
        tool_call_response(("skill_read", {"name": "demo"})),
        text_response("读到了"),
    ])
    agent = Agent(model, tools=[], workdir=tmp_path, skills_dirs=[skills], permission_mode="allow_all")
    result = asyncio.run(agent.run("x"))

    tr = agent.messages[2].blocks[0]
    assert isinstance(tr, ToolResultBlock)
    assert not tr.is_error
    assert "DEMO 步骤全文" in tr.content
    assert result.text == "读到了"


# ---------------------------------------------------------------- B-16：frontmatter 解析

def test_frontmatter_block_scalars_and_continuation():
    """B-16：块标量 >-/|、缩进续行、引号包裹、BOM——此前分别解析成
    '>-'、丢弃续行、保留引号、BOM 文件整体不识别。"""
    from svtagent.skills import parse_frontmatter

    meta, body = parse_frontmatter(
        "---\n"
        "name: demo\n"
        "description: >-\n"
        "  第一步做这个\n"
        "  第二步做那个\n"
        "---\n"
        "正文"
    )
    assert meta["name"] == "demo"
    assert meta["description"] == "第一步做这个 第二步做那个"
    assert body == "正文"

    meta2, _ = parse_frontmatter("---\nname: |\n  步骤 1\n  步骤 2\n---\nX")
    assert meta2["name"] == "步骤 1\n步骤 2"

    meta3, _ = parse_frontmatter('---\ndescription: "带引号的说明"\n---\nX')
    assert meta3["description"] == "带引号的说明"

    meta4, body4 = parse_frontmatter("﻿---\nname: bom\n---\n内容")
    assert meta4["name"] == "bom" and body4 == "内容"

    meta5, body5 = parse_frontmatter("---\nname: cont\n  续行内容\n---\nX")
    assert meta5["name"] == "cont 续行内容" and body5 == "X"
