"""记忆分层内核测试（2026-12-18 记忆线，方案 §5.3）。

覆盖：MemoryScope 多范围挂载与 scope 参数（缺省=主范围「默认取最窄」）、
memory_delete、返回值写明范围与可见性、索引注入（名称+首行+大小，上限
200 行/25KB）与系统提示不含宿主路径、空 scopes 不挂记忆工具、写入卫生
规则进工具描述、符号链接不可删（A-1）。
"""
import asyncio
from pathlib import Path

from svtagent import Agent, FakeModel, text_response
from svtagent.tools.builtin import MemoryScope, default_tools
from svtagent.tools.builtin.memory import memory_index_section


def run(coro):
    return asyncio.run(coro)


def _tools(*scopes):
    return {t.name: t for t in default_tools(workdir=Path("/tmp"), memory_scopes=list(scopes))}


def _two_scopes(tmp_path):
    proj = MemoryScope(name="project", path=tmp_path / "proj", label="项目记忆·测试项目（项目成员共享）",
                       brief="项目相关的事实：需求、决策、踩坑")
    user = MemoryScope(name="user", path=tmp_path / "user", label="个人记忆（仅本人可见）",
                       brief="用户明确表达的跨项目偏好")
    return proj, user


def test_default_scope_is_primary(tmp_path):
    """缺省 scope = 第一个挂载范围（主范围）——默认取最窄。"""
    proj, user = _two_scopes(tmp_path)
    tools = _tools(proj, user)
    r = run(tools["memory_write"].run({"name": "决策", "content": "用 SQLite"}))
    assert not r.is_error and "【项目记忆·测试项目（项目成员共享）】" in r.content
    assert "决策" in r.content
    assert (tmp_path / "proj" / "决策.md").exists()
    assert not (tmp_path / "user" / "决策.md").exists()


def test_explicit_scope_routes_to_that_scope(tmp_path):
    proj, user = _two_scopes(tmp_path)
    tools = _tools(proj, user)
    r = run(tools["memory_write"].run({"name": "偏好", "content": "喜欢简洁", "scope": "user"}))
    assert "【个人记忆（仅本人可见）】" in r.content
    assert (tmp_path / "user" / "偏好.md").exists()
    assert not (tmp_path / "proj" / "偏好.md").exists()
    # read 写明来源范围
    rd = run(tools["memory_read"].run({"name": "偏好", "scope": "user"}))
    assert "【个人记忆（仅本人可见）】" in rd.content and "喜欢简洁" in rd.content


def test_unknown_scope_is_tool_error(tmp_path):
    proj, user = _two_scopes(tmp_path)
    tools = _tools(proj, user)
    r = run(tools["memory_read"].run({"name": "x", "scope": "team"}))
    assert r.is_error and "未知记忆范围" in r.content and "project" in r.content


def test_list_groups_all_scopes_by_default(tmp_path):
    proj, user = _two_scopes(tmp_path)
    tools = _tools(proj, user)
    run(tools["memory_write"].run({"name": "甲", "content": "a"}))
    run(tools["memory_write"].run({"name": "乙", "content": "b", "scope": "user"}))
    lst = run(tools["memory_list"].run({}))
    assert "【项目记忆·测试项目（项目成员共享）】" in lst.content
    assert "【个人记忆（仅本人可见）】" in lst.content
    assert "甲" in lst.content and "乙" in lst.content
    only = run(tools["memory_list"].run({"scope": "user"}))
    assert "乙" in only.content and "甲" not in only.content


def test_memory_delete(tmp_path):
    proj, _user = _two_scopes(tmp_path)
    tools = _tools(proj)
    run(tools["memory_write"].run({"name": "旧结论", "content": "x"}))
    r = run(tools["memory_delete"].run({"name": "旧结论"}))
    assert not r.is_error and "已从【项目记忆" in r.content and "旧结论" in r.content
    assert not (tmp_path / "proj" / "旧结论.md").exists()
    # 再删 → 不存在
    r2 = run(tools["memory_delete"].run({"name": "旧结论"}))
    assert r2.is_error and "记忆不存在" in r2.content
    # 路径穿越仍拒
    for bad in ("../evil", "a/b", ".hidden"):
        r3 = run(tools["memory_delete"].run({"name": bad}))
        assert r3.is_error, bad


def test_delete_refuses_symlink(tmp_path):
    """A-1：记忆目录里被种入符号链接——删除拒绝、不跟随（目标文件不动）。"""
    proj, _user = _two_scopes(tmp_path)
    (tmp_path / "proj").mkdir()
    victim = tmp_path / "victim.md"
    victim.write_text("secret")
    (tmp_path / "proj" / "link.md").symlink_to(victim)
    tools = _tools(proj)
    r = run(tools["memory_delete"].run({"name": "link"}))
    assert r.is_error and "不是常规文件" in r.content
    assert victim.exists()


def test_empty_scopes_means_no_memory_tools(tmp_path):
    """空列表 = 显式不挂记忆（无项目的定时任务会话）。"""
    names = {t.name for t in default_tools(workdir=tmp_path, memory_scopes=[])}
    assert not ({"memory_list", "memory_read", "memory_write", "memory_delete"} & names)
    assert "bash" in names


def test_none_scopes_keeps_library_default(tmp_path):
    """不传（None）= 内核默认单范围 <workdir>/.svtagent/memory（库默认行为）。"""
    tools = {t.name: t for t in default_tools(workdir=tmp_path)}
    r = run(tools["memory_write"].run({"name": "n", "content": "c"}))
    assert not r.is_error
    assert (tmp_path / ".svtagent" / "memory" / "n.md").exists()


def test_write_description_has_hygiene_rules(tmp_path):
    proj, user = _two_scopes(tmp_path)
    tools = _tools(proj, user)
    desc = tools["memory_write"].description
    assert "写入卫生规则" in desc
    assert "项目成员共享" in desc and "个人记忆" in desc   # 范围列表进描述
    assert "不记密钥" in desc


def test_index_section_format_and_no_path_leak(tmp_path):
    """索引：各范围分组 + 名称 + 首行 + 大小；不含目录路径（事故逆向溯源链路）。"""
    proj, user = _two_scopes(tmp_path)
    tools = _tools(proj, user)
    run(tools["memory_write"].run({"name": "架构决策", "content": "选 SQLite\n第二行细节"}))
    run(tools["memory_write"].run({"name": "偏好", "content": "简洁", "scope": "user"}))
    sec = memory_index_section([proj, user])
    assert "## 项目记忆·测试项目（项目成员共享）（scope=project）" in sec
    assert "- 架构决策（" in sec and "选 SQLite" in sec
    assert "第二行细节" not in sec                       # 只有首行
    assert "## 个人记忆（仅本人可见）（scope=user）" in sec
    assert str(tmp_path) not in sec                      # 绝不暴露路径
    assert "回答引用记忆时须说明来源范围" in sec


def test_index_limits(tmp_path):
    """上限 200 行 / 25KB 截断。"""
    proj, _user = _two_scopes(tmp_path)
    tools = _tools(proj)
    for i in range(260):
        run(tools["memory_write"].run({"name": f"m{i:03d}", "content": "x"}))
    sec = memory_index_section([proj])
    assert len(sec.splitlines()) <= 220
    assert "已截断" in sec
    # 25KB 上限：长首行条目（首行保留 80 字符 ≈ 240 字节，130 条超 25KB）
    big = MemoryScope(name="p", path=tmp_path / "big", label="大")
    tools2 = _tools(big)
    for i in range(130):
        run(tools2["memory_write"].run({"name": f"b{i:03d}", "content": "长" * 2000}))
    sec2 = memory_index_section([big], max_bytes=25 * 1024)
    assert len(sec2.encode("utf-8")) <= 26 * 1024 + 200
    assert "已截断" in sec2


def test_system_prompt_has_index_and_no_data_paths(tmp_path):
    """系统提示：注入记忆索引段；不再出现「长期记忆目录: <路径>」那一行。"""
    proj, user = _two_scopes(tmp_path)
    tools = list(_tools(proj, user).values())
    tools_by_name = {t.name: t for t in tools}
    run(tools_by_name["memory_write"].run({"name": "结论", "content": "要点"}))
    agent = Agent(FakeModel([text_response("好")]), tools=tools, workdir=tmp_path,
                  memory_scopes=[proj, user])
    prompt = agent._system_prompt()
    assert "长期记忆目录" not in prompt
    assert str(tmp_path / "proj") not in prompt
    assert "结论" in prompt and "项目成员共享" in prompt
    assert "记忆" in prompt


def test_agent_memory_scopes_default(tmp_path):
    agent = Agent(FakeModel([text_response("好")]), workdir=tmp_path)
    assert len(agent.memory_scopes) == 1
    assert agent.memory_scopes[0].name == "memory"
    assert agent.memory_scopes[0].path == tmp_path.resolve() / ".svtagent" / "memory"
    # 空列表：无记忆工具、系统提示无记忆段
    agent2 = Agent(FakeModel([text_response("好")]), workdir=tmp_path, memory_scopes=[])
    assert "memory_list" not in {t.name for t in agent2.registry.all()}
    assert "长期记忆" not in agent2._system_prompt()


def test_spawn_inherits_scopes(tmp_path):
    """_spawn 派生沿用父代理的记忆挂载（方案 §5.4 子代理一行）。"""
    proj, user = _two_scopes(tmp_path)
    agent = Agent(FakeModel([text_response("好")]), workdir=tmp_path,
                  memory_scopes=[proj, user])
    child = agent._spawn()
    assert [s.name for s in child.memory_scopes] == ["project", "user"]
    assert child._memory_index == agent._memory_index
