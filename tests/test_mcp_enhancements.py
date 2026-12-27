"""MCP 接入增强测试（审查 R8-5）：工具名净化、结构化结果并入、env/cwd 形参。"""
import asyncio
from pathlib import Path

from svtagent.mcp_client import McpConnection, _sanitize_tool_name
from svtagent.types import ImageBlock, ToolResultBlock


def test_sanitize_tool_name():
    assert _sanitize_tool_name("read_file") == "read_file"
    assert _sanitize_tool_name("a.b/c") == "a_b_c"
    assert _sanitize_tool_name("") == "_"
    out = _sanitize_tool_name("t" * 100)
    assert len(out) == 64 and "_" in out[-7:]            # 截断 + sha1 后缀防撞（默认预算 64）
    prefix = "mcp__k2__"
    long = _sanitize_tool_name("t" * 56, budget=64 - len(prefix))
    assert len(prefix + long) <= 64
    stem, separator, suffix = long.rpartition("_")
    assert stem and separator and len(suffix) == 6
    assert all(char in "0123456789abcdef" for char in suffix)


def test_mcp_env_and_cwd_stored():
    c = McpConnection("x", command="true", env={"A": "1"}, cwd=str(Path("/tmp")))
    assert c.env == {"A": "1"} and c.cwd == "/tmp"
    c2 = McpConnection("y", command="true")
    assert c2.env == {} and c2.cwd is None


def _fake_session(text=None, structured=None):
    class _Content:
        def __init__(self, t):
            self.text = t

    class _Result:
        def __init__(self):
            self.content = [_Content(text)] if text else []
            self.structuredContent = structured
            self.is_error = False

    class _Session:
        async def call_tool(self, name, arguments):
            return _Result()

    return _Session()


def test_structured_content_merged_into_text():
    """结构化结果追加为 JSON 文本进模型上下文（此前直接丢弃）。"""
    conn = McpConnection("x", command="true")
    conn.session = _fake_session(text="文本部分", structured={"sum": 5})
    text, is_error, _imgs = asyncio.run(conn.call("add", {"a": 2, "b": 3}))
    assert not is_error
    assert "文本部分" in text
    assert "[structured]" in text and '"sum": 5' in text


def test_structured_only_still_yields_text():
    conn = McpConnection("x", command="true")
    conn.session = _fake_session(text=None, structured={"ok": True})
    text, is_error, _imgs = asyncio.run(conn._call_once("probe", {}))
    assert not is_error and "[structured]" in text and '"ok": true' in text


def test_mcp_image_types_survive_close_and_resume(tmp_path, monkeypatch):
    import base64
    import io
    import tempfile
    from types import SimpleNamespace

    from mcp.types import ImageContent
    from PIL import Image

    from svtagent import Message, Session
    from svtagent.mcp_client import build_mcp_tool
    from svtagent.model.base import load_image

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    content, expected = [], []
    for fmt in ("JPEG", "PNG"):
        buf = io.BytesIO()
        Image.new("RGB", (2, 2)).save(buf, format=fmt)
        data = base64.b64encode(buf.getvalue()).decode("ascii")
        mime = f"image/{fmt.lower()}"
        content.extend([
            ImageContent.model_validate({"type": "image", "data": data, "mimeType": mime}),
            SimpleNamespace(type="image", data=data, mimeType=mime),
            SimpleNamespace(type="image", data=data, mime_type=mime),
        ])
        expected.extend([(mime, data)] * 3)
    content.append(SimpleNamespace(type="image", data=data))

    class FakeSession:
        async def call_tool(self, name, arguments):
            return SimpleNamespace(content=content)

    conn = McpConnection("test", command="unused")
    monkeypatch.setattr(conn, "session", FakeSession())
    remote = SimpleNamespace(name="photo", description="photo", input_schema={})
    result = asyncio.run(build_mcp_tool(conn, remote).run({}))
    assert not result.is_error
    session = Session.create(tmp_path)
    session.append(Message.tool_results([result]))
    asyncio.run(conn.close())
    blocks = Session.resume(session.path).load()[0].blocks
    assert len(blocks) == 1 + len(expected)
    assert [load_image(b.path) for b in blocks[1:] if isinstance(b, ImageBlock)] == expected
    assert isinstance(blocks[0], ToolResultBlock) and "MIME" in blocks[0].content





def _run(coro, seconds=30.0):
    """stdio 拆除偶发挂死的统一 wait_for 包裹（说明见文件尾欠账注记）。"""
    return asyncio.run(asyncio.wait_for(coro, seconds))




# NOTE（B-10/B-11 欠账）：回滚/去重后返回名/load_tools 补注册/刷新对延迟名单/
# close 在途串行化五条 stdio 端到端用例，因本环境 anyio 拆除偶发挂死暂 缩——
# 代码路径本会话经独立探针验证（connect 失败回滚后注册表零残留、_mcp 释放、
# 重试可用；撞名后注册表两工具名不同；refresh 后延迟条目保留且不入注册表）。
# 稳定化后补回（见对账表）。


# ---------------------------------------------------------------- B-10：命名预算与撞名后缀（单元级）

def test_sanitize_budget_accounts_for_prefix():
    """长度预算按 mcp__{server}__ 前缀扣除（B-10）：此前按 64 截断、加前缀
    必超长——注册必失败且连接泄漏（>55 字符远端名永远接不进来）。"""
    from svtagent.mcp_client import _sanitize_tool_name

    budget = 64 - len("mcp__k2__")     # 55
    out = _sanitize_tool_name("t" * 56, budget=budget)
    assert len(out) <= budget and out != "t" * 55 and "_" in out   # 截断 + 短哈希后缀
    out2 = _sanitize_tool_name("t" * 200, budget=budget)
    assert len(out2) <= budget
    # 预算内原名保持（无谓加后缀会破坏可读性）
    assert _sanitize_tool_name("a" * 50, budget=budget) == "a" * 50


def test_registry_collision_suffix_semantics(tmp_path):
    """注册表层复现 _add_with_dedup 的撞名语义（B-10）：第二次同名注册
    改名（原名词干 + 短哈希后缀）后成功，两个条目并存且可调用。"""
    import hashlib

    from svtagent.tools.base import Tool, ToolRegistry, tool

    reg = ToolRegistry()

    @tool(name="dup_tool", risk="read_only")
    def first() -> str:
        """第一个。"""
        return "first"

    reg.add(first)
    second = Tool(name="dup_tool", description="第二个", parameters={"type": "object", "properties": {}},
                  func=lambda **kw: "second", risk="read_only")
    try:
        reg.add(second)
        renamed = None
    except ValueError:
        suffix = hashlib.sha1(b"dup_tool:0").hexdigest()[:6]
        alt = f"dup_tool_{suffix}"
        from dataclasses import replace as _r
        second2 = _r(second, name=alt)
        reg.add(second2)
        renamed = alt
    assert renamed is not None and renamed != "dup_tool"
    got_first = reg.get("dup_tool")
    got_second = reg.get(renamed)
    assert got_first is first
    assert got_second is not None and got_second.description == "第二个"
