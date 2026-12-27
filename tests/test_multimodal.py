"""多模态测试：ImageBlock 序列化、两线 wire 格式、降级策略、自动缩图、read_image 工具、compaction 占位。"""
import base64
from types import SimpleNamespace as NS

import pytest

from svtagent.model.base import MAX_IMAGE_BYTES, image_media_type, load_image
from svtagent.types import (
    ImageBlock,
    Message,
    TextBlock,
    ToolResult,
    ToolResultBlock,
    ToolUseBlock,
    message_from_dict,
    message_to_dict,
)

# ---------------------------------------------------------------- 类型与序列化


def test_image_block_roundtrip():
    m = Message("user", [TextBlock("看这张图"), ImageBlock("/tmp/a.png")])
    d = message_to_dict(m)
    assert d["content"][1] == {"type": "image", "path": "/tmp/a.png"}
    m2 = message_from_dict(d)
    assert isinstance(m2.blocks[1], ImageBlock) and m2.blocks[1].path == "/tmp/a.png"


def test_tool_results_pack_images_after_blocks():
    r = ToolResult("call_1", "截图完成", images=["/tmp/shot.png"])
    m = Message.tool_results([r])
    kinds = [type(b).__name__ for b in m.blocks]
    assert kinds == ["ToolResultBlock", "ImageBlock"]
    image = m.blocks[1]
    assert isinstance(image, ImageBlock) and image.path == "/tmp/shot.png"


# ---------------------------------------------------------------- 共享加载辅助


def test_load_image_helper(tmp_path):
    p = tmp_path / "a.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    loaded = load_image(str(p))
    assert not isinstance(loaded, str)
    mime, b64 = loaded
    assert mime == "image/png"
    assert base64.b64decode(b64) == b"\x89PNG\r\n\x1a\nfake"

    assert isinstance(load_image(str(tmp_path / "ghost.png")), str)  # 缺失 -> 占位
    q = tmp_path / "b.txt"
    q.write_text("x")
    assert isinstance(load_image(str(q)), str)  # 不支持的扩展名
    big = tmp_path / "c.png"
    big.write_bytes(b"\x00" * (MAX_IMAGE_BYTES + 1))
    assert "过大" in load_image(str(big))


def test_image_media_type():
    assert image_media_type("a.PNG") == "image/png"
    assert image_media_type("a.jpeg") == "image/jpeg"
    assert image_media_type("a.bmp") is None


def _anthropic():
    from svtagent.model.anthropic import AnthropicModel
    return AnthropicModel.__new__(AnthropicModel)


def test_anthropic_blocks_image_and_degrade(tmp_path):
    m = _anthropic()
    p = tmp_path / "a.png"
    p.write_bytes(b"PNGDATA")
    blocks = m._blocks(Message("user", [ImageBlock(str(p))]))
    assert blocks[0]["type"] == "image"
    assert blocks[0]["source"]["media_type"] == "image/png"
    assert base64.b64decode(blocks[0]["source"]["data"]) == b"PNGDATA"

    blocks2 = m._blocks(Message("user", [ImageBlock(str(tmp_path / "ghost.png"))]))
    assert blocks2[0] == {"type": "text", "text": "[图片丢失: " + str(tmp_path / "ghost.png") + "]"}


# ---------------------------------------------------------------- OpenAI chat 线


def _openai(**kw):
    from svtagent.model.openai_compat import OpenAICompatModel
    m = OpenAICompatModel.__new__(OpenAICompatModel)
    m.api = "chat"
    m.supports_images = True
    for k, v in kw.items():
        setattr(m, k, v)
    return m


def test_openai_chat_user_image_part(tmp_path):
    m = _openai()
    p = tmp_path / "a.png"
    p.write_bytes(b"PNG")
    msgs = [Message("user", [TextBlock("描述这张图"), ImageBlock(str(p))])]
    out = m._messages(msgs, system=None)
    assert out[0]["role"] == "user"
    parts = out[0]["content"]
    assert parts[0] == {"type": "text", "text": "描述这张图"}
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_openai_chat_degrades_when_images_off(tmp_path):
    m = _openai(supports_images=False)
    p = tmp_path / "a.png"
    p.write_bytes(b"PNG")
    out = m._messages([Message("user", [ImageBlock(str(p))])], system=None)
    assert out[0]["content"] == f"[图片: {p}]"


def test_openai_chat_tool_result_images_become_followup_user(tmp_path):
    """OpenAI tool 消息只能文本：结果图片转为紧随其后的独立 user 消息。"""
    m = _openai()
    p = tmp_path / "shot.png"
    p.write_bytes(b"PNG")
    msgs = [Message.tool_results([ToolResult("call_1", "截图完成", images=[str(p)])])]
    out = m._messages(msgs, system=None)
    assert out[0]["role"] == "tool" and out[0]["content"] == "截图完成"
    assert out[1]["role"] == "user"
    assert out[1]["content"][1]["type"] == "image_url"


def test_openai_chat_merges_consecutive_same_role_messages():
    """相邻同角色消息合并为一条（与 Anthropic 适配器同款行为）。

    run 中途失败后接续 run（或中止修复）会产生连续 user 消息；部分严格
    compatible 端点拒收同角色相邻消息，chat 线在此归并。role:"tool" 不参与
    合并（API 要求按 call_id 逐条），且天然阻断两侧 user 的相邻合并。
    """
    m = _openai()
    msgs = [
        Message.user("第一问"),
        Message.user("第二问"),
        Message.assistant("先答"),
        Message.assistant("补充"),
        Message.user("第三问"),
    ]
    out = m._messages(msgs, system=None)
    assert [o["role"] for o in out] == ["user", "assistant", "user"]
    assert out[0]["content"] == "第一问\n第二问"
    assert out[1]["content"] == "先答\n补充"
    assert out[2]["content"] == "第三问"


def test_openai_chat_merge_keeps_tool_messages_separate():
    """tool 结果逐条保留（按 call_id 配对），不并入相邻 user；拆分出的
    文本 user 与紧随的纯文本 user 相邻时同样合并。"""
    m = _openai()
    msgs = [
        Message.assistant("看一下"),
        Message("user", [ToolResultBlock("call_1", "文件内容"), TextBlock("帮我总结")]),
        Message.user("继续"),
    ]
    out = m._messages(msgs, system=None)
    assert [o["role"] for o in out] == ["assistant", "tool", "user"]
    assert out[1]["content"] == "文件内容"
    assert out[2]["content"] == "帮我总结\n继续"


# ---------------------------------------------------------------- Responses 线


def test_responses_input_formats():
    m = _openai(api="responses")
    msgs = [
        Message.user("任务"),
        Message("assistant", [
            TextBlock("我看一下"),
            ToolUseBlock("call_1", "read_image", {"path": "a.png"}),
        ]),
        Message.tool_results([ToolResult("call_1", "已读入")]),
    ]
    out = m._responses_input(msgs)
    assert out[0] == {"role": "user", "content": [{"type": "input_text", "text": "任务"}]}
    assert out[1] == {"role": "assistant", "content": "我看一下"}
    assert out[2] == {"type": "function_call", "call_id": "call_1", "name": "read_image",
                      "arguments": '{"path": "a.png"}'}
    assert out[3] == {"type": "function_call_output", "call_id": "call_1", "output": "已读入"}


def test_responses_input_image_and_reasoning_passthrough(tmp_path):
    from svtagent.types import RawBlock, TextBlock

    m = _openai(api="responses")
    p = tmp_path / "a.png"
    p.write_bytes(b"PNG")
    reasoning = {"type": "reasoning", "summary": []}
    msgs = [
        Message("user", [ImageBlock(str(p))]),
        Message("assistant", [RawBlock(reasoning), TextBlock("好")]),
    ]
    out = m._responses_input(msgs)
    assert out[0]["content"][1] == {
        "type": "input_image",
        "image_url": f"data:image/png;base64,{base64.b64encode(b'PNG').decode()}",
    }
    assert out[1] == reasoning  # RawBlock 原样回传（推理模型的 reasoning 项）
    assert out[2]["role"] == "assistant"


def test_responses_tools_flat_format():
    from svtagent.tools.base import tool

    @tool(name="t1")
    def t1() -> str:
        """测试。"""
        return "ok"

    m = _openai(api="responses")
    out = m._responses_tools([t1])
    assert out[0]["type"] == "function" and "function" not in out[0]  # 扁平，无嵌套
    assert out[0]["name"] == "t1"
    assert out[0]["strict"] is False


def test_responses_from_final_response():
    m = _openai(api="responses")
    final = NS(
        output=[
            NS(type="reasoning", model_dump=lambda: {"type": "reasoning", "summary": []}),
            NS(type="message", content=[NS(type="output_text", text="答案是 2")]),
            NS(type="function_call", call_id="c9", name="add", arguments='{"a": 1, "b": 1}'),
        ],
        usage=NS(input_tokens=100, output_tokens=10,
                 input_tokens_details=NS(cached_tokens=80, cache_write_tokens=12)),
        incomplete_details=None,
    )
    r = m._responses_from(final, streamed_text="")
    assert r.text == "答案是 2"
    assert r.tool_calls[0].id == "c9" and r.tool_calls[0].input == {"a": 1, "b": 1}
    assert r.stop_reason == "tool_use"  # 有调用优先
    assert r.usage.input_tokens == 100 and r.usage.cache_read_tokens == 80
    assert r.usage.cache_write_tokens == 12
    from svtagent.types import RawBlock as _RB
    assert isinstance(r.message.blocks[0], _RB) and r.message.blocks[0].source == "openai-responses"

    # 截断停止
    final2 = NS(output=[], usage=NS(input_tokens=1, output_tokens=1,
                                    input_tokens_details=None),
                incomplete_details=NS(reason="max_output_tokens"))
    r2 = m._responses_from(final2)
    assert r2.stop_reason == "max_tokens" and r2.text == ""


# ---------------------------------------------------------------- 自动缩图（vision extra）


def test_load_image_omits_when_jpeg_cannot_fit(tmp_path):
    from PIL import Image

    path = tmp_path / "small.png"
    Image.new("RGB", (10, 10)).save(path)
    result = load_image(str(path), max_bytes=10)
    assert isinstance(result, str) and "省略" in result


def test_load_image_auto_downscale(tmp_path):
    """装了 pillow：超限图片自动降采样转 JPEG，不再降级占位。"""
    pytest.importorskip("PIL")
    import io
    import random

    from PIL import Image

    p = tmp_path / "huge.png"
    img = Image.new("RGB", (2200, 1400))
    rnd = random.Random(7)
    img.putdata([(rnd.randint(0, 255), rnd.randint(0, 255), rnd.randint(0, 255))
                 for _ in range(2200 * 1400)])  # 随机噪声：PNG 压缩不动，必然超限
    buf = io.BytesIO()
    img.save(buf, "PNG")
    p.write_bytes(buf.getvalue())
    assert p.stat().st_size > 200_000

    result = load_image(str(p), max_bytes=200_000)  # 人为压低上限触发缩图
    assert not isinstance(result, str)  # 不是占位文本
    mime, b64 = result
    assert mime == "image/jpeg"  # 缩图统一转 JPEG
    assert len(base64.b64decode(b64)) <= 200_000


def test_load_image_oversize_without_pillow_degrades(tmp_path, monkeypatch):
    """没装 pillow：保持原降级行为，提示里带安装方式。"""
    import builtins

    real_import = builtins.__import__

    def no_pil(name, *args, **kwargs):
        if name == "PIL":
            raise ImportError("no pillow")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pil)
    p = tmp_path / "big.png"
    p.write_bytes(b"\x89PNG\r\n" + b"\x00" * (MAX_IMAGE_BYTES + 1))
    result = load_image(str(p))
    assert isinstance(result, str)
    assert "pip install pillow" in result


# ---------------------------------------------------------------- read_image 工具与 compaction


def test_read_image_tool(tmp_path):
    import asyncio

    from svtagent.tools.builtin import read_image_tool

    t = read_image_tool(tmp_path)
    p = tmp_path / "shot.png"
    p.write_bytes(b"\x89PNG\r\n" + b"\x00" * 32)

    r = asyncio.run(t.run({"path": "shot.png"}))
    assert not r.is_error and r.images == [str(p)]
    assert "shot.png" in r.content

    r2 = asyncio.run(t.run({"path": "ghost.png"}))
    assert r2.is_error and "不存在" in r2.content

    (tmp_path / "x.txt").write_text("x")
    r3 = asyncio.run(t.run({"path": "x.txt"}))
    assert r3.is_error and "不支持的图片格式" in r3.content

    big = tmp_path / "big.png"
    big.write_bytes(b"\x00" * (MAX_IMAGE_BYTES + 1))
    r4 = asyncio.run(t.run({"path": "big.png"}))
    from importlib.util import find_spec

    if find_spec("PIL") is not None:
        assert not r4.is_error and "自动缩图" in r4.content
    else:
        assert r4.is_error and "过大" in r4.content


def test_compaction_renders_image_placeholder():
    from svtagent.compaction import render_for_summary

    msgs = [Message("user", [TextBlock("看图"), ImageBlock("/tmp/pic.png")])]
    text = render_for_summary(msgs)
    assert "[图片: /tmp/pic.png]" in text
    assert "base64" not in text.lower()


# ---- load_image 编码缓存（历史图片每轮补全不再重读重编码）----


def test_load_image_caches_by_file_signature(tmp_path, monkeypatch):
    """同签名二次调用不再读盘；mtime 变化后重读（新键）。"""
    p = tmp_path / "pic.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    from pathlib import Path as _Path

    reads = {"n": 0}
    real_read = _Path.read_bytes

    def counting_read(self):
        reads["n"] += 1
        return real_read(self)

    monkeypatch.setattr(_Path, "read_bytes", counting_read)

    from svtagent.model.base import load_image

    first = load_image(str(p))
    second = load_image(str(p))
    assert first == second
    assert reads["n"] == 1  # 第二次命中缓存

    import os

    os.utime(p, (1000000, 1000000))  # mtime 变化 -> 新键 -> 重读
    load_image(str(p))
    assert reads["n"] == 2


def test_load_image_missing_still_degrades(tmp_path):
    """缓存化后丢失路径仍返回占位文本（不抛异常）。"""
    from svtagent.model.base import load_image

    out = load_image(str(tmp_path / "不存在.png"))
    assert "图片丢失" in out


def test_image_bomb_pixel_capped_before_decode(tmp_path):
    """解压炸弹（A-10）：像素数超上限时不进全量解码，直接降级占位。
    用 1.44 亿像素但文件很小的 PNG + 调低 max_bytes 强制走缩图路径。"""
    import io

    from PIL import Image

    from svtagent.model import base as imgbase

    buf = io.BytesIO()
    Image.new("L", (12000, 12000), 0).save(buf, format="PNG")   # 1.44 亿像素，文件极小
    p = tmp_path / "bomb.png"
    p.write_bytes(buf.getvalue())
    out = imgbase.load_image(str(p), max_bytes=1)   # 强制进入 _downscale（解码点）
    assert isinstance(out, str) and ("过大" in out or "省略" in out)
    # 正常小图不受影响（默认上限内，不经缩图路径）
    buf2 = io.BytesIO()
    Image.new("RGB", (100, 100), (1, 2, 3)).save(buf2, format="PNG")
    p2 = tmp_path / "ok.png"
    p2.write_bytes(buf2.getvalue())
    ok = imgbase.load_image(str(p2))
    assert isinstance(ok, tuple) and ok[0] == "image/png"
