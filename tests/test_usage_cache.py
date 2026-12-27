"""Usage 缓存维度：适配器提取逻辑（__new__ 绕过 SDK 依赖）与累加语义。"""
from types import SimpleNamespace as NS

import pytest

from svtagent.types import Usage


def test_usage_add_carries_cache_fields():
    a = Usage(100, 10, cache_read_tokens=80, cache_write_tokens=5)
    b = Usage(50, 20, cache_read_tokens=30, cache_write_tokens=15)
    c = a + b
    assert (c.input_tokens, c.output_tokens, c.cache_read_tokens, c.cache_write_tokens) == (
        150, 30, 110, 20,
    )


def test_anthropic_usage_sums_cache_into_input():
    """compaction 阈值依赖 input_tokens=总输入；Anthropic 原始值只计未命中部分。"""
    from svtagent.model.anthropic import AnthropicModel

    msg = NS(usage=NS(
        input_tokens=100, output_tokens=20,
        cache_read_input_tokens=900, cache_creation_input_tokens=50,
    ))
    u = AnthropicModel._usage_from(msg)
    assert u.input_tokens == 1050
    assert u.output_tokens == 20
    assert u.cache_read_tokens == 900
    assert u.cache_write_tokens == 50


def test_anthropic_usage_handles_missing_cache_fields():
    from svtagent.model.anthropic import AnthropicModel

    u = AnthropicModel._usage_from(NS(usage=NS(input_tokens=10, output_tokens=2)))
    assert (u.input_tokens, u.output_tokens, u.cache_read_tokens, u.cache_write_tokens) == (10, 2, 0, 0)


def test_chat_usage_flat_cache_fields():
    from svtagent.model.openai_compat import OpenAICompatModel

    u = OpenAICompatModel._usage_from(NS(
        prompt_tokens=1000, completion_tokens=50, prompt_cache_hit_tokens=800,
    ))
    assert (u.input_tokens, u.output_tokens, u.cache_read_tokens) == (1000, 50, 800)


def test_openai_usage_openai_official_shape():
    from svtagent.model.openai_compat import OpenAICompatModel

    u = OpenAICompatModel._usage_from(NS(
        prompt_tokens=1000, completion_tokens=50,
        prompt_cache_hit_tokens=None,
        prompt_tokens_details=NS(cached_tokens=600),
    ))
    assert u.cache_read_tokens == 600
    assert u.input_tokens == 1000  # prompt_tokens 本身是总输入（含命中）


def test_openai_usage_captures_cache_write():
    """OpenAI 官方 prompt_tokens_details.cache_write_tokens 是 prompt 的子集，
    须单独提取为 cache_write_tokens（此前漏映射被算进未缓存输入）。"""
    from svtagent.model.openai_compat import OpenAICompatModel

    u = OpenAICompatModel._usage_from(NS(
        prompt_tokens=1000, completion_tokens=50,
        prompt_cache_hit_tokens=None,
        prompt_tokens_details=NS(cached_tokens=600, cache_write_tokens=150),
    ))
    assert (u.input_tokens, u.output_tokens, u.cache_read_tokens, u.cache_write_tokens) == (
        1000, 50, 600, 150,
    )


def test_openai_usage_no_cache_fields():
    from svtagent.model.openai_compat import OpenAICompatModel

    u = OpenAICompatModel._usage_from(NS(prompt_tokens=100, completion_tokens=5))
    assert (u.input_tokens, u.output_tokens, u.cache_read_tokens, u.cache_write_tokens) == (
        100, 5, 0, 0,
    )


@pytest.mark.parametrize("credentials", [{}, {"api_key": "key", "auth_token": "token"}])
def test_messages_requires_exactly_one_credential(monkeypatch, credentials):
    from svtagent.model.anthropic import AnthropicModel

    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "unrelated")
    with pytest.raises(ValueError, match="只能传其一"):
        AnthropicModel("m", **credentials)


@pytest.mark.parametrize("field", ["api_key", "auth_token"])
def test_messages_only_passes_explicit_credential(monkeypatch, field):
    from unittest.mock import Mock

    from svtagent.model.anthropic import AnthropicModel

    client = Mock()
    monkeypatch.setattr("anthropic.AsyncAnthropic", client)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "unrelated")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unrelated")
    if field == "api_key":
        AnthropicModel("m", api_key="explicit")
    else:
        AnthropicModel("m", auth_token="explicit")
    client.assert_called_once()
    assert client.call_args.kwargs[field] == "explicit"
    other = "api_key" if field == "auth_token" else "auth_token"
    assert client.call_args.kwargs[other] is None


def test_anthropic_model_constructs_real_sdk_explicit_key_env_token(monkeypatch):
    """真 SDK 回归（CI 安装 anthropic extra 后执行）：双凭证场景必须能构造。"""
    anthropic = pytest.importorskip("anthropic")
    if int(anthropic.__version__.split(".")[0]) < 2:
        pytest.skip("仅验证 SDK>=2 的凭证互斥契约")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "env-bearer-token")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from svtagent.model.anthropic import AnthropicModel

    m = AnthropicModel("m", api_key="sk-explicit")
    assert m.client.api_key == "sk-explicit"
    assert m.client.auth_token is None


# ---- 对话前缀增量缓存（消息区第二个 cache_control 断点）----

from svtagent.types import Message, TextBlock, ToolResult, ToolUseBlock


def _make_model():
    from svtagent.model.anthropic import AnthropicModel

    return AnthropicModel.__new__(AnthropicModel)  # 跳过 __init__（不依赖 SDK/网络）


def test_cache_breakpoint_lands_on_last_cacheable_block():
    """常规回合（末条为 tool_results）：断点挂最后一个 tool_result 块。"""
    m = _make_model()
    msgs = [
        Message.user("任务"),
        Message("assistant", [
            TextBlock("先看文件"),
            ToolUseBlock("c1", "read_file", {"path": "x"}),
        ]),
        Message.tool_results([ToolResult("c1", "内容")]),
    ]
    out = m._api_messages(msgs)
    assert m._mark_cache_breakpoint(out) is True
    blocks = out[-1]["content"]
    assert blocks[-1]["cache_control"] == {"type": "ephemeral"}
    assert all("cache_control" not in b for b in blocks[:-1])
    assert all("cache_control" not in b for msg in out[:-1] for b in msg["content"])


def test_cache_breakpoint_skips_raw_thinking_and_falls_back():
    """末块是 thinking（RawBlock 原样往返）时向前回退到 text 块。"""
    from svtagent.types import RawBlock

    m = _make_model()
    msgs = [Message("assistant", [
        RawBlock({"type": "thinking", "thinking": "…", "signature": "sig"}),
        TextBlock("结论"),
    ])]
    out = m._api_messages(msgs)
    assert m._mark_cache_breakpoint(out) is True
    assert out[0]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in out[0]["content"][0]


def test_cache_breakpoint_all_raw_returns_false():
    """整条消息只有不可缓存块：不挂断点（system 断点仍在），返回 False。"""
    from svtagent.types import RawBlock

    m = _make_model()
    out = m._api_messages([Message("assistant", [RawBlock({"type": "thinking"})])])
    assert m._mark_cache_breakpoint(out) is False
    assert "cache_control" not in out[0]["content"][0]


def test_cache_breakpoint_total_never_exceeds_four():
    """system + 末条消息 = 2 个断点，满足 Anthropic ≤4 上限。"""
    m = _make_model()
    msgs = [
        Message.user("任务"),
        Message("assistant", [ToolUseBlock("c1", "read_file", {"path": "x"})]),
        Message.tool_results([ToolResult("c1", "内容")]),
    ]
    out = m._api_messages(msgs)
    m._mark_cache_breakpoint(out)
    total = sum(
        1
        for msg in out
        for b in msg["content"]
        if "cache_control" in b
    )
    assert total == 1  # 消息区恰 1 个；system 断点由 complete() 另挂，合计 2 ≤ 上限 4
