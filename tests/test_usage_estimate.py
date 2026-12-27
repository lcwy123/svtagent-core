"""OpenAI 线无 usage 时的估算补齐（审查 R3-6）。

compaction 阈值依赖 usage.input_tokens 作为上下文读数——provider 不回传
usage 的端点上，长会话永远不会自动压缩。现在按字符数估算补上。
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import patch

from svtagent import Message
from svtagent.model.openai_compat import OpenAICompatModel


class _FakeStream:
    def __init__(self, usage):
        self._usage = usage
        self._done = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._done:
            raise StopAsyncIteration
        self._done = True
        chunk = SimpleNamespace()
        choice = SimpleNamespace()
        delta = SimpleNamespace()
        delta.content = "你好"
        delta.tool_calls = None
        delta.reasoning_content = None
        choice.delta = delta
        choice.finish_reason = "stop"
        chunk.choices = [choice]
        chunk.usage = self._usage
        return chunk


def _model_with_stream(usage) -> OpenAICompatModel:
    async def create(**kwargs):
        return _FakeStream(usage)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with patch("openai.AsyncOpenAI", return_value=client):
        return OpenAICompatModel("m", api="chat", api_key="test-dummy")


def test_usage_estimated_when_provider_reports_none():
    model = _model_with_stream(usage=None)
    resp = asyncio.run(model.complete([Message.user("你好" * 300)], [], system="系统提示"))
    assert resp.usage.input_tokens > 0   # 估算补齐（原为 0 → 永不压缩）
    assert resp.text == "你好"


def test_provider_usage_not_overwritten():
    usage = SimpleNamespace(prompt_tokens=55, completion_tokens=7,
                            prompt_cache_hit_tokens=None,
                            prompt_tokens_details=None)
    model = _model_with_stream(usage=usage)
    resp = asyncio.run(model.complete([Message.user("你好" * 300)], [], system="系统提示"))
    assert resp.usage.input_tokens == 55 and resp.usage.output_tokens == 7
