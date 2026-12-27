"""真实适配器的挂起 → 续跑回归（FX-1，2026-11-29 E2E 计划）。

test_suspend.py 的 closable 替身验证内核不关「模型」这个对象；本文件换成
**真实的 OpenAICompatModel / AnthropicModel**——客户端与 aclose 都是真实
实现，只把 complete() 换成脚本。一旦挂起路径把客户端关掉（0.8.0 回归），
守卫就会复现与线上一致的
`RuntimeError: Cannot send a request, as the client has been closed.`
（0.8.0 起两个适配器的内层 httpx 客户端都带 is_closed 属性，经实测确认）。

不发任何网络请求：客户端指向 127.0.0.1:9（discard 端口）且 complete 被
替换；凭证用假值。
"""
import asyncio

import pytest

from svtagent import Agent
from svtagent.model.anthropic import AnthropicModel
from svtagent.model.openai_compat import OpenAICompatModel
from svtagent.permissions import Allow, Suspend
from svtagent.testing import text_response, tool_call_response
from svtagent.tools.base import tool
from svtagent.types import ModelResponse

_BASE = "http://127.0.0.1:9/v1"


@tool(name="deploy", risk="dangerous")
def deploy(env: str) -> str:
    """部署到指定环境。

    Args:
        env: 目标环境名。
    """
    return f"已部署到 {env}"


def _hook(t, args):
    return Suspend(reason="生产环境需人工审批") if t.name == "deploy" else Allow()


class _OpenAIScripted(OpenAICompatModel):
    """真实客户端 + 真实 aclose，只替换 complete 为脚本；进脚本前先查真实
    内层客户端的 is_closed，已关闭就抛与线上一致的 RuntimeError。"""

    def __init__(self, responses) -> None:
        super().__init__("scripted-openai", base_url=_BASE, api_key="test")
        self._responses = list(responses)
        self.calls = 0

    async def complete(self, messages, tools, *, system=None, on_delta=None,
                       on_thinking=None, opts=None, dynamic_system=None) -> ModelResponse:
        if getattr(getattr(self.client, "_client", None), "is_closed", False):
            raise RuntimeError("Cannot send a request, as the client has been closed.")
        self.calls += 1
        resp = self._responses.pop(0)
        return resp


class _AnthropicScripted(AnthropicModel):
    """同上，anthropic 线。"""

    def __init__(self, responses) -> None:
        super().__init__("scripted-anthropic", base_url=_BASE, api_key="test")
        self._responses = list(responses)
        self.calls = 0

    async def complete(self, messages, tools, *, system=None, on_delta=None,
                       on_thinking=None, opts=None, dynamic_system=None) -> ModelResponse:
        if getattr(getattr(self.client, "_client", None), "is_closed", False):
            raise RuntimeError("Cannot send a request, as the client has been closed.")
        self.calls += 1
        return self._responses.pop(0)


def _make(model_cls, responses, tmp_path):
    model = model_cls(responses)
    agent = Agent(model, [deploy], workdir=tmp_path,
                  permission_mode="allow_all", permission_hook=_hook)
    return model, agent


@pytest.mark.parametrize("model_cls", [_OpenAIScripted, _AnthropicScripted],
                         ids=["openai", "anthropic"])
def test_suspend_resume_keeps_real_client(tmp_path, model_cls):
    """挂起 → 批准 → 续跑：两次模型请求都真实执行（0.8.0 在第二次请求崩溃）。"""
    model, agent = _make(model_cls, [
        tool_call_response(("deploy", {"env": "prod"})),
        text_response("部署完成，任务结束"),
    ], tmp_path)

    result = asyncio.run(agent.run("部署到 prod"))
    assert result.stop_reason == "suspended"
    final = asyncio.run(agent.resume(Allow()))
    assert final.stop_reason == "end_turn"
    assert "部署完成" in final.text
    assert model.calls == 2


@pytest.mark.parametrize("model_cls", [_OpenAIScripted, _AnthropicScripted],
                         ids=["openai", "anthropic"])
def test_double_suspend_resume_keeps_real_client(tmp_path, model_cls):
    """连环审批：挂起 → 续跑 → 再挂起 → 再续跑，四次模型请求全部执行。"""
    model, agent = _make(model_cls, [
        tool_call_response(("deploy", {"env": "prod"})),
        tool_call_response(("deploy", {"env": "stage"})),
        text_response("两环境部署完成"),
    ], tmp_path)

    assert asyncio.run(agent.run("部署到 prod")).stop_reason == "suspended"
    assert asyncio.run(agent.resume(Allow())).stop_reason == "suspended"
    final = asyncio.run(agent.resume(Allow()))
    assert final.stop_reason == "end_turn"
    assert "两环境部署完成" in final.text
    assert model.calls == 3


@pytest.mark.parametrize("model_cls", [_OpenAIScripted, _AnthropicScripted],
                         ids=["openai", "anthropic"])
def test_agent_close_closes_real_client(tmp_path, model_cls):
    """对照：close() 的终结性释放不变——真实客户端被关闭且拒绝服务。"""
    model, agent = _make(model_cls, [text_response("好的")], tmp_path)
    asyncio.run(agent.run("你好"))
    inner = model.client._client
    assert inner.is_closed is False
    asyncio.run(agent.close())
    assert inner.is_closed is True
    with pytest.raises(RuntimeError, match="client has been closed"):
        asyncio.run(model.complete([], []))
