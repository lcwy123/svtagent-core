"""测试辅助自身的契约（FX-3，2026-11-29 E2E 计划）：closable 替身「关闭后拒绝服务」。

背景：FakeModel 继承 Model 基类的空操作 aclose——close() 调它等于没调，
关闭后 complete() 照常成功。真实客户端的语义是「关了就不能再发请求」，
替身没有建模这一点，审批挂起关闭模型客户端的回归（0.8.0，FX-1）因此在
全部既有测试中不可见。closable=True 让替身具备与真实一致的生命周期。
"""
import asyncio

import pytest

from svtagent import FakeModel, text_response


def test_default_fake_keeps_noop_aclose():
    """默认构造保持基类空操作语义：aclose 之后请求照常成功（既有用例零影响）。"""
    m = FakeModel([text_response("好的")])
    assert m.closed is False
    asyncio.run(m.aclose())
    assert m.closed is False   # 非 closable：不建模生命周期
    resp = asyncio.run(m.complete([], []))
    assert resp.text == "好的"


def test_closable_close_rejects_requests():
    """closable=True：aclose 置 closed，complete() 抛与真实 SDK 同文的 RuntimeError。"""
    m = FakeModel([text_response("好的")], closable=True)
    assert m.closed is False
    # 关闭前可正常使用
    resp = asyncio.run(m.complete([], []))
    assert resp.text == "好的"
    asyncio.run(m.aclose())
    assert m.closed is True
    with pytest.raises(RuntimeError, match="client has been closed"):
        asyncio.run(m.complete([], []))


def test_closable_aclose_idempotent():
    """aclose 可重复调用（与真实客户端契约一致）。"""
    m = FakeModel([text_response("好的")], closable=True)
    asyncio.run(m.aclose())
    asyncio.run(m.aclose())
    assert m.closed is True
