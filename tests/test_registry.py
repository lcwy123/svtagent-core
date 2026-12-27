"""ToolRegistry 测试：命名约束、risk 校验、重名拒绝、稳定排序。"""
import warnings

import pytest

from svtagent import Tool, ToolRegistry, tool


def make(name: str, **kwargs) -> Tool:
    @tool(name=name, **kwargs)
    async def any_tool(x: int = 0) -> str:
        """占位工具。"""
        return str(x)

    return any_tool


def test_add_get():
    reg = ToolRegistry()
    t = make("alpha")
    reg.add(t)
    assert reg.get("alpha") is t
    assert reg.get("missing") is None
    assert reg.names() == ["alpha"]


def test_duplicate_name_rejected():
    reg = ToolRegistry()
    reg.add(make("dup"))
    with pytest.raises(ValueError, match="重名"):
        reg.add(make("dup"))


def test_invalid_name_rejected():
    reg = ToolRegistry()
    with pytest.raises(ValueError):
        reg.add(make("has space"))
    with pytest.raises(ValueError):
        reg.add(make("x" * 65))


def test_invalid_risk_rejected():
    """risk 拼错（如漏下划线）必须在注册时拦截，而不是静默注册后行为错乱。"""
    reg = ToolRegistry()
    for bad in ("readonly", "read-only", "WRITE", "safe", ""):
        with pytest.raises(ValueError, match="risk 非法"):
            reg.add(make(f"bad_{abs(hash(bad))}", risk=bad))


def test_parallel_safe_non_read_only_warns():
    """parallel_safe 是「只读无副作用」承诺，配非 read_only 的 risk 应当告警。"""
    reg = ToolRegistry()
    with pytest.warns(UserWarning, match="parallel_safe"):
        reg.add(make("racy", parallel_safe=True, risk="write"))

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # 合法组合不得产生任何告警
        reg.add(make("clean", parallel_safe=True, risk="read_only"))
        reg.add(make("web", risk="network"))


def test_all_sorted_stable():
    reg = ToolRegistry()
    for n in ("charlie", "alpha", "bravo"):
        reg.add(make(n))
    assert [t.name for t in reg.all()] == ["alpha", "bravo", "charlie"]
