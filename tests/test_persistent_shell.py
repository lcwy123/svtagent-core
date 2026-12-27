"""持久 bash 会话测试：状态跨调用保持、cwd 持久化、超时恢复、错误回喂。

注意：子进程 transport 绑定事件循环，与真实使用一致，每个测试在【单个】
asyncio.run 内连续调用（agent 循环本身就是单循环）。
"""
import asyncio
from pathlib import Path

from svtagent.tools.builtin import MemoryScope, default_tools


def make_tools(tmp_path: Path):
    return {t.name: t for t in default_tools(workdir=tmp_path, memory_scopes=[MemoryScope(name="memory", path=tmp_path / "mem", label="长期记忆")])}


def test_state_persists_across_calls(tmp_path):
    tools = make_tools(tmp_path)
    bash = tools["bash"]

    async def main():
        r1 = await bash.run({"command": "export SVT_TEST=hello_persist"})
        r2 = await bash.run({"command": "echo value=$SVT_TEST"})
        return r1, r2

    r1, r2 = asyncio.run(main())
    assert not r1.is_error
    assert "value=hello_persist" in r2.content  # export 跨调用生效


def test_cwd_persists(tmp_path):
    tools = make_tools(tmp_path)
    (tmp_path / "sub").mkdir()
    bash = tools["bash"]

    async def main():
        r1 = await bash.run({"command": "cd sub && pwd"})
        r2 = await bash.run({"command": "pwd"})
        return r1, r2

    r1, r2 = asyncio.run(main())
    assert "sub" in r1.content
    assert "/sub" in r2.content  # cd 持久生效


def test_cwd_param(tmp_path):
    tools = make_tools(tmp_path)
    prior = tmp_path / "other dir"
    prior.mkdir()
    bash = tools["bash"]

    async def main():
        try:
            ok = await bash.run({"command": "export X=ready\nprintf ok > first", "cwd": prior.name})
            assert not ok.is_error and (prior / "first").read_bytes() == b"ok"
            for cwd in ("no-such-dir", str(tmp_path / "absent")):
                failed = await bash.run({"command": "printf bad > wrong\nprintf bad > second", "cwd": cwd})
                assert not (prior / cwd).exists()
                assert sorted(p.name for p in prior.iterdir()) == ["first"]
                assert failed.is_error and "未执行" in failed.content
            again = await bash.run({"command": 'printf "%s" "$X" > next'})
            assert not again.is_error and (prior / "next").read_bytes() == b"ready"
            await bash.aclose()
            restarted = await bash.run({"command": "printf ok > restarted"})
            assert not restarted.is_error and (prior / "restarted").read_bytes() == b"ok"
        finally:
            await bash.aclose()

    asyncio.run(main())


def test_cwd_dash_survives_restart(tmp_path):
    (tmp_path / "sub").mkdir()
    bash = make_tools(tmp_path)["bash"]

    async def main():
        try:
            entered = await bash.run({"command": "pwd -P", "cwd": "sub"})
            assert not entered.is_error and entered.content == str(tmp_path.resolve() / "sub")
            returned = await bash.run({"command": "pwd -P", "cwd": "-"})
            assert not returned.is_error and returned.content == str(tmp_path.resolve())
            await bash.aclose()
            restarted = await bash.run({"command": "pwd -P"})
            assert not restarted.is_error and restarted.content == returned.content
        finally:
            await bash.aclose()

    asyncio.run(main())


def test_stderr_and_exit_code(tmp_path):
    tools = make_tools(tmp_path)
    bash = tools["bash"]

    async def main():
        r = await bash.run({"command": "echo out; echo err 1>&2"})
        r2 = await bash.run({"command": "sh -c 'exit 3'"})
        r3 = await bash.run({"command": "echo alive"})
        return r, r2, r3

    r, r2, r3 = asyncio.run(main())
    assert "[stderr]" in r.content and "err" in r.content
    assert r2.is_error and "exit code: 3" in r2.content
    # shell 仍然活着（子 shell 退出不影响常驻会话）
    assert not r3.is_error and "alive" in r3.content


def test_timeout_kills_and_recovers(tmp_path):
    tools = make_tools(tmp_path)
    bash = tools["bash"]

    async def main():
        r = await bash.run({"command": "sleep 5", "timeout": 1})
        r2 = await bash.run({"command": "echo recovered"})
        return r, r2

    r, r2 = asyncio.run(main())
    assert r.is_error and "超时" in r.content
    # 超时杀掉旧 shell 后，下次调用自动重启并正常工作
    assert not r2.is_error and "recovered" in r2.content


def test_shell_exit_recovers(tmp_path):
    tools = make_tools(tmp_path)
    bash = tools["bash"]

    async def main():
        r = await bash.run({"command": "echo before"})
        r2 = await bash.run({"command": "exit 7"})  # 杀死常驻 shell
        r3 = await bash.run({"command": "echo after-restart"})
        return r, r2, r3

    r, r2, r3 = asyncio.run(main())
    assert "before" in r.content
    assert r2.is_error
    assert not r3.is_error and "after-restart" in r3.content
