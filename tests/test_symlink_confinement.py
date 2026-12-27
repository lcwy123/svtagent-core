"""叶子路径约束（2026-11-28 审查 A-1）：

工作目录里被种入符号链接（沙箱容器对 bind-mount 的 workdir、一次已获批的
bash、或自带软链的解压内容都可能种入）时，逐个工具核对读写都不能跟着链接
穿出工作目录；写工具在「真实目录 / 软链」被并发翻转时也不越界（TOCTOU）。
"""
import asyncio
import os
import shutil
import threading
import time

import pytest

from svtagent.tools.builtin import default_tools


@pytest.fixture()
def env(tmp_path):
    wd = tmp_path / "wd"
    wd.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("OUTSIDE-SECRET line1\nline2\n", encoding="utf-8")
    (outside / "victim_mem.txt").write_text("original-mem\n", encoding="utf-8")
    (outside / "victim_todo.json").write_text("[]", encoding="utf-8")
    (wd / "leak.txt").symlink_to(outside / "secret.txt")          # 文件软链
    (wd / "linkdir").symlink_to(outside)                          # 目录软链
    mem = wd / ".svtagent" / "memory"
    mem.mkdir(parents=True)
    (mem / "leak.md").symlink_to(outside / "secret.txt")
    (mem / "pwn.md").symlink_to(outside / "victim_mem.txt")
    (wd / ".svtagent" / "todos.json").symlink_to(outside / "victim_todo.json")
    fifo = wd / "pipe"
    os.mkfifo(fifo)
    tools = {t.name: t for t in default_tools(wd, confine_reads=True)}
    return wd, outside, tools, fifo


def run(tool, **args):
    return asyncio.run(tool.run(args))


def test_symlink_reads_rejected(env):
    _wd, _outside, tools, _fifo = env
    r = run(tools["read_file"], path="leak.txt")
    assert r.is_error and ("工作目录之外" in r.content or "符号链接" in r.content)
    r = run(tools["read_file"], path="linkdir/secret.txt")
    assert r.is_error and ("工作目录之外" in r.content or "符号链接" in r.content)
    r = run(tools["grep"], pattern="OUTSIDE-SECRET", path=".")
    assert not r.is_error
    assert "OUTSIDE-SECRET" not in r.content
    assert "已跳过" in r.content                      # 软链被跳过并有提示
    r = run(tools["memory_read"], name="leak")
    assert r.is_error
    r = run(tools["glob"], pattern="linkdir/*")
    assert not r.is_error and "victim" not in r.content and "secret" not in r.content
    r = run(tools["glob"], pattern="**/*")
    assert "secret.txt" not in r.content and "victim" not in r.content
    listed = run(tools["memory_list"])
    assert "leak" not in listed.content and "pwn" not in listed.content


def test_symlink_writes_do_not_reach_outside(env):
    """replace-over-symlink 语义：写成功时替换的是界内目录项（链接被界内真实
    文件取代），界外目标永不被触碰；目录分量是软链时整个写入被拒。"""
    wd, outside, tools, _fifo = env
    r = run(tools["memory_write"], name="pwn", content="clobbered\n")
    assert not r.is_error
    assert (outside / "victim_mem.txt").read_text(encoding="utf-8") == "original-mem\n"
    assert (wd / ".svtagent" / "memory" / "pwn.md").is_file()      # 链接已被界内文件取代
    assert not (wd / ".svtagent" / "memory" / "pwn.md").is_symlink()
    r = run(tools["todo_write"], todos=[{"content": "t", "status": "pending"}])
    assert not r.is_error
    assert (outside / "victim_todo.json").read_text(encoding="utf-8") == "[]"
    assert (wd / ".svtagent" / "todos.json").is_file() and not (wd / ".svtagent" / "todos.json").is_symlink()
    r = run(tools["write_file"], path="linkdir/planted.txt", content="x")
    assert r.is_error                       # 目录分量是软链 → 整体拒绝
    assert not (outside / "planted.txt").exists()
    r = run(tools["edit_file"], path="leak.txt", old_string="line1", new_string="X")
    assert r.is_error
    assert (outside / "secret.txt").read_text(encoding="utf-8").startswith("OUTSIDE-SECRET")


def test_platform_persistence_files_protected(env):
    wd, _outside, tools, _fifo = env
    for target in (".svtagent/trace.jsonl", ".svtagent/job.json",
                   ".svtagent/sessions/abc123.jsonl"):
        r = run(tools["write_file"], path=target, content="forged")
        assert r.is_error and "持久化文件" in r.content, target
    r = run(tools["edit_file"], path=".svtagent/trace.jsonl",
            old_string="a", new_string="b")
    assert r.is_error and "持久化文件" in r.content
    # 工作数据不受限：memory / todos / skills 照常可写
    r = run(tools["memory_write"], name="ok", content="fine\n")
    assert not r.is_error
    assert (wd / ".svtagent" / "memory" / "ok.md").read_text(encoding="utf-8") == "fine\n"


def test_fifo_rejected_fast(env):
    _wd, _outside, tools, _fifo = env

    async def go():
        return await asyncio.wait_for(tools["read_file"].run({"path": "pipe"}), timeout=2)

    r = asyncio.run(go())      # FIFO 的 open 不会被挂住（O_NONBLOCK），且拒绝在 lstat 就发生
    assert r.is_error


def test_nonconfine_reads_symlink_still_allowed(tmp_path):
    """库默认（confine_reads=False）读软链保持旧行为——约束只属于多租户开关。"""
    wd = tmp_path / "wd"
    wd.mkdir()
    outside = tmp_path / "out"
    outside.mkdir()
    (outside / "s.txt").write_text("VISIBLE\n", encoding="utf-8")
    (wd / "link.txt").symlink_to(outside / "s.txt")
    tools = {t.name: t for t in default_tools(wd, confine_reads=False)}
    r = run(tools["read_file"], path="link.txt")
    assert not r.is_error and "VISIBLE" in r.content


def test_write_toctou_closed(tmp_path):
    """「真实目录 / 软链」并发翻转下写 200 次：任何一次都不许落到界外（A-1 核心）。"""
    wd = tmp_path / "wd"
    wd.mkdir()
    outside = tmp_path / "outside"
    flip = outside / "flipdir"
    outside.mkdir()
    flip.mkdir()
    tools = {t.name: t for t in default_tools(wd, confine_reads=True)}
    write = tools["write_file"]
    sub = wd / "sub"
    sub.mkdir()
    stop = threading.Event()

    def flipper():
        as_link = False
        while not stop.is_set():
            try:
                if sub.is_symlink() or sub.is_dir():
                    if sub.is_symlink():
                        sub.unlink()
                    else:
                        shutil.rmtree(sub)
            except OSError:
                pass
            try:
                if as_link:
                    sub.symlink_to(flip)
                else:
                    sub.mkdir()
                as_link = not as_link
            except OSError:
                pass
            time.sleep(0.0005)

    th = threading.Thread(target=flipper, daemon=True)
    th.start()

    async def go():
        ok = 0
        for i in range(200):
            # 翻转线程随时可能删掉 sub：写入要么成功落进真实目录、要么被拒
            # （is_error）；绝不允许异常逃逸，更不允许内容落到 flip/ 里
            try:
                r = await asyncio.wait_for(
                    write.run({"path": "sub/x.txt", "content": f"v{i}"}), timeout=5)
            except (TimeoutError, OSError) as e:
                raise AssertionError(f"第 {i} 次写异常逃逸: {e!r}") from e
            if not r.is_error:
                ok += 1
            await asyncio.sleep(0)
        assert ok > 0, "200 次写入全部被拒——翻转竞争没有打到真实路径，测试无效"

    try:
        asyncio.run(go())
    finally:
        stop.set()
        th.join(timeout=2)
    assert not (flip / "x.txt").exists(), "写入落到了工作目录之外（TOCTOU 未关死）"
    # 收尾清理，避免 tmp_path 清理撞上翻转线程留下的软链
    if sub.is_symlink():
        sub.unlink()
    elif sub.is_dir():
        shutil.rmtree(sub, ignore_errors=True)
