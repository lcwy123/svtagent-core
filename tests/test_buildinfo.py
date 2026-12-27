"""buildinfo.commit() 三形态（NV-3）：源码检出干净 / 带未提交改动 / 非 git 检出。"""
import subprocess

import pytest

from svtagent import buildinfo


@pytest.fixture(autouse=True)
def _fresh_cache(tmp_path, monkeypatch):
    # 同一组测试也从已安装的 wheel 运行，明确模拟检出的项目根目录。
    (tmp_path / "pyproject.toml").touch()
    monkeypatch.setattr(buildinfo, "_PROJECT_DIR", tmp_path)
    buildinfo.commit.cache_clear()
    yield
    buildinfo.commit.cache_clear()


def _fake_run(responses):
    """按命令首词顺序返回预设 stdout 的 subprocess.run 替身。"""
    queue = list(responses)

    def run(cmd, **kw):
        class R:
            returncode = 0
            stdout = queue.pop(0)
        return R()

    return run


def test_commit_clean_checkout(monkeypatch):
    """源码检出：返回 12 位短哈希。"""
    monkeypatch.setattr(buildinfo.subprocess, "run",
                        _fake_run(["abc123def456\n", ""]))
    ref = buildinfo.commit()
    assert ref == "abc123def456"
    assert len(ref) == 12


def test_commit_dirty_checkout(monkeypatch):
    """有未提交的已跟踪改动：短哈希 + -dirty。"""
    monkeypatch.setattr(buildinfo.subprocess, "run",
                        _fake_run(["abc123def456\n", " M svtagent/agent.py\n"]))
    assert buildinfo.commit() == "abc123def456-dirty"


def test_commit_not_a_checkout(monkeypatch, tmp_path):
    """wheel 安装态（项目目录无 pyproject.toml）：返回 None。"""
    installed = tmp_path / "site-packages"
    installed.mkdir()
    monkeypatch.setattr(buildinfo, "_PROJECT_DIR", installed)
    assert buildinfo.commit() is None


def test_commit_git_failure(monkeypatch):
    """git 不可用 / 非仓库：SubprocessError 收敛为 None。"""
    def boom(*a, **kw):
        raise subprocess.SubprocessError("no git")
    monkeypatch.setattr(buildinfo.subprocess, "run", boom)
    assert buildinfo.commit() is None
