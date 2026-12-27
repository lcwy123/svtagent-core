"""构建信息：当前代码对应的提交（NV-3，2026-12-05）。

版本号之外，源码检出时可取到
12 位短哈希（工作区有未提交的已跟踪改动时加 ``-dirty``）；wheel 安装态
拿不到 git 仓库，返回 ``None``（展示层显示为 wheel）。

纯标准库、进程内缓存（lru_cache）；公开函数，harness 与内核共用
（同仓同提交，无需重复实现）。"""
from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

# 源码检出的判定锚点：本包上一级目录 = 含 pyproject.toml 的项目目录
# （wheel 安装态是 site-packages/svtagent/，其上级无 pyproject.toml）
_PROJECT_DIR = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def commit() -> str | None:
    """当前代码的提交短哈希；不可得（wheel 安装 / 无 git）返回 None。"""
    if not (_PROJECT_DIR / "pyproject.toml").is_file():
        return None
    try:
        head = subprocess.run(
            ["git", "-C", str(_PROJECT_DIR), "rev-parse", "--short=12", "HEAD"],
            capture_output=True, text=True, timeout=3, check=True,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "-C", str(_PROJECT_DIR), "status", "--porcelain",
             "--untracked-files=no"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{head}-dirty" if dirty else head
