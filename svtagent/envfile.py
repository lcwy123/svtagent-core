""".env 加载：解析委托 python-dotenv（业界标准语义——多行值、BOM、行内注释、
${VAR} 插值、引号转义全对齐；纯 Python 零传递依赖），本模块只保留两条项目
纪律：不覆盖已存在的环境变量（真实 shell/CI 注入始终优先）、缺文件安静返回。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


def load_env_file(path: str | Path, *, override: bool = False) -> list[str]:
    """把一个 .env 文件的键值加载进 os.environ。

    Returns:
        实际写入的键名列表（被已有环境变量挡下的不在此列）。
    """
    from dotenv import dotenv_values

    p = Path(path).expanduser()
    if not p.is_file():
        return []
    loaded: list[str] = []
    for key, value in (dotenv_values(p) or {}).items():
        if not key or value is None:
            continue
        if override or key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


# ---- 工作区 .env 信任门（审查 D-1/D-2，决策 D6）----
# 不可信仓库自带的 <workdir>/.svtagent/.env 能注入任意环境变量：
# 实测 BASH_ENV=.svtagent/evil.sh + 用户批准一条无害 ls，内核常驻 bash
# 就先执行了仓库脚本；SVTAGENT_BASE_URL 同时被改道。加载前须显式信任。


def read_env_file(path: str | Path) -> dict[str, str]:
    """只读解析 .env（不写环境变量；信任门预览/审计用）。"""
    from dotenv import dotenv_values

    p = Path(path).expanduser()
    if not p.is_file():
        return {}
    return {k: v for k, v in (dotenv_values(p) or {}).items()
            if k and v is not None}


def _trust_db_path() -> Path:
    return Path.home() / ".svtagent" / "trusted.json"


def is_trusted(workdir: str | Path) -> bool:
    try:
        db = json.loads(_trust_db_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    key = str(Path(workdir).resolve())
    return key in db


def trust(workdir: str | Path) -> None:
    """记录信任（首次时间定格）。目录不存在时创建 ~/.svtagent。"""
    db_path = _trust_db_path()
    try:
        db = json.loads(db_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        db = {}
    db[str(Path(workdir).resolve())] = time.strftime("%Y-%m-%dT%H:%M:%S")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.write_text(json.dumps(db, ensure_ascii=False, indent=2), encoding="utf-8")
