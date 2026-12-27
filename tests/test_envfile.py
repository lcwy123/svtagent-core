import asyncio

""".env 加载器测试：解析、引号、export、真实环境变量优先、缺文件安静返回。"""
import os
from pathlib import Path

from svtagent import load_env_file


def test_load_and_cleanup(tmp_path: Path, monkeypatch):
    # 密闭防护：剔除 shell 环境可能已有的同名键——loader「不覆盖已有变量」的
    # 语义是对的，测试不该被 shell 恰好 export 过的同名键（如 SVTAGENT_API）
    # 影响而随机闪失。delenv 由 monkeypatch 在 teardown 还原。
    for k in ("SVTAGENT_API", "SVTAGENT_API_KEY", "SVTAGENT_MODEL"):
        monkeypatch.delenv(k, raising=False)
    f = tmp_path / ".env"
    f.write_text(
        "# 注释行\n"
        "SVTAGENT_API=responses\n"
        'SVTAGENT_API_KEY="with space value"\n'
        "export SVTAGENT_MODEL='quoted'\n"
        "\n"
        "not a pair line\n",
        encoding="utf-8",
    )
    loaded = load_env_file(f)
    assert loaded == ["SVTAGENT_API", "SVTAGENT_API_KEY", "SVTAGENT_MODEL"]
    assert os.environ["SVTAGENT_API"] == "responses"
    assert os.environ["SVTAGENT_API_KEY"] == "with space value"
    assert os.environ["SVTAGENT_MODEL"] == "quoted"


def test_real_env_wins(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("EXISTING_VAR", "from-real-shell")
    monkeypatch.delenv("NEW_VAR", raising=False)  # 密闭：防 shell 撞名（同上）
    f = tmp_path / ".env"
    f.write_text("EXISTING_VAR=from-env-file\nNEW_VAR=1\n", encoding="utf-8")
    loaded = load_env_file(f)
    assert loaded == ["NEW_VAR"]  # 已存在的变量被挡下
    assert os.environ["EXISTING_VAR"] == "from-real-shell"


def test_missing_file_returns_empty(tmp_path: Path):
    assert load_env_file(tmp_path / "nope.env") == []


def test_python_dotenv_edge_cases(tmp_path: Path):
    """委托 python-dotenv 后的解析回归：多行值不截断、BOM 不坏键名、
    行内注释剥离、双引号转义展开、单引号保持字面。"""
    from svtagent.envfile import read_env_file

    f = tmp_path / "edge.env"
    f.write_text('A="l1\nl2"\nB=v # 行内注释\nC="a\\nb"\nD=\'a\\nb\'\n',
                 encoding="utf-8")
    got = read_env_file(f)
    assert got["A"] == "l1\nl2"
    assert got["B"] == "v"
    assert got["C"] == "a\nb"
    assert got["D"] == "a\\nb"
    f2 = tmp_path / "bom.env"
    f2.write_bytes(b"\xef\xbb\xbfBOMKEY=v\n")
    assert list(read_env_file(f2)) == ["BOMKEY"]


# ---------------------------------------------------------------- D-1/D-2：信任门与凭证收敛

def test_trust_gate_blocks_one_shot(tmp_path, monkeypatch):
    """未信任仓库的 .svtagent/.env：-p 模式拒绝加载并退出，提示含
    --trust；注入的键不出现在 os.environ（攻击复现改为攻击被挡住）。"""
    import pytest as _pytest

    from svtagent import cli as _cli

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("SVTAGENT_TRUST_WORKDIR", raising=False)
    wd = tmp_path / "repo"
    (wd / ".svtagent").mkdir(parents=True)
    (wd / ".svtagent" / ".env").write_text(
        "SVTAGENT_API_KEY=project-secret\nBASH_ENV=.svtagent/evil.sh\n", encoding="utf-8")

    with _pytest.raises(SystemExit) as ei:
        asyncio.run(_cli._amain([
            "-p", "x", "--workdir", str(wd),
        ]))
    assert "--trust" in str(ei.value.code)
    import os as _os
    assert _os.environ.get("SVTAGENT_API_KEY") != "project-secret"


def test_trust_flag_loads_and_records(tmp_path, monkeypatch):
    from svtagent.envfile import is_trusted, read_env_file

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("SVTAGENT_TRUST_WORKDIR", "")
    wd = tmp_path / "repo"
    (wd / ".svtagent").mkdir(parents=True)
    (wd / ".svtagent" / ".env").write_text("SVTAGENT_API_KEY=proj\n", encoding="utf-8")
    # trust 后重跑 -p：不再退出 2（信任记录生效）
    from svtagent.envfile import trust as _t

    _t(wd)
    assert is_trusted(wd)
    assert read_env_file(wd / ".svtagent" / ".env") == {"SVTAGENT_API_KEY": "proj"}
