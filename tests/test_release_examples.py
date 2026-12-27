"""Exercise the published examples without model requests or user credentials."""
import os
import re
import runpy
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

import svtagent

ROOT = Path(__file__).resolve().parents[1]


def run_python(tmp_path, *args, **variables):
    env = {
        "PATH": os.defpath,
        "HOME": str(tmp_path),
        "PYTHONPATH": str(Path(svtagent.__file__).resolve().parents[1]),
        "PYTHONUTF8": "1",
        **variables,
    }
    return subprocess.run([sys.executable, *args], cwd=tmp_path, env=env, check=False,
                          capture_output=True, encoding="utf-8", timeout=20)


@pytest.mark.parametrize("entry", ["cli", "python"])
def test_readme_summarizes_local_file(tmp_path, monkeypatch, capsys, entry):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    content = "A small Python library for working with text."
    (tmp_path / "README.md").write_text(content, encoding="utf-8")
    model = svtagent.FakeModel([
        svtagent.tool_call_response(("read_file", {"path": "README.md"})),
        svtagent.text_response("A Python text library."),
    ], closable=True)
    monkeypatch.chdir(tmp_path)
    if entry == "cli":
        from svtagent import cli

        example = re.search(r"^svtagent --read-only -p .+$", readme, re.MULTILINE)
        assert example, "Missing CLI example"
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setattr(cli, "create_model", lambda **kwargs: model)
        cli.main(shlex.split(example[0])[1:])
    else:
        example = re.search(r"```python\n(.+?)\n```", readme, re.DOTALL)
        assert example, "Missing Python example"
        script = tmp_path / "app.py"
        script.write_text(example[1], encoding="utf-8")
        monkeypatch.setattr(svtagent, "create_model", lambda: model)
        runpy.run_path(str(script), run_name="__main__")

    result = model.calls[1]["messages"][-1].blocks[0]
    assert not result.is_error and content in result.content
    assert "A Python text library." in capsys.readouterr().out
    assert model.closed


def test_approval_script(tmp_path):
    result = run_python(tmp_path, ROOT / "examples/approval.py")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["等待审批，写入 0 次", "模拟批准，写入 1 次"]


def test_examples_require_configured_key(tmp_path):
    for script in ("quickstart.py", "deepseek.py"):
        result = run_python(tmp_path, ROOT / "examples" / script,
                            SVTAGENT_API="responses", SVTAGENT_BASE_URL="https://example.org",
                            SVTAGENT_MODEL="m", SVTAGENT_API_KEY="  ")
        assert result.returncode == 1
        assert result.stderr.strip() == "请先配置 SVTAGENT_API_KEY。未发送模型请求。"
