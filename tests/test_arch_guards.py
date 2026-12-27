"""内核只依赖标准库、自身和明确允许的运行时模块。"""
import ast
import sys
from pathlib import Path

KERNEL_SRC = Path(__file__).resolve().parents[1] / "svtagent"
# 按 Python 导入名列出依赖。MCP 1.x 和 2.x 分别使用 httpx 和 httpx2。
ALLOWED = sys.stdlib_module_names | {
    "svtagent", "PIL", "anthropic", "certifi", "dotenv", "httpx", "httpx2",
    "mcp", "openai", "opentelemetry", "pydantic",
}


def find_import_violations(source: str) -> list[str]:
    """检查绝对导入和使用字符串字面量指定模块的动态导入。"""
    tree = ast.parse(source)
    violations = []
    loaders = {"__import__", "importlib.import_module"}

    def check(line: int, module: str) -> None:
        if not module.startswith(".") and module.partition(".")[0] not in ALLOWED:
            violations.append(f"{line}: {module}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                check(node.lineno, alias.name)
                if alias.name == "importlib" and alias.asname:
                    loaders.add(alias.asname + ".import_module")
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            check(node.lineno, node.module)
            if node.module == "importlib":
                for alias in node.names:
                    if alias.name == "import_module":
                        loaders.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or ast.unparse(node.func) not in loaders:
            continue
        name = node.args[0] if node.args else next(
            (kw.value for kw in node.keywords if kw.arg == "name"), None)
        if isinstance(name, ast.Constant) and isinstance(name.value, str):
            check(node.lineno, name.value)
    return violations


def test_guard_detects_undeclared_imports():
    assert find_import_violations(
        "import os, example_app\n"
        "import example_app.utils as u\n"
        "from example_app.storage import Store\n"
    ) == ["1: example_app", "2: example_app.utils", "3: example_app.storage"]


def test_guard_detects_literal_dynamic_imports():
    cases = [
        "__import__('example_app')",
        "import importlib\nimportlib.import_module('example_app.config')",
        "import importlib as lib\nlib.import_module(name='example_app')",
        "from importlib import import_module as load\nload('example_app')",
    ]
    for source in cases:
        assert find_import_violations(source), source


def test_guard_allows_kernel_and_runtime_imports():
    assert not find_import_violations(
        "from svtagent.types import Message\n"
        "from ..tools import base\n"
        "from PIL import Image\n"
        "import json, importlib\n"
        "importlib.import_module('mcp.types')\n"
        "x = 'example_app'\n"
    )


def test_kernel_imports_are_independent():
    files = sorted(KERNEL_SRC.rglob("*.py"))
    assert files, f"找不到内核源码目录 {KERNEL_SRC}"
    offenders = [
        f"{file.relative_to(KERNEL_SRC.parent)}:{violation}"
        for file in files
        for violation in find_import_violations(file.read_text(encoding="utf-8"))
    ]
    assert not offenders, "内核存在未列入允许范围的依赖：\n" + "\n".join(offenders)
