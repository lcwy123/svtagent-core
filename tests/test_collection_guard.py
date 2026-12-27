"""核对 tests 顶层定义 test_ 函数的文件是否符合 pytest 默认收集模式。

仅检查 test_*.py 和 *_test.py 的命名规则，不扫描子目录中的辅助脚本。
"""
import ast
from pathlib import Path


def test_every_file_defining_tests_is_collected():
    root = Path(__file__).parent
    strays = []
    for f in sorted(root.glob("*.py")):
        if f.name == "conftest.py":
            continue
        tree = ast.parse(f.read_text(encoding="utf-8"))
        has_tests = any(
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_")
            for n in tree.body
        )
        if has_tests and not (f.name.startswith("test_") or f.name.endswith("_test.py")):
            strays.append(f.name)
    assert not strays, f"这些文件定义了测试但不会被 pytest 收集（改名或去掉测试函数）: {strays}"
