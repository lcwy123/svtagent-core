"""grep 工具的独立工作进程（2026-11-28 审查 A-2）。

正则匹配期间 CPython 不释放 GIL：一次灾难性回溯（如 ``(a+)+$`` 对几十个
字符）会冻结整个进程——事件循环心跳停摆、所有租户的会话与超时机制全部
失效。把「目录扫描 + 逐文件匹配」放进本进程执行，主进程 wait_for 超时后
kill，冻结被限制在子进程里。

纪律：只依赖标准库；以 ``python -I``（隔离模式）启动，绝不 import
svtagent。参数从 argv[1] 读 JSON，结果以一行 JSON 写 stdout：
``{"ok": true, "out": "…"}`` 或 ``{"ok": false, "error": "…"}``。

Windows 无子进程 IO 的完整支持时由调用方退化为进程内直接调用本模块的
``_search``（同一份逻辑，见 grep.py）。
"""
import fnmatch
import json
import os
import re
import stat
import sys

SKIP_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".svtagent", "dist", "build",
}
MAX_FILE_BYTES = 1_000_000


def _search(req: dict) -> dict:
    """执行一次搜索。req 见 grep.py 组装的键；返回 JSON 安全的 dict。"""
    rx = re.compile(req["pattern"], re.IGNORECASE if req.get("ignorecase") else 0)
    base = req["base"]
    include = req.get("include", "*") or "*"
    max_results = max(1, min(int(req.get("max_results", 50)), 1000))
    confine = bool(req.get("confine"))
    real_root = os.path.realpath(req["workdir"])

    targets = []
    single_file = os.path.isfile(base)
    if single_file:
        targets.append(base)
    elif os.path.isdir(base):
        for root, dirs, files in os.walk(base):
            # 名单与主进程 grep.py 保持一致：跳 .git/.venv/node_modules 等
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for fn in files:
                if fnmatch.fnmatch(fn, include):
                    targets.append(os.path.join(root, fn))
    else:
        return {"ok": False, "error": f"路径不存在: {req['path']}"}

    def rel(p: str) -> str:
        # 相对真实工作目录输出；祖先含符号链接时 relpath 兜底，不泄露绝对路径
        rp = os.path.realpath(p)
        if rp.startswith(real_root + os.sep):
            return rp[len(real_root) + 1:]
        try:
            return os.path.relpath(p, req["workdir"])
        except ValueError:
            return p

    results: list[str] = []
    hit_cap = False
    skipped = 0
    oversized = 0
    for fp in targets:
        if len(results) >= max_results:
            hit_cap = True
            break
        try:
            st = os.lstat(fp)
            if stat.S_ISLNK(st.st_mode):
                if confine:
                    skipped += 1
                    continue
                st = os.stat(fp)
            if not stat.S_ISREG(st.st_mode):
                skipped += 1
                continue
            if st.st_size > MAX_FILE_BYTES:
                if single_file:
                    return {"ok": False, "error":
                            f"{req['path']} 超过单文件上限 {MAX_FILE_BYTES} 字节，未搜索"}
                oversized += 1
                continue
            with open(fp, "rb") as f:
                data = f.read()
            if b"\x00" in data[:4096]:
                continue  # 二进制
            text = data.decode("utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if rx.search(line):
                results.append(f"{rel(fp)}:{lineno}: {line.strip()[:200]}")
                if len(results) >= max_results:
                    hit_cap = True
                    break

    if not results:
        out = f"（无匹配；已跳过 {skipped} 个符号链接/非常规文件）" if skipped else "（无匹配）"
    else:
        out = "\n".join(results)
        if hit_cap:
            out += f"\n... [已达 max_results={max_results}，可缩小搜索范围或提高上限]"
        if skipped:
            out += f"\n[已跳过 {skipped} 个符号链接/非常规文件]"
    if oversized:
        out += f"\n[搜索不完整：已跳过 {oversized} 个超过 {MAX_FILE_BYTES} 字节的文件]"
    return {"ok": True, "out": out}


def main() -> None:
    try:
        req = json.loads(sys.argv[1])
        res = _search(req)
    except re.error as e:
        res = {"ok": False, "error": f"正则无效: {e}"}
    except (LookupError, OSError, OverflowError, RecursionError, TypeError, ValueError) as e:
        res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    sys.stdout.write(json.dumps(res, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
