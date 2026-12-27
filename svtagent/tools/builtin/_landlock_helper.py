"""Landlock 启动器 helper（内核机制件）：施加策略后 exec bash，同一进程。

用法（由 sandbox.landlock_launcher_argv 组装，勿手工调用）::

    python3 -I _landlock_helper.py '<策略JSON>' -- /bin/bash --noprofile --norc

策略 JSON 形态（sandbox.build_landlock_rules 产出）::

    {"handled_fs": <掩码>, "handled_net": <网络管辖位>,
     "rules": [["/路径", <允许的访问位>], ...]}

进程内生效顺序：create_ruleset → add_rule×N → PR_SET_NO_NEW_PRIVS →
restrict_self → execv——限制随 exec 保持，bash 与其全部子进程都处于规则内。
任何一步失败都以 exit 126 退出（宿主探测已先行，走到这里还失败就按
fail-closed 让 bash 起不来，绝不静默裸跑——Codex 同款语义）。

注意：-I 隔离模式（忽略 PYTHONPATH/PYTHONSTARTUP）由调用方保证；本文件
只用标准库，零依赖。
"""
import ctypes
import json
import os
import sys
from typing import NoReturn

_CREATE, _ADD, _RESTRICT = 444, 445, 446   # landlock 通用系统调用号
_PR_SET_NO_NEW_PRIVS = 38


class _Attr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64),
                ("handled_access_net", ctypes.c_uint64),
                ("scoped", ctypes.c_uint64)]


class _PathBeneath(ctypes.Structure):
    _fields_ = [("allowed_access", ctypes.c_uint64),
                ("parent_fd", ctypes.c_int32)]


def _die(msg: str) -> NoReturn:
    sys.stderr.write(f"[landlock] {msg}\n")
    raise SystemExit(126)


def _open_path(path: str) -> int:
    if sys.platform == "linux":
        return os.open(path, os.O_PATH | os.O_CLOEXEC)
    _die("Landlock 仅支持 Linux")


def main() -> None:
    try:
        sep = sys.argv.index("--")
    except ValueError:
        _die("argv 缺 -- 分隔符")
    try:
        payload = json.loads(sys.argv[1])
    except (IndexError, json.JSONDecodeError) as e:
        _die(f"策略解析失败: {e}")
    libc = ctypes.CDLL(None, use_errno=True)
    handled_fs = int(payload["handled_fs"])
    handled_net = int(payload.get("handled_net", 0))
    attr = _Attr(handled_fs, handled_net, 0)
    fd = libc.syscall(_CREATE, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    if fd < 0:
        _die(f"create_ruleset 失败 errno={ctypes.get_errno()}")
    for path, bits in payload.get("rules", []):
        bits = int(bits) & handled_fs   # 授权位必须是 handled 的子集，否则 EINVAL
        if bits == 0:
            continue
        try:
            pfd = _open_path(path)
        except OSError as e:
            _die(f"open {path}: {e}")   # 组装后路径消失：fail-closed
        pb = _PathBeneath(bits, pfd)
        rc = libc.syscall(_ADD, fd, ctypes.c_uint32(1), ctypes.byref(pb), 0)
        os.close(pfd)
        if rc < 0:
            _die(f"add_rule {path} errno={ctypes.get_errno()}")
    libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)
    if libc.syscall(_RESTRICT, fd, 0) < 0:
        _die(f"restrict_self errno={ctypes.get_errno()}")
    os.close(fd)
    bash_argv = sys.argv[sep + 1:]
    if not bash_argv:
        _die("缺 bash argv")
    os.execv(bash_argv[0], bash_argv)


main()
