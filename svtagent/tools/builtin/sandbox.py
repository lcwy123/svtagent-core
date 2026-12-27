"""bash 原生沙箱，支持 macOS Seatbelt 和 Linux Landlock。

- 权限决策（调用前）由 permission_hook 照常裁决，与本模块无关；
- **运行中强制**在这里：给 bash 进程套 OS 原生沙箱——macOS 用 Seatbelt
  （``sandbox-exec -p``，零安装）、Linux 用 Landlock（ctypes 直调系统调用，
  ABI ≥ 1 即可用，网络位需 ≥ 4）；
- 沙箱内的 EPERM/EACCES 经 bash 的既有输出通道原样回喂模型（内核原则：
  一切工具错误收敛为 is_error ToolResult）。

内核只提供**机制**：策略数据类 + 两种机制的启动器构造；**策略**（拒哪些
路径、放行哪些根）由宿主推导后传入 :class:`NativePolicy`。库默认不传
launcher 即不启用——``default_tools`` 不带 ``bash_launcher`` 时 bash 仍是
裸 shell，与 ``confine_reads`` 同款可选语义。

两类引擎共用以下边界，回归入口见 tests/test_native_sandbox.py。

1. ``data_roots`` 指定默认禁止读写的宿主数据目录。
2. ``workdirs`` 读写回放（本会话工作目录与挂载）；``readonly_roots`` 只读
   回放（清除存档等——「被清理结果可取回」能力不静默失效）；
3. 工作目录之外禁写，例外：系统临时目录、/dev/null、终端、
   ``writable_roots``；
4. 读默认宽（除数据根外），``deny_read`` 可再收紧；
5. ``deny_network`` 控制网络访问（Seatbelt 拒 network*，Landlock 在 ABI ≥ 4 时限制 TCP 连接和绑定）。

引擎差异：

- Seatbelt 规则**后匹配者生效**：数据根拒绝必须排在通用放行之后，回放
  子树再排其后；路径一律先 realpath（/tmp → /private/tmp）；一条规则内
  一条路径（多过滤器是「与」）——一路径一规则；工作目录嵌在数据根内时
  git 会向上遍历，需对祖先链放行 file-read-metadata（可 stat、不可列
  目录、不可读内容），否则 git 报 Invalid path；
- Landlock 是**并集语义**：祖先授了读，子树无法再拒——「除数据根外全
  可读」做不到，只能枚举放行顶层目录并跳过数据根祖先链；TRUNCATE
  （ABI ≥ 3）与 IOCTL_DEV（ABI ≥ 5）是独立权限位，漏了会让 open("w")
  打开已存在文件失败；非目录不能授 READ_DIR；/dev/null 要显式授读写
  （否则重定向都失败）；Landlock 不限元数据，无 Seatbelt 的 git 祖先
  问题。**/proc 永不放行**——同 uid 的 environ 可经 /proc 读到。
- 探测不到可用引擎时，:func:`native_engine` 返回 None，
  :func:`bash_launcher` 抛出 RuntimeError。
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

__all__ = [
    "NativePolicy",
    "bash_launcher",
    "build_landlock_rules",
    "build_seatbelt_profile",
    "landlock_probe",
    "native_engine",
    "reset_probe_cache",
]

# ---- Landlock 常量（linux/landlock.h；通用系统调用号，x86_64/aarch64 相同）----

_CREATE, _ADD, _RESTRICT = 444, 445, 446
_PR_SET_NO_NEW_PRIVS = 38

FS = {
    "EXECUTE": 1 << 0, "WRITE_FILE": 1 << 1, "READ_FILE": 1 << 2,
    "READ_DIR": 1 << 3, "REMOVE_DIR": 1 << 4, "REMOVE_FILE": 1 << 5,
    "MAKE_CHAR": 1 << 6, "MAKE_DIR": 1 << 7, "MAKE_REG": 1 << 8,
    "MAKE_SOCK": 1 << 9, "MAKE_FIFO": 1 << 10, "MAKE_SYM": 1 << 11,
    "REFER": 1 << 12,       # ABI 2（不 handled：跨目录链接复制维持原语义）
    "TRUNCATE": 1 << 13,    # ABI 3：open("w") 截断已存在文件是独立权限位
    "IOCTL_DEV": 1 << 14,   # ABI 5：设备 ioctl
}
NET_CONNECT, NET_BIND = 1 << 0, 1 << 1     # handled_access_net 字段内的位

# handled 掩码探测序列（从宽到窄，第一个被内核接受的生效；不含 REFER——
# 授读写时叠加它会让规则更宽，探针在 ABI=8 上以 0x7FFF 实证可用）
_HANDLED_CANDIDATES = (0x7FFF, 0x3FFF, 0x1FFF, 0x0FFF)


@dataclass(frozen=True)
class NativePolicy:
    """宿主推导出的沙箱策略（纯数据；路径支持 ~，启动时统一 realpath）。"""

    data_roots: tuple[str, ...] = ()      # 默认拒绝读写的宿主数据目录
    workdirs: tuple[str, ...] = ()        # 可读写的工作目录
    readonly_roots: tuple[str, ...] = ()  # 只读回放：清除存档等（数据根内）
    writable_roots: tuple[str, ...] = ()  # 宿主指定的额外可写根
    deny_read: tuple[str, ...] = ()       # 追加拒读清单（凭据目录等，可选）
    deny_network: bool = False            # 默认不限制网络

    def __init__(
        self,
        data_roots: Iterable[str] = (),
        workdirs: Iterable[str] = (),
        readonly_roots: Iterable[str] = (),
        writable_roots: Iterable[str] = (),
        deny_read: Iterable[str] = (),
        deny_network: bool = False,
    ) -> None:
        # 接受单路径或路径集合。裸字符串须视作一条路径，不能按字符展开。
        def paths(value: Iterable[str]) -> tuple[str, ...]:
            return (value,) if isinstance(value, str) else tuple(value)

        object.__setattr__(self, "data_roots", paths(data_roots))
        object.__setattr__(self, "workdirs", paths(workdirs))
        object.__setattr__(self, "readonly_roots", paths(readonly_roots))
        object.__setattr__(self, "writable_roots", paths(writable_roots))
        object.__setattr__(self, "deny_read", paths(deny_read))
        object.__setattr__(self, "deny_network", deny_network)


def _rp(path: str | os.PathLike) -> str:
    """realpath 归一（Seatbelt 按解析后的真实路径匹配——坑 2；不存在也宽松）。"""
    return os.path.realpath(os.path.expanduser(str(path)))


def _quote(path: str) -> str:
    return path.replace("\\", "\\\\").replace('"', '\\"')


def _temp_dirs() -> list[str]:
    """系统临时目录集合（硬边界的组成部分，机制自带，不由宿主配置）。
    realpath 去重（/tmp 与 /private/tmp 合并）。"""
    cand = {"/tmp", "/var/tmp", tempfile.gettempdir(), os.environ.get("TMPDIR") or ""}
    return sorted({_rp(p) for p in cand if p})


# ---------------------------------------------------------------- Seatbelt


def build_seatbelt_profile(policy: NativePolicy) -> str:
    """生成 Seatbelt profile（纯函数，探针 build_profile 语义 + 只读回放）。

    规则顺序即坑 1：通用放行 → 写白名单制 → 数据根拒绝 → 回放子树 →
    祖先元数据 → 网络。全程一路径一规则（坑 3）。"""
    data = sorted({_rp(p) for p in policy.data_roots})
    work = sorted({_rp(p) for p in policy.workdirs})
    ro = sorted({_rp(p) for p in policy.readonly_roots})
    wr = sorted({_rp(p) for p in policy.writable_roots})
    dr = sorted({_rp(p) for p in policy.deny_read})
    rules = [
        "(version 1)",
        "(allow default)",
        "(deny file-write*)",     # 写白名单制：此后只放行下列写路径
        '(allow file-read* (literal "/dev/null"))',
        '(allow file-write* (literal "/dev/null"))',
        '(allow file-write* (regex "^/dev/ttys[0-9]+"))',   # 终端
    ]
    for d in _temp_dirs():
        rules.append(f'(allow file-write* (subpath "{_quote(d)}"))')
    for w in wr:
        rules.append(f'(allow file-write* (subpath "{_quote(w)}"))')
    for p in dr:   # deny_read 收紧读：排在通用放行后（后匹配者生效）
        rules.append(f'(deny file-read* (subpath "{_quote(p)}"))')
    for d in data:  # 数据根拒读写：排通用放行后、回放前
        rules.append(f'(deny file-read* (subpath "{_quote(d)}"))')
        rules.append(f'(deny file-write* (subpath "{_quote(d)}"))')
    for p in ro:    # 回放只读（清除存档等）：排数据根拒绝后
        rules.append(f'(allow file-read* (subpath "{_quote(p)}"))')
    for w in work:  # 回放工作目录读写
        rules.append(f'(allow file-read* (subpath "{_quote(w)}"))')
        rules.append(f'(allow file-write* (subpath "{_quote(w)}"))')
    # 祖先元数据（坑 4）：工作目录嵌在数据根内时，git 等向上遍历的工具会对
    # 被拒祖先报 Invalid path——放行 file-read-metadata（可 stat，不可列
    # 目录、不可读内容）。一路径一条规则，语义不赌同类型多过滤器。
    anc: set[str] = set()
    for w in work:
        for d in data:
            if not (w + "/").startswith(d + "/"):
                continue
            cur = os.path.dirname(w)
            while cur.startswith(d):
                anc.add(cur)
                cur = os.path.dirname(cur)
    for a in sorted(anc):
        rules.append(f'(allow file-read-metadata (literal "{_quote(a)}"))')
    if policy.deny_network:
        rules.append("(deny network*)")
    return "\n".join(rules) + "\n"


# ---------------------------------------------------------------- Landlock


@cache
def landlock_abi() -> int:
    """Landlock ABI 版本（ctypes 直调 create_ruleset；≤0 = 不可用）。
    内核特性，进程生命周期内恒定，探一次即缓存。"""
    value = 0
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            r = libc.syscall(_CREATE, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
            value = int(r) if r >= 0 else -ctypes.get_errno()
        except (OSError, AttributeError, ValueError):
            value = 0
    return value


def landlock_probe() -> dict:
    """探测 Landlock 可用性并定 handled 掩码（EINVAL 降级序列）。
    返回 {"abi": n, "handled_fs": m}；不可用抛 RuntimeError。"""
    abi = landlock_abi()
    if abi < 1:
        raise RuntimeError(f"Landlock 不可用（ABI={abi}，需内核 ≥ 5.13）")
    libc = ctypes.CDLL(None, use_errno=True)
    for handled in _HANDLED_CANDIDATES:
        attr = (ctypes.c_uint64 * 3)(handled, 0, 0)
        fd = libc.syscall(_CREATE, ctypes.byref(attr), ctypes.c_size_t(24), ctypes.c_uint32(0))
        if fd >= 0:
            os.close(fd)
            return {"abi": abi, "handled_fs": handled}
        errno = ctypes.get_errno()
        if errno != 22:   # EINVAL → 换下一个候选；其他错误直接判死
            raise RuntimeError(f"landlock create_ruleset errno={errno}")
    raise RuntimeError("landlock handled 掩码探测全部失败")


def build_landlock_rules(policy: NativePolicy, handled_fs: int) -> list[tuple[str, int]]:
    """生成 Landlock 规则清单（纯函数）：枚举放行 + 路径级回放。

    并集语义（坑 1）决定只能枚举放行：顶层目录逐个授读+执行，跳过数据根
    祖先链与 /proc /sys /dev /run /boot；再按路径粒度补工作目录、临时目录、
    可写根、只读回放与设备文件。同路径多位合并（add_rule 是叠加）。"""
    rd = (FS["READ_FILE"] | FS["READ_DIR"]) & handled_fs
    rwx = rd | (FS["EXECUTE"] & handled_fs)
    rw = rd | ((FS["WRITE_FILE"] | FS["REMOVE_DIR"] | FS["REMOVE_FILE"]
                | FS["MAKE_DIR"] | FS["MAKE_REG"] | FS["MAKE_SYM"]
                | FS["TRUNCATE"] | FS["IOCTL_DEV"]) & handled_fs)
    data = sorted({_rp(p) for p in policy.data_roots})
    skip = set(data)
    for d in data:   # 数据根祖先链：授了任何一个都放大整棵子树（坑 1）
        cur = d
        while True:
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            skip.add(parent)
            cur = parent
    skip |= {"/proc", "/sys", "/dev", "/run", "/boot"}
    merged: dict[str, int] = {}
    try:
        tops = sorted(e.path for e in os.scandir("/") if e.is_dir())
    except OSError:
        tops = []
    for t in tops:
        rp = _rp(t)
        if rp not in skip:
            merged[rp] = merged.get(rp, 0) | rwx
    for dev, bits in (("/dev/null", FS["READ_FILE"] | FS["WRITE_FILE"]),
                      ("/dev/urandom", FS["READ_FILE"]),
                      ("/dev/zero", FS["READ_FILE"]),
                      ("/dev/random", FS["READ_FILE"])):
        if os.path.exists(dev):
            merged[dev] = merged.get(dev, 0) | (bits & handled_fs)

    def _roots_data_root(path: str) -> bool:
        """判断路径是否为数据根或其祖先。Landlock 会将祖先的权限授予整个子树。"""
        return any(p.startswith(path + "/") or p == path for p in data)

    for d in _temp_dirs():
        if not _roots_data_root(d):
            merged[d] = merged.get(d, 0) | rw
    for p in policy.writable_roots:
        rp = _rp(p)
        if not _roots_data_root(rp):
            merged[rp] = merged.get(rp, 0) | rw
    for p in policy.deny_read:   # 枚举制下「拒」= 不放行：从清单剔除
        merged.pop(_rp(p), None)
    for p in policy.readonly_roots:
        merged[_rp(p)] = merged.get(_rp(p), 0) | rd
    for w in policy.workdirs:
        merged[_rp(w)] = merged.get(_rp(w), 0) | rw
    return sorted(merged.items())


def landlock_net_handled(policy: NativePolicy, abi: int) -> int:
    """网络管辖位：断网且 ABI ≥ 4 时管辖 connect/bind（无规则 = 全拒）；
    否则 0 = 不管辖（网络照通——Landlock 只有端口粒度，无域名白名单）。"""
    if policy.deny_network and abi >= 4:
        return NET_CONNECT | NET_BIND
    return 0


_LANDLOCK_HELPER = Path(__file__).with_name("_landlock_helper.py")


def landlock_launcher_argv(policy: NativePolicy) -> list[str]:
    """Landlock 启动器 argv 前缀：python -I helper '<策略JSON>' --，后续由
    PersistentShell 拼上 bash。策略经 argv 传（远小于 OS 上限，免临时文件）。"""
    probe = landlock_probe()
    if policy.deny_network and probe["abi"] < 4:
        raise RuntimeError(
            f"Landlock 网络管辖需 ABI ≥ 4，本机 {probe['abi']}——无法兑现断网配置")
    # Optional read grants (e.g. a future cleared archive) need an existing
    # inode. Omit absent grants; a path lost after assembly still fails closed.
    policy = replace(policy, readonly_roots=tuple(
        p for p in policy.readonly_roots if os.path.exists(p)))
    rules = build_landlock_rules(policy, probe["handled_fs"])
    payload = json.dumps(
        {"handled_fs": probe["handled_fs"],
         "handled_net": landlock_net_handled(policy, probe["abi"]),
         "rules": [[p, b] for p, b in rules]},
        separators=(",", ":"))
    return [sys.executable, "-I", str(_LANDLOCK_HELPER), payload, "--"]


# ---------------------------------------------------------------- 引擎探测

_SEATBELT_BIN = "/usr/bin/sandbox-exec"
_native_cache: dict = {"engine": None, "ts": 0.0}
_NATIVE_CACHE_TTL = 10.0


def reset_probe_cache() -> None:
    """清空引擎探测缓存（测试用；docker 侧有同款 reset_docker_cache）。"""
    _native_cache["ts"] = 0.0
    landlock_abi.cache_clear()


def _seatbelt_available() -> bool:
    """sandbox-exec 存在且能跑通最小 profile（子进程实证，~5ms）。"""
    if not os.path.exists(_SEATBELT_BIN):
        return False
    try:
        r = subprocess.run(
            [_SEATBELT_BIN, "-p", "(version 1)(allow default)", "/bin/echo", "ok"],
            capture_output=True, timeout=10, check=False)
        return r.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def native_engine() -> str | None:
    """本机可用的原生沙箱引擎："seatbelt" / "landlock" / None（不可用）。

    结果缓存 TTL 10 秒（Seatbelt 探测要起子进程；reset_probe_cache 可清）。
    调用方（宿主）据 None 走 fail-closed：拒建会话，绝不静默裸跑。"""
    now = time.monotonic()
    if now - _native_cache["ts"] < _NATIVE_CACHE_TTL:
        return _native_cache["engine"]
    engine: str | None = None
    if sys.platform == "darwin":
        engine = "seatbelt" if _seatbelt_available() else None
    elif sys.platform.startswith("linux"):
        try:
            landlock_probe()
            engine = "landlock"
        except RuntimeError:
            engine = None
    _native_cache["engine"] = engine
    _native_cache["ts"] = now
    return engine


def bash_launcher(policy: NativePolicy) -> list[str]:
    """按平台构造 bash 启动器 argv 前缀（PersistentShell 拼在 bash 之前）。
    引擎不可用抛 RuntimeError——宿主翻译为 fail-closed，绝不静默裸跑。"""
    engine = native_engine()
    if engine == "seatbelt":
        return [_SEATBELT_BIN, "-p", build_seatbelt_profile(policy)]
    if engine == "landlock":
        return landlock_launcher_argv(policy)
    raise RuntimeError(
        "原生沙箱不可用：本平台没有 Seatbelt/Landlock（或探测失败）——"
        "按 fail-closed 拒绝启用，不要降级裸跑")
