"""文件系统工具：read_file / write_file / edit_file / glob。

路径一律基于 agent 工作目录解析（绝对路径亦可）。写操作恒被约束在工作
目录内：resolve 判界 + openat 链逐级 O_NOFOLLOW 打开（判界与打开之间没有
可被符号链接翻转利用的窗口，见 open_confined）；读操作按 confine_reads
开关约束（default_tools 的可选参数——多租户 harness 恒开，库默认关以保持
既有行为），开启时软链与非常规文件（管道/设备等）一律拒绝。
read_file / glob 只读可并行；write / edit 需要串行并接受权限审批。
"""
from __future__ import annotations

import asyncio
import difflib
import errno
import os
import secrets
import stat
from pathlib import Path

from ...types import ToolResult
from ..base import Tool, ToolError, tool


def _resolve(workdir: Path, path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else workdir / p


def resolve_inside(workdir: Path, path: str, fp: Path | None = None) -> Path:
    """把 path 解析到工作目录之内并返回真实路径；越界抛 ToolError。

    resolve 之后再判定（而非字面 relative_to）：`..` 相对路径与符号链接
    （含工作目录内指向外部的链接）都逃不出去。写工具恒经此约束（2026-11-26
    审查 R1：此前 `../../../config.json` 可写出工作目录——多租户部署下可零
    审批读写平台配置与相邻租户目录）；读工具按 confine_reads 开关选用
    （见 default_tools）。
    """
    root = Path(workdir).resolve()
    target = (fp if fp is not None else _resolve(workdir, path)).resolve()
    if target != root and not target.is_relative_to(root):
        raise ToolError(_OUTSIDE_MSG.format(path=path, root=root))
    return target


def _ensure_inside(workdir: Path, path: str, fp: Path) -> None:
    """写操作只允许落在工作目录内（与 default 权限模式的『本地写放行』配套的安全约束）。"""
    resolve_inside(workdir, path, fp)


# ---- confined 打开与原子写（2026-11-28 审查 A-1）----
# resolve_inside 回答「解析后的目标在不在界内」；但 resolve 与真正 open 之间
# 有窗口：并发把路径分量从真实目录翻转成指向界外的符号链接，照旧能越界
# （实测 6/6 轮成功）。openat 链 + O_NOFOLLOW 把窗口关死：从真实工作目录
# 出发逐级打开分量，任何一级是符号链接即失败——判界与打开不再依赖文件系统
# 保持不变。Windows 无 dir_fd/O_NOFOLLOW，退回 resolve 判界后直接打开
# （等同旧行为，不实测）。

_OUTSIDE_MSG = ("路径 {path} 在工作目录之外（{root}），当前策略只允许访问工作目录内的路径。"
                "如确需访问外部路径，请由用户调整权限策略（自定义 permission_hook 或使用 bash 并批准）。")

# 内核/平台持久化文件：不允许文件工具改写（会话历史、轨迹、job 标记是审计
# 与恢复的根基）。memory/skills/todos 等工作数据不受限。
_PROTECTED_RELS = (".svtagent/trace.jsonl", ".svtagent/job.json", ".svtagent/.env")


def _relative_components(root: Path, path: str) -> tuple[list[str], Path]:
    """path → root 之下的相对分量列表；越界抛 ToolError（文案与 resolve_inside 一致）。"""
    p = Path(path).expanduser()
    real_root = Path(root).resolve()
    if p.is_absolute() or ".." in p.parts:
        # 注意锚点：相对路径必须相对 root 解析（Path.resolve 相对进程 cwd）
        rp = (p if p.is_absolute() else real_root / p).resolve()
        if rp != real_root and not rp.is_relative_to(real_root):
            raise ToolError(_OUTSIDE_MSG.format(path=path, root=real_root))
        rel = rp.relative_to(real_root)
    else:
        rel = p
    return list(rel.parts), real_root


def open_confined(root: Path, path: str, flags: int, *, mode: int = 0o644,
                  mkdirs: bool = False) -> int:
    """在 root 之内打开 path（POSIX openat 链，返回文件描述符）。

    - 逐级 O_NOFOLLOW：路径中任何一级是符号链接都失败，软链逃不出去；
    - O_NONBLOCK：FIFO/socket 不会被 open 挂住（调用方再以 fstat 验常规文件）；
    - mkdirs=True（写路径）：缺失的父目录逐级创建——建在当前 fd 之下，仍在界内。
    失败统一转 ToolError（含原路径，文案含「不存在」便于模型理解）。
    """
    if os.name == "nt":   # Windows 无 dir_fd/O_NOFOLLOW：退回 resolve 判界
        return os.open(resolve_inside(root, path), flags, mode)
    parts, real_root = _relative_components(root, path)
    if not parts:
        raise ToolError(f"路径指向工作目录本身: {path}")
    dir_fd = os.open(str(real_root), os.O_RDONLY | os.O_DIRECTORY)
    try:
        for comp in parts[:-1]:
            try:
                nxt = os.open(comp, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                              dir_fd=dir_fd)
            except FileNotFoundError:
                if not mkdirs:
                    raise
                os.mkdir(comp, 0o755, dir_fd=dir_fd)
                nxt = os.open(comp, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                              dir_fd=dir_fd)
            except OSError as e:
                if e.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise ToolError(f"{path} 含符号链接或非目录分量（{comp}），已拒绝访问") from None
                raise ToolError(f"无法打开 {path}: {e}") from None
            os.close(dir_fd)
            dir_fd = nxt
        try:
            return os.open(parts[-1], flags | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
                           mode, dir_fd=dir_fd)
        except FileNotFoundError:
            raise ToolError(f"路径不存在: {path}") from None
        except OSError as e:
            if e.errno == errno.ELOOP:
                raise ToolError(f"{path} 含符号链接分量，已拒绝访问") from None
            raise ToolError(f"无法打开 {path}: {e}") from None
    finally:
        os.close(dir_fd)


def atomic_write_confined(root: Path, path: str, data: bytes) -> None:
    """ confined 原子写：同目录临时文件 + os.replace。

    - 中途失败（ENOSPC 等）不留半截文件、不损原内容；
    - os.replace 替换的是目录项本身——即使原位置被换成符号链接，
      替换后也是界内的真实文件，界外目标不受影响；
    - 覆写时保留原文件权限位。
    """
    if os.name == "nt":   # Windows：resolve 判界后临时文件 + replace（无 dir_fd）
        fp = resolve_inside(root, path)
        tmp = fp.with_name(fp.name + f".{secrets.token_hex(6)}.tmp")
        stream = tmp.open("xb")
        try:
            with stream:
                stream.write(data)
            os.replace(tmp, fp)
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
        return
    parts, real_root = _relative_components(root, path)
    if not parts:
        raise ToolError(f"路径指向工作目录本身: {path}")
    dir_fd = os.open(str(real_root), os.O_RDONLY | os.O_DIRECTORY)
    try:
        for comp in parts[:-1]:
            try:
                nxt = os.open(comp, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                              dir_fd=dir_fd)
            except FileNotFoundError:
                os.mkdir(comp, 0o755, dir_fd=dir_fd)
                nxt = os.open(comp, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                              dir_fd=dir_fd)
            except OSError as e:
                if e.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise ToolError(f"{path} 含符号链接或非目录分量（{comp}），已拒绝访问") from None
                raise ToolError(f"无法打开 {path}: {e}") from None
            os.close(dir_fd)
            dir_fd = nxt
        name = parts[-1]
        try:
            st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
            fmode = stat.S_IMODE(st.st_mode)
        except OSError:
            fmode = 0o644
        tmp_name = f".{name}.{secrets.token_hex(6)}.tmp"
        fd = os.open(tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                     | os.O_CLOEXEC, fmode, dir_fd=dir_fd)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except BaseException:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
            raise
    finally:
        os.close(dir_fd)


def _detect_eol(data: str) -> str:
    """判定文件的主导行尾（A-7）：CRLF > CR > LF 取多者；不分明的按 LF。"""
    crlf = data.count("\r\n")
    lf = data.count("\n") - crlf
    cr = data.count("\r") - crlf
    if crlf and crlf >= lf and crlf >= cr:
        return "\r\n"
    if cr > lf:
        return "\r"
    return "\n"


def _to_eol(s: str, eol: str) -> str:
    """把模型给出的字符串按目标行尾参与匹配/替换（先归一到 LF 再转）。"""
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    return s.replace("\n", eol) if eol != "\n" else s


def _guard_platform_files(workdir: Path, path: str) -> None:
    """内核/平台持久化文件不允许被文件工具改写（越界报错仍由写约束负责）。"""
    try:
        target = resolve_inside(workdir, path)
    except ToolError:
        return
    root = Path(workdir).resolve()
    try:
        rel = target.relative_to(root)
    except ValueError:
        return
    rel_s = "/".join(rel.parts)
    if rel_s in _PROTECTED_RELS:
        raise ToolError(f"{path} 是内核/平台持久化文件，不能由工具改写")
    if (len(rel.parts) >= 3 and rel.parts[0] == ".svtagent" and rel.parts[1] == "sessions"
            and rel_s.endswith(".jsonl")):
        raise ToolError(f"{path} 是会话持久化文件，不能由工具改写")


# 内核约定的项目密钥文件（PMA）：CLI 会对 <workdir>/.svtagent/.env 做信任门加载，
# 文件工具此前既能改写（注入 BASH_ENV/SVTAGENT_BASE_URL 等，信任门挡不住从工具
# 进来的注入）也能在隔离模式下整份读进上下文。
_SECRET_RELS = (".svtagent/.env",)


def _guard_secret_reads(workdir: Path, path: str) -> None:
    """隔离模式（confine_reads=True）专用：内核约定的密钥文件不进模型上下文。

    与 _guard_platform_files 同款解析；比较对**小写**做——默认文件系统不区分
    大小写，.SVTAGENT/.ENV 与 .svtagent/.env 是同一个文件（harness 下载接口
    的内部目录屏蔽同此教训）。路径越界在此静默放行，由调用方的读约束负责报错；
    仅在 confine_reads 分支接线，默认模式读行为不变。"""
    try:
        target = resolve_inside(workdir, path)
    except ToolError:
        return
    root = Path(workdir).resolve()
    try:
        rel = target.relative_to(root)
    except ValueError:
        return
    if "/".join(rel.parts).lower() in _SECRET_RELS:
        raise ToolError(f"{path} 是内核约定的密钥文件，隔离模式下不能读取")


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def read_file_tool(workdir: Path, *, confine_reads: bool = False) -> Tool:
    @tool(
        parallel_safe=True,
        risk="read_only",
        description="读取文件内容，返回带行号的文本。大文件用 offset/limit 分段读取，不适用于图片等二进制文件。",
    )
    async def read_file(path: str, offset: int = 0, limit: int = 2000) -> str:
        """读取文件内容（带行号，cat -n 风格）。

        Args:
            path: 文件路径（相对路径基于工作目录）。
            offset: 起始行号（0 起），用于分段读取大文件。
            limit: 最多读取的行数。
        """
        def _read() -> str:
            if confine_reads:
                _guard_secret_reads(workdir, path)   # PMA：密钥文件不进上下文
                fd = open_confined(workdir, path, os.O_RDONLY)   # O_NOFOLLOW+O_NONBLOCK
            else:
                fp0 = _resolve(workdir, path)
                if not fp0.is_file():
                    raise ToolError(f"文件不存在: {path}")
                fd = os.open(fp0, os.O_RDONLY | os.O_NONBLOCK)
            lim = max(0, limit)   # 局部变量不得与参数同名（内层函数重绑定会遮蔽外层）
            start = max(0, offset)
            lines_out: list[bytes] = []
            total = 0                 # 已读过的行数（全文口径，含窗口之外）
            rest_after_window = 0     # 窗口之后的行数（计数有预算，超预算转抽样）
            consumed = 0              # 窗口凑齐前已扫描的字节
            head = b""                # 头 8KB 二进制探测
            head_checked = False
            tail_probe = _READ_WINDOW_BYTES   # 窗口后尾段计数/抽样预算（字节）
            tail_sampled = False              # 尾段行数只数了抽样（非全文精确）
            with os.fdopen(fd, "rb") as f:
                if lim == 0:
                    return "(该区间无内容)"
                if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                    raise ToolError(f"{path} 不是常规文件，拒绝读取")
                for raw in f:
                    if not head_checked:
                        head += raw
                        if len(head) >= 8192:
                            head_checked = True
                            if b"\x00" in head[:8192]:
                                raise ToolError(f"{path} 是二进制文件，无法按文本读取")
                            head = b""
                    total += 1
                    if total <= start:
                        continue
                    if len(lines_out) >= lim:
                        # 窗口已凑齐。此前这里把全文数完才停——limit=10 读
                        # 200MB 文件也要整扫（CI 实测峰值内存 408MB：Linux
                        # 把读过的页计进 RSS，macOS 口径不同没暴露，属实现
                        # 缺陷而非测试抖动）。现在尾段按字节预算数：预算内
                        # 数到文件尾（精确行数）；超预算停扫转抽样提示——
                        # 扫描字节有界（窗口+_READ_WINDOW_BYTES），内存同理。
                        if not tail_sampled:
                            rest_after_window += 1
                            tail_probe -= len(raw)
                            if tail_probe <= 0:
                                tail_sampled = True
                                break   # 停扫！此前只置标志仍 continue 迭代到
                                        # 文件尾——预算形同虚设（CI 二轮实测
                                        # 405MB 与修前几乎相同即此）
                        continue
                    if len(raw) > 1_000_000:
                        raise ToolError(
                            f"{path} 存在超长单行（>1MB），无法按行读取；请先拆分超长行")
                    consumed += len(raw)
                    if consumed > _READ_WINDOW_BYTES and len(lines_out) + 1 < lim:
                        raise ToolError(
                            f"文件过大（扫到第 {total} 行仍未凑齐 offset+limit 窗口，"
                            f"已扫描 {consumed} 字节 > {_READ_WINDOW_BYTES}）；"
                            "请减小 limit 并用 offset 分段读取")
                    lines_out.append(raw)
                if not head_checked and head and b"\x00" in head[:8192]:
                    raise ToolError(f"{path} 是二进制文件，无法按文本读取")
            out = [f"{start + i + 1:>6}\t{ln.decode('utf-8', errors='replace').rstrip()}"
                   for i, ln in enumerate(lines_out)]
            result = "\n".join(out) if out else "(该区间无内容)"
            if rest_after_window > 0 or tail_sampled:
                end = start + len(lines_out)
                if tail_sampled:
                    result += (f"\n... [第 {end + 1} 行起还有大量行"
                               f"（已抽样确认超 {rest_after_window} 行），可用 offset={end} 继续]")
                else:
                    result += f"\n... [第 {end + 1} 行起还有 {rest_after_window} 行，可用 offset={end} 继续]"
            return result

        # 磁盘 IO 放线程：不阻塞事件循环，parallel_safe 批次才能真并行
        return await asyncio.to_thread(_read)

    return read_file


_READ_WINDOW_BYTES = 2_000_000   # offset..offset+limit 窗口凑齐前最多扫描的字节数


def write_file_tool(workdir: Path) -> Tool:
    @tool(
        risk="write",
        description="创建新文件或整体重写已有文件。对小改动优先使用 edit_file，避免覆盖无关内容。",
    )
    async def write_file(path: str, content: str) -> ToolResult:
        """创建或整体重写一个文件（UTF-8）。

        Args:
            path: 目标文件路径，父目录不存在时自动创建。
            content: 完整文件内容。
        """
        def _write() -> ToolResult:
            _guard_platform_files(workdir, path)
            try:
                existed = resolve_inside(workdir, path).exists()
            except ToolError:
                existed = False
            atomic_write_confined(workdir, path, content.encode("utf-8"))
            verb = "覆写" if existed else "新建"
            return ToolResult(
                call_id="",
                content=f"已{verb} {path}（{len(content)} 字符）",
                display=f"{verb} {path}",
            )

        return await asyncio.to_thread(_write)

    return write_file


def edit_file_tool(workdir: Path) -> Tool:
    @tool(
        risk="write",
        description="把文件中的一段旧文本精确替换为新文本。old_string 必须与文件内容逐字符一致（含缩进），"
        "且在文件中唯一；多次出现时需补充上下文或使用 replace_all。",
    )
    async def edit_file(
        path: str, old_string: str, new_string: str, replace_all: bool = False
    ) -> ToolResult:
        """编辑文件：替换 old_string 为 new_string。

        Args:
            path: 目标文件路径。
            old_string: 要被替换的原文（必须精确匹配，仅空文件允许空串）。
            new_string: 替换后的新文本。
            replace_all: old_string 多次出现时是否全部替换（默认要求唯一）。
        """
        def _edit() -> ToolResult:
            _guard_platform_files(workdir, path)
            try:
                fd = open_confined(workdir, path, os.O_RDONLY)
            except ToolError as e:
                if "不存在" in str(e):
                    raise ToolError(f"文件不存在: {path}") from None
                raise
            with os.fdopen(fd, "rb") as f:
                if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                    raise ToolError(f"{path} 不是常规文件，拒绝编辑")
                try:
                    data = f.read().decode("utf-8")
                except UnicodeDecodeError:
                    # errors="replace" 会把无法解码的字节静默换成 U+FFFD 再整体
                    # 写回——一次编辑就把整个文件打烂（审查 R2-3），宁可拒绝
                    raise ToolError(f"{path} 不是 UTF-8 文本文件，无法安全编辑") from None
            # 行尾保持（A-7）：按文件主导行尾参与匹配与写回——此前 read_text/
            # write_text 的通用换行翻译会把 CRLF/CR 文件整个改写成 LF，
            # 改一个词、diff 和校验和全变
            if data and old_string == "":
                raise ToolError("非空文件的 old_string 不得为空，请提供要替换的原文")
            eol = _detect_eol(data)
            old_s = _to_eol(old_string, eol)
            new_s = _to_eol(new_string, eol)
            count = data.count(old_s)
            if count == 0:
                raise ToolError("old_string 未在文件中找到（请逐字符核对，包括缩进与换行）")
            if count > 1 and not replace_all:
                raise ToolError(f"old_string 出现了 {count} 次，请补充更多上下文使其唯一，或使用 replace_all")
            n = count if replace_all else 1
            new_data = data.replace(old_s, new_s) if replace_all else data.replace(old_s, new_s, 1)
            atomic_write_confined(workdir, path, new_data.encode("utf-8"))
            diff = "\n".join(difflib.unified_diff(
                (_to_eol(data, "\n") if eol != "\n" else data).splitlines(),
                (_to_eol(new_data, "\n") if eol != "\n" else new_data).splitlines(),
                lineterm="", n=2))
            if len(diff) > 3000:
                diff = diff[:3000] + "\n..."
            return ToolResult(call_id="", content=f"已编辑 {path}（替换 {n} 处）", display=diff)

        return await asyncio.to_thread(_edit)

    return edit_file


def glob_tool(workdir: Path, *, confine_reads: bool = False) -> Tool:
    @tool(
        name="glob",
        parallel_safe=True,
        risk="read_only",
        description="按 glob 模式查找文件（支持 ** 递归），按修改时间从新到旧排列。",
    )
    async def glob(pattern: str, path: str = ".") -> str:
        """按模式查找文件。

        Args:
            pattern: glob 模式，如 "**/*.py"、"src/**/*.json"。
            path: 搜索根目录（默认工作目录）。
        """
        base = resolve_inside(workdir, path) if confine_reads else _resolve(workdir, path)
        if not base.is_dir():
            raise ToolError(f"目录不存在: {path}")

        def _scan() -> str:
            real_root = Path(workdir).resolve()
            files: list[Path] = []
            skipped = 0
            for p in base.glob(pattern):
                if not p.is_file():
                    continue
                if confine_reads:
                    # 软链（含指向界内的）不列——结果按解析位置判界（A-1）
                    try:
                        rp = p.resolve()
                        if rp == real_root or not rp.is_relative_to(real_root):
                            skipped += 1
                            continue
                    except OSError:
                        skipped += 1
                        continue
                files.append(p)
            files.sort(key=_mtime, reverse=True)
            if not files:
                return "（无匹配文件）"
            shown = files[:200]

            def rel(p: Path) -> str:
                # 输出一律相对工作目录；祖先含符号链接（如 /tmp→/private/tmp）
                # 时 relative_to 会失败，退回按真实路径再试，而不是泄露绝对路径（A-8）
                try:
                    return str(p.relative_to(real_root))
                except ValueError:
                    return str(p)

            result = "\n".join(rel(p) for p in shown)
            if len(files) > 200:
                result += f"\n... [共 {len(files)} 个匹配，仅显示最近修改的 200 个]"
            if skipped:
                result += f"\n[已跳过 {skipped} 个符号链接/越界路径]"
            return result

        return await asyncio.to_thread(_scan)

    return glob


def file_tools(workdir: Path, *, confine_reads: bool = False) -> list[Tool]:
    return [
        read_file_tool(workdir, confine_reads=confine_reads),
        write_file_tool(workdir),
        edit_file_tool(workdir),
        glob_tool(workdir, confine_reads=confine_reads),
    ]
