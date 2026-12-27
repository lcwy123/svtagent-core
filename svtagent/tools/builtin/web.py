"""web_fetch 工具：抓取 URL 并抽取正文（stdlib 实现，零额外依赖）。

默认 allow_private=True。设置 allow_private=False 时检查主机名解析出的
每个地址，发现非公网地址即拒绝，重定向目标也会检查。
"""
from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
import ssl
import time
import urllib.parse
import urllib.request
from contextlib import suppress
from html.parser import HTMLParser
from urllib.request import Request, urlopen

from ..base import Tool, ToolError, tool

_MAX_BYTES = 2_000_000
_FETCH_TOTAL_SECONDS = 24.0   # 抓取总时限（工具超时 30s 的 80%）：单次操作超时
                              # 挡不住慢速滴水服务器，读取循环里还要查总钟（A-4）


def _pkg_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("svtagent")
    except (PackageNotFoundError, OSError, UnicodeError):  # 直接引用源码或元数据不可读
        return "unknown"


_UA = f"Mozilla/5.0 (compatible; svtagent/{_pkg_version()})"


def _public_ip(ip) -> bool:
    """判断是否公网可路由地址；先拆开 IPv4 映射 / 6to4 / Teredo 里包着的地址。

    用 is_global 一票判定（A-9）：私网/回环/链路本地/多播/保留/未指定/
    CGNAT（100.64.0.0/10，Tailscale 等走这段）全部不公网。"""
    for attr in ("ipv4_mapped", "sixtofour", "teredo"):
        inner = getattr(ip, attr, None)
        if inner is not None:
            ip = inner.ip if hasattr(inner, "ip") else inner
    return ip.is_global


def assert_public_url(url: str) -> None:
    """SSRF 防护检查：url 的主机名必须只解析到公网地址，否则抛 ToolError。

    建立连接时域名还会再次解析，本检查不能阻止 DNS 重绑定。
    需要严格网络隔离时，宿主应同时限制运行进程的出站网络访问。
    """
    host = urllib.parse.urlsplit(url).hostname
    if not host:
        raise ToolError(f"URL 缺少主机名: {url}")
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError as e:
        raise ToolError(f"域名无法解析: {host}（{e}）") from None
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not _public_ip(ip):
            raise ToolError(f"已拒绝访问内网/保留地址 {ip}（{host}）")


class _CheckedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """重定向目标同样过公网检查（urllib 内建的重定向次数上限等逻辑不变）。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        assert_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _TextExtractor(HTMLParser):
    """单遍线性 HTML → 文本（A-5）：script/style 内容丢弃，块级标签换行。

    此前是逐条 re.sub 的实现——注释/标签组合是二次型回溯，160KB 恶意页
    实测 11.5 秒且解析线程不可取消。HTMLParser 事件驱动无回溯。"""

    _BLOCK = frozenset({
        "p", "div", "br", "li", "tr", "td", "th", "h1", "h2", "h3", "h4",
        "h5", "h6", "section", "article", "header", "footer", "blockquote",
        "pre", "table", "ul", "ol",
    })

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip = 0   # script/style/noscript/svg 嵌套深度

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "svg"):
            self._skip += 1
        elif not self._skip and tag in self._BLOCK:
            self._parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "svg"):
            self._skip = max(0, self._skip - 1)
        elif not self._skip and tag in self._BLOCK:
            self._parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self._parts.append(data)


def _html_to_text(html: str) -> str:
    """HTML → 正文：单遍线性（A-5），压缩空白。"""
    p = _TextExtractor()
    with suppress(AssertionError, ValueError):  # HTML 格式错误时保留已解析部分
        p.feed(html)
        p.close()
    text = "".join(p._parts)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n\s*", "\n\n", text)
    return text.strip()


def _decode_body(data: bytes, ctype: str) -> str:
    """按 Content-Type / meta charset 解码（A-5）；识别不了回落 utf-8。"""
    m = re.search(r"charset=([\w\-]+)", ctype or "", re.IGNORECASE)
    enc = m.group(1) if m else None
    if not enc:
        head = data[:4096].decode("ascii", errors="ignore")
        m2 = re.search(r"""<meta[^>]+charset=["']?([\w\-]+)""", head, re.IGNORECASE)
        enc = m2.group(1) if m2 else "utf-8"
    try:
        return data.decode(enc, errors="replace")
    except (LookupError, UnicodeDecodeError):
        return data.decode("utf-8", errors="replace")


def web_fetch_tool(*, allow_private: bool = True) -> Tool:
    """构造 web_fetch 工具。

    默认允许访问私网。设置 allow_private=False 可检查目标及重定向地址，
    详见 assert_public_url。
    """
    @tool(
        risk="network",
        timeout=30.0,
        result_limit=20_000,
        description="抓取一个 http/https URL，返回正文文本（HTML 自动去标签，JSON/纯文本原样返回）。"
        "搜索请走 MCP 搜索服务，本工具只按 URL 抓取。",
    )
    async def web_fetch(url: str, max_chars: int = 8000) -> str:
        """抓取 URL 内容。

        Args:
            url: 完整 URL（http/https）。
            max_chars: 最多返回的字符数。
        """
        if not url.startswith(("http://", "https://")):
            raise ToolError("仅支持 http/https URL")

        def _fetch():
            if not allow_private:
                assert_public_url(url)
            req = Request(url, headers={"User-Agent": _UA, "Accept": "*/*"})
            deadline = time.monotonic() + _FETCH_TOTAL_SECONDS

            def _read_capped(resp):
                """分块读到 _MAX_BYTES 为止；总时限到即中止（A-4：单次操作
                的 socket 超时挡不住每 15s 滴一字的慢速服务器）。"""
                chunks: list[bytes] = []
                total = 0
                while total < _MAX_BYTES:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"抓取总时限 {_FETCH_TOTAL_SECONDS:g}s 已到")
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    total += len(chunk)
                return b"".join(chunks)

            # SSL 证书链：macOS 上 /etc/ssl/cert.pem 缺中间证书（Cloudflare
            # 等 CDN 链验证失败），certifi 的 CA 包齐全——装了就用（E2E
            # 2026-11-30 发现：uv 管理的 Python 下 web_fetch 全部
            # CERTIFICATE_VERIFY_FAILED，curl 反而能过）
            context = None
            try:
                import certifi

                context = ssl.create_default_context(cafile=certifi.where())
            except ImportError:
                pass

            if allow_private:
                with urlopen(req, timeout=20, context=context) as resp:  # URL 由模型给出，权限层把关
                    return resp.status, resp.headers.get("Content-Type", ""), _read_capped(resp)
            opener = urllib.request.build_opener(
                _CheckedRedirectHandler, urllib.request.HTTPSHandler(context=context))
            with opener.open(req, timeout=20) as resp:
                return resp.status, resp.headers.get("Content-Type", ""), _read_capped(resp)

        try:
            status, ctype, data = await asyncio.to_thread(_fetch)
        except Exception as e:
            raise ToolError(f"抓取失败: {type(e).__name__}: {e}") from e

        if b"\x00" in data[:4096]:
            raise ToolError("二进制内容，无法按文本展示")
        text = _decode_body(data, ctype)
        looks_html = "html" in ctype.lower() or bool(re.search(r"<html|<!doctype", text[:1000], re.IGNORECASE))
        if looks_html:
            text = _html_to_text(text)
        if len(text) > max_chars:
            text = text[:max_chars] + f"\n... [已截断，原始 {len(text)} 字符；可增大 max_chars，或把 URL 保存为文件后用 read_file 分段读取]"
        return f"[{status}] {url}\n\n{text}"

    return web_fetch
