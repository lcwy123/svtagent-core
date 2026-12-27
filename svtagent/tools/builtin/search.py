"""web_search 工具：网页搜索（DuckDuckGo Lite 默认后端，零 API key；后端可插拔）。"""
from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from html import unescape
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

from ..base import Tool, ToolError, tool


def _pkg_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("svtagent")
    except (PackageNotFoundError, OSError, UnicodeError):  # 直接引用源码或元数据不可读
        return "unknown"


_UA = f"Mozilla/5.0 (compatible; svtagent/{_pkg_version()})"

# SearchBackend: async (query, max_results) -> list[{title,url,snippet}]；异常按工具错误回喂
SearchBackend = Callable[[str, int], Any]

_TOKEN_RE = re.compile(
    r"""<a[^>]+href="(https?://[^"]+)"[^>]*>(.*?)</a>"""
    r"""|class=['"]result-snippet['"]>(.*?)</td>""",
    re.DOTALL)


def _parse_lite(html: str) -> list[dict]:
    """Lite 结果页 → [{title,url,snippet}]（A-9：链接与摘要按文档顺序配对）。

    此前两条 findall 各自收集、再按过滤前的下标拼——结果过滤后摘要会串到
    别的结果头上。逐 token 扫描，摘要归最近一条链接。"""
    pairs: list[dict] = []
    for m in _TOKEN_RE.finditer(html):
        if m.group(1) is not None:
            pairs.append({"url": m.group(1), "title_html": m.group(2), "snippet": ""})
        elif pairs:
            pairs[-1]["snippet"] = m.group(3)
    out: list[dict] = []
    seen: set[str] = set()
    for p in pairs:
        url = unescape(p["url"])
        if "duckduckgo.com" in url or url in seen:
            continue
        title = unescape(re.sub(r"<[^>]+>", "", p["title_html"])).strip()
        snippet = unescape(re.sub(r"<[^>]+>", "", p["snippet"])).strip()
        out.append({"title": title or url, "url": url, "snippet": snippet})
        seen.add(url)
    return out


def _ddg_lite_backend(query: str, max_results: int) -> list[dict]:
    """DuckDuckGo Lite 抓取解析（无 API key；页面结构变化时报错回喂，不自愈）。"""
    req = Request(
        f"https://lite.duckduckgo.com/lite/?q={quote(query)}",
        headers={"User-Agent": _UA, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"},
    )
    with urlopen(req, timeout=20) as resp:  # 查询来自模型，由权限层把关
        html = resp.read().decode("utf-8", errors="replace")
    items = _parse_lite(html)[:max_results]
    if not items:
        raise ToolError("搜索无结果（后端页面可能已变化，或网络不可达）")
    return items


def web_search_tool(backend: SearchBackend | None = None, max_results: int = 8) -> Tool:
    """构造 web_search 工具。backend 缺省 DuckDuckGo Lite；可插拔（Tavily/Brave 等自实现）。"""

    async def _run_backend(query: str, limit: int) -> list[dict]:
        nonlocal_backend = backend or _ddg_lite_backend
        if asyncio.iscoroutinefunction(nonlocal_backend):
            return await nonlocal_backend(query, limit)
        # 同步后端（默认 DDG 抓取是阻塞 urlopen）放线程跑，不卡事件循环
        result = await asyncio.to_thread(nonlocal_backend, query, limit)
        if asyncio.iscoroutine(result):  # 兼容「同步壳返回协程」的写法
            return await result
        return result

    @tool(name="web_search", risk="network", result_limit=8_000,
          description="网页搜索，返回标题/链接/摘要列表。查最新信息、资料、文档时用。")
    async def web_search(query: str) -> str:
        """搜索网页并返回结果列表。

        Args:
            query: 搜索关键词（简洁明确，可用空格分隔多个词）。
        """
        try:
            items = await _run_backend(query, max_results)
        except ToolError:
            raise
        except Exception as e:
            raise ToolError(f"搜索失败: {type(e).__name__}: {e}") from e
        lines = [
            f"{i}. {it['title']}\n   {it['url']}" + (f"\n   {it['snippet']}" if it["snippet"] else "")
            for i, it in enumerate(items, 1)
        ]
        return f"搜索「{query}」共 {len(items)} 条：\n\n" + "\n".join(lines)

    return web_search
