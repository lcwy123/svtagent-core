"""M2 新工具测试：grep 内容搜索、todo 清单、web_fetch 的 HTML 抽取。"""
import asyncio
import json
from pathlib import Path

import pytest

from svtagent.tools.builtin import MemoryScope, default_tools
from svtagent.tools.builtin.web import _html_to_text


def run(coro):
    return asyncio.run(coro)


def make_tools(tmp_path: Path):
    return {t.name: t for t in default_tools(workdir=tmp_path, memory_scopes=[MemoryScope(name="memory", path=tmp_path / "mem", label="长期记忆")])}


# ---------------------------------------------------------------- grep


def test_grep_basic(tmp_path):
    tools = make_tools(tmp_path)
    (tmp_path / "a.py").write_text("def hello():\n    pass\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("say hello world\n", encoding="utf-8")
    (tmp_path / "c.md").write_text("HELLO there\n", encoding="utf-8")

    r = run(tools["grep"].run({"pattern": "hello"}))
    assert "a.py:1" in r.content and "b.txt:1" in r.content
    assert "c.md" not in r.content  # 默认区分大小写

    r2 = run(tools["grep"].run({"pattern": "hello", "case_insensitive": True}))
    assert "c.md:1" in r2.content

    r3 = run(tools["grep"].run({"pattern": "hello", "include": "*.py"}))
    assert "a.py" in r3.content and "b.txt" not in r3.content


def test_grep_skips_hidden_and_junk_dirs(tmp_path):
    tools = make_tools(tmp_path)
    (tmp_path / ".venv" / "lib").mkdir(parents=True)
    (tmp_path / ".venv" / "lib" / "x.py").write_text("needle\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "y.py").write_text("needle\n", encoding="utf-8")

    r = run(tools["grep"].run({"pattern": "needle"}))
    assert "src/y.py" in r.content
    assert ".venv" not in r.content


def test_grep_invalid_regex_and_no_match(tmp_path):
    tools = make_tools(tmp_path)
    r = run(tools["grep"].run({"pattern": "("}))
    assert r.is_error and "正则无效" in r.content

    r2 = run(tools["grep"].run({"pattern": "zzz-not-there"}))
    assert "无匹配" in r2.content


def test_grep_large_files_are_reported(tmp_path):
    tools = make_tools(tmp_path)
    grep = tools["grep"]
    for size in (999_999, 1_000_000, 1_000_001):
        name = f"{size}.txt"
        (tmp_path / name).write_bytes(b"needle".ljust(size, b"z"))
        result = run(grep.run({"pattern": "needle", "path": name}))
        if size <= 1_000_000:
            assert not result.is_error and f"{name}:1:" in result.content
        else:
            assert result.is_error and "1000000" in result.content and "未搜索" in result.content
            read = run(tools["read_file"].run({"path": name}))
            assert read.is_error and "grep" not in read.content

    matched = run(grep.run({"pattern": "needle"}))
    assert "999999.txt:1:" in matched.content and "1000000.txt:1:" in matched.content
    assert "1000001.txt:1:" not in matched.content
    missed = run(grep.run({"pattern": "not-in-test-files"}))
    for result in (matched, missed):
        assert not result.is_error and "跳过 1 个" in result.content and "1000000" in result.content


# ---------------------------------------------------------------- todo


def test_todo_write_roundtrip(tmp_path):
    tools = make_tools(tmp_path)
    r = run(tools["todo_write"].run({"todos": [
        {"content": "第一步：调研", "status": "completed"},
        {"content": "第二步：实现", "status": "in_progress"},
        {"content": "第三步：测试", "status": "pending"},
    ]}))
    assert not r.is_error
    assert "[x] 第一步：调研" in r.content
    assert "[~] 第二步：实现" in r.content
    assert "[ ] 第三步：测试" in r.content

    saved = json.loads((tmp_path / ".svtagent" / "todos.json").read_text(encoding="utf-8"))
    assert saved[1] == {"content": "第二步：实现", "status": "in_progress"}


def test_todo_rejects_bad_status(tmp_path):
    tools = make_tools(tmp_path)
    r = run(tools["todo_write"].run({"todos": [{"content": "x", "status": "done"}]}))
    assert r.is_error  # Literal 校验


# ---------------------------------------------------------------- web（离线部分）


def test_html_to_text():
    html = """
    <html><head><style>body{color:red}</style></head>
    <body>
      <script>alert(1)</script>
      <h1>标题</h1>
      <p>第一段 <b>加粗</b> 文本。</p>
      <p>第二段</p>
    </body></html>
    """
    text = _html_to_text(html)
    assert "标题" in text and "第一段 加粗 文本。" in text
    assert "alert" not in text and "color:red" not in text
    assert "<" not in text


# ---------------------------------------------------------------- web SSRF 防护（审查 R1-3）


def _fake_getaddrinfo(ip):
    return lambda host, port: [(None, None, None, "", (ip, 0))]


def test_web_guard_rejects_private_hosts(monkeypatch):
    """SSRF 防护：私网/回环/链路本地/保留段全部拒绝（含 IPv4 映射的 IPv6）；公网放行。"""
    import pytest

    from svtagent.tools.builtin import web as webmod

    private = ["127.0.0.1", "10.0.0.1", "172.16.0.5", "192.168.1.1",
               "169.254.169.254", "0.0.0.0", "::1", "::ffff:127.0.0.1"]
    for ip in private:
        monkeypatch.setattr(webmod.socket, "getaddrinfo", _fake_getaddrinfo(ip))
        with pytest.raises(webmod.ToolError, match="内网/保留地址"):
            webmod.assert_public_url("http://example.com/x")

    monkeypatch.setattr(webmod.socket, "getaddrinfo", _fake_getaddrinfo("93.184.216.34"))
    webmod.assert_public_url("http://example.com/x")   # 公网：不抛

    def _boom(host, port):
        raise OSError("nameserver 不可达")

    monkeypatch.setattr(webmod.socket, "getaddrinfo", _boom)
    with pytest.raises(webmod.ToolError, match="域名无法解析"):
        webmod.assert_public_url("http://example.com/x")


def test_web_fetch_allow_private_default_unchanged(monkeypatch):
    """allow_private 默认 True：库用户既有行为不变（不做 SSRF 检查，回环可抓）。"""
    from svtagent.tools.builtin import web as webmod

    class _FakeResp:
        status = 200
        def __init__(self):
            self.headers = {"Content-Type": "text/plain"}

        def read(self, n=-1):
            return b"hello"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(webmod.socket, "getaddrinfo", _fake_getaddrinfo("127.0.0.1"))
    # context 参数为 certifi 支持（web.py）新增——桩按关键字透传
    monkeypatch.setattr(webmod, "urlopen", lambda req, timeout, context=None: _FakeResp())

    t = webmod.web_fetch_tool()   # 默认 allow_private=True
    r = asyncio.run(t.run({"url": "http://127.0.0.1:9/x"}))
    assert not r.is_error and "hello" in r.content

    t2 = webmod.web_fetch_tool(allow_private=False)
    r2 = asyncio.run(t2.run({"url": "http://127.0.0.1:9/x"}))
    assert r2.is_error and "内网/保留地址" in r2.content


# ---------------------------------------------------------------- 子进程隔离（A-2）

def test_catastrophic_regex_times_out_without_freezing(tmp_path):
    """指数回溯正则：子进程被杀、工具报错、事件循环心跳不停（A-2 核心）。

    此前匹配在进程内 to_thread 线程执行——re 匹配期间不释放 GIL，实测
    13 秒内心跳 0 次、wait_for 超时从未触发。现在冻结被限制在子进程里。"""
    import time

    wd = tmp_path / "wd"
    wd.mkdir()
    (wd / "bomb.txt").write_text("a" * 40 + "b\n", encoding="utf-8")
    tools = {t.name: t for t in default_tools(wd)}
    heartbeats = []

    async def go():
        async def heart():
            for _ in range(80):
                await asyncio.sleep(0.05)
                heartbeats.append(1)

        h = asyncio.create_task(heart())
        t0 = time.monotonic()
        r = await asyncio.wait_for(
            tools["grep"].run({"pattern": "(a+)+$", "path": ".", "timeout": 1}),
            timeout=15)
        dt = time.monotonic() - t0
        h.cancel()
        return r, dt

    r, dt = asyncio.run(go())
    assert r.is_error and "灾难性回溯" in r.content
    assert dt < 5, f"超时终止耗时 {dt:.1f}s"
    assert len(heartbeats) >= 10, "事件循环被冻结（心跳不足）"


def test_catastrophic_regex_polynomial_also_killed(tmp_path):
    """多项式型回溯（(a*)*c 对 2 万个 a）同样被超时终止。"""
    wd = tmp_path / "wd"
    wd.mkdir()
    (wd / "bomb.txt").write_text("a" * 20000 + "\n", encoding="utf-8")
    tools = {t.name: t for t in default_tools(wd)}

    async def go():
        return await asyncio.wait_for(
            tools["grep"].run({"pattern": "(a*)*c", "path": ".", "timeout": 1}),
            timeout=15)

    r = asyncio.run(go())
    assert r.is_error and "灾难性回溯" in r.content


# ---------------------------------------------------------------- A-4 / A-5 / A-9

def test_html_to_text_is_linear():
    """HTMLParser 单遍解析：4 万条注释构造的恶意页应在 1 秒级完成（旧实现 11.5s）。"""
    import time

    evil = "<!--" * 40000
    t0 = time.monotonic()
    out = _html_to_text(evil)
    dt = time.monotonic() - t0
    assert dt < 5, f"解析耗时 {dt:.1f}s（应线性）"
    assert isinstance(out, str)


def test_html_to_text_drops_script_and_keeps_text():
    out = _html_to_text("<p>可见</p><script>alert(1)</script><style>x{}</style><div>正文</div>")
    assert "可见" in out and "正文" in out
    assert "alert" not in out and "x{}" not in out


def test_public_ip_rejects_cgnat():
    """CGNAT（100.64.0.0/10，Tailscale 走这段）不算公网（A-9）。"""
    import ipaddress

    from svtagent.tools.builtin.web import _public_ip

    assert not _public_ip(ipaddress.ip_address("100.100.100.100"))
    assert not _public_ip(ipaddress.ip_address("10.0.0.1"))
    assert _public_ip(ipaddress.ip_address("8.8.8.8"))


def test_assert_public_url_rejects_cgnat_host(tmp_path, monkeypatch):
    import socket as _socket

    from svtagent.tools.builtin.web import ToolError, assert_public_url

    def fake_getaddrinfo(host, port):
        return [(2, 1, 6, "", ("100.100.100.100", 0))]

    monkeypatch.setattr(_socket, "getaddrinfo", fake_getaddrinfo)
    with pytest.raises(ToolError, match="内网|保留|拒绝"):
        assert_public_url("https://tailscale-host.example/x")


def test_search_snippet_pairs_with_own_result():
    """摘要与链接按文档顺序配对：A 的摘要不会串给 B（A-9）。"""
    from svtagent.tools.builtin.search import _parse_lite

    html = (
        '<td><a href="https://a.example/1">结果甲</a></td>'
        '<tr><td class="result-snippet">甲的摘要</td></tr>'
        '<td><a href="https://b.example/2">结果乙</a></td>'
        '<tr><td class="result-snippet">乙的摘要</td></tr>'
    )
    items = _parse_lite(html)
    assert [it["url"] for it in items] == ["https://a.example/1", "https://b.example/2"]
    assert items[0]["snippet"] == "甲的摘要"
    assert items[1]["snippet"] == "乙的摘要"


def test_checked_redirect_to_loopback_rejected():
    """重定向目标过公网检查（A-9）：私网地址被拒、目标页零命中。"""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    hits = {"secret": 0}

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/redirect"):
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{PORT}/secret")
                self.end_headers()
            elif self.path.startswith("/secret"):
                hits["secret"] += 1
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(b"SECRET-CONTENT")
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    PORT = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        tools = {t.name: t for t in default_tools(Path("/tmp"), web_allow_private=False)}
        r = asyncio.run(tools["web_fetch"].run(
            {"url": f"http://127.0.0.1:{PORT}/redirect"}))
        assert r.is_error and ("拒绝" in r.content or "内网" in r.content)
        assert hits["secret"] == 0
    finally:
        srv.shutdown()


def test_web_fetch_total_deadline(tmp_path, monkeypatch):
    """慢速滴水服务器：总时限到即中止，不留常驻抓取线程（A-4）。"""
    import threading
    import time as _t
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from svtagent.tools.builtin import web as _web

    monkeypatch.setattr(_web, "_FETCH_TOTAL_SECONDS", 2.0)

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            try:
                for _ in range(20):   # ~6s 滴水，远超 2s 总时限即可
                    self.wfile.write(b"x")
                    self.wfile.flush()
                    _t.sleep(0.3)
            except ConnectionError:
                return  # 客户端到达请求时限，已关闭连接

        def log_message(self, *a):
            pass

    # ThreadingHTTPServer：请求在独立线程，shutdown() 不被慢 handler 阻塞
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        tools = {t.name: t for t in default_tools(tmp_path)}
        t0 = _t.monotonic()
        r = asyncio.run(asyncio.wait_for(
            tools["web_fetch"].run({"url": f"http://127.0.0.1:{port}/"}), timeout=20))
        dt = _t.monotonic() - t0
        assert r.is_error and ("时限" in r.content or "抓取失败" in r.content)
        assert dt < 15
    finally:
        srv.shutdown()


# ---------------------------------------------------------------- grep 密钥屏蔽（PMA）


def test_grep_confined_blocks_secret_and_platform_dir(tmp_path):
    """PMA：隔离模式下 grep 不能把 .svtagent/.env 与 .svtagent 根带进上下文
    （worker 遍历根目录时不过滤，直接指过去等于绕过 SKIP_DIRS）；
    子目录（memory/cleared）照常可搜；默认模式行为不变。"""
    tools = {t.name: t for t in default_tools(workdir=tmp_path, confine_reads=True)}
    (tmp_path / ".svtagent" / "memory").mkdir(parents=True)
    (tmp_path / ".svtagent" / ".env").write_text("API_KEY=sk-secret", encoding="utf-8")
    (tmp_path / ".svtagent" / "memory" / "m1.md").write_text("结论：用青瓷色\n", encoding="utf-8")
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")

    r = run(tools["grep"].run({"pattern": "API_KEY", "path": ".svtagent/.env"}))
    assert r.is_error and "密钥文件" in r.content

    r2 = run(tools["grep"].run({"pattern": ".", "path": ".svtagent"}))
    assert r2.is_error and "平台内部目录" in r2.content

    r3 = run(tools["grep"].run({"pattern": "结论", "path": ".svtagent/memory"}))
    assert not r3.is_error and "青瓷" in r3.content

    # 默认（非隔离）模式不变（回归锚）
    tools2 = make_tools(tmp_path)
    r4 = run(tools2["grep"].run({"pattern": "API_KEY", "path": ".svtagent/.env"}))
    assert not r4.is_error and "sk-secret" in r4.content
