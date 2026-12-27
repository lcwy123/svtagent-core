"""文件工具工作目录约束（审查 R1-1 / R1-2）。

此前 _ensure_inside 用字面 relative_to，`../..` 相对路径可写出工作目录
（多租户部署下可零审批读写平台配置与相邻租户目录，实测复现过）；读工具
完全没有边界。现在：写恒约束（resolve 后判定，`..` 与符号链接均不可越界），
读按 confine_reads 开关（默认 False，库用户既有行为不变；多租户 harness 恒开）。
"""
import asyncio

from svtagent import default_tools


def _tool(workdir, name, *, confine_reads=False):
    return next(
        t for t in default_tools(workdir, confine_reads=confine_reads) if t.name == name
    )


def run_tool(tool, **args):
    return asyncio.run(tool.run(args))


# ---------------------------------------------------------------- 写约束（恒开）

def test_write_rejects_dotdot_escape(tmp_path):
    wd = tmp_path / "wd"
    wd.mkdir()
    r = run_tool(_tool(wd, "write_file"), path="../outside.txt", content="越界")
    assert r.is_error and "在工作目录之外" in r.content
    assert not (tmp_path / "outside.txt").exists()

    r2 = run_tool(_tool(wd, "write_file"), path="../../../outside.txt", content="越界")
    assert r2.is_error and "在工作目录之外" in r2.content
    assert not (tmp_path.parent / "outside.txt").exists()


def test_write_rejects_symlink_escape(tmp_path):
    """工作目录内的符号链接指向外部：resolve 后判定 + openat O_NOFOLLOW，穿不出去
    （A-1 起：判界与打开之间没有可翻转的窗口；软链分量有独立报错文案）。"""
    wd = tmp_path / "wd"
    wd.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (wd / "link").symlink_to(outside)
    r = run_tool(_tool(wd, "write_file"), path="link/x.txt", content="穿出去")
    assert r.is_error and ("在工作目录之外" in r.content or "符号链接" in r.content)
    assert not (outside / "x.txt").exists()


def test_write_absolute_path_outside_rejected(tmp_path):
    wd = tmp_path / "wd"
    wd.mkdir()
    r = run_tool(_tool(wd, "write_file"), path=str(tmp_path / "abs.txt"), content="x")
    assert r.is_error and "在工作目录之外" in r.content
    assert not (tmp_path / "abs.txt").exists()


def test_write_inside_workdir_still_works(tmp_path):
    """绕一下仍在目录内的相对路径（sub/../ok.txt）照常可用。"""
    wd = tmp_path / "wd"
    wd.mkdir()
    r = run_tool(_tool(wd, "write_file"), path="sub/../ok.txt", content="正常")
    assert not r.is_error
    assert (wd / "ok.txt").read_text(encoding="utf-8") == "正常"

    r2 = run_tool(_tool(wd, "edit_file"), path="ok.txt",
                  old_string="正常", new_string="改好")
    assert not r2.is_error
    assert (wd / "ok.txt").read_text(encoding="utf-8") == "改好"


# ---------------------------------------------------------------- 读约束（confine_reads 开关）

def test_reads_confined_when_enabled(tmp_path):
    wd = tmp_path / "wd"
    wd.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("秘密", encoding="utf-8")

    r = run_tool(_tool(wd, "read_file", confine_reads=True), path=str(outside))
    assert r.is_error and "在工作目录之外" in r.content

    r2 = run_tool(_tool(wd, "glob", confine_reads=True), pattern="**/*", path=str(tmp_path))
    assert r2.is_error and "在工作目录之外" in r2.content

    r3 = run_tool(_tool(wd, "grep", confine_reads=True), pattern="秘密", path=str(tmp_path))
    assert r3.is_error and "在工作目录之外" in r3.content

    # 工作目录内照常
    (wd / "ok.txt").write_text("内容", encoding="utf-8")
    r4 = run_tool(_tool(wd, "read_file", confine_reads=True), path="ok.txt")
    assert not r4.is_error and "内容" in r4.content


def test_reads_unconfined_by_default(tmp_path):
    """confine_reads 默认 False：库用户读工作目录外的既有行为不变。"""
    wd = tmp_path / "wd"
    wd.mkdir()
    outside = tmp_path / "plain.txt"
    outside.write_text("外部内容", encoding="utf-8")
    r = run_tool(_tool(wd, "read_file"), path=str(outside))
    assert not r.is_error and "外部内容" in r.content


def test_read_image_confined(tmp_path):
    wd = tmp_path / "wd"
    wd.mkdir()
    outside = tmp_path / "pic.png"
    outside.write_bytes(b"\x89PNG\r\n" + b"\x00" * 32)
    r = run_tool(_tool(wd, "read_image", confine_reads=True), path=str(outside))
    assert r.is_error and "在工作目录之外" in r.content


# ---------------------------------------------------------------- 非 UTF-8 编辑防护（审查 R2-3）


def test_edit_file_rejects_non_utf8(tmp_path):
    """edit_file 此前用 errors="replace" 读写：非 UTF-8 文件一经编辑，无法解码
    的字节被静默换成 U+FFFD 再整体写回——一次编辑打烂整个文件。现在拒绝
    编辑，文件字节原样不动。"""
    wd = tmp_path / "wd"
    wd.mkdir()
    raw = "中文注释".encode("gbk")
    f = wd / "gbk.txt"
    f.write_bytes(raw)
    r = run_tool(_tool(wd, "edit_file"), path="gbk.txt", old_string="x", new_string="y")
    assert r.is_error and "不是 UTF-8" in r.content
    assert f.read_bytes() == raw


# ---------------------------------------------------------------- 密钥文件（PMA：项目模型批次）


def test_secret_env_write_always_rejected(tmp_path):
    """PMA：.svtagent/.env 恒禁写——堵「经文件工具向项目 .env 注入
    BASH_ENV / SVTAGENT_BASE_URL，用户信任目录后 CLI 加载即中招」；文件不存在
    同样拒绝（防先创建再注入）。"""
    wd = tmp_path / "wd"
    wd.mkdir()
    r = run_tool(_tool(wd, "write_file"), path=".svtagent/.env", content="BASH_ENV=/tmp/x")
    assert r.is_error and "不能由工具改写" in r.content
    assert not (wd / ".svtagent" / ".env").exists()

    # 已存在的文件同样拒绝（edit_file 要求文件在，先手工造一个）
    (wd / ".svtagent").mkdir()
    (wd / ".svtagent" / ".env").write_text("API_KEY=sk-secret", encoding="utf-8")
    r2 = run_tool(_tool(wd, "edit_file"),
                  path=".svtagent/.env", old_string="API_KEY", new_string="HACKED")
    assert r2.is_error and "不能由工具改写" in r2.content
    assert "API_KEY=sk-secret" in (wd / ".svtagent" / ".env").read_text(encoding="utf-8")


def test_secret_env_read_confined_only(tmp_path):
    """PMA：隔离模式禁读 .svtagent/.env（大小写变体同判——比较对小写做）；
    默认模式行为不变（回归锚）。"""
    wd = tmp_path / "wd"
    (wd / ".svtagent").mkdir(parents=True)
    (wd / ".svtagent" / ".env").write_text("API_KEY=sk-secret", encoding="utf-8")

    r = run_tool(_tool(wd, "read_file", confine_reads=True), path=".svtagent/.env")
    assert r.is_error and "密钥文件" in r.content

    r2 = run_tool(_tool(wd, "read_file"), path=".svtagent/.env")
    assert not r2.is_error and "sk-secret" in r2.content

    r3 = run_tool(_tool(wd, "read_file", confine_reads=True), path=".SVTAGENT/.ENV")
    assert r3.is_error and "密钥文件" in r3.content


def test_confined_still_reads_cleared_and_sessions(tmp_path):
    """PMA 不误伤：清除存档（compaction 的取回路径）与会话文件照常可读。"""
    wd = tmp_path / "wd"
    (wd / ".svtagent" / "cleared").mkdir(parents=True)
    (wd / ".svtagent" / "cleared" / "abc-123.txt").write_text("原文存档", encoding="utf-8")
    (wd / ".svtagent" / "sessions").mkdir(parents=True)
    (wd / ".svtagent" / "sessions" / "x.jsonl").write_text("{}", encoding="utf-8")
    rf = _tool(wd, "read_file", confine_reads=True)
    r = run_tool(rf, path=".svtagent/cleared/abc-123.txt")
    assert not r.is_error and "原文存档" in r.content
    r2 = run_tool(rf, path=".svtagent/sessions/x.jsonl")
    assert not r2.is_error
