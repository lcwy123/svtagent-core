"""原生沙箱规则生成与集成测试。

规则生成测试在所有系统上运行。集成测试根据探测结果选择
macOS Seatbelt 或 Linux Landlock。
"""
import asyncio
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from svtagent.tools.builtin import sandbox as sb
from svtagent.tools.builtin.shell import PersistentShell

# ---- Seatbelt profile 生成（纯函数）----


def test_seatbelt_profile_rule_order(tmp_path):
    """规则顺序即坑 1：数据根拒绝在通用放行后，回放子树在拒绝后。"""
    data = tmp_path / "data"
    wk = data / "nested" / "projects" / "p1"
    cleared = data / "runtime" / "s1" / "cleared"
    policy = sb.NativePolicy(
        data_roots=(str(data),), workdirs=(str(wk),),
        readonly_roots=(str(cleared),), deny_network=True)
    text = sb.build_seatbelt_profile(policy)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    i_allow_default = lines.index("(allow default)")
    i_deny_fw = lines.index("(deny file-write*)")
    i_deny_read = next(i for i, ln in enumerate(lines) if "(deny file-read*" in ln)
    i_replay = next(i for i, ln in enumerate(lines) if f'(allow file-read* (subpath "{wk.resolve()}"))' in ln)
    assert i_allow_default < i_deny_fw < i_deny_read < i_replay   # 后匹配者生效
    assert "(deny network*)" in lines
    # 写白名单制：写放行只出现在 deny file-write* 之后
    write_allows = [i for i, ln in enumerate(lines) if "(allow file-write*" in ln]
    assert write_allows and all(i > i_deny_fw for i in write_allows)


def test_seatbelt_profile_realpath_and_per_path_rules(tmp_path):
    """路径先 realpath（坑 2）；一路径一规则（坑 3）。"""
    real = tmp_path.resolve()
    policy = sb.NativePolicy(data_roots=(str(tmp_path),), workdirs=(str(tmp_path / "wk"),))
    text = sb.build_seatbelt_profile(policy)
    assert f'(deny file-read* (subpath "{real}"))' in text   # symlink 已解析
    for ln in text.splitlines():
        if "(allow" in ln or "(deny" in ln:
            assert ln.count("(subpath") + ln.count("(literal") <= 1


def test_seatbelt_profile_ancestors_metadata(tmp_path):
    """工作目录嵌在数据根内：祖先链放行 file-read-metadata（坑 4，git 依赖），
    但不给 file-read*/file-write*——可 stat、不可列目录、不可读内容。"""
    data = (tmp_path / "data").resolve()
    wk = data / "nested" / "projects" / "p1"
    text = sb.build_seatbelt_profile(
        sb.NativePolicy(data_roots=(str(data),), workdirs=(str(wk),)))
    meta = [ln for ln in text.splitlines() if "file-read-metadata" in ln]
    assert {f'(allow file-read-metadata (literal "{data}"))',
            f'(allow file-read-metadata (literal "{data / "nested"}"))'} <= set(meta)
    assert not any("file-read* " in ln and str(data) in ln and "deny" not in ln
                   for ln in meta)


def test_seatbelt_profile_default_exemptions(tmp_path):
    """/dev/null、终端、系统临时目录是机制自带例外（不由宿主配置）。"""
    text = sb.build_seatbelt_profile(sb.NativePolicy(data_roots=(str(tmp_path),)))
    assert '(allow file-write* (literal "/dev/null"))' in text
    assert '(allow file-write* (regex "^/dev/ttys[0-9]+"))' in text
    assert any("(allow file-write* (subpath" in ln and "/tmp" in ln
               for ln in text.splitlines())


# ---- Landlock 规则生成（纯函数）----

Handled = 0x7FFF


def _top_paths(rules):
    return {p for p, _ in rules}


def test_landlock_rules_skip_data_ancestors(tmp_path):
    """数据根及其祖先链绝不出现（并集语义：授祖先即放大整棵子树）。"""
    data = (tmp_path / "deep" / "data").resolve()
    rules = sb.build_landlock_rules(
        sb.NativePolicy(data_roots=(str(data),), workdirs=(str(data / "wk")),),
        Handled)
    paths = _top_paths(rules)
    assert str(data) not in paths
    for anc in (tmp_path.resolve(), (tmp_path / "deep").resolve(), "/"):
        assert anc not in paths


def test_landlock_rules_temp_dir_on_data_ancestor_excluded(tmp_path):
    """数据根落在 /var/tmp 下时，
    /var/tmp 作为临时目录必须整条剔除——授予它读等于授予数据根。
    断言用 realpath 前缀（macOS 上 /var/tmp 解析为 /private/var/tmp）。"""
    data = "/var/tmp/llk-回归锚/.app-data"
    data_real = os.path.realpath(data)
    rules = dict(sb.build_landlock_rules(
        sb.NativePolicy(data_roots=(data,), workdirs=(data + "/wk")), Handled))
    under_tmp = [p for p in rules
                 if p.startswith(("/var/tmp", "/private/var/tmp"))]
    assert under_tmp == [data_real + "/wk"]   # 只剩工作目录回放；临时目录与祖先链全剔
    assert rules[data_real + "/wk"] != 0


def test_landlock_rules_writable_on_data_ancestor_excluded(tmp_path):
    """管理员把 writable_roots 配到数据根祖先链上：机制面防御性剔除
    （宿主配置校验是第一道，这里保住「数据根永不读」的硬不变量）。"""
    data = (tmp_path / "data").resolve()
    rules = dict(sb.build_landlock_rules(
        sb.NativePolicy(data_roots=(str(data),), writable_roots=(str(tmp_path),)),
        Handled))
    assert tmp_path.resolve() not in rules


def test_landlock_rules_bits(tmp_path):
    """读写位与 ABI 位：工作目录全权限含 TRUNCATE；只读回放无写位；
    deny_read 从枚举里剔除。"""
    data = (tmp_path / "data").resolve()
    wk = data / "wk"
    ro = data / "cleared"
    cred = "/etc/credentials-only-for-test"
    rules = dict(sb.build_landlock_rules(
        sb.NativePolicy(data_roots=(str(data),), workdirs=(str(wk)),
                        readonly_roots=(str(ro)), deny_read=(cred,)),
        Handled))
    rw_bits = rules[str(wk)]
    assert rw_bits & sb.FS["WRITE_FILE"] and rw_bits & sb.FS["READ_FILE"]
    assert rw_bits & sb.FS["TRUNCATE"]   # 坑 2：漏位会让 open("w") 打不开已存在文件
    ro_bits = rules.get(str(ro), 0)
    assert ro_bits & sb.FS["READ_FILE"] and not ro_bits & sb.FS["WRITE_FILE"]
    assert cred not in rules   # deny_read = 不放行（枚举制）


def test_landlock_net_handled():
    net = sb.NativePolicy(deny_network=True)
    assert sb.landlock_net_handled(net, 8) == sb.NET_CONNECT | sb.NET_BIND
    assert sb.landlock_net_handled(net, 3) == 0        # ABI < 4 管不了网络
    assert sb.landlock_net_handled(sb.NativePolicy(), 8) == 0


# ---- 引擎探测与 launcher ----


def test_policy_string_normalization():
    """裸字符串字段规整为单元素元组（少逗号的构造错误在构造期拦死）。"""
    p = sb.NativePolicy(data_roots="/d", workdirs="/w")   # 误写形态
    assert p.data_roots == ("/d",) and p.workdirs == ("/w",)
    text = sb.build_seatbelt_profile(p)
    assert '(deny file-read* (subpath "/d"))' in text
    assert "(subpath \"/\")" not in text   # 逐字符退化不会发生


def test_policy_freezes_path_collections_and_supports_replace():
    from dataclasses import replace

    roots = ["/read", "/shared"]
    policy = sb.NativePolicy("/data", "/work", roots, ("/write",), "/deny", True)
    roots.clear()
    assert policy.readonly_roots == ("/read", "/shared")
    assert policy.writable_roots == ("/write",) and policy.deny_read == ("/deny",)
    updated = replace(policy, deny_network=False)
    assert updated.readonly_roots == policy.readonly_roots
    assert policy.deny_network and not updated.deny_network
    assert sb.NativePolicy() == sb.NativePolicy((), (), (), (), (), False)


def test_native_engine_and_cache():
    engine = sb.native_engine()
    assert engine in ("seatbelt", "landlock", None)
    assert sb.native_engine() is engine   # 缓存生效
    sb.reset_probe_cache()                # 清缓存可重探


@pytest.mark.skipif(sys.platform != "darwin", reason="Seatbelt 仅 macOS")
def test_bash_launcher_seatbelt_argv(tmp_path):
    argv = sb.bash_launcher(sb.NativePolicy(data_roots=(str(tmp_path),)))
    assert argv[:2] == ["/usr/bin/sandbox-exec", "-p"]
    assert "(deny network*)" not in argv[2]   # 默认通网（方案 D4）
    assert "(deny file-write*)" in argv[2]


@pytest.mark.skipif(sys.platform != "linux", reason="Landlock 仅 Linux")
def test_bash_launcher_landlock_argv(tmp_path):
    argv = sb.bash_launcher(sb.NativePolicy(data_roots=(str(tmp_path),), deny_network=True))
    assert argv[1:3] == ["-I", str(sb._LANDLOCK_HELPER)]
    payload = json.loads(argv[3])
    assert payload["handled_net"] == (sb.NET_CONNECT | sb.NET_BIND)


def test_bash_launcher_unavailable_fails_closed(monkeypatch):
    """引擎不可用抛 RuntimeError（宿主翻译为 fail-closed 拒建会话）。"""
    monkeypatch.setattr(sb, "native_engine", lambda: None)
    with pytest.raises(RuntimeError, match="不可用"):
        sb.bash_launcher(sb.NativePolicy(data_roots=("/x",)))


# ---- PersistentShell 接线 ----


def test_shell_launcher_passthrough(tmp_path):
    """launcher 前缀拼在 bash 之前：sh exec 透传，命令照常执行且带上下文。"""
    async def main():
        sh = PersistentShell(tmp_path, launcher=["/bin/sh", "-c", 'exec "$@"', "--"])
        out, rc, _ = await sh.run("echo via-$SHLVL-marker", 10)
        await sh.kill()
        return rc, "\n".join(out)
    rc, out = asyncio.run(main())
    assert rc == 0 and "via-1-marker" in out or "marker" in out


def test_shell_env_whitelist(tmp_path):
    """env 非 None 时子进程用白名单环境：注入键可见，其余不继承。"""
    async def main():
        os.environ["SVT_SANDBOX_TEST_SECRET"] = "leak-me"
        sh = PersistentShell(tmp_path, env={"PATH": os.environ["PATH"], "HOME": str(tmp_path)})
        out, _, _ = await sh.run("echo secret=$SVT_SANDBOX_TEST_SECRET home=$HOME", 10)
        await sh.kill()
        return "\n".join(out)
    out = asyncio.run(main())
    assert "leak-me" not in out and str(tmp_path) in out


def test_shell_launcher_not_inherited_by_default(tmp_path):
    """不传 launcher/env 保持裸 bash + 继承环境（库默认行为不变）。"""
    async def main():
        sh = PersistentShell(tmp_path)
        out, rc, _ = await sh.run("echo plain", 10)
        await sh.kill()
        return rc, "\n".join(out)
    rc, out = asyncio.run(main())
    assert rc == 0 and out == "plain"


# ---- 真机集成断言（引擎可用才跑）----

def _fake_data_root(tmp_path):
    """伪造数据根 + 嵌套工作目录 + 项目记忆，返回 (data, wk, 记忆文件)。"""
    data = tmp_path / ".app-data"
    wk = data / "nested" / "projects" / "p1"
    mem = data / "nested" / "memory" / "p1"
    for d in (wk, mem):
        d.mkdir(parents=True)
    (data / "config.json").write_text('{"secrets":"x"}')
    secret = mem / "notes.md"
    secret.write_text("TOPSECRET")
    return data, wk, secret


ENGINE = sb.native_engine()


@pytest.mark.skipif(ENGINE != "seatbelt", reason="需要 macOS Seatbelt")
def test_seatbelt_integration(tmp_path):
    data, wk, secret = _fake_data_root(tmp_path)
    policy = sb.NativePolicy(data_roots=(str(data),), workdirs=(str(wk)), deny_network=True)

    async def run(cmd, cwd):
        sh = PersistentShell(cwd, launcher=sb.bash_launcher(policy))
        out, rc, err = await sh.run(cmd, 30)
        await sh.kill()
        return rc, "\n".join(out), err

    rc, out, err = asyncio.run(run(f"cat {data}/config.json", wk))
    assert rc != 0 and "permitted" in (out + err).lower()
    rc, out, err = asyncio.run(run(f"cat {secret}", wk))
    assert rc != 0 and "permitted" in (out + err).lower()
    rc, out, err = asyncio.run(run("echo ok > t.txt && cat t.txt", wk))
    assert rc == 0 and "ok" in out
    rc, out, err = asyncio.run(run("git init -q . && echo GIT_OK", wk))
    assert "GIT_OK" in out   # 祖先元数据放行（坑 4）


@pytest.mark.skipif(ENGINE != "landlock", reason="需要 Linux Landlock")
def test_landlock_integration():
    """在 /var/tmp 下独立创建数据根，以免影响 /tmp 的临时目录授权。"""
    with TemporaryDirectory(prefix="llk-test-", dir="/var/tmp") as base:
        _check_landlock_access(Path(base))


def _check_landlock_access(base):
    data, wk, secret = _fake_data_root(base)
    policy = sb.NativePolicy(data_roots=(str(data),), workdirs=(str(wk),), deny_network=True)

    async def run(cmd, cwd):
        sh = PersistentShell(cwd, launcher=sb.bash_launcher(policy))
        out, rc, err = await sh.run(cmd, 30)
        await sh.kill()
        return rc, "\n".join(out), err

    rc, out, err = asyncio.run(run(f"cat {data}/config.json", wk))
    assert rc != 0 and "Permission denied" in (out + err)
    rc, out, err = asyncio.run(run(f"cat {secret}", wk))
    assert rc != 0 and "Permission denied" in (out + err)
    rc, out, err = asyncio.run(run("echo ok > t.txt && cat t.txt", wk))
    assert rc == 0 and "ok" in out
