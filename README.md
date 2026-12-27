# svtagent

[![PyPI](https://img.shields.io/pypi/v/svtagent.svg)](https://pypi.org/project/svtagent/)
[![GitHub Release](https://img.shields.io/github/v/release/lcwy123/svtagent-core.svg)](https://github.com/lcwy123/svtagent-core/releases/latest)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://github.com/lcwy123/svtagent-core/blob/main/pyproject.toml)
[![Kernel CI](https://github.com/lcwy123/svtagent-core/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/lcwy123/svtagent-core/actions/workflows/ci.yml)
[![Apache-2.0](https://img.shields.io/github/license/lcwy123/svtagent-core.svg)](https://github.com/lcwy123/svtagent-core/blob/main/LICENSE)

**svtagent 是一个轻量、可嵌入的 Python AI Agent 内核。** 你可以在终端里让模型读取文件、总结项目，也可以在 Python 应用中注册自己的工具，让写入操作等待用户批准。

首个正式版 **0.14.0** 已发布到 [PyPI](https://pypi.org/project/svtagent/0.14.0/)。[GitHub Release v0.14.0](https://github.com/lcwy123/svtagent-core/releases/tag/v0.14.0) 提供发布说明、源码和两个 PyPI 发行文件的 SHA-256。

[快速安装](#使用方法) · [离线体验](#离线体验写入审批) · [配置模型](#配置模型) · [使用指南](https://github.com/lcwy123/svtagent-core/blob/main/docs/usage.md) · [示例](https://github.com/lcwy123/svtagent-core/tree/main/examples)

## 使用方法

### 安装 svtagent

推荐从 PyPI 安装，无需克隆仓库。准备 **Python 3.11 或更高版本**，在 Bash 或 Zsh 中运行以下命令。已有虚拟环境可跳过前两行。如果系统只提供 `python3`，请在第一行用它替换 `python`。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install svtagent
python -m pip check
svtagent --version
```

依赖检查应报告 `No broken requirements found.`，最后一行显示安装的版本。要复现首个正式版，请将安装命令替换为 `python -m pip install "svtagent==0.14.0"`。

### 离线体验写入审批

安装后即可在同一终端运行，无需密钥。`FakeModel` 模拟一次写文件请求。默认权限允许本地写入，这里用 `permission_hook` 返回 `Suspend()`，让 Agent 在执行工具前暂停。

```bash
python - <<'PY'
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from svtagent import Agent, FakeModel, Suspend, tool_call_response

async def main():
    request = tool_call_response(("write_file", {"path": "note.txt", "content": "Hi"}))
    model = FakeModel([request])
    with TemporaryDirectory() as folder:
        agent = Agent(model, workdir=folder, permission_hook=lambda *_: Suspend())
        try:
            result = await agent.run("保存一条笔记")
            print(result.stop_reason)
            assert not (Path(folder) / "note.txt").exists()
        finally:
            await agent.close()

asyncio.run(main())
PY
```

输出 `suspended` 且断言通过，说明写入已暂停，文件尚未创建。脚本退出后不保留这次请求。[发布说明](https://github.com/lcwy123/svtagent-core/releases/tag/v0.14.0)中的「试一次写入审批」展示如何批准请求并恢复执行。

### 配置模型

接入真实模型时，命令行和 Python 共用协议、服务地址、模型名和密钥。下面以 [DeepSeek Responses API](https://api-docs.deepseek.com/zh-cn/api/create-response/) 为例。按[官方入门指南](https://api-docs.deepseek.com/zh-cn/)申请密钥后，在同一终端运行以下命令，按提示粘贴密钥并回车。输入时不会显示密钥。

```bash
export SVTAGENT_API=responses
export SVTAGENT_BASE_URL=https://api.deepseek.com
export SVTAGENT_MODEL=deepseek-flash
printf 'API Key > ' && read -rs SVTAGENT_API_KEY && export SVTAGENT_API_KEY
```

使用其他服务时，请按[模型配置指南](https://github.com/lcwy123/svtagent-core/blob/main/docs/usage.md#配置模型)一起更换协议、地址、模型和密钥。SDK 会自动追加请求路径。

### 5 分钟搭好第一个 Agent

让 Agent **读取 README，用一句话概括项目**。下面两种方式任选其一。只读模式限制可调用的工具，读取的内容仍会发送到模型服务，调用可能产生费用。

请在只含可分享内容的目录中运行。如果还没有 `README.md`，可以先创建一个演示目录并进入它。

```bash
mkdir svtagent-demo && cd svtagent-demo &&
  printf '%s\n' '本项目用 Python 统计每周读过的书，并生成阅读报告。' > README.md
```

#### 在终端中使用

```bash
svtagent --read-only -p "读取 README.md，用一句话概括这个项目。"
```

`--read-only` 只允许调用标记为只读的工具，`-p` 让 Agent 完成任务后退出。想继续提问，可以在同一目录运行 `svtagent --read-only --resume latest`。

#### 在 Python 应用中使用

将下面的代码保存为同一目录下的 `app.py`，在配置模型的终端里运行 `python app.py`。

```python
import asyncio

from svtagent import Agent, create_model


async def main():
    agent = Agent(create_model(), permission_mode="read_only")
    try:
        result = await agent.run("读取 README.md，用一句话概括这个项目。")
        print(result.text)
    finally:
        await agent.close()


asyncio.run(main())
```

`create_model()` 读取环境变量。模型请求 `read_file` 时，Agent 检查权限、读取文件并把结果交还给模型。`result.text` 是模型的最终回答，例如「这个 Python 项目会按周统计阅读书目并生成报告。」

### 其他安装方式

- **本地 wheel**。从 [PyPI](https://pypi.org/project/svtagent/0.14.0/) 下载 wheel，在下载目录运行 `python -m pip install ./svtagent-0.14.0-py3-none-any.whl`。
- **源码**。解压 PyPI 源码包或获取[项目仓库](https://github.com/lcwy123/svtagent-core)源码，在包含 `pyproject.toml` 的根目录运行 `python -m pip install .`。

示例脚本仅随源码提供。在源码根目录运行 `python examples/approval.py` 可离线检查审批和会话恢复，依次输出「等待审批，写入 0 次」和「模拟批准，写入 1 次」。

### 常见问题

- 找不到 `svtagent` 命令时，检查虚拟环境是否激活。可以用 `python -m svtagent --version` 确认当前 Python 能否运行它。
- 配置缺失时，在启动进程的同一终端核对四项环境变量，避免打印密钥。工作区信任检查拦下单次任务时，确认环境变量已设置，再用 `--no-project-env` 跳过项目配置。
- MCP 导入失败时，运行 `python -m pip show mcp`，确认 SDK 版本满足 `>=1.22.0,<3`。在源码根目录运行 `python examples/mcp_demo.py`，应看到 `echo: ping`。

## 项目定位

**模型决定下一步做什么，你决定它能做什么。** svtagent 根据 `@tool` 的类型注解校验参数，按权限规则决定是否执行，再把结果交还给模型。这个循环可以持续多轮，直到模型给出答案、任务等待审批或达到运行上限。

模型接入按协议组织。只要服务支持相应协议和任务所需的能力，切换模型时只需更新配置，工具和权限规则可以复用。

## 功能组成

| 模块 | 你可以做什么 |
| --- | --- |
| [模型接入](https://github.com/lcwy123/svtagent-core/blob/main/docs/usage.md#接入模型) | 通过 OpenAI Responses、OpenAI Chat Completions 或 Anthropic Messages 接入模型 |
| [执行引擎](https://github.com/lcwy123/svtagent-core/blob/main/docs/usage.md#处理图片与结构化输出) | 运行多轮任务，传入图片，流式接收文本，或按指定格式获取结构化结果 |
| [工具与扩展](https://github.com/lcwy123/svtagent-core/blob/main/docs/usage.md#定义工具与审批规则) | 读写文件、搜索代码、执行 Shell 命令、访问网页，用 `@tool` 注册函数或接入 [MCP](https://github.com/lcwy123/svtagent-core/blob/main/docs/usage.md#连接-mcp-服务) |
| [权限与审批](https://github.com/lcwy123/svtagent-core/blob/main/docs/usage.md#选择权限模式) | 按工具名、风险和参数决定是否执行，也可以暂停任务，等用户审批后继续 |
| [上下文与记忆](https://github.com/lcwy123/svtagent-core/blob/main/docs/usage.md#保存会话与管理上下文) | 恢复会话、压缩长对话、保存长期记忆、按需加载 Skills |
| [多智能体协作](https://github.com/lcwy123/svtagent-core/blob/main/docs/usage.md#委派给子代理) | 将独立任务委派给子 Agent，并行执行并汇总结果 |
| [运行控制](https://github.com/lcwy123/svtagent-core/blob/main/docs/usage.md#限制用量与处理重试) | 限制轮数、令牌用量和运行时间，重试临时失败的请求，识别重复调用 |
| [观测与评测](https://github.com/lcwy123/svtagent-core/blob/main/docs/usage.md#运行评测与查看轨迹) | 订阅事件、查看调用轨迹、统计用量、批量评测或接入 OpenTelemetry |

---

[扩展指南](https://github.com/lcwy123/svtagent-core/blob/main/docs/extending.md) · [贡献指南](https://github.com/lcwy123/svtagent-core/blob/main/CONTRIBUTING.md) · [更新日志](https://github.com/lcwy123/svtagent-core/blob/main/CHANGELOG.md) · [问题反馈](https://github.com/lcwy123/svtagent-core/issues) · [安全报告](https://github.com/lcwy123/svtagent-core/blob/main/SECURITY.md)
