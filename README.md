# svtagent

**一个轻量、可嵌入的 Python AI Agent 内核。**

[Python 3.11+](pyproject.toml) · [Apache 2.0](LICENSE) · [快速开始](#使用方法) · [使用指南](docs/usage.md) · [示例](examples/)

## 项目定位

svtagent 让大模型能够使用工具完成任务。你可以在终端里直接运行 Agent，也可以在 Python 应用里为它选择模型、提供工具、设置权限。

**模型决定下一步做什么，你决定它能做什么。** svtagent 负责两者之间的执行过程。内核会按 `@tool` 的类型注解校验参数，按权限规则决定是否执行，再把结果交还给模型。这个循环可以持续多轮，直到模型给出答案、任务等待审批或达到运行上限。

模型接入按协议组织。只要服务支持相应协议和任务所需的能力，切换模型时只需更新配置，工具和权限规则可以复用。

## 功能组成

| 模块 | 你可以做什么 |
| --- | --- |
| [模型接入](docs/usage.md#接入模型) | 通过 OpenAI Responses、OpenAI Chat Completions 或 Anthropic Messages 接入模型 |
| [执行引擎](docs/usage.md#处理图片与结构化输出) | 运行多轮任务，传入图片，流式接收文本，或按指定格式获取结构化结果 |
| [工具与扩展](docs/usage.md#定义工具与审批规则) | 读写文件、搜索代码、执行 Shell 命令、访问网页，用 `@tool` 注册函数或接入 [MCP](docs/usage.md#连接-mcp-服务) |
| [权限与审批](docs/usage.md#选择权限模式) | 按工具名、风险和参数决定是否执行，也可以暂停任务，等用户审批后继续 |
| [上下文与记忆](docs/usage.md#保存会话与管理上下文) | 恢复会话、压缩长对话、保存长期记忆、按需加载 Skills |
| [多智能体协作](docs/usage.md#委派给子代理) | 将独立任务委派给子 Agent，并行执行并汇总结果 |
| [运行控制](docs/usage.md#限制用量与处理重试) | 限制轮数、令牌用量和运行时间，重试临时失败的请求，识别重复调用 |
| [观测与评测](docs/usage.md#运行评测与查看轨迹) | 订阅事件、查看调用轨迹、统计用量、批量评测或接入 OpenTelemetry |

## 使用方法

### 安装 svtagent

准备 Python 3.11 或更高版本。收到源码包后先解压，或在[项目仓库](https://github.com/lcwy123/svtagent-core)开放后获取源码。进入包含 `pyproject.toml` 的内核根目录。下例使用 Bash 或 Zsh，已有虚拟环境时可跳过前两行。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

如果已有安装包，也可以运行 `python -m pip install ./svtagent-0.14.0rc3-py3-none-any.whl`。

从源码安装后，可运行 `python examples/approval.py` 离线检查挂起、审批、写入和会话恢复，无需模型或密钥。示例脚本随源码提供，wheel 不包含脚本。成功时依次输出“等待审批，写入 0 次”和“模拟批准，写入 1 次”。

遇到启动问题时，先检查以下三项。

- 配置缺失时，在启动进程的同一终端核对下方四项环境变量，避免打印密钥。
- 单任务被工作区信任检查拦下时，可用 `--no-project-env` 忽略项目配置，或核实文件后再使用 `--trust`。
- MCP 导入失败时，运行 `python -m pip show mcp` 确认当前环境中的 SDK 版本满足 `>=1.22.0,<3`，再运行[本地回显示例](examples/mcp_demo.py)。

### 配置模型

命令行和 Python 共用四项配置，分别是**协议类型、服务地址、模型名称和访问密钥**。

首次使用推荐 [DeepSeek](https://api-docs.deepseek.com/) 的 `deepseek-flash`。先[获取访问密钥](https://platform.deepseek.com/api_keys)，再在 Bash 或 Zsh 中运行以下命令，按提示粘贴密钥并回车。输入时密钥不会显示。

```bash
export SVTAGENT_API=responses
export SVTAGENT_BASE_URL=https://api.deepseek.com
export SVTAGENT_MODEL=deepseek-flash
printf 'API Key > ' && read -rs SVTAGENT_API_KEY && export SVTAGENT_API_KEY
```

上面的配置选择了 Responses。使用同一个 DeepSeek 模型时，也可以按下表切换协议和服务地址。

| 协议 | `SVTAGENT_API` | `SVTAGENT_BASE_URL` |
| --- | --- | --- |
| OpenAI Responses | `responses` | `https://api.deepseek.com` |
| OpenAI Chat Completions | `chat` | `https://api.deepseek.com` |
| Anthropic Messages | `messages` | `https://api.deepseek.com/anthropic` |

### 5 分钟搭好第一个 Agent

试着让 Agent **读一份 README，写一句项目简介**。在包含 `README.md` 的目录中，任选下面一种方式运行。文件内容会发送到模型服务，调用可能产生费用。

#### 在终端中使用

```bash
svtagent --read-only -p "读取 README.md，用一句话概括这个项目。"
```

`--read-only` 只允许调用标记为只读的工具，`-p` 让 Agent 完成任务后退出。想继续提问，可以运行 `svtagent --read-only --resume latest`。

#### 在 Python 应用中使用

将下面的代码保存为 `app.py`，在配置模型的同一个终端里运行 `python app.py`。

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

`create_model()` 读取模型配置，`agent.run()` 负责调用内置的 `read_file` 工具并把内容交给模型。最终答案保存在 `result.text` 中。

以本项目为例，可能得到这样的摘要。

> svtagent 让开发者用 Python 构建可以调用工具的 AI Agent，并控制每次操作的权限和资源用量。

---

[扩展指南](docs/extending.md) · [贡献指南](CONTRIBUTING.md) · [更新日志](CHANGELOG.md) · [问题反馈](https://github.com/lcwy123/svtagent-core/issues) · [安全报告](SECURITY.md)
