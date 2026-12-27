# svtagent 使用指南

[返回首页](../README.md) · [扩展指南](extending.md) · [安全与运行边界](../SECURITY.md)

安装后可按[使用方法](../README.md#使用方法)创建项目助手。脚本路径相对于源码根目录，wheel 不含示例和配套文件。

- [接入模型](#接入模型)和[使用命令行](#使用命令行)
- [定义工具与审批规则](#定义工具与审批规则)、[连接 MCP 服务](#连接-mcp-服务)和[委派给子代理](#委派给子代理)
- [处理图片与结构化输出](#处理图片与结构化输出)
- [保存会话与管理上下文](#保存会话与管理上下文)
- [限制用量与处理重试](#限制用量与处理重试)
- [运行评测与查看轨迹](#运行评测与查看轨迹)

## 接入模型

### 配置模型

CLI 和 Python 的 `create_model()` 使用相同的四项配置。选择服务支持的协议，并填写该协议对应的根地址。SDK 会追加请求路径。

| 配置 | 环境变量 | CLI | Python |
| --- | --- | --- | --- |
| 协议类型 | `SVTAGENT_API` | `--api` | `api` |
| 服务地址 | `SVTAGENT_BASE_URL` | `--base-url` | `base_url` |
| 模型名称 | `SVTAGENT_MODEL` | `--model` | `model` |
| 访问密钥 | `SVTAGENT_API_KEY` | `--api-key` | `api_key` |

| 协议 | 取值 | 追加路径 | Python 适配器 |
| --- | --- | --- | --- |
| OpenAI Responses | `responses` | `/responses` | `OpenAICompatModel` |
| OpenAI Chat Completions | `chat` | `/chat/completions` | `OpenAICompatModel` |
| Anthropic Messages | `messages` | `/v1/messages` | `AnthropicModel` |

可以按 [README](../README.md#配置模型) 在终端导出环境变量，或把下面的内容写入可信项目的 `.svtagent/.env`。这里用 [DeepSeek](https://api-docs.deepseek.com/) 举例。替换密钥占位符，并确保该文件不会提交到仓库。

```dotenv
SVTAGENT_API=responses
SVTAGENT_BASE_URL=https://api.deepseek.com
SVTAGENT_MODEL=deepseek-flash
SVTAGENT_API_KEY=your-api-key
```

CLI 对每一项配置按以下顺序取值，先找到的值生效。

1. 显式 CLI 参数。
2. 当前进程环境变量。
3. `--env-file` 指定的文件。
4. 已信任的工作区 `.svtagent/.env`。
5. 全局 `~/.svtagent/.env`。

工作区文件只提供上表的模型配置。首次交互时 CLI 会询问是否信任工作区。单任务模式遇到未信任的文件会退出，可用 `--no-project-env` 跳过。确认目录可信后可用 `--trust` 记录信任。显式指定的文件及全局文件会加载到进程环境中，请只使用可信文件。切换服务时一起检查地址和密钥，避免把旧密钥发送给新服务。

### 用 Python 发起请求

`create_model()` 读取环境变量。Python 程序需要显式调用 `load_env_file()` 才会加载配置文件。下面的示例只请求一条回复。

```python
import asyncio
from svtagent import Agent, create_model, load_env_file

load_env_file(".svtagent/.env")

async def main():
    agent = Agent(create_model(), tools=[], skills_dirs=[])
    try:
        result = await agent.run("请仅回复 OK")
        print(result.text, result.usage)
    finally:
        await agent.close()

asyncio.run(main())
```

也可以显式传入配置，参数优先于对应的环境变量。协议选项会传给相应的适配器，例如通过 `reasoning_effort` 或 `thinking` 显式设置推理模式。

```python
import os
from svtagent import create_model

model = create_model(
    api="responses",
    base_url="https://api.deepseek.com",
    model="deepseek-flash",
    api_key=os.environ["SVTAGENT_API_KEY"],
)
```

后续 Python 片段假定应用已提供模型、输入和回调。把含 `await` 的代码放进异步函数，在任务结束后关闭 Agent。

## 使用命令行

配置好四项环境变量后，可以直接启动，也可以通过参数覆盖单次运行的配置。下面的切换命令沿用前面示例中的 DeepSeek 模型和密钥。

```bash
svtagent
svtagent --read-only -p "请仅回复 OK"
svtagent --read-only --resume latest
svtagent --api chat --base-url https://api.deepseek.com
svtagent --api messages --base-url https://api.deepseek.com/anthropic
```

`-p` 要求任务包含非空白字符。正常完成返回 0，执行出错返回 1，任务未完成、中断或参数错误返回 2。

恢复旧会话前请核对协议和地址。历史消息与工具结果会发送到当前选定的服务。

| 交互命令 | 用途 |
| --- | --- |
| `/help`、`/exit` | 查看帮助或退出 |
| `/new`、`/sessions`、`/resume <id>` | 新建、列出或恢复会话 |
| `/tools`、`/usage`、`/model <名称>` | 查看工具和用量，切换模型 |
| `/compact` | 压缩当前上下文 |

在行尾输入 `\` 可续行。运行中按 Ctrl-C 中断任务并回到提示符，再按一次退出。会话默认保存在 `<workdir>/.svtagent/sessions/`，可用 `--sessions-dir` 更改。

## 定义工具与审批规则

### 注册工具

```python
from svtagent import Agent, tool

@tool(parallel_safe=True, risk="read_only")
async def length(value: str) -> str:
    """返回字符数。

    Args:
        value: 待计数的字符串。
    """
    return str(len(value))

agent = Agent(model, tools=[length], skills_dirs=[])
```

`@tool` 根据类型注解生成 JSON Schema，用文档字符串首行和 `Args:` 描述工具及参数。装饰器会校验参数、填充默认值，并向函数传递类型注解对应的对象。直接构造 `Tool` 时，`parameters` 仅向模型描述输入，工具实现需自行校验。框架将 `ToolError` 等执行异常转换为带 `is_error` 的结果，模型可以据此纠正调用。返回 `ToolResult` 时，`content` 供模型读取，`display` 供界面展示差异或格式化输出。

| 字段 | 作用 |
| --- | --- |
| `risk` | 权限判断依据，可选 `read_only`、`write`、`network` 或 `dangerous`，默认 `dangerous` |
| `parallel_safe` | 允许同批并行执行。仅在确认并发调用不会相互影响后开启 |
| `timeout` | 单次调用等待上限，单位为秒，默认 60 |
| `result_limit` | 默认保留至多 20,000 个字符，超长时截取首尾，截断标记计入上限 |

对未明确支持安全取消的异步工具，超时同样会记为 `unknown`。同步工具在工作线程中执行。超时后 Agent 会停止等待，并将执行结果标为 `unknown`。线程可能继续运行，关闭事件循环时也可能等待线程结束。对有副作用的操作，请先核实结果再决定是否重试。需要强制终止的操作应由工具在可管理的子进程中执行，并在超时或取消时回收子进程。依赖事件循环的工具请用 `async def` 定义。

### 选择权限模式

用 `Agent(model, permission_mode="read_only")` 等方式指定权限。

| 模式 | 默认行为 |
| --- | --- |
| `default` | 允许本地读写。网络请求与高风险工具交给 `ask_handler` 确认，未配置则拒绝 |
| `read_only` | 只允许标为 `read_only` 的工具，对应 CLI 的 `--read-only` |
| `allow_all` | 放行所有工具，对应未指定任何规则时的 `--yolo` |

`permission_hook(tool, args)` 必须返回 `Allow()`、`Deny("理由")`、`Ask()` 或 `Suspend()`。返回布尔值、类本身或其他无效结果时，框架将 `ToolError` 作为工具错误交给模型。

也可以用 `rule_hook` 按顺序匹配工具名通配符或 `risk:级别`。命中第一条后停止，未命中时使用 `base_mode`。例如拒绝部署工具并允许指定的只读工具。

```python
from svtagent.permissions import rule_hook

hook = rule_hook([("deny", "deploy_*"), ("allow", "length")], base_mode="read_only")
agent = Agent(model, tools=[length], permission_hook=hook)
```

CLI 的 `--deny` 优先于 `--allow`。同时使用 `--yolo` 与任一规则会提示 `--yolo` 不生效，未命中的工具按 `default` 处理。例如 `svtagent --deny 'deploy_*' --allow 'read_*'`。可参考[离线工具示例](../examples/custom_tool.py)验证允许和拒绝两条路径。

### 写入前挂起

默认策略允许本地写入。要在写入前暂停，可对[审批示例](../examples/approval.py)中的 `append_marker` 使用以下规则。

```python
from svtagent.permissions import rule_hook

hook = rule_hook([("suspend", "risk:write")])
agent = Agent(model, tools=[append_marker], permission_hook=hook)
```

`Ask` 在同一事件循环中等待回答。`Suspend` 发出 `run_suspended` 事件，立即返回 `stop_reason="suspended"`。应用先展示 `agent.pending_call` 中的工具与参数，取得审批决定后，调用 `await agent.resume(Allow())` 或 `await agent.resume(Deny("理由"))`。工具发起的提问则需要 `Answer`。

挂起时不要关闭仍要续跑的 Agent。恢复时可以按需重建 MCP 连接。并发或重复恢复会报错，无效决定会保留待办。

跨进程恢复需要保存 `agent.suspend_snapshot()`。在全新的 Agent 上重新连接所需 MCP 服务，调用 `agent.restore_from_snapshot(snapshot)`，再提交审批决定。使用过结构化输出时，还需提供原来的 `output_schema`。单独读取会话历史无法还原待办，详见[扩展指南](extending.md)。

如果恢复时绑定了 JSONL 会话，文件应为空或与快照历史一致。若已记录待审批调用的派发，但尚无结果，恢复会停止，请先核实工具的实际执行情况。宿主需保证同一份快照和会话同时只有一个进程在恢复。

### 检查内置工具的权限边界

不传 `tools` 时，Agent 使用[内置工具](../svtagent/tools/builtin/__init__.py)。可在工作目录查看工具名、风险级别和并行设置。

```python
from pathlib import Path
from svtagent import default_tools

for item in default_tools(Path.cwd()):
    print(item.name, item.risk, item.parallel_safe)
```

内置文件写入限于工作目录，记忆工具使用配置的记忆目录。文件读取默认不限目录。可在 `default_tools` 中设置 `confine_reads=True` 限制读取，设置 `web_allow_private=False` 检查网页请求和重定向地址。文件工具的目录限制不适用于 Bash 或自定义工具。需要强隔离时，应由应用限制进程权限和网络访问。

`edit_file` 只允许在空文件中使用空的 `old_string`。在非空文件中必须提供要匹配的原文，即使使用 `replace_all=True` 也一样。常驻 Bash 的 `cwd` 相对当前 Shell 目录解析，目录切换失败时不会执行命令。

内置 `grep` 会跳过超过 1,000,000 字节的单个文件。若结果提示有跳过的文件，请缩小范围或拆分后再查，不能据此认定所有文件都没有匹配。

工具较多时，可传入 `deferred_tools=["mcp__fs__*", "read_*"]`。匹配的工具先只列出名称，模型通过 `load_tools` 按需加载参数定义。新接入的 MCP 工具也遵守此规则。

## 连接 MCP 服务

支持 MCP Python SDK `>=1.22.0,<3`。运行 `python examples/mcp_demo.py` 可离线自检[本地回显服务](../tests/fixtures/mcp_echo_server.py)。只启动你信任的进程。下面的片段会调用配置的模型。

```python
import sys
from pathlib import Path
from svtagent import Agent
from svtagent.permissions import rule_hook

name = "mcp__echo__echo"
hook = rule_hook([("allow", name)], base_mode="read_only")
agent = Agent(model, tools=[], skills_dirs=[], permission_hook=hook)
try:
    server = Path("tests/fixtures/mcp_echo_server.py").resolve(strict=True)
    await agent.connect_mcp("echo", command=sys.executable, args=[str(server)],
                            allowed_tools=[name])
    result = await agent.run("请用 echo 回显 ping")
finally:
    await agent.close()
```

同名服务一次只能建立一条连接，即使没有可见工具也会保留名称。调用 `await agent.disconnect_mcp("echo")` 会移除该服务的活动工具和延迟工具，旧工具引用也会失效。审批挂起时自动释放的连接仍可在恢复后按需重建。

远程服务可用 `await agent.connect_mcp("search", url="https://search.example.com/mcp")` 连接，并为实际工具单独配置权限。工具名遵循 `mcp__{server}__{tool}`，默认风险为 `network`。默认模式下，未配置询问处理器时会拒绝调用。

`connect_mcp(timeout=...)` 覆盖连接初始化和第一轮工具清单的全部分页。MCP 图片按 JPEG、PNG、GIF 或 WebP 的媒体类型保存。缺少或无法识别类型时会提示省略。为支持会话重放，关闭连接后仍会保留临时图片，宿主应在相关会话到期且不再引用时清理。

连接中断时，客户端可能重连并重试一次。有写入副作用的服务应使用幂等键避免重复执行。监听 `mcp_tools_changed` 可获知工具清单变化。

使用 CLI 时，将以下内容保存为 `mcp.json`，运行 `svtagent --mcp-config mcp.json`。确保 PATH 中的 `python` 指向当前虚拟环境。配置顶层和 `mcpServers` 必须是 JSON 对象。单个服务连接失败会显示提示，其他服务仍可继续接入。

```json
{ "mcpServers": { "echo": { "command": "python", "args": ["tests/fixtures/mcp_echo_server.py"] } } }
```

## 委派给子代理

```python
child = Agent(child_model, tools=[])
parent = Agent(parent_model, tools=[child.as_tool()], ask_handler=confirm)
```

父代理通过 `task(prompt)` 委派任务。子代理可以使用不同模型、工具和权限，无法直接看到父代理上下文。请在提示中给出完成任务所需的全部信息。委派属于 `dangerous` 操作，默认需要确认。子代理遇到模型截断、过滤或其他异常终态时，父代理会收到带结束原因的错误结果。轮数、预算和运行时限触发的提前结束仍会标注部分结果。

- [单次委派](../examples/subagent.py)默认使用同一子代理，多次调用共享历史。父代理收到最终结果，并通过 `subagent_event` 查看进度。可用 `propagate_events=False` 关闭事件转发。
- [并行委派](../examples/multi_agent/fan_out_research.py)使用 `child.as_tool(parallel_safe=True, max_parallel=2)`。每次调用有独立的空历史，共用子代理的模型客户端并继承 `summary_filter`，事件转发给本次调用的父代理。并发达到上限时排队。关闭父代理时，子代理统一释放客户端。
- 可在 `as_tool()` 中用 `max_turns` 和 `max_budget_tokens` 限制每个子任务。Agent 的 `max_delegate_depth` 默认为 2，计入最外层后最多三层。

## 处理图片与结构化输出

### 图片输入

```python
result = await agent.run("检查图像输入", images=[image_path])
```

只传入有权发送的文件。`ImageBlock(path)` 在历史中保存路径，适配器在发送时读取并编码图片。也可以用 `read_image` 把本地图片加入对话。

- 每次请求按图片源文件大小累计，超过 20,000,000 字节时从最早的图片开始用文本占位，不改写历史中的引用。该预算不包含 Base64 编码开销。
- 单图超过 5 MiB 时尝试用 Pillow 缩至长边 1568 像素以内并转成 JPEG。图片缺失、无法处理或压缩历史时，使用占位文本。
- Anthropic 支持在用户消息中混排图片。OpenAI 兼容适配器支持 Chat Completions 和 Responses，工具返回的图片会附在后续用户消息中。仅 OpenAI 兼容适配器支持设置 `supports_images=False` 以文本代替图片。

### 结构化输出

```python
from pydantic import BaseModel

class Report(BaseModel):
    summary: str
    score: int

result = await agent.run("读 note.txt 并按要求汇报", output_schema=Report)
if result.structured is not None:
    print(result.structured.summary)
```

`output_schema` 只接受 Pydantic 的 `BaseModel` 子类。模型通过临时工具 `final_answer` 提交结果，校验通过后写入 `result.structured`。校验失败或仅返回纯文本时，框架会要求模型重新提交，直到达到轮数限制。该工具只在本次运行期间生效，独立于常规工具注册和权限判断。

## 保存会话与管理上下文

### 会话与长期记忆

```python
from svtagent import Agent, Session

session = Session.create(".svtagent/sessions")
agent = Agent(model, session=session)
# 下次用 Session.resume(session.path) 打开同一份会话
```

`Session.create()` 默认用时间戳和 UUID 生成编号，独占创建会话文件，遇到重名会重试。空文件不会出现在最近会话和 CLI 列表里。旧会话仍可按原路径打开。显式传入 `session_id` 时，请由调用方协调对同一文件的写入。

会话逐行追加到 JSONL 文件。重新打开时会逐行检查日志，从最后一条完整压缩快照开始重建消息。旧日志仍保留在磁盘上，扫描时间随文件大小增加。新记录保留协议块的来源及回复被截断等终止状态。旧记录中未保存的信息无法还原。多工具批次中，每个完成的结果会单独记录，整批完成后重放只采用最终结果。恢复审批时，工具结果及其配图按原调用顺序合并。中断恢复时会保留已记录的结果。派发前的记录能帮助区分未启动和结果未知的调用。遇到“执行结果未知”时，先核实实际状态，再决定是否重试。

恢复时会保留没有末尾换行的完整记录，默认修复损坏的尾行。只读检查可用 `session.load(repair_tail=False)`。记忆工具将跨会话的内容保存在 `.svtagent/memory/*.md`，可直接查看和编辑。会话、记忆及轨迹可能包含敏感内容，请限制访问。

### 控制上下文长度

`context_limit` 默认取模型声明的窗口，未声明时使用 160,000 个 token。输入统计包含缓存读写。框架按以下两个阈值处理旧消息，并向会话文件追加可重放的记录。

1. 达到 `context_limit × clear_at`（默认 50%）时，在本地将最近 `keep_recent` 条之外、长度至少 200 字符的成功工具结果替换为占位符。原文默认存入 `.svtagent/cleared/`，已注册 `read_file` 时可按路径取回。用 `clear_spill=False` 关闭存档，或用 `context_editing=False` 关闭这一步。
2. 达到 `context_limit × compact_at`（默认 80%）时，调用模型摘要旧历史，保留最近的消息并维护工具调用与结果的配对。自动压缩和上下文超限重试中的摘要请求均计入当次运行预算，未采用的摘要也会按模型返回的用量计入。手动压缩的用量不会转入下一次运行。

```python
agent = Agent(model, context_editing=True, clear_at=0.5,
              auto_compact=True, context_limit=200_000, compact_at=0.85, keep_recent=8)
# 已有历史时，可按需手动执行以下操作
agent.clear_old_results()
await agent.compact(force=True)
```

手动压缩仅可在 Agent 空闲时执行。运行中、审批挂起或已有压缩任务时调用会抛出 `AgentBusyError`。摘要未正常完成或压缩期间历史发生变化时，内核会放弃提交摘要并保留当前历史。

### 按需加载技能

将 Markdown 文件放入 `.svtagent/skills/`，或通过 `skills_dirs=[...]` 指定目录。框架识别目录顶层的 `*.md` 和任意深度的 `SKILL.md`。文件头支持 `name` 和 `description`。

```markdown
---
name: text-format
description: 定义文本输出格式。
---
# 输出格式
使用 UTF-8，保留原文换行。
```

系统提示先列出名称和描述。需要时，模型用 `skill_read(name)` 读取全文。未发现技能时不添加该工具。用 `skills_dirs=[]` 可关闭加载。

## 限制用量与处理重试

| 参数 | 含义 | 达到限制时的 `stop_reason` |
| --- | --- | --- |
| `max_turns` | 单次运行轮数上限，默认 50 | `max_turns` |
| `max_budget_tokens` | 输入与输出 token 总量 | `budget_exceeded` |
| `run_timeout` | 单次运行时限，单位为秒 | `timeout` |

框架在执行工具前和进入下一轮前检查用量与时间。模型退避和摘要重试共用剩余时限，等待后已无时间发起请求时将提前返回 `timeout`。时限不会强制终止已发出的模型请求。已开始的批次可能执行完毕，超限后会保留结果并停止后续模型请求。提前停止时，框架为尚未配对的工具调用补充结果，方便继续会话。审批恢复保留用量计数，时限从 `resume()` 开始重新计算，包含已批准工具的执行时间。

### 请求失败与重复调用

- Chat Completions 和 Responses 返回的工具调用如果被截断，或参数无法解析为 JSON 对象，整批都不会执行。框架会在预算和轮数允许时要求模型重新提交。内容过滤或其他未完成状态会结束本次运行。

- 对 408、429、5xx 和临时网络故障，框架默认最多重试 4 次（`max_retries`）。指数退避从 1 秒（`retry_base_delay`）开始，先限制在 30 秒内再加随机抖动。有效的 `Retry-After` 优先，最长等待 60 秒。内置适配器关闭了 SDK 自带重试。
- 流式输出中途失败时，已开始的文本段会以 `text_end(interrupted=True)` 结束。重试结果会单独输出，界面可据此丢弃未完成的片段。
- 每次重试产生 `model_retry` 事件。字段 `via` 为 `retry_after` 或 `backoff`。通常不会重试 400、401 等错误，识别到上下文超长时会尝试缩短历史。
- 同一工具以相同参数连续调用且没有进展时，第 3、4 次提醒，第 5 次起拒绝。成功结果发生变化会重新计数，但连续同参调用仍从第 21 次起拒绝。提醒和拒绝都会产生 `tool_stall` 事件。可用 `stall_exempt=["poll_*"]` 豁免轮询工具，或用 `stall_detection=False` 关闭检测。

### 模型选项

默认不强制指定推理模式。Messages 适配器支持 `thinking="adaptive"` 或 `thinking="enabled"` 及 `thinking_budget`。Responses 和 Chat Completions 支持 `reasoning_effort="low"`、`"medium"` 或 `"high"`。可用 `agent.run(..., model_opts={...})` 覆盖单次请求参数，具体支持情况取决于模型。

应用可订阅 `thinking_delta` 和 `thinking` 实时事件。框架保留协议所需的原始消息块，OpenAI Chat 不会回传 `reasoning_content`。需要展示服务商允许的摘要时，参阅[扩展指南](extending.md)中的 `summary_filter`。

## 运行评测与查看轨迹

从源码根目录运行[离线评测](../examples/evals/cases.py)。测试用例采用合成数据，结果用于验证内核行为。

```bash
python -m svtagent.evals examples/evals
```

加上 `--real` 会使用上面的四项配置访问外部模型，需先核对服务、凭据和费用。[独立评审示例](../examples/evals/multi_judge/cases.py)还需要分别配置 `SVTAGENT_JUDGE_API`、`SVTAGENT_JUDGE_BASE_URL`、`SVTAGENT_JUDGE_MODEL` 和 `SVTAGENT_JUDGE_API_KEY`。真实评测会读取用例目录下的 `.svtagent/.env`，未信任时会拒绝加载。确认所有传入目录都可信后，可用 `--real --trust` 记录信任。仅运行可信来源的 Python 用例。合并目录时，请确保同批运行的用例 ID 唯一，避免仅大小写或路径写法不同的名称。目录冲突会在执行用例前报错并列出来源文件。

```bash
python -m svtagent.evals examples/evals --real
```

用 `svtagent --trace .svtagent/trace.jsonl` 可记录交互任务的工具调用、结果、权限、重试和压缩事件。轨迹省略逐段文本、推理事件和过程摘要，并截断过长字符串。CLI 写入后不在内存保留所有行。库中 `TrajectoryRecorder` 默认保留行，纯文件记录可设 `keep_rows=False`。写入失败会告警，评测清单中 `trace_path` 为空，原因见 `trace_error`。

- **事件**　外部取消时 `run_end` 的结果带 `stop_reason="cancelled"`，调用方仍会收到 `CancelledError`。审批拒绝、问答续跑也会产生 `tool_result`。挂起时 OTel 工具 span 结束，续跑的结果记录在新运行段中。
- **报告**　`manifest.json` 汇总通过率、判分结果、用量和轮数。发生异常时仍统计已记录的用量与轮数。`run_end` 在恢复执行时同时给出累计值和本段的 `segment_usage`、`segment_turns`。每个用例另有轨迹。`Diagnostics` 可帮助定位参数校验失败、工具错误、权限拒绝和结果截断。
- **判分**　`file_contains`、`file_matches` 和 `final_text_contains` 可检查输出。自定义 `grade` 可检查轨迹，也可用 [`llm_judge` 和 `Rubric`](../examples/evals/multi_judge/cases.py) 调用独立模型评分并给出理由。`all_of` 支持同步与异步判分组合。自定义评审和候选提案的模型响应必须以 `end_turn` 正常结束且不带工具调用。评分必须是有限数值，范围从 0 到 `max_score`（含两端）。
- **重复运行**　用例需要有状态工具时，传入 `EvalCase(tools_factory=...)` 为每次运行创建新实例，不能同时提供 `tools`。`HillClimb` 的候选工作目录在 `out_dir/runs/<climb_id>/<tag>/`，同名标签的最新清单仍可在 `out_dir/<tag>/manifest.json` 查看。审计记录中 `archive` 标识清单和运行编号，`evaluate` 记录是否采纳。
- **费用**　`CostTable` 使用调用方提供的价格，区分未命中输入、缓存读取、缓存写入和输出。
- **会话回放**　`from_session(path, grade=..., replay_mode="verified")` 默认使用 `ReplayModel`。选择可能执行工具的模式前，请先核对副作用并准备隔离的工作目录。自定义 `model_factory` 会用新模型重新运行任务，不应用历史回放策略。

| `replay_mode` | 行为 |
|---|---|
| `recorded` | 只回填历史工具结果及配图，不调用工具。缺失或有歧义的结果显示为错误。 |
| `verified`（默认） | 仅重新执行明确记录为 `executed` 的调用。旧会话缺少派发证据时沿用历史结果。评测默认允许执行，必要时通过 `agent_kwargs` 限制权限。 |
| `live` | 在当前权限策略下重新运行有效调用，包括当时被权限或预算拦截的调用。默认使用 `permission_mode="default"`。异常模型终态仍会阻止派发。 |

对旧会话需要重跑实际工具时，请显式选择 `live`。只回填的结果不计入本次真实执行次数。`tool_succeeded` 和 `tool_failed` 限定当前任务，按原轮次和调用编号合并历史与轨迹。同一次调用的状态冲突时，两种判定均不通过。

接入 OpenTelemetry 时，先配置 SDK 和导出器，再将事件桥接到运行和工具调用对应的 span。仅安装 API 时不会导出数据。

```python
from svtagent.otel import OTelBridge

OTelBridge(capture_content=False).attach(agent)
```

为兼容原有接入，省略 `capture_content` 时仍会采集任务及工具参数（各至多 500 字符），插话、重试和压缩详情及错误消息（各至多 300 字符），以及异常状态描述（至多 200 字符）。截断不会移除敏感信息。推荐显式传入 `False`，只保留工具名、调用标识、状态、结果长度、重试与压缩数值等元数据。导出前仍需核对这些标识的含义和保留期限。

此开关仅作用于 OTel 桥。会话、评测目录及 `--trace` 指定的本地文件仍可能记录任务、参数、回答与结果。请限制目录访问，按保留期限清理，分享前单独脱敏。
