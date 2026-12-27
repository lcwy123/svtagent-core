# 基于内核建平台：公开 API 契约指南

自定义工具、会话、事件订阅和审批可以独立组合。跨进程审批需要宿主保存待办和恢复所需的上下文。

## 接入点一：Tool 协议（沙箱执行器替换内置工具）

平台可用容器化实现替换任一内置工具：构造同样的 `Tool` 对象加入注册表即可
（`ToolRegistry.remove(name)` + `add(yours)`），执行管线、权限、截断、事件
对平台工具一视同仁。

```python
from svtagent.tools.base import Tool, ToolError, tool

@tool(risk="read_only", parallel_safe=True)
async def length(value: str) -> str:
    """计算字符数。"""
    return str(len(value))

def count(value):
    if not isinstance(value, str):
        raise ToolError("value 必须是字符串")
    return str(len(value))

manual_length = Tool(
    name="manual_length",
    description="计算字符数。",
    parameters={
        "type": "object",
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
        "additionalProperties": False,
    },
    func=count,
    risk="read_only",
    parallel_safe=True,
)
```

`Tool` 公开契约：`name / description / parameters / parallel_safe / cancel_safe / risk /
timeout / result_limit / source`。`@tool` 校验并传入类型化参数。手工构造 `Tool` 时，`parameters` 用于向模型描述参数，平台需自行校验输入。`func` 返回 str 或
`ToolResult`（`content` 给模型、`display` 给 UI、`images` 带图片路径）。
工具的普通执行异常会转换为 `is_error` 结果。错误文本会发送给模型，避免包含凭据或私人数据。

**可取消的只读工具**。仅对 `risk="read_only"` 且显式声明 `cancel_safe=True` 的工具，
立即调整会请求取消正在执行的操作。默认关闭，与 `parallel_safe` 独立。
工具须在取消时释放资源、结束工作进程并继续抛出 `CancelledError`。不能中止后台线程
或可能引发外部写入的工具不要声明。内置 grep 在非 Windows 平台支持取消。

**可选的生命周期钩子 `aclose`**：持有常驻资源的工具（容器句柄、常驻进程、
临时文件）可提供 `Tool.aclose`——无参、同步或 async；`Agent.close()` 会
逐个调用（含延迟加载的工具）。钩子须可重复调用，资源在下次使用时惰性
重建。内置 bash 即据此结束常驻 shell（整进程组，含后台任务）；平台自建的
容器化工具可用它回收容器。`Agent.close(close_tools=False)` 只是不关工具，
其余照旧（解绑子代理转发、关 MCP、**关模型客户端**）——本方法是终结性
释放。内核的审批挂起**不走** close()：走私有的 `_release_mcp()` 只释放
MCP 连接（批准后由平台重连），模型客户端与常驻 shell 都留给续跑
（0.8.0 曾由 close() 承担挂起清理，把客户端一并关掉导致续跑必崩，
2026-11-29 FX-1 修复）。

**问答工具标记 `user_input`**（TG，2026-12-03 起公开）：`Tool.user_input=True`
（@tool 同名参数）表示「结果来自用户」——dispatch 不执行该工具，而是像审批
一样挂起 run（`stop_reason="suspended"`，`run_suspended.input` 即问题载荷），
等人工 `await agent.resume(Answer(...))` 把答案格式化成工具结果回喂模型。
无交互通道的环境自动免疫：子代理（委派深度 ≥1）与 `Agent(interactive=False)`
（评测/无人值守）的请求工具清单不含 user_input 工具；被硬调用时降级为
is_error 回喂（模型自行决策），**不会挂起卡死**。内置 `ask_user`
（结构化提问：question/options/multi_select/allow_freeform）即此协议的实现。

**模型侧的同名钩子 `Model.aclose`**（C-6 契约，可选）：释放底层 HTTP
客户端——无参 async、可重复调用；只在 `Agent.close()` 时被调用。
**审批挂起不调用它**：挂起只是「等审批」，续跑用同一个客户端。
测试替身若要建模客户端生命周期，参考 `FakeModel(closable=True)`
（关闭后 `complete()` 拒绝服务）。

## 接入点二：Session 注入（存储后端）

自建存储后端只需实现 `svtagent.session.SessionStore` 约定的四个同步方法。构造 Agent 时传入 `Agent(session=...)`：

```python
class MySessionStore:                      # 不需要继承任何内核基类
    def load(self) -> list[Message]: ...                       # 重放历史（含 compact/clear 记录重放；同步方法）
    def append(self, msg: Message) -> None: ...                # append-only 追加（崩溃安全语义由你定）
    def record_compact(self, messages: list[Message]) -> None: ...  # 压缩记录（load 时据此重放）
    def record_clear(self, edits: list[dict]) -> None: ...     # 上下文编辑轻档：增量清除记录
    #   edits 每条 {mi, bi, content, drop_images}（就地替换占位符/删配图）；
    #   内核在清除工具结果原文时调用，落盘与否由你定
```

`Message` 经 `svtagent.types.message_to_dict / message_from_dict` 往返
JSON（图片块只存路径引用）。CLI 还读取 `session.id` / `session.path`
用于展示——平台自建存储可自行提供等价属性。

需要在进程退出后恢复多工具批次的部分结果时，可在存储类上显式实现同步方法
`record_tool_progress(self, index: int, msg: Message) -> None`。每个工具完成后，
内核传入从零开始的批内序号和包含该结果及配图的消息。重放未完成批次时按序号合并，
整批结果或完整历史写入后忽略对应的中间记录。原有四个方法仍可独立使用。

如需区分进程退出时哪些工具尚未开始，可同时实现
`record_tool_state(self, call_id: str | None) -> None`。传入 `None` 时开始跟踪上一条
助手消息中的调用。授权完成后、实际派发前，内核同步写入调用编号。只在存在完整
跟踪记录时，才能将尚无派发记录的调用标为未执行。已记录派发但缺少结果的调用
视为结果未知。只读加载期间不补写结果，实际续跑时才修复未完成批次。

自定义存储在 `load()` 时可将 `ToolUseBlock.started` 设为 `True`（已有派发记录）、
`False`（确认未派发）或 `None`（无跟踪信息）。恢复审批快照时，内核会拒绝再次
执行已标记为派发的待办。宿主仍需保证同一会话只有一个写入者。

## 接入点三：EventBus（可观测 / SSE 桥）

`agent.on(event_type, handler)`（`"*"` 订阅全部）是唯一消费面。**payload
JSON 安全契约**：每个事件 data 的值必须通过 `svtagent.events.ensure_jsonable`
——None/bool/int/float/str、dataclass、pydantic BaseModel、list/tuple、
str 键 dict。emit 时内核强制校验违规即抛；桥接方用
递归展开数据类、列表与字典，遇到 Pydantic 模型时调用 `model_dump(mode="json")`，以便日期、UUID 等字段能直接序列化。
事件字段见 [events.py](../svtagent/events.py)，示例见[公开契约测试](../tests/test_contract.py)。

### 可展示摘要

`Agent(summary_filter=过滤函数)` 启用可展示摘要。适配器只将供应商明确允许展示的摘要写入
`ModelResponse.display_summary`。过滤函数接收整段文本，返回空字符串即可丢弃。
非空结果在落盘前发出 `process_summary` 事件（仅含 `text`），并随助手消息的
`process_summary` 字段序列化。内置适配器不把该字段发送给模型。缺省关闭，普通
`thinking` 与 `thinking_delta` 仅作实时事件，不用于摘要回放，也不写入轨迹。

## 接入点三补充：运行中插话（queue_input）

需要撤回时传 `queue_input(text, images, input_id=编号, owner=发送人标识)`，同一队列内编号唯一。消费前在相同事件循环调用 `withdraw_input(编号, owner=发送人标识)`，成功返回 True。带编号的插话在 `run_input` 事件中返回 `input_id`。挂起快照保留尚未消费的队列，`queued_inputs` 返回副本。

任务途中把用户消息并入当前 run（「转向」语义）：`agent.queue_input(text, images=None) -> bool`——循环在每次请求模型之前送达队列（每条先发 `run_input` 事件、后落盘）；模型给出最终回答但队列非空时不结束（发 `turn_end` 继续下一轮，轮数/预算/时限照常生效）；结构化输出已受理 `final_answer` 则照常结束；挂起期间入队的插话在 resume 后第一轮送达；取消/提前停止时未送达的插话保留（`agent.pending_inputs` 供平台读取处置），下一次 `run()` 开始时清空；没有运行中的 run 时返回 `False`、不留存。并发守卫不变（`run()` 仍抛 `AgentBusyError`——插话不开新 run）。

立即调整使用 `agent.queue_input(text, interrupt=True)`，在运行所属的事件循环调用。
批准挂起期间拒绝该模式。受理后立即请求取消本轮生成和可取消的只读操作，不能再撤回。
其余在途操作等它们返回，旧批次尚未执行的调用补齐未执行结果，已完成的结果保留。
下一轮按队列顺序消费所有输入。调整沿用原任务限额，中断轮次计入总轮数。达到上限时
未送达的要求仍留在 `pending_inputs`。外层任务取消优先，调整不会把停止变成续跑。

若正文已开始，`text_end` 的 `interrupted=true` 表示丢弃这一段未完成的内容。
已送达的调整在 `run_input` 里携带 `interrupt=true`。普通插话和正常正文不带这两个标志。

## 接入点四：权限审批（Hook / Ask / Suspend）

```python
from svtagent.permissions import Allow, Deny, Ask, Suspend

def hook(tool, args) -> Allow | Deny | Ask | Suspend: ...   # 可为 async
agent = Agent(model, permission_hook=hook, ask_handler=...)  # Ask 的人机确认（可 async）
```

- `Deny(reason)` 拒绝并回喂模型；`Ask` 交给 `ask_handler`（同进程同步等待）；
- `Suspend(reason)` 挂起 run：`stop_reason="suspended"` + `run_suspended`
  事件，平台任意时长/任意方式审批后 `await agent.resume(Allow())` 或 `await agent.resume(Deny("未获批准"))`
  续跑（决定即审批，不再过钩子）。跨进程转交由平台负责（挂起现场 v2 在内存）。
- **问答挂起复用同一条 resume**（TG）：`agent.pending_call`（公开读数）返回
  `{tool, input, reason, question}`——`question=True` 时待处理的是 user_input
  工具提问，须 `await agent.resume(Answer(selections=[...], text=..., skipped=...))`
  作答续跑（答案格式化成工具结果回喂；skipped 回喂「用户跳过」非错误结果）。
  两类现场与 decision 类型**互斥**：不符即 `TypeError` 且不消耗挂起现场。
  `run_resume` 事件问答时带 `decision="answer"` 与 `answer` 载荷；
  `suspend_snapshot()["question"]` 随快照持久化，跨进程恢复同语义。
- **挂起现场 v2**（M14，2026-12-17）：快照增 `approval_input` 键——裁决时已
  校验并代入默认值的实际参数；审批挂起的 `pending_call.input` 与
  `run_suspended.input` 同样返回该值（问答仍为原始入参）。
  `restore_from_snapshot` 只接受 `version == 2`，旧快照抛 `ValueError`。
  `resume(Allow)` 派发前用同一份验证参数复核：解析结果与之不符即重新挂起
  （原调用悬空、不补工具结果、不重复计费），平台须以新审批单重新决议——
  「参数变化须重新确认」。

失速检测按工具名和规范化参数计数，比较截断后、追加提醒前的成功结果正文和图片路径。
成功结果变化时从本次重新计数，错误文本变化不算进展。连续无进展时第 3、4 次提醒，
第 5 次在权限裁决前拦截。即使每次结果都变，同参连续调用也最多放行 20 次。
并行调用按派发顺序计数，只有最近派发的受检调用能更新进度。
可用 `Agent(stall_detection=False)` 整体关闭，`Agent(stall_exempt=[fnmatch 模式])`
定向豁免轮询/重试类合法工具（豁免调用完全不触碰检测器，防穿插洗线，0.9.0）；
上下文编辑占位符的取回提示随工具面自适应（`compaction.clear_tool_results*`
的 `retrieval_note` 键参，缺省为内置文案）。

文件工具的平台文件护栏（0.11.0）：`.svtagent/.env`（内核 CLI 约定的项目
密钥文件）列入恒禁写清单（`write_file` / `edit_file` 拒绝，堵经工具注入
BASH_ENV / SVTAGENT_BASE_URL）；`default_tools(confine_reads=True)` 隔离模式下
`read_file` / `grep` 不能读取该文件、也不能把 `.svtagent` 根目录作为搜索目标
（默认模式读行为不变）。项目自己的 `.env`（如仓库根目录）不在屏蔽范围。

记忆分层（2026-12-18）：`Agent(memory_scopes=[MemoryScope(...), ...])` 取代旧的
`memory_dir` 单目录形态（`default_tools(workdir, memory_scopes=...)` 同）。
`MemoryScope(name, path, label, brief)` 是一个挂载范围——`name` 是工具参数
`scope` 的取值（如 "project" / "user"），`label` 给模型看（可见性写明在
label 里），`brief` 一句话说明该放什么。**默认取最窄**：`scope` 缺省 = 第一个
挂载范围（主范围）；宿主给项目会话挂 `[项目, 个人]`、非项目会话挂 `[个人]`、
无人值守任务只挂 `[项目]`（无项目则不挂）。`memory_scopes=None`（不传）= 内核
默认单范围 `<workdir>/.svtagent/memory`（库默认行为不变）；`[]` = 显式不挂
记忆工具。工具四件套：`memory_list(scope=None)`（缺省列全部范围并分组）、
`memory_read(name, scope=None)`、`memory_write(name, content, scope=None)`、
`memory_delete(name, scope=None)`（新增）；写入卫生规则进 `memory_write` 描述，
返回值写明范围与可见性（`已保存到【label】：name`）。会话启动把各范围的条目
索引（名称+首行+大小，上限 200 行 / 25KB）注入系统提示，**不暴露宿主路径**
（不再有「长期记忆目录: <路径>」那一行）；记忆工具未装配（纯业务工具面）时
不注入索引。子代理 `_spawn` 自动沿用父代理的挂载。

## 子代理和评测检查

在内核源码根目录安装依赖后运行。以下两个脚本使用 FakeModel，无需访问外部服务。

- [单次委派](../examples/subagent.py)用 `as_tool()` 注册子代理，核对父代理收到的工具结果。
- [并行委派](../examples/multi_agent/fan_out_research.py)设置 `parallel_safe=True` 和 `max_parallel`，核对各次调用的历史与 `subagent_event`。脚本保留原文件名，只处理固定测试输入。

```bash
python examples/subagent.py
python examples/multi_agent/fan_out_research.py
```

[评审器测试夹具](../examples/evals/multi_judge/cases.py)将 `llm_judge` 与 `Rubric` 组合。数据与评分条件均为合成输入。`--real` 会请求模型服务并可能产生费用，离线回归不需要此选项。委派与事件转发的接口见 [subagent.py](../svtagent/subagent.py)。
