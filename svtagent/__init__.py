"""svtagent：轻量、开放、方便连接的 Python agent 框架。

快速开始::

    from svtagent import Agent, create_model

    agent = Agent(create_model(), permission_mode="read_only")
    try:
        result = await agent.run("统计当前目录的 py 文件数")
    finally:
        await agent.close()

模块导览：
- svtagent.types      消息 / 内容块 / 工具调用与结果
- svtagent.tools      @tool 装饰器、ToolRegistry、内置工具
- svtagent.model      Model 抽象与协议适配器
- svtagent.permissions 权限钩子（allow / deny / ask / suspend）
- svtagent.compaction 上下文管理（轻档清除 / 重档压缩）
- svtagent.tools.builtin.memory 长期记忆工具（markdown 库）
- svtagent.session    JSONL 会话持久化
- svtagent.testing    FakeModel 离线回放测试
"""
from .agent import Agent, AgentBusyError
from .envfile import load_env_file
from .events import EventBus
from .model import create_model
from .model.retry import ContextOverflowError, is_context_overflow
from .permissions import Allow, Ask, Deny, Suspend, default_hook
from .session import Session
from .skills import Skill, SkillRegistry, skill_read_tool
from .testing import FakeModel, text_response, tool_call_response
from .tools.base import RiskLevel, Tool, ToolError, ToolRegistry, tool
from .tools.builtin import MemoryScope, default_tools
from .tools.builtin.fs import resolve_inside
from .tools.builtin.web import assert_public_url
from .types import (
    Answer,
    ImageBlock,
    Message,
    ModelResponse,
    RawBlock,
    RunResult,
    TextBlock,
    ToolCall,
    ToolResult,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
)

__version__ = "0.14.0rc3"

__all__ = [
    "Agent",
    "AgentBusyError",
    "Allow",
    "Answer",
    "Ask",
    "ContextOverflowError",
    "Deny",
    "EventBus",
    "FakeModel",
    "ImageBlock",
    "MemoryScope",
    "Message",
    "ModelResponse",
    "RawBlock",
    "RiskLevel",
    "RunResult",
    "Session",
    "Skill",
    "SkillRegistry",
    "Suspend",
    "TextBlock",
    "Tool",
    "ToolCall",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "ToolResultBlock",
    "ToolUseBlock",
    "Usage",
    "assert_public_url",
    "create_model",
    "default_hook",
    "default_tools",
    "is_context_overflow",
    "load_env_file",
    "resolve_inside",
    "skill_read_tool",
    "text_response",
    "tool",
    "tool_call_response",
]
