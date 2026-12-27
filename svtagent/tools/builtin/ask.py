"""ask_user：agent 主动向用户发起结构化提问（TG 批次，2026-12-03）。

零新机制：与审批共用 Suspend/resume 管线——工具带 user_input 标记，dispatch
在执行前拦截挂起（问题载荷就是工具入参，rides in run_suspended.input），
人工 `resume(Answer(selections, text))` 把答案格式化成 ToolResult 回喂模型。
不新增事件类型；前端按 pending tool == ask_user 分流「问题卡」vs「审批卡」。

子代理 / 无头环境不暴露本工具（构造请求工具清单时过滤；调用到也降级为
错误回喂），防止挂起把父任务/无人值守流程卡死。
"""
from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from ...types import ToolResult
from ..base import Tool

ASK_USER_NAME = "ask_user"


class _Question(BaseModel):
    model_config = ConfigDict(strict=True)

    question: str = Field(pattern=r"\S", description="要向用户提出的问题（一句话，用户视角措辞）")
    options: list[Annotated[str, Field(pattern=r"\S")]] = Field(
        min_length=2, max_length=8,
        description="候选选项文本（2-8 个）；界面会自动追加「其他（自由回答）」末项",
    )
    multi_select: bool = Field(False, description="true=允许多选；默认 false=单选")
    allow_freeform: bool = Field(True, description="是否允许自由文本回答（默认 true）")


_DESCRIPTION = (
    "需要用户补充信息或替用户做选择时，向用户提问并等待回答。适用于任务中"
    "无法自行推断的关键歧义（如目标环境、格式偏好、范围边界）；给出 2-8 个"
    "候选选项，单选或多选，界面会追加自由回答末项。不要用它请求审批或闲聊；"
    "能自行合理决策的事直接决策。子代理不可用（没有与用户对话的通道）。"
)


def _unreachable(args: dict) -> ToolResult:  # pragma: no cover - 正常永不到达
    """ask_user 由执行管线拦截，从不真正执行；被绕过执行即实现缺陷。"""
    return ToolResult(
        call_id="",
        content="[实现缺陷] ask_user 未经挂起管线执行（应由 Agent 拦截并等待 Answer）",
        is_error=True,
    )


def make_ask_user_tool() -> Tool:
    """构造 ask_user 工具实例（每次 Agent 装配给出新实例）。"""
    return Tool(
        name=ASK_USER_NAME,
        description=_DESCRIPTION,
        parameters=_Question.model_json_schema(),
        _validator=_Question,
        func=_unreachable,
        risk="read_only",       # 提问无副作用：默认权限模式直接放行
        parallel_safe=False,    # 一次只问一题；被批处理时沿用挂起的同批取消机制
        user_input=True,        # dispatch 拦截标记（tools/base.py）
    )
