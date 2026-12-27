"""todo_write 工具：把任务计划外化为结构化清单（长任务不跑偏，Claude Code 实证机制）。

清单持久化到 <workdir>/.svtagent/todos.json（或 <runtime_dir>/todos.json，
RS-2 运行态外置），session resume 后依然可查。
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from ..base import Tool, tool
from .fs import atomic_write_confined


class TodoItem(BaseModel):
    content: str = Field(description="事项内容")
    status: Literal["pending", "in_progress", "completed"] = Field(
        default="pending", description="pending=待办 / in_progress=进行中 / completed=已完成"
    )


_ICONS = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}


def todo_tool(workdir: Path, runtime_dir: Path | None = None) -> Tool:
    @tool(
        risk="write",
        description="写入当前任务清单（整体覆盖）。开始复杂任务前先建清单；"
        "每完成一项就更新状态，始终恰好保持一项为 in_progress。",
    )
    async def todo_write(todos: list[TodoItem]) -> str:
        """更新任务清单。

        Args:
            todos: 完整清单（整体覆盖旧清单）。
        """
        def _write() -> str:
            text = json.dumps(
                [{"content": t.content, "status": t.status} for t in todos],
                ensure_ascii=False,
                indent=2,
            )
            if runtime_dir is not None:
                # RS-2：运行态外置——目标在工作目录外，不走 atomic_write_confined
                #（那个函数要求界内；此处路径来自宿主而非模型，不需要防符号链接）。
                # 临时文件 + os.replace 保持原子性。
                target = Path(runtime_dir)
                target.mkdir(parents=True, exist_ok=True)
                tmp = target / ".todos.json.tmp"
                tmp.write_text(text, encoding="utf-8")
                os.replace(tmp, target / "todos.json")
            else:
                # confined 原子写（A-1）：todos.json 被换成指向外部的符号链接时，
                # os.replace 替换的是目录项本身——界外目标不受影响，链接被界内真实文件取代
                atomic_write_confined(workdir, ".svtagent/todos.json", text.encode("utf-8"))
            lines = [f"{_ICONS.get(t.status, '[ ]')} {t.content}" for t in todos]
            return "清单已更新（{} 项）：\n{}".format(len(todos), "\n".join(lines))

        return await asyncio.to_thread(_write)

    return todo_write
