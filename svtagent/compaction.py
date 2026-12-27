"""compaction：上下文管理（两级递进）。

轻档——上下文编辑（context editing / Claude Code microcompact 思路）：
- 触发：usage.input_tokens 超过 context_limit * clear_at（默认 0.5）；
- 动作：只把 keep_recent 窗口之外的大号 tool_result 原文替换为占位符
  （tool_use 调用参数保留，模型仍知道自己调用过什么）；占位符带存档
  路径，模型需要时可 read_file 取回原文——信息不真丢；
- 为什么便宜：不做 LLM 摘要，纯本地替换；一次清一批再重建缓存，
  稳态下缓存断点照常推进。

重档——摘要压缩（auto-compact 思路）：
- 触发：usage.input_tokens 超过 context_limit * compact_at（默认 0.8）；
- 动作：把旧历史压缩成一份要点笔记，保留最近 keep_recent 条原文；
- 安全性：调用和结果整批送入摘要或保留原文。若保留段由 assistant 开始，
  在它前面插入 user 角色的摘要，保持消息配对。

落盘：session 追加轻档编辑记录或重档全量历史，旧原文保留在文件前段。
"""
from __future__ import annotations

import uuid
from pathlib import Path

from .types import Block, ImageBlock, Message, TextBlock, ToolResultBlock, ToolUseBlock

COMPACTION_SYSTEM = "你是记录员。输出精炼、信息密集的中文要点笔记，不写寒暄。"

COMPACTION_PROMPT = """你正在压缩一个 agent 的对话历史（上下文即将超限）。
请把下面的历史压缩成一份要点笔记，供后续工作无缝继续。必须保留：
1. 用户的原始任务目标与约束
2. 已完成的关键步骤与结论（重要文件路径、命令、数据、决定）
3. 未完成的事项与下一步计划
4. 用户的重要偏好与纠偏指令
直接输出笔记正文。

=== 对话历史开始 ===
"""

COMPACTION_PROMPT_END = "\n=== 对话历史结束 ==="


# ---------------------------------------------------------------- 上下文编辑（轻档）

CLEAR_MARKER = "[工具结果已清除"
CLEAR_MIN_CHARS = 200  # 更短的结果不值得清（占位符本身有 token 成本）


#: 占位符的默认取回提示。仅当工具面确有 read_file 时才应生效——由调用方
#: （Agent.clear_old_results）按注册表探测传入中性文案，缺省保持历史逐字。
DEFAULT_RETRIEVAL_NOTE = "需要时用 read_file 取回"


def _clear_result_block(
    b: ToolResultBlock, spill_dir: Path | None, retrieval_note: str | None = None
) -> ToolResultBlock:
    """单个 tool_result 块的清除：原文可选存档，内容替换为占位符。

    retrieval_note 是存档路径后的括号提示（None = 默认文案）；工具面没有
    read_file 的 agent 必须传中性文案，否则模型收到无法执行的死路指令。"""
    original = b.content
    path_note = ""
    if spill_dir is not None:
        try:
            spill_dir.mkdir(parents=True, exist_ok=True)
            p = spill_dir / f"{b.call_id or 'result'}-{uuid.uuid4().hex[:6]}.txt"
            p.write_text(original, encoding="utf-8")
            note = retrieval_note or DEFAULT_RETRIEVAL_NOTE
            path_note = f"，原文已存档: {p}（{note}）"
        except OSError:
            path_note = ""  # 存档失败降级为无路径占位符，不影响清除本身
    return ToolResultBlock(b.call_id, f"{CLEAR_MARKER}：原 {len(original)} 字符{path_note}]",
                           execution=b.execution, cleared=True)


def clear_tool_results(
    messages: list[Message],
    keep_from: int,
    spill_dir: Path | None = None,
    *,
    retrieval_note: str | None = None,
) -> tuple[int, int]:
    """把 messages[:keep_from] 里的大号 tool_result 原文替换为占位符（就地修改）。

    规则：
    - 只清 user 消息里的 ToolResultBlock（assistant 的 tool_use 调用参数保留）；
    - 跳过 is_error（失败信息保持可见——「保留失败」原则）与已清除占位符；
    - 短于 CLEAR_MIN_CHARS 的不清；
    - 被清除结果紧跟的 ImageBlock（结果配图）一并省略。

    返回 (清除块数, 释放字符数)。retrieval_note 见
    clear_tool_results_with_edits。
    """
    cleared, freed, _ = clear_tool_results_with_edits(
        messages, keep_from, spill_dir, retrieval_note=retrieval_note)
    return cleared, freed


def clear_tool_results_with_edits(
    messages: list[Message],
    keep_from: int,
    spill_dir: Path | None = None,
    *,
    retrieval_note: str | None = None,
) -> tuple[int, int, list[dict]]:
    """同 clear_tool_results，另返回增量编辑记录（审查 R8-1）。

    每条编辑：{"mi": 消息下标, "bi": 块下标, "content": 占位符全文,
    "drop_images": bool}。bi 相对该消息编辑前的块列表；Session 重放时按
    bi 从大到小应用（删块不影响后续下标）。"""
    cleared = freed = 0
    edits: list[dict] = []
    for mi, m in enumerate(messages[:keep_from]):
        if m.role != "user" or isinstance(m.content, str):
            continue
        new_blocks: list = []
        skip_images = False
        for bi, b in enumerate(m.blocks):
            if isinstance(b, ImageBlock):
                if not skip_images:
                    new_blocks.append(b)
                continue  # skip_images 时配图省略
            skip_images = False
            if (
                isinstance(b, ToolResultBlock)
                and not b.is_error
                and not b.content.startswith(CLEAR_MARKER)
                and len(b.content) >= CLEAR_MIN_CHARS
            ):
                new_blocks.append(_clear_result_block(b, spill_dir, retrieval_note))
                cleared += 1
                freed += len(b.content)
                skip_images = True
                # 清除结果紧跟的配图一并省略：重放方据 drop_images 删除
                next_is_image = (
                    bi + 1 < len(m.blocks) and isinstance(m.blocks[bi + 1], ImageBlock))
                edits.append({"mi": mi, "bi": bi,
                              "content": new_blocks[-1].content,
                              "drop_images": next_is_image})
                continue
            new_blocks.append(b)
        m.content = new_blocks
    return cleared, freed, edits


def render_for_summary(messages: list[Message]) -> str:
    """把历史渲染成给压缩器看的纯文本（thinking 块不进摘要；图片只占位——压缩请求本身不发图）。"""
    lines: list[str] = []
    for m in messages:
        if isinstance(m.content, str):
            lines.append(f"[{m.role}] {m.content[:2000]}")
            continue
        for b in m.blocks:
            if isinstance(b, TextBlock):
                lines.append(f"[{m.role}] {b.text[:2000]}")
            elif hasattr(b, "name") and hasattr(b, "input"):  # ToolUseBlock
                args = str(b.input)[:300]
                lines.append(f"[{m.role}] 调用工具 {b.name}({args})")
            elif isinstance(b, ToolResultBlock):
                lines.append(f"[{m.role}] 工具结果(err={b.is_error}): {b.content[:300]}")
            elif isinstance(b, ImageBlock):
                lines.append(f"[{m.role}] [图片: {b.path}]")
            # RawBlock（thinking 等）跳过
    return "\n".join(lines)


def find_safe_cut(messages: list[Message], keep_recent: int) -> int:
    """从 floor = len - keep_recent 起找最近的 user 消息位置。
    找不到任何 user 位置时返回 len(messages)（即全部压缩）。

    轻档只清除切点前的结果。重档另用 find_summary_cut 维护完整工具批次。
    """
    n = len(messages)
    floor = max(0, n - keep_recent)
    for p in range(floor, n):
        if messages[p].role == "user":
            return p
    return n


def find_summary_cut(messages: list[Message], keep_recent: int) -> int:
    """调用在旧段时，把紧随的结果和配图也交给摘要器，保留尚未派发的调用。"""
    cut = find_safe_cut(messages, keep_recent)
    while 0 < cut < len(messages) and messages[cut].role == "user":
        if not any(isinstance(b, ToolResultBlock) for b in messages[cut].blocks):
            break
        cut += 1
    if (cut and cut == len(messages) and messages[-1].role == "assistant"
            and any(isinstance(b, ToolUseBlock) for b in messages[-1].blocks)):
        cut -= 1
    return cut


def strip_orphan_tool_results(first: Message) -> Message:
    """kept 首条 user 消息里配对被切掉的 tool_result 块剥离（返回新消息）。"""
    blocks: list[Block] = [b for b in first.blocks if not isinstance(b, ToolResultBlock)]
    return Message("user", blocks) if blocks else Message("user", [TextBlock("")])


def summary_blocks(summary: str) -> list[TextBlock]:
    """压缩笔记作为 TextBlock 注入（并入 kept 首条 user 消息，保持角色交替）。"""
    return [
        TextBlock(
            "<compaction-context>\n"
            "以下是此前工作的压缩记忆，原对话已归档；请把它当作你的工作上下文继续任务：\n\n"
            f"{summary}\n"
            "</compaction-context>"
        )
    ]
