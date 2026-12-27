"""JSONL 会话持久化：每行一条序列化消息，追加写、逐行 flush，可 resume。

设计要点：
- append-only 追加写盘：进程崩溃最多丢最后一行，不影响已落盘历史；
- JSON Lines：方便流式查看、grep、以及未来接其他分析工具；
- Session.resume + Agent(session=...) 即可继续上次对话。
"""
from __future__ import annotations

import json
import os
import warnings
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from .types import (
    ImageBlock,
    Message,
    ToolResultBlock,
    ToolUseBlock,
    message_from_dict,
    message_to_dict,
)

DEFAULT_SESSION_DIR = ".svtagent/sessions"


class SessionStore(Protocol):
    """Agent 支持的最小会话接口。增量检查点和命令行路径由具体后端提供。"""

    def load(self) -> list[Message]: ...
    def append(self, msg: Message) -> None: ...
    def record_compact(self, messages: list[Message]) -> None: ...
    def record_clear(self, edits: list[dict]) -> None: ...


def _new_id() -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex}"


class Session:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    # ---- 构造 ----

    @classmethod
    def create(cls, directory: str | Path = DEFAULT_SESSION_DIR, session_id: str | None = None) -> Session:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if session_id:
            return cls(directory / f"{session_id}.jsonl")
        # 即使多进程在首次 append 前同时创建，也只允许一个调用者占用该文件名。
        while True:
            path = directory / f"{_new_id()}.jsonl"
            try:
                path.touch(exist_ok=False)
            except FileExistsError:
                continue
            return cls(path)

    @classmethod
    def resume(cls, path: str | Path) -> Session:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"会话文件不存在: {p}")
        return cls(p)

    @classmethod
    def latest(cls, directory: str | Path = DEFAULT_SESSION_DIR) -> Session | None:
        d = Path(directory)
        files = (p for p in d.glob("*.jsonl") if p.stat().st_size)
        latest = max(files, key=lambda p: p.stat().st_mtime_ns, default=None)
        return cls(latest) if latest else None

    # ---- 基本操作 ----

    @property
    def id(self) -> str:
        return self.path.stem

    def _ensure_newline_ended(self) -> None:
        """直接追加也要修复未写完的记录，完整但缺换行的记录只补分隔符。"""
        try:
            with self.path.open("rb") as f:
                if not f.seek(0, os.SEEK_END):
                    return
                f.seek(-1, os.SEEK_END)
                last = f.read(1)
        except FileNotFoundError:
            return
        if last != b"\n":
            self.load()
            with self.path.open("a+b") as f:
                if f.seek(0, os.SEEK_END):
                    f.seek(-1, os.SEEK_END)
                    if f.read(1) != b"\n":
                        f.write(b"\n")

    def append(self, msg: Message, *, retry_input: bool = False) -> None:
        self._ensure_newline_ended()
        row = message_to_dict(msg)
        if retry_input:
            row["retry_input"] = True
        if msg.track_dispatch:
            row["track_dispatch"] = True
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def record_tool_state(self, call_id: str | None) -> None:
        """None 开始追踪上一条助手消息。实际派发前先同步写入调用编号。"""
        self._ensure_newline_ended()
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"type": "tool_state", "started": call_id}) + "\n")

    def record_tool_progress(self, index: int, msg: Message) -> None:
        """多工具批次的中间结果。完整结果消息落盘后，重放只使用完整消息。"""
        self._ensure_newline_ended()
        row = {"type": "tool_progress", "index": index, "message": message_to_dict(msg)}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def record_compact(self, messages: list[Message]) -> None:
        """写入压缩记录：压缩后的全量新历史。load() 时据此重放——
        文件前段的旧原文保留可审计，重建的历史从压缩点开始。"""
        self._ensure_newline_ended()
        record: dict[str, str | list[dict] | bool] = {
            "type": "compact",
            "messages": [message_to_dict(m) for m in messages],
        }
        if messages and messages[-1].track_dispatch:
            record["track_dispatch"] = True
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def record_clear(self, edits: list[dict]) -> None:
        """写入增量清除记录（审查 R8-1）：每条编辑 {mi, bi, content, drop_images}。
        load() 重放时就地替换占位符/删配图——不再全量重写整个历史（此前每次
        清除全量落盘，长会话文件膨胀 10 倍）。仅追加写，原始行为不变。"""
        self._ensure_newline_ended()
        record = {"type": "clear", "edits": edits}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _records(self, repair_tail: bool) -> Iterator[dict]:
        """流式校验整个 JSONL，只从最后一条完整的压缩记录开始重建消息。"""
        with self.path.open("rb") as stream:
            initial = os.fstat(stream.fileno())
            end = initial.st_size

            def lines(start: int) -> Iterator[tuple[int, bytes]]:
                # 只按 LF 分行，保留 JSON 字符串内的 U+2028、U+2029 和 NEL。
                # 两遍都以打开时的大小为界，不把并发追加的记录读入这一轮。
                stream.seek(start)
                while start < end:
                    line = stream.readline(end - start)
                    if not line:
                        raise OSError("读取期间会话文件被截断")
                    if line.strip():
                        yield start, line
                    start += len(line)

            snapshot = 0
            records = lines(0)
            for offset, line in records:
                try:
                    obj = json.loads(line.decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    if next(records, None) is not None:
                        raise  # 后面仍有非空行，中段损坏不能自动修复。
                    end = offset
                    if not repair_tail:
                        break
                    with self.path.open("r+b") as repair:
                        current = os.fstat(repair.fileno())
                        if not os.path.samestat(initial, current) or current.st_size != initial.st_size:
                            raise
                        repair.truncate(offset)
                    warnings.warn(
                        f"会话 {self.path} 末行损坏（疑似进程中断截断），已跳过该行", stacklevel=3
                    )
                    break
                if obj.get("type") == "compact":
                    snapshot = offset
                del obj

            for _, line in lines(snapshot):
                yield json.loads(line.decode("utf-8"))

    def load(self, *, repair_tail: bool = True) -> list[Message]:
        """重建当前历史。只读检索传 repair_tail=False，忽略写入中的半行并保持原文件。"""
        if not self.path.exists():
            return []
        out: list[Message] = []
        progress: dict[int, Message] = {}
        dispatch: dict[str, bool] = {}
        for obj in self._records(repair_tail):
            if obj.get("type") == "tool_state":
                if obj["started"] is not None:
                    dispatch[obj["started"]] = True
                elif out and out[-1].role == "assistant":
                    dispatch = {b.id: False for b in out[-1].blocks if isinstance(b, ToolUseBlock)}
                continue
            if obj.get("type") == "tool_progress":
                progress[obj["index"]] = message_from_dict(obj["message"])
                continue
            if obj.get("type") == "compact":
                progress.clear()
                dispatch.clear()
                out = [message_from_dict(d) for d in obj.get("messages", [])]
            elif obj.get("type") == "clear":
                # 增量清除记录（审查 R8-1）：就地替换占位符/删配图。
                # 同一条消息内按块下标从大到小应用（B-6）——升序在 drop_images
                # 删除块后会让后续 bi 偏移，且内存侧 clear_old_results 本就是
                # 降序；只对 ToolResultBlock 生效（此前占位符被写到 ImageBlock
                # 等块的 .content 上，重放与内存分叉）
                for e in sorted(obj.get("edits", []),
                                key=lambda x: -int(x.get("bi", 0))):
                    mi, bi = e.get("mi"), e.get("bi")
                    if not isinstance(mi, int) or not isinstance(bi, int):
                        continue
                    if not 0 <= mi < len(out):
                        continue
                    blocks = out[mi].content
                    if isinstance(blocks, str) or not 0 <= bi < len(blocks):
                        continue
                    result = blocks[bi]
                    if not isinstance(result, ToolResultBlock):
                        continue
                    result.content = e["content"]
                    result.marker_span = None
                    result.cleared = True
                    if e.get("drop_images"):
                        end = bi + 1
                        while end < len(blocks) and isinstance(blocks[end], ImageBlock):
                            end += 1
                        del blocks[bi + 1:end]
            else:
                msg = message_from_dict(obj)
                dispatch.clear()
                if progress:
                    if not any(isinstance(b, ToolResultBlock) for b in msg.blocks):
                        out.append(_progress_message(progress))
                    progress.clear()
                # 重试保留独立日志行，回放仅合并显式标记且与上一条相同的文本输入。
                if not (obj.get("retry_input") is True and msg.role == "user"
                        and isinstance(msg.content, str) and out and out[-1] == msg):
                    out.append(msg)
            if obj.get("track_dispatch") and out and out[-1].role == "assistant":
                dispatch = {b.id: False for b in out[-1].blocks if isinstance(b, ToolUseBlock)}
        # 多工具审批恢复时，待处理的助手消息之后还有一条同批结果。
        # 仅标注派发状态，实际续跑时再给悬空调用补结果。
        if dispatch:
            for msg in reversed(out[-2:]):
                if msg.role == "assistant":
                    for use in msg.blocks:
                        if isinstance(use, ToolUseBlock):
                            use.started = dispatch.get(use.id)
                    break
        if progress:
            out.append(_progress_message(progress))
        return out


def _progress_message(progress: dict[int, Message]) -> Message:
    # 并行调用可能乱序完成。每个结果与其配图按原始调用顺序一起恢复。
    return Message("user", [b for i in sorted(progress) for b in progress[i].blocks])
