"""轨迹记录与诊断：事件流 -> 可回溯的 trace JSONL -> 红信号统计（自进化的数据基础）。

思路对齐阿里 AgentLoop 的观测层：无法观测就无法优化。svtagent 的事件总线
天生就是轨迹源，记录器只是一个订阅者——循环零改动。

- TrajectoryRecorder：挂到 agent.events 上，把事件落盘（text_delta 折叠，
  长字符串截断）；默认同步保留 rows 供离线分析，keep_rows=False 时只写盘。
- Diagnostics / diagnose()：从轨迹算红信号（工具错误率、参数校验失败、
  截断、重试、压缩次数、权限拒绝……），直接指向优化层：
  改 prompt（参数错多）还是修工具（执行错多）还是调循环参数（轮数/预算/压缩）。
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, TextIO

# 单字符串记录上限（工具结果等内容可能很长，轨迹里只留诊断所需）
_STR_CAP = 4000


def _jsonable(v: Any) -> Any:
    """递归转 JSON 安全结构；dataclass 展开字段，超长字符串截断。"""
    if is_dataclass(v) and not isinstance(v, type):
        return {k: _jsonable(getattr(v, k)) for k in v.__dataclass_fields__}
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (str, int, float, bool)) or v is None:
        if isinstance(v, str) and len(v) > _STR_CAP:
            return v[:_STR_CAP] + f"...[截断，原始 {len(v)} 字符]"
        return v
    return str(v)


class TrajectoryRecorder:
    """将事件写入 JSONL。首次写入失败会告警并设置 error，不中断主任务。"""

    def __init__(self, path: str | Path, *, keep_rows: bool = True) -> None:
        self.path = Path(path)
        self.keep_rows = keep_rows
        self.rows: list[dict] = []
        self.error = ""
        self._fh: TextIO | None = None
        self._unsubscribe: list[Callable[[], None]] = []

    def attach(self, agent) -> None:
        self._unsubscribe.append(agent.on("*", self._on_event))

    def _record_error(self, exc: Exception) -> None:
        if not self.error:
            self.error = f"{type(exc).__name__}: {exc}"
            logging.getLogger(__name__).warning(
                "轨迹写入失败，文件可能缺失或不完整（%s）: %s", self.path, self.error)

    def _on_event(self, ev) -> None:
        if self.error and not self.keep_rows:
            return
        source = ev.data.get("event") if ev.type == "subagent_event" else ev
        if getattr(source, "type", None) in ("text_delta", "thinking_delta", "thinking", "process_summary"):
            return  # 推理文本不留轨迹，过程摘要仅随消息保存
        row = {"ts": round(ev.ts, 3), "type": ev.type, "data": _jsonable(ev.data)}
        if ev.type == "tool_result":
            content = getattr(ev.data.get("result"), "content", None)
            if isinstance(content, str) and len(content) > _STR_CAP:
                # 诊断显示保留截断提示，判分只读取真实正文的范围。
                row["data"]["content_chars"] = _STR_CAP
        if self.keep_rows:
            self.rows.append(row)
        if self.error:
            return
        try:
            if self._fh is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._fh = self.path.open("a", encoding="utf-8")
            self._fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        except (OSError, ValueError) as exc:
            self._record_error(exc)

    def close(self) -> None:
        while self._unsubscribe:
            self._unsubscribe.pop()()
        if self._fh is not None:
            try:
                self._fh.close()
            except (OSError, ValueError) as exc:  # 缓冲写入可能在 close 时才失败
                self._record_error(exc)
            finally:
                self._fh = None


@dataclass
class Diagnostics:
    """从轨迹算出的红信号统计——「该改 prompt / 修工具 / 调循环」的定位依据。"""

    turn_count: int = 0
    tool_call_count: int = 0
    tool_error_count: int = 0          # 工具执行错误 -> 修工具
    schema_fail_count: int = 0         # 参数校验失败 -> 改工具描述/prompt
    unknown_tool_count: int = 0        # 幻觉工具名 -> 改 prompt/工具清单
    denied_count: int = 0              # 权限拒绝 -> 调权限规则
    truncations: int = 0               # 结果截断 -> 调 result_limit
    retries: int = 0                   # 模型请求重试 -> 网络/限流
    stalls: int = 0                    # 失速重复调用 -> 模型在错误路径空转（查工具描述/换模型）
    context_clears: int = 0            # 旧工具结果清除次数 -> 上下文压力（先于压缩的轻档信号）
    compactions: int = 0               # 压缩次数 -> 上下文压力
    stop_reason: str = ""
    errors_by_tool: dict[str, int] = field(default_factory=dict)

    def red_flags(self) -> list[str]:
        """人话版的优化建议（非空即值得看对应层）。"""
        tips: list[str] = []
        if self.schema_fail_count:
            tips.append(f"参数校验失败 ×{self.schema_fail_count} → 检查工具描述/参数 schema")
        if self.tool_error_count:
            worst = max(self.errors_by_tool, key=self.errors_by_tool.__getitem__) if self.errors_by_tool else "?"
            tips.append(f"工具执行错误 ×{self.tool_error_count}（最多: {worst}）→ 修工具实现")
        if self.unknown_tool_count:
            tips.append(f"幻觉工具名 ×{self.unknown_tool_count} → 补充工具清单说明")
        if self.truncations:
            tips.append(f"结果截断 ×{self.truncations} → 调大工具 result_limit")
        if self.stalls:
            tips.append(f"失速重复调用 ×{self.stalls} → 模型在错误路径空转（改工具描述或换更强模型）")
        if self.denied_count:
            tips.append(f"权限拒绝 ×{self.denied_count} → 调整权限规则或模式")
        if self.context_clears:
            tips.append(f"旧工具结果清除 ×{self.context_clears} → 上下文压力（留意长结果工具）")
        if self.compactions:
            tips.append(f"上下文压缩 ×{self.compactions} → 关注压缩后表现")
        if self.stop_reason in ("max_turns", "budget_exceeded", "timeout"):
            tips.append(f"未正常收尾（{self.stop_reason}）→ 调整循环参数/预算")
        return tips


def diagnose(rows: list[dict]) -> Diagnostics:
    """离线分析 trace 行（TrajectoryRecorder.rows 或从 trace.jsonl 读回）。

    tool_call 与 tool_result 通过 call_id 关联（结果事件不带工具名）。
    """
    d = Diagnostics()
    call_names: dict[str, str] = {}
    for r in rows:
        t, data = r.get("type"), r.get("data") or {}
        if t == "turn_start":  # 最终答复、挂起和失败均可能没有 turn_end
            d.turn_count += 1
        elif t == "model_retry":
            d.retries += 1
        elif t == "tool_stall":
            d.stalls += 1
        elif t == "context_clear":
            d.context_clears += 1
        elif t == "compact_end":
            d.compactions += 1
        elif t == "tool_call":
            d.tool_call_count += 1
            call_names[data.get("call_id", "")] = data.get("name", "?")
        elif t == "tool_result":
            res = data.get("result") or {}
            if not isinstance(res, dict):
                continue
            content = str(res.get("content", ""))
            name = call_names.get(res.get("call_id", ""), "?")
            if res.get("is_error"):
                if content.startswith("参数错误"):
                    d.schema_fail_count += 1
                elif content.startswith("未知工具"):
                    d.unknown_tool_count += 1      # D-9：非工具实现错误，不再计 tool_error_count
                elif content.startswith(("工具调用被拒绝", "工具调用被用户拒绝", "当前权限模式")):
                    d.denied_count += 1            # D-9：精确匹配固定文案（此前「连接被拒绝」误判）
                else:
                    d.tool_error_count += 1
                    d.errors_by_tool[name] = d.errors_by_tool.get(name, 0) + 1
            if "结果过长已截断" in content or (res.get("truncated") if isinstance(res, dict) else False):
                d.truncations += 1
        elif t == "run_end":
            d.stop_reason = str((data.get("result") or {}).get("stop_reason", ""))
    return d
