"""事件总线处理器异常上报（审查 R2-7）：静默吞掉改为可上报，不影响循环。"""
import asyncio

from svtagent.events import EventBus


def test_sync_handler_error_reported_not_raised():
    seen = []
    bus = EventBus(on_handler_error=lambda ev, h, exc: seen.append((ev.type, str(exc))))

    def bad(ev):
        raise RuntimeError("处理器炸了")

    bus.on("x", bad)
    bus.on("x", lambda ev: seen.append(("ok", ev.data["k"])))  # 其他处理器照常跑
    bus.emit("x", k=1)   # 不抛

    assert ("x", "处理器炸了") in seen
    assert ("ok", 1) in seen


def test_debug_diagnostics_keep_business_data_out_of_log(caplog):
    import logging

    def handler(event):
        raise ValueError(event.data["text"])

    failures: list[BaseException] = []
    bus = EventBus(on_handler_error=lambda _, __, exc: failures.append(exc))
    bus.on("sample", handler)
    with caplog.at_level(logging.DEBUG, logger="svtagent.events"):
        bus.emit("sample", text="synthetic-private-message")
    assert len(failures) == 1 and str(failures[0]) == "synthetic-private-message"
    assert "ValueError" in caplog.text and "handler" in caplog.text
    assert "synthetic-private-message" not in caplog.text
    assert all(not record.exc_info or record.exc_info[2] is None for record in caplog.records)


def test_async_handler_error_reported():
    seen = []
    bus = EventBus(on_handler_error=lambda ev, h, exc: seen.append((ev.type, str(exc))))

    async def bad(ev):
        raise RuntimeError("异步处理器炸了")

    bus.on("y", bad)

    async def go():
        bus.emit("y", k=1)
        for _ in range(50):
            await asyncio.sleep(0.01)
            if seen:
                break
        else:
            # for...else：仅当循环耗尽仍未见上报时才失败——失败断言若写在
            # 循环之后（无 else），break 成功跳出也会撞上它（自打脸教训）
            raise AssertionError("异步处理器的异常未被上报")

    asyncio.run(go())
    assert seen[0][0] == "y" and "异步" in seen[0][1]


def test_future_handler_reports_errors_and_releases_reference():
    async def main():
        seen = []
        bus = EventBus(on_handler_error=lambda ev, handler, exc: seen.append((ev.type, exc)))
        future = asyncio.get_running_loop().create_future()
        bus.on("event", lambda ev: future)
        bus.emit("event")
        error = ValueError("future failed")
        future.set_exception(error)
        await asyncio.sleep(0)
        assert seen == [("event", error)]
        assert not bus._bg

    asyncio.run(main())


def test_default_path_stays_silent():
    """不注入回调：行为与历史一致（吞掉、不抛、无上报）。"""
    bus = EventBus()

    def bad(ev):
        raise ValueError("应被吞掉")

    bus.on("z", bad)
    bus.emit("z", k=1)   # 不抛即通过


# ---------------------------------------------------------------- B-8：事件语义

def test_recoverable_overflow_emits_no_error(tmp_path):
    """上下文超限自动恢复：无 error 事件（可恢复路径发 warning/仅
    context_overflow），run 正常完成（B-8 语义收紧）。"""
    import asyncio

    from svtagent import Agent, FakeModel, text_response
    from svtagent.model.retry import ContextOverflowError

    class OnceOverflow(FakeModel):
        """第一次补全抛超限，其后照常回放。"""

        async def complete(self, messages, tools, **kw):
            if not getattr(self, "_raised", False):
                self._raised = True
                raise ContextOverflowError("context too long")
            return await super().complete(messages, tools, **kw)

    model = OnceOverflow([text_response("恢复后完成")])
    agent = Agent(model, tools=[], workdir=str(tmp_path), permission_mode="allow_all",
                  auto_compact=False, context_editing=False)
    kinds = []
    agent.on("*", lambda ev: kinds.append(ev.type))
    r = asyncio.run(agent.run("任务"))
    assert r.stop_reason == "end_turn"
    assert "error" not in kinds, "可恢复的超限不应发 error"
    assert "context_overflow" in kinds


def test_compaction_failure_emits_warning_not_error(tmp_path, monkeypatch):
    """压缩失败继续运行：发 warning(kind=compaction_failed)，不发 error。"""
    import asyncio

    from svtagent import Agent, FakeModel, text_response, tool_call_response

    class _Once(FakeModel):
        async def complete(self, messages, tools, **kw):
            if len(self.calls) == 2 and not getattr(self, "_broke", False):
                self._broke = True
                raise RuntimeError("压缩器炸了")
            return await super().complete(messages, tools, **kw)

    model = _Once([
        tool_call_response(("read_file", {"path": "a"}), input_tokens=10_000),
        text_response("完成"),
    ])
    agent = Agent(model, tools=[], workdir=str(tmp_path), permission_mode="allow_all",
                  auto_compact=True, context_limit=100, compact_at=0.5, keep_recent=1)

    async def boom_compact(*a, **k):
        raise RuntimeError("压缩器炸了")

    monkeypatch.setattr(agent, "_compact", boom_compact)   # 被测：run 循环里「压缩失败 → warning」分支
    got = []
    agent.on("*", lambda ev: got.append((ev.type, ev.data)))
    r = asyncio.run(agent.run("跑"))
    assert r.stop_reason == "end_turn"
    warns = [d for t, d in got if t == "warning"]
    errors = [d for t, d in got if t == "error"]
    assert any(d.get("kind") == "compaction_failed" for d in warns)
    assert errors == [], "可恢复的压缩失败不应发 error"


def test_fatal_error_emits_error_then_run_end(tmp_path):
    """真正失败：error 在 run_end(error) 之前，中间没有其它事件收口。"""
    import asyncio

    from svtagent import Agent, FakeModel

    class Boom(FakeModel):
        async def complete(self, messages, tools, **kw):
            raise RuntimeError("模型彻底不可用")

    agent = Agent(Boom([]), tools=[], workdir=str(tmp_path), permission_mode="allow_all")
    seq = []
    agent.on("*", lambda ev: seq.append(ev.type))
    try:
        asyncio.run(agent.run("跑"))
    except RuntimeError:
        pass
    assert "error" in seq
    assert seq.index("error") < seq.index("run_end")


def test_error_run_end_carries_real_turns_and_usage(tmp_path):
    """异常路径的 run_end 带真实 turns/usage（B-8）：此前 turns=0 usage 全零。"""
    import asyncio

    from svtagent import (
        Agent,
        FakeModel,
        default_tools,
        text_response,
        tool_call_response,
    )

    class Boom2(FakeModel):
        async def complete(self, messages, tools, **kw):
            if len(self.calls) >= 1:
                raise RuntimeError("第二轮炸")
            return await super().complete(messages, tools, **kw)

    model = Boom2([tool_call_response(("write_file", {"path": "x", "content": "1"}),
                                      input_tokens=700, output_tokens=30),
                   text_response("不该到这里")])
    agent = Agent(model, tools=default_tools(tmp_path), workdir=str(tmp_path),
                  permission_mode="allow_all")
    ends = []
    agent.on("run_end", lambda ev: ends.append(ev.data["result"]))
    try:
        asyncio.run(agent.run("跑"))
    except RuntimeError:
        pass
    assert len(ends) == 1
    res = ends[0]
    assert res.stop_reason == "error"
    assert res.turns >= 1 and res.usage.input_tokens >= 700, \
        f"run_end 零值: turns={res.turns} usage={res.usage}"
