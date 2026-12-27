"""结构化输出测试：final_answer 出口工具、校验自纠、纯文本提醒、dict 拒收、混合调用。"""
import asyncio

import pytest
from pydantic import BaseModel

from svtagent import Agent, FakeModel, text_response, tool_call_response
from svtagent.agent import _FINAL_ANSWER_NAME
from svtagent.tools.builtin import default_tools
from svtagent.types import ToolResultBlock


class Answer(BaseModel):
    summary: str
    score: int


def make_agent(tmp_path, responses, **kw):
    tools = kw.pop("tools", None) or default_tools(workdir=tmp_path)
    kw.setdefault("permission_mode", "allow_all")
    return Agent(FakeModel(responses), tools, workdir=tmp_path, **kw)


def test_structured_happy_path(tmp_path):
    """工具轮 -> final_answer 提交 -> RunResult.structured 为校验后的模型实例。"""
    (tmp_path / "note.txt").write_text("hello", encoding="utf-8")
    agent = make_agent(tmp_path, [
        tool_call_response(("read_file", {"path": "note.txt"})),
        tool_call_response((_FINAL_ANSWER_NAME, {"summary": "内容是 hello", "score": 5})),
    ])
    result = asyncio.run(agent.run("读文件并总结", output_schema=Answer))

    assert isinstance(result.structured, Answer)
    assert result.structured.summary == "内容是 hello"
    assert result.structured.score == 5
    assert result.stop_reason == "end_turn"
    # 出口工具只在 run 期间注入，不进注册表
    assert _FINAL_ANSWER_NAME not in agent.registry.names()


def test_validation_error_feeds_back_for_self_correction(tmp_path):
    """参数不符 schema：按工具错误回喂，模型自纠后重提。"""
    agent = make_agent(tmp_path, [
        tool_call_response((_FINAL_ANSWER_NAME, {"summary": "只有文本"})),
        tool_call_response((_FINAL_ANSWER_NAME, {"summary": "补齐了", "score": 3})),
    ])
    result = asyncio.run(agent.run("总结", output_schema=Answer))

    assert result.structured == Answer(summary="补齐了", score=3)
    feedback = [
        b for m in agent.messages if m.role == "user"
        for b in m.blocks
        if isinstance(b, ToolResultBlock) and b.is_error
    ]
    assert any("参数不符合 schema" in b.content for b in feedback)


def test_text_only_response_gets_nudged(tmp_path):
    """模型用纯文本收尾：提醒改用 final_answer，随后提交成功。"""
    agent = make_agent(tmp_path, [
        text_response("我直接说结论：内容是 hello，评分 5"),
        tool_call_response((_FINAL_ANSWER_NAME, {"summary": "hello", "score": 5})),
    ])
    result = asyncio.run(agent.run("总结", output_schema=Answer))

    assert result.structured == Answer(summary="hello", score=5)
    nudges = [m for m in agent.messages
              if m.role == "user" and "final_answer" in m.text]
    assert len(nudges) == 1


def test_dict_schema_rejected_with_clear_error(tmp_path):
    """裸 JSON Schema dict 无法被 pydantic 校验：明确报错指路 BaseModel。"""
    agent = make_agent(tmp_path, [])
    with pytest.raises(TypeError, match="BaseModel"):
        asyncio.run(agent.run("x", output_schema={"type": "object"}))


def test_mixed_calls_others_executed_and_history_valid(tmp_path):
    """final_answer 与普通工具同轮出现：其他调用照常执行，历史无悬挂 tool_use。"""
    (tmp_path / "a.txt").write_text("A", encoding="utf-8")
    agent = make_agent(tmp_path, [
        tool_call_response(
            ("final_answer", {"summary": "一次给出", "score": 4}),
            ("read_file", {"path": "a.txt"}),
        ),
    ])
    result = asyncio.run(agent.run("总结", output_schema=Answer))

    assert result.structured == Answer(summary="一次给出", score=4)
    last = agent.messages[-1]
    assert last.role == "user"
    assert len(last.blocks) == 2
    assert not any(b.is_error for b in last.blocks if isinstance(b, ToolResultBlock))


def test_structured_schema_with_non_json_field_types(tmp_path):
    """B-1：schema 含 date/Path/Enum/UUID/Decimal 等字段时，模型正确提交的
    瞬间不得因 run_end 事件的 JSON 安全校验抛错（此前 python 模式 dump）。"""
    from datetime import date, datetime
    from decimal import Decimal
    from enum import Enum
    from pathlib import Path as _P
    from uuid import UUID as _U

    from pydantic import BaseModel

    from svtagent import Agent, FakeModel
    from svtagent.testing import Message, ModelResponse
    from svtagent.types import ToolCall, ToolUseBlock, Usage

    class Kind(Enum):
        A = "a"

    class Out(BaseModel):
        when: date
        moment: datetime
        where: _P
        kind: Kind
        ref: _U
        amount: Decimal

    def _resp():
        args = {
            "when": "2026-11-28", "moment": "2026-11-28T10:00:00",
            "where": "/tmp/x", "kind": "a", "ref": "00000000-0000-0000-0000-000000000001",
            "amount": "1.50",
        }
        msg = Message("assistant", [ToolUseBlock("call_1", "final_answer", args)])
        call = ToolCall("call_1", "final_answer", args)
        return ModelResponse(message=msg, text="", tool_calls=[call],
                             stop_reason="tool_use", usage=Usage(10, 5))

    agent = Agent(FakeModel([_resp()]), tools=[], workdir=str(tmp_path),
                  permission_mode="allow_all")
    events = []
    agent.on("*", lambda ev: events.append(ev))
    result = asyncio.run(agent.run("提交", output_schema=Out))
    assert isinstance(result.structured, Out)
    assert result.structured.when == date(2026, 11, 28)
    assert result.structured.kind is Kind.A
    assert isinstance(result.structured.where, _P)
    assert result.structured.ref == _U("00000000-0000-0000-0000-000000000001")
    # run_end 事件的 payload 可 json.dumps（校验在 emit 时已强制）
    import json as _json
    run_end = next(e for e in events if e.type == "run_end")
    _json.dumps({"result": run_end.data}, default=str)   # 不抛即过


def test_structured_text_only_respects_budget(tmp_path):
    """纯文本循环也受预算约束（B-7）：此前提醒分支在预算检查之前，
    2000 预算实测跑满 50 轮、7.5 万 token。"""
    from pydantic import BaseModel

    from svtagent import Agent, FakeModel, text_response

    class Out(BaseModel):
        x: str

    model = FakeModel([text_response("还是纯文本", input_tokens=900, output_tokens=50)] * 3)
    agent = Agent(model, tools=[], workdir=str(tmp_path), permission_mode="allow_all",
                  max_budget_tokens=1_000)
    r = asyncio.run(agent.run("提交", output_schema=Out))
    assert r.stop_reason == "budget_exceeded", f"stop={r.stop_reason} usage={r.usage}"
    assert r.turns <= 3


def test_structured_text_only_reports_max_turns(tmp_path):
    """到最后一轮仍未提交：stop_reason 如实为 max_turns（此前 end_turn 让
    调用方误判成功）。"""
    from pydantic import BaseModel

    from svtagent import Agent, FakeModel, text_response

    class Out(BaseModel):
        x: str

    model = FakeModel([text_response("仍是纯文本")] * 2)
    agent = Agent(model, tools=[], workdir=str(tmp_path), permission_mode="allow_all",
                  max_turns=2)
    r = asyncio.run(agent.run("提交", output_schema=Out))
    assert r.stop_reason == "max_turns" and r.structured is None


def test_invalid_final_answer_respects_budget(tmp_path):
    bad = tool_call_response(("final_answer", {}), input_tokens=100)
    agent = make_agent(tmp_path, [bad, text_response("extra")], max_budget_tokens=1)
    result = asyncio.run(agent.run("q", output_schema=Answer))
    assert (len(agent.model.calls), result.stop_reason) == (1, "budget_exceeded")


@pytest.mark.parametrize("last_valid", [True, False])
def test_final_answers_are_paired(tmp_path, last_valid):
    resp = tool_call_response(
        ("final_answer", {"summary": "前", "score": 1}),
        ("final_answer", {"summary": "后", "score": 2} if last_valid else {}),
    )
    agent = make_agent(tmp_path, [resp])
    result = asyncio.run(agent.run("q", output_schema=Answer, max_turns=1))
    assert (result.structured.score if result.structured else None) == (2 if last_valid else None)
    actual = [b.call_id for msg in agent.messages for b in msg.blocks if isinstance(b, ToolResultBlock)]
    assert sorted(actual) == sorted(c.id for c in resp.tool_calls)


def test_truncated_final_answer_retries_without_executing_siblings(tmp_path):
    truncated = tool_call_response(
        ("write_file", {"path": "skip.txt", "content": "skip"}),
        ("final_answer", {"summary": "截断", "score": 1}),
    )
    truncated.stop_reason = "max_tokens"
    agent = make_agent(tmp_path, [
        truncated, tool_call_response(("final_answer", {"summary": "完整", "score": 2})),
    ])
    result = asyncio.run(agent.run("q", output_schema=Answer))
    assert result.structured.score == 2
    assert not (tmp_path / "skip.txt").exists()
