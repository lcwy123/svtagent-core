"""TG：ask_user 问答挂起与 Answer 续跑——与审批同管线，类型互斥。"""
import asyncio

import pytest

from svtagent import (
    Agent,
    Answer,
    FakeModel,
    Suspend,
    default_tools,
    text_response,
    tool_call_response,
)
from svtagent.events import Event


def ask_call(*opts, multi=False):
    spec = {"question": "部署到哪个环境？", "options": list(opts), "multi_select": multi}
    return tool_call_response(("ask_user", spec))


def mk_agent(model, tmp_path, **kw):
    kw.setdefault("permission_mode", "allow_all")
    return Agent(model, tools=default_tools(tmp_path), workdir=str(tmp_path), **kw)


@pytest.mark.parametrize("spec", [
    {},
    {"question": "  ", "options": ["A", "B"]},
    {"question": "选项", "options": ["A"]},
    {"question": "选项", "options": ["A"] * 9},
    {"question": "选项", "options": ["A", ""]},
    {"question": "选项", "options": ["A", "B"], "multi_select": "false"},
])
def test_invalid_question_does_not_suspend(tmp_path, spec):
    model = FakeModel([tool_call_response(("ask_user", spec)), text_response("done")])
    agent = mk_agent(model, tmp_path)
    assert asyncio.run(agent.run("ask")).stop_reason == "end_turn"
    assert agent.pending_call is None
    result = model.calls[1]["messages"][-1].blocks[0]
    assert result.is_error and result.execution == "not_started" and "参数错误" in result.content


def test_ask_suspends_and_answer_resumes(tmp_path):
    events: list[Event] = []
    model = FakeModel([
        ask_call("生产", "预发", "本地"),
        text_response("已按你的选择部署预发"),
    ])
    agent = mk_agent(model, tmp_path)
    agent.on("*", events.append)
    r = asyncio.run(agent.run("部署"))
    assert r.stop_reason == "suspended"
    # 问答现场公开读数（平台分流依据）
    pc = agent.pending_call
    assert pc and pc["question"] is True and pc["tool"] == "ask_user"
    assert pc["input"]["question"] == "部署到哪个环境？"
    sus = [e for e in events if e.type == "run_suspended"]
    assert sus and sus[0].data["input"]["options"] == ["生产", "预发", "本地"]
    assert not [e for e in events if e.type == "error"]

    r2 = asyncio.run(agent.resume(Answer(selections=["预发"])))
    assert r2.stop_reason == "end_turn"
    # 答案回喂进历史（模型可见），且 run_resume 带 answer 载荷（前端盖章）
    fed = model.calls[1]["messages"]
    assert any("用户回答问题" in str(m.content) and "预发" in str(m.content) for m in fed)
    rr = [e for e in events if e.type == "run_resume"]
    assert rr[0].data["decision"] == "answer"
    assert rr[0].data["answer"] == {"selections": ["预发"], "text": "", "skipped": False}


def test_answer_multi_text_and_skipped(tmp_path):
    model = FakeModel([
        ask_call("甲", "乙", "丙", multi=True),
        ask_call("补充说明？", "无"),
        text_response("完成"),
    ])
    agent = mk_agent(model, tmp_path)
    r = asyncio.run(agent.run("任务"))
    assert r.stop_reason == "suspended" and agent.pending_call["question"]
    r = asyncio.run(agent.resume(Answer(selections=["甲", "丙"], text="另外注意超时")))
    assert r.stop_reason == "suspended"          # 连环问答：第二次挂起
    r = asyncio.run(agent.resume(Answer(skipped=True)))
    assert r.stop_reason == "end_turn"
    msgs = str(model.calls[2]["messages"])
    assert "甲、丙" in msgs and "另外注意超时" in msgs
    assert "跳过了问题" in msgs


def test_decision_type_exclusive_no_side_effect(tmp_path):
    """问答现场收 Allow → TypeError 且不消耗现场；审批现场收 Answer 同理。"""
    model = FakeModel([ask_call("A", "B"), text_response("ok")])
    agent = mk_agent(model, tmp_path)
    asyncio.run(agent.run("任务"))
    try:
        asyncio.run(agent.resume(Suspend()))   # 非法类型
        assert False, "应 TypeError"
    except TypeError:
        pass
    assert agent.pending_call and agent.pending_call["question"]   # 现场完好
    r = asyncio.run(agent.resume(Answer(selections=["A"])))
    assert r.stop_reason == "end_turn"

    def hook(t, args):
        return Suspend(reason="审批")
    model2 = FakeModel([
        tool_call_response(("bash", {"command": "echo hi"})),
        text_response("done"),
    ])
    agent2 = mk_agent(model2, tmp_path, permission_hook=hook)
    asyncio.run(agent2.run("任务"))
    assert agent2.pending_call and agent2.pending_call["question"] is False
    try:
        asyncio.run(agent2.resume(Answer(selections=["x"])))
        assert False, "应 TypeError"
    except TypeError:
        pass
    assert agent2.pending_call is not None      # 审批现场同样不被消耗


def test_subagent_and_noninteractive_degraded(tmp_path):
    """TG（D10）：子代理与 interactive=False 环境——ask_user 不进请求工具清单；
    被硬调用时降级为错误回喂，run 不挂起不卡死。"""
    child = mk_agent(FakeModel([text_response("子结论")]), tmp_path)
    child._depth = 1                       # 模拟委派层级（内核测试可用内部态）
    m = FakeModel([ask_call("A", "B"), text_response("自行决策完成")])
    agent = mk_agent(m, tmp_path, interactive=False)
    r = asyncio.run(agent.run("任务"))
    assert r.stop_reason == "end_turn"      # 没有挂起
    names = [t.name for t in m.calls[0]["tools"]]
    assert "ask_user" not in names          # 清单已过滤
    assert "没有可对话的用户" in str(m.calls[1]["messages"])
    # 子代理侧同样过滤
    cm = FakeModel([text_response("ok")])
    ca = mk_agent(cm, tmp_path)
    asyncio.run(ca.run("任务"))
    assert "ask_user" in [t.name for t in cm.calls[0]["tools"]]   # 顶层可见（对照）
    child_model = FakeModel([text_response("done")])
    c2 = mk_agent(child_model, tmp_path)
    c2._depth = 1
    asyncio.run(c2.run("子任务"))
    assert "ask_user" not in [t.name for t in child_model.calls[0]["tools"]]


def test_snapshot_roundtrip_question(tmp_path):
    """跨进程：快照带 question 标记，全新 agent restore 后可 Answer 续跑。"""
    from svtagent import Session

    model = FakeModel([ask_call("红", "蓝"), text_response("选蓝")])
    agent = mk_agent(model, tmp_path)
    asyncio.run(agent.run("配色"))
    snap = agent.suspend_snapshot()
    assert snap["question"] is True and snap["pending_call"]["name"] == "ask_user"

    session = Session.create(tmp_path)
    fresh = mk_agent(FakeModel([text_response("选蓝")]), tmp_path, session=session)
    fresh.restore_from_snapshot(snap)
    assert fresh.pending_call["question"] is True
    r = asyncio.run(fresh.resume(Answer(selections=["蓝"])))
    assert r.stop_reason == "end_turn" and r.text == "选蓝"
    assert Session.resume(session.path).load() == fresh.messages
