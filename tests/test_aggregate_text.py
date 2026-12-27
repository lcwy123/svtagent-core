"""非流式正文聚合补发（闭环 P2-3，外部反馈延伸）：适配器不回调 on_delta 时，
此前内核不发任何 text 事件——前端直播区空白，只能靠历史回放。补发形态与
thinking 聚合（既有行为）完全同构：流式态不重复补，非流式态补一条聚合 text。"""
import asyncio

from svtagent import Agent, FakeModel, text_response, tool_call_response


def _collect(agent):
    kinds, texts = [], []
    agent.on("*", lambda e: kinds.append(e.type))
    agent.on("text", lambda e: texts.append(e.data["text"]))
    return kinds, texts


def test_aggregate_text_emitted_when_not_streamed(tmp_path):
    model = FakeModel([text_response("你好，世界")])
    agent = Agent(model, [], workdir=tmp_path, permission_mode="allow_all")
    kinds, texts = _collect(agent)
    result = asyncio.run(agent.run("hi"))

    assert result.text == "你好，世界"
    assert "text_delta" not in kinds      # 非流式：无增量（现状即如此）
    assert texts == ["你好，世界"]         # 补发聚合正文（本批新增）
    assert "text" in kinds


def test_no_aggregate_when_streamed(tmp_path):
    model = FakeModel([text_response("流式内容")], stream_text=True)
    agent = Agent(model, [], workdir=tmp_path, permission_mode="allow_all")
    kinds, texts = _collect(agent)
    asyncio.run(agent.run("hi"))

    assert "text_delta" in kinds          # 流式态：delta 已在
    assert texts == []                    # 绝不重复补聚合


def test_no_aggregate_for_tool_only_turn(tmp_path):
    """工具轮无正文 → 不补发空 text 事件；最终文本轮正常补。"""
    model = FakeModel([
        tool_call_response(("bash", {"command": "echo x"})),
        text_response("完成"),
    ])
    agent = Agent(model, [], workdir=tmp_path, permission_mode="allow_all")
    kinds, texts = _collect(agent)
    asyncio.run(agent.run("跑个命令"))

    assert texts == ["完成"]              # 只有文本轮补一条
    assert kinds.count("text") == 1


def test_aggregate_text_multiturn_order(tmp_path):
    """多轮：聚合 text 出现在各自 turn 内、run_end 之前（顺序可依赖）。"""
    model = FakeModel([
        tool_call_response(("bash", {"command": "ls"})),
        text_response("中间说明"),
    ])

    async def two_runs():
        agent = Agent(model, [], workdir=tmp_path, permission_mode="allow_all")
        seq1, t1 = [], []
        agent.on("*", lambda e: seq1.append(e.type))
        agent.on("text", lambda e: t1.append(e.data["text"]))
        await agent.run("一")
        return seq1, t1

    seq, texts = asyncio.run(two_runs())
    assert texts == ["中间说明"]
    assert seq.index("text") < seq.index("run_end")
