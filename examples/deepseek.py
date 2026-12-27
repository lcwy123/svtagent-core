"""显式传入协议、地址和模型名称。运行前设置 SVTAGENT_API_KEY，调用可能计费。"""
import asyncio

from svtagent import Agent, create_model


async def main() -> None:
    try:
        model = create_model(
            api="responses",
            base_url="https://api.deepseek.com",
            model="deepseek-flash",
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    agent = Agent(model, tools=[], skills_dirs=[])
    try:
        result = await agent.run("请仅回复 OK")
        print(result.text, result.usage)
    finally:
        await agent.close()


if __name__ == "__main__":
    asyncio.run(main())
