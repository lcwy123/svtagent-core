"""按 README 配置四项 SVTAGENT_* 环境变量，再运行 python examples/quickstart.py。"""
import asyncio

from svtagent import Agent, create_model


async def main() -> None:
    try:
        model = create_model()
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
