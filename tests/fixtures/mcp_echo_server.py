"""MCP 测试服务器（stdio）：两个小工具，供 test_mcp.py 通过官方 SDK 全链路测试。

    python tests/fixtures/mcp_echo_server.py

兼容 mcp 1.x（FastMCP）与 2.x（MCPServer）。
"""
from mcp import server

if hasattr(server, "MCPServer"):
    mcp = server.MCPServer("echo-server")
elif hasattr(server, "FastMCP"):
    mcp = server.FastMCP("echo-server")
else:
    raise ImportError("当前 MCP SDK 未提供 MCPServer 或 FastMCP")


@mcp.tool()
def echo(text: str) -> str:
    """原样返回文本。"""
    return f"echo: {text}"


@mcp.tool()
def add(a: int, b: int) -> int:
    """两数相加。"""
    return a + b


@mcp.tool()
def die() -> str:
    """立即终止 server 进程（连接健壮性测试用）。"""
    import os

    os._exit(1)
    return "(不可达)"


if __name__ == "__main__":
    mcp.run()
