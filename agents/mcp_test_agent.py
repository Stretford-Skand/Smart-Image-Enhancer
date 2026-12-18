"""
agents/mcp_test_agent.py
-------------------------
Day 9 -- Test client for agents/mcp_server.py.

Connects over stdio, calls all five tools (get_psnr, get_ssim,
get_training_status, suggest_hyperparams, get_recent_history), and prints
each result -- including the structured error responses (isError,
errorCategory, isRetryable, context) when a tool fails.

Run with: python agents/mcp_test_agent.py
"""

import asyncio
import json
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def call_tool(session: ClientSession, name: str, arguments: dict) -> dict:
    result = await session.call_tool(name, arguments)
    return json.loads(result.content[0].text)


def print_result(tool_name: str, arguments: dict, result: dict) -> None:
    print(f"\n--- {tool_name}({arguments}) ---")
    if result.get("isError"):
        print(
            f"ERROR [{result['errorCategory']}] "
            f"isRetryable={result['isRetryable']}: {result['context']}"
        )
    else:
        print(f"OK: {result}")


async def main():
    server_script = Path(__file__).parent / "mcp_server.py"
    params = StdioServerParameters(command="python", args=[str(server_script)])

    data_dir  = Path(__file__).parent.parent / "data" / "train"
    low_path  = str((data_dir / "low"  / "0000.png").resolve())
    high_path = str((data_dir / "high" / "0000.png").resolve())

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            calls = [
                ("get_psnr", {"low_path": low_path, "high_path": high_path}),
                ("get_ssim", {"low_path": low_path, "high_path": high_path}),
                ("get_training_status", {}),
                ("suggest_hyperparams", {}),
                ("get_recent_history", {"n": 5}),
                # deliberate error: missing files -- exercises errorCategory='not_found'
                ("get_psnr", {"low_path": "does_not_exist_low.png", "high_path": "does_not_exist_high.png"}),
                # deliberate error: invalid n -- exercises errorCategory='invalid_input'
                ("get_recent_history", {"n": 0}),
            ]

            for tool_name, arguments in calls:
                result = await call_tool(session, tool_name, arguments)
                print_result(tool_name, arguments, result)


if __name__ == "__main__":
    asyncio.run(main())
