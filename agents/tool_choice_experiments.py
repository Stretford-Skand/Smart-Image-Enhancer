"""
agents/tool_choice_experiments.py
-----------------------------------
Day 17 Part 2 -- tool_choice: "auto" vs "any" vs a forced single tool
(deferred from Week 2's Domain 2 Task 2.3).

Three single-shot calls against the same 5 tools from mcp_server.py
(get_psnr, get_ssim, get_training_status, suggest_hyperparams,
get_recent_history), varying only tool_choice, to make the difference
between "guarantees a tool is called" and "guarantees which tool" directly
observable:

1. Forced   {"type": "tool", "name": "get_psnr"} on an irrelevant prompt
            -- confirm get_psnr fires regardless of the question asked.
2. "any"                                          on the same prompt
            -- confirm a tool still fires, but Claude picks which one.
3. "auto"   on a prompt that needs no tool
            -- confirm a plain-text reply is possible, no tool call at all.

Single-shot like quality_reporter.py, not a loop: we only need to inspect
what comes back, never execute a tool or send a result back to Claude.

Run with: python agents/tool_choice_experiments.py
"""

import asyncio
import sys
from pathlib import Path

import anthropic
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

sys.stdout.reconfigure(encoding='utf-8')  # Windows: force UTF-8 before any print output

client = anthropic.Anthropic()


def mcp_tool_to_anthropic(tool) -> dict:
    """Convert an MCP Tool object (.name, .description, .inputSchema) into
    the {name, description, input_schema} shape the Anthropic API expects."""
    return {
        "name":         tool.name,
        "description":  tool.description,
        "input_schema": tool.inputSchema,
    }


# ==============================================================================
# Single forced/unforced call -- no loop, no execute_tool. We only need to
# see what Claude decided to do, not carry a conversation forward.
# ==============================================================================

def run_single_call(label: str, tools: list, prompt: str, tool_choice: dict) -> None:
    print(f"\n{'=' * 60}")
    print(f"{label}  --  tool_choice={tool_choice}")
    print(f"Prompt: {prompt!r}")
    print("-" * 60)

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1024,
        tools=tools,
        tool_choice=tool_choice,
        messages=[{"role": "user", "content": prompt}],
    )

    print(f"stop_reason = '{response.stop_reason}'")

    tool_calls = [block for block in response.content if block.type == "tool_use"]
    if tool_calls:
        for block in tool_calls:
            print(f"Tool called: {block.name}({block.input})")
    else:
        text = next((block.text for block in response.content if hasattr(block, "text")), "(no text)")
        print(f"Text reply: {text}")


# ==============================================================================
# Entry point
# ==============================================================================

async def main():
    server_script = Path(__file__).parent / "mcp_server.py"
    params = StdioServerParameters(command="python", args=[str(server_script)])

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            listed = await session.list_tools()
            tools = [mcp_tool_to_anthropic(t) for t in listed.tools]
            print(f"Tools available: {[t['name'] for t in tools]}")

    # Claude is only called after the MCP session closes -- these are plain
    # Anthropic API calls, the MCP tools are just borrowed for their schemas.
    irrelevant_prompt = "What's the weather like today?"
    no_tool_prompt    = "In one sentence, what does PSNR measure, conceptually?"

    run_single_call(
        "Test 1: FORCED (get_psnr)",
        tools, irrelevant_prompt,
        {"type": "tool", "name": "get_psnr"},
    )

    run_single_call(
        "Test 2: ANY",
        tools, irrelevant_prompt,
        {"type": "any"},
    )

    run_single_call(
        "Test 3: AUTO (no tool needed)",
        tools, no_tool_prompt,
        {"type": "auto"},
    )


if __name__ == "__main__":
    asyncio.run(main())
