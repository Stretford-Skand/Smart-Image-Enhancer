"""
agents/sdk_coordinator.py
--------------------------
Day 26 (Domains 1.3, 1.7) -- coordinator.py rebuilt on the Claude Agent SDK.
    python agents/sdk_coordinator.py --check    offline check, no API calls
    python agents/sdk_coordinator.py --run      full run (paid, stops at MAX_BUDGET_USD)
    python agents/sdk_coordinator.py --ask "..." --session ID          resume a session (paid)
    python agents/sdk_coordinator.py --ask "..." --session ID --fork   branch from it (paid)
Run it from the same folder each time: sessions are saved per working directory.

The image functions, tool schemas and subagent prompts are imported from
coordinator.py, so this file shows only what the Agent SDK changes.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from claude_agent_sdk import (
    AgentDefinition, AssistantMessage, ClaudeAgentOptions, ResultMessage, ToolUseBlock,
    create_sdk_mcp_server, query, tool,
)

sys.path.insert(0, str(Path(__file__).parent.parent))
from agents import coordinator as raw  # noqa: E402 -- needs the sys.path line above

SERVER_NAME = "images"
MAX_BUDGET_USD = 0.25


# ==============================================================================
# STEP 2a -- Image tools, served by an in-process MCP server
# ==============================================================================

# Comments: Raj
# We define a MCP tool here with @tool decorator.
# handler is a common term for the function that implements the tool's behavior.
# handler can be renamed to anything, but it must be async and take a single dict argument.
# fn is passed from coordinator.py and is the actual function that implements the tool's behavior. It takes keyword arguments and returns a dict of results.

def make_sdk_tool(spec: dict, fn):
    """Wrap one coordinator.py function as an Agent SDK tool."""
    @tool(spec["name"], spec["description"], spec["input_schema"])
    async def handler(args: dict) -> dict:
        result = fn(**args)
        return {
            "content":  [{"type": "text", "text": json.dumps(result)}],
            "is_error": result["isError"],
        }
    return handler


CHECKER_TOOLS = [
    make_sdk_tool(tool_spec, getattr(raw, f"_{tool_spec['name']}")) for tool_spec in raw.DATASET_CHECKER_TOOLS
]
EVALUATOR_TOOLS = [
    make_sdk_tool(tool_spec, getattr(raw, f"_{tool_spec['name']}")) for tool_spec in raw.MODEL_EVALUATOR_TOOLS
]

IMAGE_SERVER = create_sdk_mcp_server(name=SERVER_NAME, tools=CHECKER_TOOLS + EVALUATOR_TOOLS)


def full_names(tools: list) -> list:
    """Claude sees MCP tools as mcp__<server>__<tool>, so tool lists must use that name."""
    return [f"mcp__{SERVER_NAME}__{t.name}" for t in tools]


# ==============================================================================
# STEP 2b -- Subagent definitions
# description = when the coordinator should use it (the coordinator reads this)
# prompt      = the subagent's own system prompt
# tools       = the ONLY tools it may use. NOTE:CCA
# ==============================================================================

SUBAGENTS = {
    "dataset-checker": AgentDefinition(
        description=(
            "Checks that a low/high image pair exists, is readable and has matching dimensions. "
            "Does not measure quality. Needs both absolute image paths in its prompt."
        ),
        prompt=raw.DATASET_CHECKER_SYSTEM,
        tools=full_names(CHECKER_TOOLS),
        model="haiku",
        background=False,   # the coordinator waits for the result
    ),
    "model-evaluator": AgentDefinition(
        description=(
            "Measures PSNR and SSIM between a low and a high quality image and gives a verdict. "
            "Does not check that the files are valid. Needs both absolute image paths in its prompt."
        ),
        prompt=raw.MODEL_EVALUATOR_SYSTEM,
        tools=full_names(EVALUATOR_TOOLS),
        model="haiku",
        background=False,   # the coordinator waits for the result
    ),
}


# ==============================================================================
# STEP 3 -- Coordinator
# The prompt gives goals and quality criteria, not a step-by-step procedure. NOTE:CCA
# ==============================================================================

COORDINATOR_PROMPT = """
You are an image analysis coordinator. Goal: a short, accurate quality report for one image pair,
covering whether the pair is valid and how degraded the low image is.

Delegate all checks and measurements to your subagents. Do not call image tools yourself.
The two subagents do not need each other's results, so spawn both in the same response.
Subagents see only the prompt you write: include both absolute paths in each one.

A good report:
- states whether the pair is valid, with the dimensions
- gives the PSNR and SSIM values exactly as measured, each with its verdict
- says plainly what could not be checked, and never fills a gap with a guess
- discards the quality scores if the pair turns out to be invalid
""".strip()


def build_options(session: str = None, fork: bool = False) -> ClaudeAgentOptions:
    return ClaudeAgentOptions(
        system_prompt=COORDINATOR_PROMPT,
        model="haiku",
        agents=SUBAGENTS,
        mcp_servers={SERVER_NAME: IMAGE_SERVER},
        tools=["Agent"],                 # built-in tools that exist: no Bash, Read, Edit...
        allowed_tools=[                  # calls approved in advance
            "Agent",                     # the exam calls this "Task". NOTE:CCA
            *full_names(CHECKER_TOOLS + EVALUATOR_TOOLS),   # needed by the subagents
        ],
        permission_mode="dontAsk",       # anything not approved above is denied
        setting_sources=[],              # don't load this project's CLAUDE.md, hooks or settings
        # setting_sources=[] does not cover Claude Code's auto-memory, so switch it off separately
        env={"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"},
        strict_mcp_config=True,          # only our image server, not the ones in .mcp.json
        max_turns=10,
        max_budget_usd=MAX_BUDGET_USD,
        resume=session,                  # Step 4: load this session's history (None = new session)
        fork_session=fork,               # Step 4: continue in a copy, leave the original unchanged
    )


async def run_coordinator(prompt: str, session: str = None, fork: bool = False) -> None:
    async for message in query(prompt=prompt, options=build_options(session, fork)):
        if isinstance(message, AssistantMessage):
            who = "subagent" if message.parent_tool_use_id else "coordinator"
            for block in message.content:
                if isinstance(block, ToolUseBlock):
                    # Two Agent calls with the same message id = spawned in parallel
                    print(f"[{who}] message {message.message_id}: {block.name}({block.input})")
        elif isinstance(message, ResultMessage):
            print(f"\n{message.subtype} | session {message.session_id} | "
                  f"cost ${message.total_cost_usd or 0:.4f}\n")
            print(message.result or message.errors)


# ==============================================================================
# OFFLINE CHECK -- runs the tools directly, without Claude
# ==============================================================================

async def check(low: str, high: str) -> None:
    for name, agent in SUBAGENTS.items():
        print(f"\n{name}\n  tools: {agent.tools}")

    options = build_options()
    print(f"\ncoordinator\n  tools: {options.tools}\n  allowed_tools: {options.allowed_tools}")

    print("\nTool results")
    for t in CHECKER_TOOLS:
        print(f"  {t.name}: {await t.handler({'path': low})}")
    for t in EVALUATOR_TOOLS:
        print(f"  {t.name}: {await t.handler({'low_path': low, 'high_path': high})}")
    print(f"  missing file: {await CHECKER_TOOLS[0].handler({'path': 'nope.png'})}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="run the image tools offline, no API calls")
    mode.add_argument("--run", action="store_true", help="run the coordinator (paid API calls)")
    mode.add_argument("--ask", metavar="QUESTION", help="continue a saved session (paid API calls)")
    parser.add_argument("--session", metavar="ID", help="session id printed by an earlier run")
    parser.add_argument("--fork", action="store_true", help="branch from --session")
    args = parser.parse_args()
    if bool(args.ask) != bool(args.session) or (args.fork and not args.session):
        parser.error("--ask and --session go together, and --fork needs both")

    data_dir = Path(__file__).parent.parent / "data" / "train"
    low, high = (str((data_dir / side / "0000.png").resolve()) for side in ("low", "high"))
    if args.check:
        asyncio.run(check(low, high))
    elif args.ask:
        asyncio.run(run_coordinator(args.ask, args.session, args.fork))
    else:
        asyncio.run(run_coordinator(
            f"Produce a quality report for this image pair.\nLow:  {low}\nHigh: {high}"))
