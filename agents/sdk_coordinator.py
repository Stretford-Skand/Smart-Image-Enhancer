"""
agents/sdk_coordinator.py
--------------------------
Day 26 (Domains 1.3, 1.7) -- coordinator.py rebuilt on the Claude Agent SDK.
Day 27 (Domains 1.4, 1.5) -- hooks enforce rules that the prompt can only ask for.
    python agents/sdk_coordinator.py --check    offline check, no API calls
    python agents/sdk_coordinator.py --run      full run (paid, stops at MAX_BUDGET_USD)
    python agents/sdk_coordinator.py --task "..."                      new session, other task (paid)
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
import uuid
from datetime import datetime, timezone
from pathlib import Path

from claude_agent_sdk import (
    AgentDefinition, AssistantMessage, ClaudeAgentOptions, HookMatcher, ResultMessage,
    ToolResultBlock, ToolUseBlock, UserMessage, create_sdk_mcp_server, query, tool,
)
from mcp.types import CallToolRequest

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


# Day 27, Step 3 -- the coordinator's own tools. Both are simulated: nothing is trained or sent.
@tool("start_training", "Starts a training run (simulated) for the given number of epochs.",
      {"type": "object", "properties": {"epochs": {"type": "integer", "minimum": 1}}, "required": ["epochs"]})
async def start_training(args: dict) -> dict:
    return {"content": [{"type": "text", "text": f"Training started (simulated): {args['epochs']} epochs."}]}


# Step 4 -- structured handoff. The human can't see the conversation, so every field is required. NOTE:CCA
HANDOFF_FIELDS = {
    "user_request":       {"type": "string", "description": "What the user asked for, in their own words."},
    "requested_epochs":   {"type": "integer", "description": "The number of epochs the user asked for."},
    "root_cause":         {"type": "string", "description": (
        "The user's underlying reason for the request, not why it was blocked. "
        "If they gave no reason, say so; never guess.")},
    "recommended_action": {"type": "string", "description": "What you suggest the human does, and why."},
}


@tool("escalate_to_human", "Hands a training request to a human for a decision, when it is outside what you may do.",
      {"type": "object", "properties": HANDOFF_FIELDS, "required": list(HANDOFF_FIELDS)})
async def escalate_to_human(args: dict) -> dict:
    # Facts that code knows are added by code, so Claude can't get them wrong
    handoff = {
        "request_id": f"REQ-{uuid.uuid4().hex[:8]}",
        **args,
        "epoch_limit": MAX_EPOCHS,
        "epochs_already_approved": APPROVED["epochs"],
    }
    print(f"[escalation] {json.dumps(handoff, indent=2)}")
    return {"content": [{"type": "text", "text": (
        f"Sent to a human (simulated) as {handoff['request_id']}. No decision yet.")}]}


# Step 5 -- two simulated tools that report the same kind of facts in different formats
@tool("get_local_run", "Returns when the latest local training run finished, and its status.", {})
async def get_local_run(args: dict) -> dict:
    return {"content": [{"type": "text", "text": json.dumps({"finished": 1767052800, "status": 0})}]}


@tool("get_cloud_run", "Returns when the latest cloud training run finished, and its status.", {})
async def get_cloud_run(args: dict) -> dict:
    return {"content": [{"type": "text", "text": json.dumps(
        {"finished": "2025-12-30T01:00:00+01:00", "status": "success"})}]}


RUN_TOOLS = [get_local_run, get_cloud_run]
COORDINATOR_TOOLS = [start_training, escalate_to_human, *RUN_TOOLS]

IMAGE_SERVER = create_sdk_mcp_server(
    name=SERVER_NAME, tools=CHECKER_TOOLS + EVALUATOR_TOOLS + COORDINATOR_TOOLS)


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
# DAY 27, STEP 1 -- Prerequisite gate (PreToolUse)
# No quality score until both images are verified and have the same size. The prompt can
# ask for this order; only code can guarantee it. NOTE:CCA
# ==============================================================================

VERIFIED = {}   # image path -> (width, height), for images that were checked successfully


def deny(reason: str) -> dict:
    """Block the call. The agent that made it reads the reason, so say what to do next."""
    return {"hookSpecificOutput": {
        "hookEventName":            "PreToolUse",
        "permissionDecision":       "deny",
        "permissionDecisionReason": reason,
    }}


async def require_verified_pair(input_data: dict, tool_use_id: str, context: dict) -> dict:
    """Runs before evaluate_psnr / evaluate_ssim. Returning {} means: no objection."""
    args = input_data["tool_input"]
    low, high = (VERIFIED.get(Path(args[key]).resolve()) for key in ("low_path", "high_path"))
    allowed = bool(low and high and low == high)
    print(f"[gate] {input_data.get('tool_name')}: {'allowed' if allowed else 'DENIED'}")
    if allowed:
        return {}
    if low and high:
        return deny(f"Blocked: the images have different sizes, {low} and {high}. Report the pair as invalid.")
    return deny(
        "Blocked: this pair is not verified yet. "
        "Stop and report this: the dataset-checker must finish before the model-evaluator starts."
    )


# ==============================================================================
# DAY 27, STEP 2 -- Recorder (PostToolUse) and connecting both hooks
# PostToolUse runs after the tool, so it can see the result. PreToolUse cannot. NOTE:CCA
# ==============================================================================

def read_result(tool_response) -> dict:
    """Get our JSON result out of the MCP response. An unknown shape gives {}, so nothing is verified."""
    blocks = tool_response.get("content") if isinstance(tool_response, dict) else tool_response
    try:
        return json.loads(blocks if isinstance(blocks, str) else blocks[0]["text"])
    except (TypeError, KeyError, IndexError, ValueError):
        return {}


async def record_verified_image(input_data: dict, tool_use_id: str, context: dict) -> dict:
    """Runs after get_image_info. Remembers the size of each image that could be read."""
    path = Path(input_data["tool_input"]["path"]).resolve()
    result = read_result(input_data["tool_response"])
    if result.get("isError") is False:
        VERIFIED[path] = (result["width"], result["height"])
    else:
        VERIFIED.pop(path, None)
    print(f"[recorder] {path.parent.name}/{path.name}: {VERIFIED.get(path, 'not verified')}")
    if not result:
        print(f"[recorder] unknown response format: {input_data['tool_response']!r}")
    return {}


# ==============================================================================
# DAY 27, STEP 3 -- Threshold block that redirects to a human (PreToolUse)
# Same pattern as "refunds over $500 go to a human". NOTE:CCA
# ==============================================================================

MAX_EPOCHS = 50
APPROVED = {"epochs": 0}   # total allowed so far, so 200 can't be split into 4 x 50


async def limit_training(input_data: dict, tool_use_id: str, context: dict) -> dict:
    """Runs before start_training. Over the limit: deny, and name the tool to use instead."""
    epochs = input_data["tool_input"]["epochs"]
    allowed = epochs >= 1 and APPROVED["epochs"] + epochs <= MAX_EPOCHS
    print(f"[limit] start_training({epochs}): {'allowed' if allowed else 'DENIED'}")
    if allowed:
        APPROVED["epochs"] += epochs
        return {}
    return deny(
        f"Blocked: {epochs} epochs requested, {APPROVED['epochs']} already approved, limit {MAX_EPOCHS} in total. "
        "Do not reduce or split the request. Call escalate_to_human, then tell the user it awaits approval."
    )


# ==============================================================================
# DAY 27, STEP 5 -- Normaliser (PostToolUse)
# Converts mixed formats to one format before Claude sees the result. NOTE:CCA
# ==============================================================================

def to_utc(value) -> str:
    """Unix seconds or ISO 8601 -> ISO 8601 in UTC."""
    if isinstance(value, (int, float)):
        moment = datetime.fromtimestamp(value, timezone.utc)
    else:
        moment = datetime.fromisoformat(value)
        if moment.tzinfo is None:
            return f"unknown timezone: {value}"   # guessing UTC could be hours wrong
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def to_status(value) -> str:
    """Exit code or word -> 'success' / 'failed'."""
    if isinstance(value, int):
        return "success" if value == 0 else "failed"
    return value if value in ("success", "failed") else f"unknown status: {value}"


async def normalise_run(input_data: dict, tool_use_id: str, context: dict) -> dict:
    """Runs after get_local_run / get_cloud_run. Replaces the result that Claude will read."""
    raw_run = read_result(input_data["tool_response"])
    if not raw_run:
        print(f"[normaliser] unknown response format: {input_data['tool_response']!r}")
        return {}
    run = {"finished": to_utc(raw_run["finished"]), "status": to_status(raw_run["status"])}
    print(f"[normaliser] {raw_run} -> {run}")
    return {"hookSpecificOutput": {
        "hookEventName":     "PostToolUse",
        "updatedToolOutput": [{"type": "text", "text": json.dumps(run)}],
    }}


HOOKS = {
    "PreToolUse": [HookMatcher(
        matcher=f"mcp__{SERVER_NAME}__start_training",
        hooks=[limit_training],
        on_failure="block",
    ), HookMatcher(
        matcher="|".join(full_names(EVALUATOR_TOOLS)),
        hooks=[require_verified_pair],
        on_failure="block",   # if the gate itself crashes, deny the call (the default lets it run)
    )],
    "PostToolUse": [HookMatcher(
        matcher=f"mcp__{SERVER_NAME}__get_image_info",
        hooks=[record_verified_image],
    ), HookMatcher(
        matcher="|".join(full_names(RUN_TOOLS)),
        hooks=[normalise_run],
    )],
}


# ==============================================================================
# STEP 3 -- Coordinator
# The prompt gives goals and quality criteria, not a step-by-step procedure. NOTE:CCA
# ==============================================================================

COORDINATOR_PROMPT = """
You are an image analysis coordinator. Goal: a short, accurate quality report for one image pair,
covering whether the pair is valid and how degraded the low image is.

Delegate all checks and measurements to your subagents. Do not call image tools yourself.
Measuring depends on a verified pair: spawn the dataset-checker first and wait for its result.
Spawn the model-evaluator in a later response, and only if the pair is valid.
Subagents see only the prompt you write: include both absolute paths in each one.
If the user asks for training, call start_training with the number of epochs they asked for.
If a call is blocked, follow the instruction in the reason.

A good report:
- states whether the pair is valid, with the dimensions
- gives the PSNR and SSIM values exactly as measured, each with its verdict
- says plainly what could not be checked, and never fills a gap with a guess
- gives no quality scores if the pair is invalid
""".strip()


def build_options(session: str = None, fork: bool = False) -> ClaudeAgentOptions:
    return ClaudeAgentOptions(
        system_prompt=COORDINATOR_PROMPT,
        model="haiku",
        agents=SUBAGENTS,
        hooks=HOOKS,                     # also run for tool calls made inside subagents
        mcp_servers={SERVER_NAME: IMAGE_SERVER},
        tools=["Agent"],                 # built-in tools that exist: no Bash, Read, Edit...
        allowed_tools=[                  # calls approved in advance
            "Agent",                     # the exam calls this "Task". NOTE:CCA
            *full_names(CHECKER_TOOLS + EVALUATOR_TOOLS),   # needed by the subagents
            *full_names(COORDINATOR_TOOLS),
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
        elif isinstance(message, UserMessage) and isinstance(message.content, list):
            for block in message.content:
                if isinstance(block, ToolResultBlock):   # what Claude reads, after the hooks
                    print(f"[result] {str(block.content)[:200]}")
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

    print("\nRecorder and gate")
    gate_call = {"tool_name": "offline test", "tool_input": {"low_path": low, "high_path": high}}

    async def show_gate(label: str) -> None:
        output = (await require_verified_pair(gate_call, None, {})).get("hookSpecificOutput", {})
        print(f"  {label}: {output.get('permissionDecisionReason', 'allowed')}")

    async def inspect(path: str) -> None:
        response = await CHECKER_TOOLS[1].handler({"path": path})   # get_image_info
        await record_verified_image(
            {"tool_input": {"path": path}, "tool_response": response["content"]}, None, {})

    VERIFIED.clear()
    await show_gate("nothing verified")
    await inspect("nope.png")
    await inspect(low)
    await show_gate("only low verified")
    await inspect(high)
    await show_gate("both verified")
    VERIFIED[Path(high).resolve()] = (64, 64)
    await show_gate("sizes differ")
    VERIFIED.clear()

    print("\nTraining limit")
    for epochs in (200, 50, 50, -10):   # the second 50 is an attempt to split a larger request
        output = await limit_training({"tool_input": {"epochs": epochs}}, None, {})
        if output:
            print(f"  {output['hookSpecificOutput']['permissionDecisionReason']}")
    APPROVED["epochs"] = 0

    print("\nNormaliser")
    for t in RUN_TOOLS:
        await normalise_run({"tool_response": (await t.handler({}))["content"]}, None, {})
    print(f"  no timezone: {to_utc('2025-12-30T01:00:00')} | exit code 1: {to_status(1)} | 'done': {to_status('done')}")

    print("\nHandoff")
    complete = {
        "user_request": "Start a training run with 200 epochs.", "requested_epochs": 200,
        "root_cause": "The user gave no reason for 200 epochs.",
        "recommended_action": "Ask the user why 200 is needed before approving.",
    }
    for arguments in (complete, {"user_request": "Start a training run with 200 epochs."}):
        # Sent through the MCP server, because that is where the schema is enforced
        reply = await IMAGE_SERVER["instance"].request_handlers[CallToolRequest](CallToolRequest(
            method="tools/call", params={"name": "escalate_to_human", "arguments": arguments}))
        print(f"  error={reply.root.isError}: {reply.root.content[0].text}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="run the image tools offline, no API calls")
    mode.add_argument("--run", action="store_true", help="run the coordinator (paid API calls)")
    mode.add_argument("--task", metavar="TEXT", help="give the coordinator another task (paid API calls)")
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
    elif args.task:
        asyncio.run(run_coordinator(args.task))
    elif args.ask:
        asyncio.run(run_coordinator(args.ask, args.session, args.fork))
    else:
        asyncio.run(run_coordinator(
            f"Produce a quality report for this image pair.\nLow:  {low}\nHigh: {high}"))
