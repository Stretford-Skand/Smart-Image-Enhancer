"""
agents/session_demo.py
-----------------------
Demonstrates session management: interruption, resume, and fork.

Usage:
    python agents/session_demo.py --mode start    # new session, interrupts after step 1
    python agents/session_demo.py --mode resume   # continue the interrupted session
    python agents/session_demo.py --mode fork     # branch at the saved point (main unchanged)
    python agents/session_demo.py --mode fork --fork-at 1            # branch right after message 1
    python agents/session_demo.py --mode fork --fork-at-text "step 2" # branch after first match

Session state is stored in:
    agents/session_state.json   -- main session
    agents/session_fork.json    -- forked branch
"""

import sys
import json
import copy
import argparse
from pathlib import Path
from anthropic import Anthropic

sys.stdout.reconfigure(encoding='utf-8')

SESSION_FILE = Path(__file__).parent / "session_state.json"
FORK_FILE    = Path(__file__).parent / "session_fork.json"

client = Anthropic()

TOOLS = [
    {
        "name": "compute_step",
        "description": (
            "Computes one step of a 3-step numerical analysis. "
            "Step 1: doubles the input value. "
            "Step 2: adds 10 to the input value. "
            "Step 3: takes the square root of the input value. "
            "Always call steps in order: 1 first, then 2 with step-1 result, then 3 with step-2 result."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "step":  {"type": "integer", "description": "Step number to execute: 1, 2, or 3"},
                "value": {"type": "number",  "description": "Numeric input for this step"}
            },
            "required": ["step", "value"]
        }
    }
]


def execute_tool(name: str, tool_input: dict) -> str:
    if name == "compute_step":
        step  = tool_input["step"]
        value = tool_input["value"]
        if step == 1:
            result = value * 2
        elif step == 2:
            result = value + 10
        elif step == 3:
            result = round(value ** 0.5, 4)
        else:
            return json.dumps({"error": f"invalid step {step}"})
        return json.dumps({"step": step, "result": result})
    return json.dumps({"error": f"unknown tool {name}"})


def blocks_to_dicts(content) -> list:
    """Convert Anthropic SDK content blocks to plain dicts for JSON storage."""
    result = []
    for block in content:
        if hasattr(block, 'model_dump'):
            result.append(block.model_dump())
        elif isinstance(block, dict):
            result.append(block)
        else:
            result.append({"type": "text", "text": str(block)})
    return result


def save_session(messages: list, label: str = "main") -> None:
    path = SESSION_FILE if label == "main" else FORK_FILE
    with path.open("w", encoding="utf-8") as f:
        json.dump(messages, f, indent=2)
    print(f"[session] Saved {len(messages)} messages to {path.name}")


def load_session(label: str = "main"):
    path = SESSION_FILE if label == "main" else FORK_FILE
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        messages = json.load(f)
    print(f"[session] Loaded {len(messages)} messages from {path.name}")
    return messages


def run_loop(messages: list, interrupt_after: int = None, label: str = "main") -> tuple:
    """
    Run agentic loop until end_turn or planned interruption.
    interrupt_after: save state and exit after this many tool-call rounds (simulates a crash).
    Returns (messages, was_interrupted).
    """
    tool_rounds = 0

    while True:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=512,
            tools=TOOLS,
            messages=messages
        )

        messages.append({"role": "assistant", "content": blocks_to_dicts(response.content)})

        if response.stop_reason == "end_turn":
            for block in response.content:
                if hasattr(block, "text"):
                    print(f"[{label}] Final: {block.text}")
            return messages, False

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    result = execute_tool(block.name, block.input)
                    s = block.input.get('step')
                    v = block.input.get('value')
                    print(f"[{label}] compute_step(step={s}, value={v}) => {result}")
                    tool_results.append({
                        "type":        "tool_result",
                        "tool_use_id": block.id,
                        "content":     result
                    })

            messages.append({"role": "user", "content": tool_results})
            tool_rounds += 1

            if interrupt_after and tool_rounds >= interrupt_after:
                print(f"\n[{label}] *** INTERRUPT: simulating crash after tool round {tool_rounds} ***")
                save_session(messages, label)
                return messages, True
        else:
            # Unexpected stop_reason -- surface it rather than silently looping
            print(f"[{label}] Unexpected stop_reason: {response.stop_reason}")
            break
    return messages, False


def cmd_start():
    """Start a fresh session and interrupt after the first tool call."""
    print("=== START: New session (interrupts after step 1) ===\n")
    messages = [{
        "role":    "user",
        "content": (
            "Run a 3-step analysis on the number 16: "
            "call compute_step for step 1, then step 2 with that result, "
            "then step 3 with that result, then give me a final summary of all three steps."
        )
    }]
    _, interrupted = run_loop(messages, interrupt_after=1)
    if interrupted:
        print("\nTo continue: python agents/session_demo.py --mode resume")


def cmd_resume():
    """Resume the interrupted session -- model sees all prior tool results."""
    print("=== RESUME: Continuing from saved session ===\n")
    messages = load_session("main")
    if messages is None:
        print("No saved session. Run --mode start first.")
        sys.exit(1)

    user_turns      = sum(1 for m in messages if m["role"] == "user")
    assistant_turns = sum(1 for m in messages if m["role"] == "assistant")
    print(f"History: {user_turns} user turn(s), {assistant_turns} assistant turn(s).")
    print("Model sees the step-1 result already in history -- continues from step 2.\n")

    run_loop(messages)
    save_session(messages)


def _has_dangling_tool_use(message: dict) -> bool:
    """True if an assistant message ends with a tool_use that has no tool_result yet."""
    if message["role"] != "assistant":
        return False
    for block in message["content"]:
        block_type = block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
        if block_type == "tool_use":
            return True
    return False


def _message_haystack(message: dict) -> str:
    """Flatten a message's content into a single searchable string."""
    content = message["content"]
    if isinstance(content, str):
        return content
    return json.dumps(content, default=str)


def _find_fork_index_by_text(messages: list, text: str) -> int:
    """
    Return the 1-based message count up to and including the first message whose
    content contains `text` (case-insensitive substring match).
    """
    needle = text.lower()
    for i, message in enumerate(messages, start=1):
        if needle in _message_haystack(message).lower():
            return i
    raise ValueError(f"No message contains the text {text!r}")


def cmd_fork(fork_at: int = None, fork_at_text: str = None):
    """
    Fork the saved session, diverging without touching main.

    fork_at:      1-based message index -- keep messages[:fork_at]
    fork_at_text: fork after the first message containing this text (resolved to an index)
    Neither given -> fork at the full saved session (old default behaviour).
    """
    print("=== FORK: Branching from saved session ===\n")
    main_messages = load_session("main")
    if main_messages is None:
        print("No saved session. Run --mode start first.")
        sys.exit(1)

    if fork_at is not None and fork_at_text is not None:
        print("Pass only one of --fork-at or --fork-at-text, not both.")
        sys.exit(1)

    if fork_at_text is not None:
        try:
            fork_at = _find_fork_index_by_text(main_messages, fork_at_text)
            print(f"Matched {fork_at_text!r} at message {fork_at}/{len(main_messages)}.")
        except ValueError as e:
            print(str(e))
            sys.exit(1)

    if fork_at is None:
        branch_point = main_messages
    else:
        if not (1 <= fork_at <= len(main_messages)):
            print(f"--fork-at must be between 1 and {len(main_messages)} "
                  f"(saved session has {len(main_messages)} messages).")
            sys.exit(1)
        branch_point = main_messages[:fork_at]
        if _has_dangling_tool_use(branch_point[-1]):
            print(f"Fork point {fork_at} cuts right after a tool call with no tool_result yet -- "
                  f"that message list can't be resent as-is. Try index {fork_at + 1} "
                  f"(includes the matching tool_result) or an earlier point.")
            sys.exit(1)

    # Deep copy is the fork -- shares no references with main
    fork_messages = copy.deepcopy(branch_point)
    print(f"Fork point: {len(fork_messages)} / {len(main_messages)} messages "
          f"(identical to main up to this point).\n")

    # Diverge: inject a different instruction into the fork branch
    fork_messages.append({
        "role":    "user",
        "content": (
            "For the remaining steps, multiply each result by 100 before passing it "
            "to the next step. Then summarise."
        )
    })

    print("Running fork (different instruction) -- main session is NOT modified...\n")
    run_loop(fork_messages, label="fork")
    save_session(fork_messages, "fork")

    main_reloaded = load_session("main")
    print(f"\nMain session: {len(main_reloaded)} messages (unchanged)")
    print(f"Fork session: {len(fork_messages)} messages (diverged)")


def main():
    parser = argparse.ArgumentParser(description="Session management demo -- CCA exam prep")
    parser.add_argument(
        "--mode",
        choices=["start", "resume", "fork"],
        default="start",
        help="start=new session  resume=continue  fork=branch without touching main"
    )
    parser.add_argument(
        "--fork-at",
        type=int,
        default=None,
        help="(--mode fork) Fork after the Nth saved message (1-based), instead of the full session."
    )
    parser.add_argument(
        "--fork-at-text",
        type=str,
        default=None,
        help="(--mode fork) Fork after the first saved message containing this text."
    )
    args = parser.parse_args()

    if args.mode == "fork":
        cmd_fork(fork_at=args.fork_at, fork_at_text=args.fork_at_text)
    else:
        {"start": cmd_start, "resume": cmd_resume}[args.mode]()


if __name__ == "__main__":
    main()
