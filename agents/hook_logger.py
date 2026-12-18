"""
agents/hook_logger.py
---------------------
PostToolUse hook -- appends a log line to agents/tool_call_log.txt.

Registered in .claude/settings.json. Claude Code runs this script after
every tool call in a session. Data arrives as JSON on stdin.

CCA exam point: hooks are harness-level enforcement. They run OUTSIDE the
model and outside the agentic loop -- the model cannot observe or bypass them.
This is what makes hooks deterministic, unlike system prompt instructions.

SCOPE NOTE: This hook fires for Claude Code's own tool calls (Bash, Read,
Edit, etc.). It does NOT fire for API-level tool calls made by a standalone
Python script like coordinator.py -- those are application-level, not
harness-level.
"""

import sys
import json
from datetime import datetime
from pathlib import Path

LOG_PATH = Path(__file__).parent / "tool_call_log.txt"


def main():
    raw = sys.stdin.read().strip()
    if not raw:
        return

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {"tool_name": "unknown", "raw": raw[:120]}

    tool_name = data.get("tool_name", "unknown")
    tool_input = data.get("tool_input", {})
    truncated  = str(tool_input)[:80].replace("\n", " ")
    timestamp  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {tool_name} -- {truncated}\n")


if __name__ == "__main__":
    main()
