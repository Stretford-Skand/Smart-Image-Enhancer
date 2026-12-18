"""
agents/hook_instructions_logger.py
----------------------------------
InstructionsLoaded hook -- appends a log line to agents/instructions_loaded_log.txt.

Registered in .claude/settings.json. Claude Code runs this script every time a
CLAUDE.md or .claude/rules/*.md file is loaded into context. Data arrives as
JSON on stdin.

load_reason values:
    session_start    -- eagerly loaded at launch
    nested_traversal -- subdirectory CLAUDE.md, loaded when Claude touches that dir
    path_glob_match  -- rule with `paths:` frontmatter whose glob matched a file
    include          -- pulled in through an @import
    compact          -- re-loaded after /compact

CCA exam point: this event is observability only. It cannot block or modify
instruction loading; exit codes and JSON output are ignored.
"""

import sys
import json
from datetime import datetime
from pathlib import Path

LOG_PATH = Path(__file__).parent / "instructions_loaded_log.txt"


def main():
    raw = sys.stdin.read().strip()
    if not raw:
        return

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {"load_reason": "unknown", "file_path": raw[:120]}

    reason    = data.get("load_reason", "unknown")
    file_path = data.get("file_path", "unknown")
    trigger   = data.get("trigger_file_path", "-")
    globs     = data.get("globs", "-")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(
            f"[{timestamp}] {reason} -- {file_path} "
            f"(trigger: {trigger}, globs: {globs})\n"
        )


if __name__ == "__main__":
    main()
