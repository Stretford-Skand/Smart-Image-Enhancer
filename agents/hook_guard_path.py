"""
agents/hook_guard_path.py
--------------------------
PreToolUse hook -- blocks a tool call if the target file_path starts with
a protected directory.

Usage (from settings.json):
    python agents/hook_guard_path.py <action> <protected_path>

    action         -- label used in the error message, e.g. "write" or "read"
    protected_path -- directory prefix to block, e.g. "C:\\Program Files"

Examples:
    python agents/hook_guard_path.py write "C:\\Program Files"
    python agents/hook_guard_path.py read  "C:\\ProgramData"

Exit codes:
    0 -- allow the tool call to proceed
    1 -- block the tool call; stdout becomes the error Claude receives
"""

import sys
import json


def main():
    if len(sys.argv) < 3:
        sys.exit(0)

    action    = sys.argv[1]
    protected = sys.argv[2].lower()

    raw = sys.stdin.read().strip()
    if not raw:
        sys.exit(0)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        sys.exit(0)

    file_path = data.get("tool_input", {}).get("file_path", "")

    if file_path.lower().startswith(protected):
        print(f"BLOCKED: {action} operations on {sys.argv[2]} are not allowed. Path: {file_path}")
        sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()
