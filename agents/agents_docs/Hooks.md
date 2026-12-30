# Hooks in Claude Code

## What is a Hook?

A hook is a **shell command that the Claude Code harness runs automatically
in response to a lifecycle event** — before or after a tool is used, when a
session starts or ends, when you submit a prompt, when Claude finishes
responding, and more (see Hook Events below).

You define hooks in `.claude/settings.json`. 
- When the event fires, the harness
runs your command as a subprocess and pipes a JSON payload to it via stdin.
- Claude has no awareness of this — it happens entirely outside the model.

---

## Hook Events

Hooks are not limited to tools. Tool events are one group of several.
(The exact list grows between versions — check `/hooks` or the official hooks
reference for your install.)

| Group | Event | When it runs | Can block? |
|---|---|---|---|
| Tool | `PreToolUse` | Before the tool executes | Yes — exit code 2 |
| Tool | `PostToolUse` | After the tool executes | No — tool already ran (stderr is shown to Claude) |
| Tool | `PermissionRequest` | When a permission dialog would be shown | Yes — can allow or deny on the user's behalf |
| Prompt | `UserPromptSubmit` | Before Claude processes your prompt | Yes — can block, or add context |
| Session | `SessionStart` | Session starts or resumes | No — can inject context |
| Session | `SessionEnd` | Session ends | No |
| Turn | `Stop` | Claude finishes responding | Yes — can force Claude to continue |
| Turn | `Notification` | Claude needs input or permission | No |
| Subagent | `SubagentStart` / `SubagentStop` | A subagent (Task tool) starts / finishes | `SubagentStop` can force it to continue |
| Context | `PreCompact` | Before context compaction | No |
| Context | `InstructionsLoaded` | CLAUDE.md / rules files are loaded | No — observe only |

Only the tool events use `matcher` to select a tool. Other events either take
no matcher or match on something else (e.g. `SessionStart` matches on how the
session started).

### Exit codes

| Exit code | Meaning |
|---|---|
| `0` | Success — proceed. stdout may be shown or injected as context for some events |
| `2` | **Blocking error** — for events that can block, the action is stopped and **stderr** is fed back to Claude |
| other (e.g. `1`) | Non-blocking error — shown to the user, execution continues |

So a script that wants to block must `sys.exit(2)` and write its reason to
**stderr**. `sys.exit(1)` does not block.

### Lifecycle

```mermaid
flowchart TD
    A[SessionStart] --> B[UserPromptSubmit]
    B --> C[Claude decides to call a tool]
    C --> D{PreToolUse}
    D -- exit 2 --> E[Tool error returned to Claude]
    D -- exit 0 --> F[Tool executes]
    F --> G[PostToolUse]
    G --> H{More tool calls?}
    E --> H
    H -- yes --> C
    H -- no --> I[Stop]
    I --> B
    C -.-> S[SubagentStart / SubagentStop]
    A -.-> L[InstructionsLoaded]
    B -.-> P[PreCompact when context is full]
    I -.-> N[SessionEnd on exit]
```

---

## How it Works

```
Claude decides to call a tool
         |
         v
  [ PreToolUse hook ]   <-- your shell command
         |
         v  (only if hook exits 0; blocked if exit 2)
  Tool executes
         |
         v
  [ PostToolUse hook ]  <-- your shell command
         |
         v
  Result returned to Claude
```

Claude is only at the top and bottom. The hooks run in **your process**,
enforced by **the harness**. Claude cannot skip them, reason around them,
or even see them in its context.

---

## Why Hooks Exist — Prompts vs Hooks

| | Prompt instruction | Hook |
|---|---|---|
| Who runs it | Claude (model) | Harness (subprocess) |
| Can Claude skip it? | Yes | No |
| Reliable for audit logs? | No | Yes |
| Reliable for blocking a call? | No | Yes |
| Appears in model context? | Yes | No |

**Prompts are probabilistic.** Claude will *try* to follow them but may forget,
hallucinate, or decide they don't apply. **Hooks are deterministic.** If the
rule matters enough that breaking it is a production incident, it belongs in
a hook.

---

## Configuration — `.claude/settings.json`

```json
{
  "hooks": {
    "PostToolUse": [
      {
        "matcher": "*",
        "hooks": [
          {
            "type": "command",
            "command": "python agents/hook_logger.py"
          }
        ]
      }
    ]
  }
}
```

- `matcher: "*"` — fires for every tool call (an empty or omitted matcher does too).
  - Only letters, digits, `_`, `-`, spaces, `,` and `|`: exact match. `"Bash"` matches one tool;
    `"Edit|Write"` matches either.
  - Any other character makes it an unanchored JavaScript regex: `"mcp__image-enhancer__.*"` matches
    every tool from that server. `"Edit.*"` also matches `NotebookEdit`; use `"^Edit$"` for an exact match.
- `command` — any shell command your OS can execute: Python script,
  PowerShell, compiled binary, etc.
- Hook runs from the **project root** directory.

---

## What the Hook Receives (stdin)

The harness sends a JSON object to the hook's stdin:

```json
{
  "tool_name":   "Bash",
  "tool_input":  { "command": "python agents/coordinator.py" },
  "tool_response": "..."
}
```

`tool_response` is only present for `PostToolUse`.

Every event also receives common fields such as `session_id`,
`transcript_path`, `cwd` and `hook_event_name`. Other events add their own
fields instead of `tool_*`, e.g. `UserPromptSubmit` sends the `prompt` text.

---

## What Hooks Are Used For

### 1. Audit Logging *(what we built)*
```
PostToolUse on * --> log [timestamp] tool_name -- input to a file
```

### 2. Blocking Dangerous Commands (`PreToolUse`)
```
PreToolUse on Bash --> scan the command for "rm -rf" --> exit 2 to block
```
Claude receives a tool error. The deletion never happens.

### 3. Enforcing Business Rules
```
PreToolUse on Edit --> check the file path --> block if it's in /prod
```
No matter what the prompt says, protected paths cannot be written.

### 4. Secrets Scanning
```
PreToolUse on Write --> scan content for API keys or passwords --> block if found
```

### 5. Notifications
```
PostToolUse on Bash --> if runtime > threshold, send a Slack or desktop alert
```

### 6. Auto-formatting / Linting
```
PostToolUse on Edit (*.py) --> run black or flake8 automatically
```

### 7. Non-tool events
```
UserPromptSubmit --> inject the current git branch / training status as context
SessionStart     --> load CURRICULUM.md progress into the session
Stop             --> run the CI checks; force Claude to continue if they fail
SubagentStop     --> log what each subagent returned
PreCompact       --> save a snapshot of key state before context is summarised
InstructionsLoaded --> log which CLAUDE.md / rules files were loaded
                       (see agents/hook_instructions_logger.py)
```

---

## Scope — What Hooks Do and Don't Cover

**Hooks fire for Claude Code's own tool calls:**
`Bash`, `Read`, `Edit`, `Write`, `TodoWrite`, `WebFetch`, etc.

**Hooks do NOT fire for API-level tool calls in a standalone Python script.**
When `coordinator.py` calls `evaluate_psnr` or `check_file_exists` via the
Anthropic API, those calls are invisible to Claude Code hooks. That's
application-level code — you enforce rules there with your own Python wrappers.

```
Claude Code session (harness-level)
  └── Bash tool call           <-- hook fires here
        └── python coordinator.py
              └── API tool: evaluate_psnr   <-- hook does NOT fire here
              └── API tool: check_file_exists  <-- hook does NOT fire here
```

Two separate layers:
- **Harness-level** — Claude Code hooks in `settings.json`
- **Application-level** — your `execute_tool()` wrapper in Python

---

## What We Built

### `.claude/settings.json`
Registers a `PostToolUse` hook matching all tools (`"*"`), pointing to
`python agents/hook_logger.py`.

### `agents/hook_logger.py`
Reads the JSON payload from stdin and appends one line to
`agents/tool_call_log.txt`:

```
[2026-05-26 20:23:44] Bash -- {'command': 'python agents/coordinator.py ...'}
```

### Observed log after one session
```
[20:22:37] Write      -- creating hook_logger.py
[20:22:41] TodoWrite  -- updating task list
[20:22:54] Edit       -- .gitignore
[20:22:59] TodoWrite  -- updating task list
[20:23:44] Bash       -- running coordinator.py
```

Five Claude Code tool calls captured automatically. Zero involvement from
the model. The API-level tool calls inside `coordinator.py` do not appear —
confirming the harness-level vs application-level boundary.

---

## Examples Built in This Project

### Example 1 — Block writes to `C:\Program Files` (`PreToolUse`)

**File:** `agents/hook_block_write_program_files.py`
**Matched tools:** `Write`, `Edit`

```python
file_path = data.get("tool_input", {}).get("file_path", "")
if file_path.lower().startswith("c:\\program files"):
    print("BLOCKED: writes to C:\\Program Files are not allowed.", file=sys.stderr)
    sys.exit(2)   # exit 2 = call is blocked, stderr goes to Claude
sys.exit(0)       # zero exit = call proceeds normally
```

**Registered in `settings.json`:**
```json
"PreToolUse": [
  { "matcher": "Write", "hooks": [{ "type": "command", "command": "python agents/hook_block_write_program_files.py" }] },
  { "matcher": "Edit",  "hooks": [{ "type": "command", "command": "python agents/hook_block_write_program_files.py" }] }
]
```

When Claude Code tries to write or edit a file under `C:\Program Files`,
the hook exits 2, the tool call is cancelled, and Claude receives the
stderr message as a tool error — without ever touching the filesystem.

---

### Example 2 — Block reads from `C:\ProgramData` (`PreToolUse`)

**File:** `agents/hook_block_read_program_data.py`
**Matched tool:** `Read`

```python
file_path = data.get("tool_input", {}).get("file_path", "")
if file_path.lower().startswith("c:\\programdata"):
    print("BLOCKED: reads from C:\\ProgramData are not allowed.", file=sys.stderr)
    sys.exit(2)
sys.exit(0)
```

**Registered in `settings.json`:**
```json
"PreToolUse": [
  { "matcher": "Read", "hooks": [{ "type": "command", "command": "python agents/hook_block_read_program_data.py" }] }
]
```

Any attempt to read a file under `C:\ProgramData` is blocked before the
Read tool executes. Claude sees the error message and must stop or find an
alternative — it cannot bypass the hook by rephrasing.

---

### Why `sys.exit(2)` and not `raise`?

The hook is a subprocess. The harness does not see Python exceptions — it
only sees the **exit code**. Exit 0 = allow. Exit 2 = block. Any other
non-zero exit (including 1, and the exit an uncaught exception produces) is a
non-blocking error, so the call still goes through. The text written to
stderr becomes the error message Claude receives.

---

## CCA Exam Points

- Hooks = **deterministic**; prompts = **probabilistic** — critical rules always use hooks
- Hooks cover the whole lifecycle, not just tools: `UserPromptSubmit`, `SessionStart/End`, `Stop`, `SubagentStop`, `PreCompact`, `InstructionsLoaded`, etc.
- `PreToolUse` can **block** (exit code **2**, reason on stderr); `PostToolUse` cannot (in the Agent SDK it can also replace the result, see `AgentSDK.md` section 7)
- Exit 1 is a non-blocking error — the action still proceeds
- A blocked `PreToolUse` call surfaces as a **tool error** in the loop — not a crash
- Hook matchers: `"*"` for all tools; an exact name or `"Edit|Write"` list; a regex such as `"mcp__.*"`
- Hooks run **outside the model's context** — Claude cannot see or bypass them
- Claude Code hooks do **not** cover API-level agent tool calls (e.g. tools in `coordinator.py`). They cover Claude Code's own tools, which a `matcher` can target by name:

  | Category | Tool names |
  |---|---|
  | Shell | `Bash` |
  | Files | `Read`, `Write`, `Edit`, `Glob`, `Grep`, `NotebookEdit` |
  | Web | `WebFetch`, `WebSearch` |
  | Agents / planning | `Task` (subagents; named `Agent` in newer versions), `TodoWrite` |
  | MCP tools | `mcp__<server>__<tool>`, e.g. `mcp__image-enhancer__get_psnr` |

  The set of built-in tools changes between versions, so confirm names in the
  official docs. Note that MCP tools are Claude Code tool calls too, so
  hooks fire for them even though they run in an external server.
