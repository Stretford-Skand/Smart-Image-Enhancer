# Claude Agent SDK

Days 26-27, task statements 1.3, 1.4, 1.5 and 1.7. Code: `agents/sdk_coordinator.py`, which rebuilds
`agents/coordinator.py`. For spawning subagents, see `TaskTool.md`.

---

## 1. Messages API vs Agent SDK

| What the agent needs | Messages API (`coordinator.py`) | Agent SDK (`sdk_coordinator.py`) |
|---|---|---|
| The loop | `run_agentic_loop()` checks `stop_reason` | Built into `query()` |
| Define a subagent | System prompt, tool list and a `run_...()` function | One `AgentDefinition` |
| Delegate | Two custom tools, `delegate_to_...` | One built-in tool, `Task` (now named `Agent`) |
| Define a tool | JSON schema plus `execute_tool()` | `@tool` function served by an in-process MCP server |
| Find the right function | `execute_tool()` looks it up by name | The SDK calls the matching handler |
| Send back the result | Build the `tool_result` with its `tool_use_id` | Return `content` and `is_error` |
| Resume or fork | Not built in: save and copy `messages` yourself | `resume` and `fork_session` options |

The same in both: hub-and-spoke, and a subagent sees only the prompt it is given.

---

## 2. What happens inside a tool handler?

`@tool` gives Claude the name, description and inputs. The function below it runs when Claude calls
the tool.

```python
@tool(spec["name"], spec["description"], spec["input_schema"])
async def handler(args: dict) -> dict:
    result = fn(**args)
    return {
        "content":  [{"type": "text", "text": json.dumps(result)}],
        "is_error": result["isError"],
    }
```

| Line | What it does |
|---|---|
| `async def handler(args)` | The SDK passes Claude's inputs as one dictionary: `{"path": "..."}` |
| `result = fn(**args)` | Unpacks it into named arguments: `_check_file_exists(path="...")` |
| `content` | What Claude reads: a list of blocks. `json.dumps` turns the result into text |
| `is_error` | Marks the call as failed, copied from the function's own `isError` |

`handler` sits inside `make_sdk_tool(spec, fn)` because all four tools need the same wrapping. Each
handler remembers its own `fn`.

---

## 3. Defining a tool directly, and is `is_error` custom?

Without the wrapper, `@tool` goes straight on the function:

```python
@tool("check_file_exists", "Checks whether a file exists at the given path.", {"path": str})
async def check_file_exists(args: dict) -> dict:
    p = Path(args["path"])
    if not p.is_file():
        return {"content": [{"type": "text", "text": f"File not found: {p}"}], "is_error": True}
    return {"content": [{"type": "text", "text": f"Exists, {p.stat().st_size} bytes"}]}
```

The return format stays the same:

| Part | Whose name is it? | Required? |
|---|---|---|
| `content` | SDK | Yes, a list of blocks |
| `json.dumps(...)` | Our choice | No. `text` must be a string, but plain text works |
| `is_error` | SDK | No, defaults to `False` |

**Trap:** the SDK (0.2.205) reads `result.get("is_error", False)`. If the key is misspelled, or written
`isError`, the failed call is reported as a success, with no warning.

| Spelling | Where it is used |
|---|---|
| `is_error` | Agent SDK (Python) tool results, and Messages API `tool_result` blocks |
| `isError` | The MCP protocol field, and the dictionaries returned by our `coordinator.py` functions |

---

## 4. Which built-in tools exist?

They come with the SDK, so you only name them. Your own tools are served through MCP.

| Tool | What it does |
|---|---|
| `Read` / `Write` / `Edit` | Read a file / create or overwrite it / replace exact text in it |
| `Bash` | Runs a shell command |
| `Glob` | Finds files by **name** (`**/*.png`) |
| `Grep` | Searches **inside** files (`def psnr`) |
| `WebSearch` / `WebFetch` | Search the web / read a web page |
| `Agent` (exam: `Task`) | Spawns a subagent |
| `Skill` | Runs a skill, such as `/verify` |

`tools=["Agent"]` leaves out all the others: the coordinator only delegates (least privilege).

---

## 5. Why is `Agent` in both `tools` and `allowed_tools`?

`tools` decides whether a built-in tool exists; `allowed_tools` decides whether calling it needs approval.

**Example:** in an office, `tools` is which rooms are in the building, and `allowed_tools` is which doors
your badge opens without asking.

| `Agent` is in | What happens |
|---|---|
| both | Claude sees it and the call runs straight away |
| `tools` only | Claude sees it, but the permission mode decides (`dontAsk` denies it) |
| `allowed_tools` only | Claude never sees it, so there is nothing to approve |

MCP tools are not listed in `tools`: `mcp_servers` makes them available, and `allowed_tools` approves them.

**Exam answer:** `allowedTools` must include `"Task"`, or the coordinator can't spawn subagents.

---

## 6. Sessions: resume or fork?

| | Resume | Fork |
|---|---|---|
| Options | `resume=ID` | `resume=ID` and `fork_session=True` |
| Session id | Same | New |
| Original session | Grows | Unchanged |
| Use it to | Continue one line of work | Compare alternatives from a shared baseline |

**Example:** resume is writing on in the same notebook; fork is photocopying it and writing in the copy.

- A fork copies the history as it is at that moment. To compare two ideas, fork twice from the same
  baseline, before discussing either idea.
- The coordinator's session keeps the subagents' final reports, not their tool calls.
- If files changed since the run, tell the resumed session what changed. If much of the history is
  stale, start a new session with a structured summary.

**Observed (2026-12-29, Haiku):** fork A (denoising) and fork B (brightness) got new session ids. The
original kept its id, still knew the SSIM score (0.1442) without spawning a subagent, and answered that
no improvement ideas had been discussed. Each run cost under $0.005.

**Isolation trap:** the resumed session also quoted this project's memory notes, although
`setting_sources=[]` was set. That option did not keep auto-memory out, so
`CLAUDE_CODE_DISABLE_AUTO_MEMORY=1` is now set in `env`. Not yet confirmed with a live run.

---

## 7. Hooks: rules that code enforces

In Claude Code a hook is a shell command. In the Agent SDK it is an async Python function, connected to
tools by a `HookMatcher` and passed in `ClaudeAgentOptions(hooks=...)`.

| Our hook | Event | What it does |
|---|---|---|
| `require_verified_pair` | `PreToolUse` | Denies PSNR/SSIM until both images are verified with the same size |
| `record_verified_image` | `PostToolUse` | Stores the size of each image that was read; the gate checks this record |
| `limit_training` | `PreToolUse` | Denies more than 50 epochs in total and redirects to a human |
| `normalise_run` | `PostToolUse` | Converts times and statuses to one format |

**Which event?** `PreToolUse` sees only the inputs, and can stop the call. `PostToolUse` sees the result,
and can replace it before Claude reads it.

### What a hook returns

| Return | Meaning |
|---|---|
| `{}` | No objection |
| `permissionDecision: "deny"` + `permissionDecisionReason` | The call is blocked and the agent reads the reason |
| `updatedToolOutput` | Claude reads this instead of the original result |

All but `{}` go inside `hookSpecificOutput`, together with `hookEventName`.

### Writing a useful denial reason

| Part | Example |
|---|---|
| What was blocked, and why | "200 epochs requested, 0 already approved, limit 50 in total" |
| What not to do | "Do not reduce or split the request" |
| Where to go instead | "Call escalate_to_human, then tell the user it awaits approval" |

The reason goes to the agent that made the call. A blocked subagent can only act on it with its own tools.

### Traps

- **A crashed hook lets the call through by default.** Set `on_failure="block"` on a gate.
- **Check the total, not each call.** Otherwise 200 epochs pass as 4 x 50.
- **Check a recorded fact, not Claude's word.** Claude saying "I verified it" proves nothing.
- **A gate stops the tool call, not the text.** Claude could still write an invented score.
- **Don't guess when converting.** A time without a timezone is reported as unknown, not assumed to be UTC.
- **Our records live in memory.** They reset when the script starts, so a real limit must be saved.

### Structured handoff

The human can't see the conversation, so every field is required by the tool's schema.

| Exam (refund) | Ours (training) | Filled in by |
|---|---|---|
| Customer ID | `request_id` | Code, so it can't be invented |
| Root cause | `root_cause`: the user's reason, not why it was blocked | Claude |
| Amount | `requested_epochs` | Claude |
| Recommended action | `recommended_action` | Claude |
| - | `user_request` | Claude |
| - | `epoch_limit`, `epochs_already_approved` | Code |

A schema guarantees that the fields are there, not that they are true.
