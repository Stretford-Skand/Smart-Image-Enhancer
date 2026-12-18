# Session Management in Claude Code

## What is a Session?

A session is a **stable, identified message list** — the full conversation history between the user,
Claude, and tool calls. A session has an ID so it can be found and resumed later.

In the Claude Code CLI, Claude manages session IDs automatically. In the Anthropic Python API,
the session is the `messages` list you maintain in your code.

---

## Two Session Operations

| Operation | What it does |
|---|---|
| `--resume` | Reload the full message history — model sees all prior tool calls and results |
| `fork_session` | Deep-copy the message list at the current point — experiments diverge without touching the original |

---

## Where Resume/Fork Actually Live: Three Layers (exam-relevant)

These are three different products, and "does it have resume/fork?" has a different answer
for each one. Don't conflate them:

| Layer | Has native resume/fork? | What you actually use |
|---|---|---|
| **Raw Anthropic Messages API** (`client.messages.create()`) | **No.** No `resume()`, `fork()`, or session-ID parameter of any kind. | You hand-roll it: save/reload or deep-copy the `messages` list yourself (see below) |
| **Claude Agent SDK** (`claude-agent-sdk` / `@anthropic-ai/claude-agent-sdk`) | **Yes.** Native `query()` options. | `resume` and `fork_session` (Python) / `forkSession` (TypeScript) |
| **Claude Code CLI** | **Yes.** First-class commands. | `--resume`, `--continue`/`-c`, `--fork-session`, and the in-session `/branch` command |

Only the **raw Messages API** is the "pure application-layer, build-it-yourself" case. Both the
Agent SDK and the CLI sit on top of it and provide resume/fork as real, built-in primitives —
they are not something you need to hand-roll when using them.

### The raw Messages API case, in detail

`client.messages.create()` has no `resume()`, `fork()`, or session-ID parameter; it only ever
sees the `messages` array you pass in.

**Why:** the raw Messages API is **stateless by design** — each call is self-contained and the
server keeps nothing between calls. There's no server-side conversation object to resume or
fork, because there's no server-side conversation state at all. The model has no memory of your
last call; "memory" only exists in whatever `messages` array you (the caller) hand it this time.
That's why `session_demo.py` saves to `session_state.json`: the JSON file is standing in for the
context management the CLI and Agent SDK give you for free — at this layer, you ARE the session
store.

| Concept | How it is actually implemented (raw Messages API) |
|---|---|
| Resume | Save the `messages` list to JSON on interruption; reload it and pass it to the next `client.messages.create()` call |
| Fork | `copy.deepcopy(messages)` the list at the branch point; append a diverging instruction; pass each copy to independent `client.messages.create()` calls |

**The raw API only cares about the `messages` array you pass in.**
"Session", "resume", and "fork" are conventions your code enforces there — not API primitives.

---

## How Resume Works

```
Session saved at interruption:
  messages = [user_task, assistant_step1_call, tool_result_step1]
                                                ^
                                          last known state

Resume loads this list.
Model receives it and continues as if the crash never happened.
It already KNOWS step-1 result -- it doesn't re-run it.
```

Key property: **the model sees every tool call and result that happened before the crash.**
It picks up from the exact message boundary, not from a summary.

### In code

```python
# Save on interruption
with open("session_state.json", "w") as f:
    json.dump(messages, f)

# Resume: reload and feed to the same loop
with open("session_state.json") as f:
    messages = json.load(f)
run_loop(messages)
```

---

## Fork: the real primitives (CLI and Agent SDK)

Before the conceptual walkthrough below, the actual entry points:

- **Claude Code CLI**: `--fork-session`, used together with `--resume`/`--continue`:
  ```bash
  claude --resume abc123 --fork-session   # branches off session abc123 into a new session
  ```
- **In an active CLI session**: the `/branch` slash command forks the current conversation
  on the spot, without leaving the session.
- **Claude Agent SDK**: `fork_session=True` (Python) / `forkSession: true` (TypeScript) as a
  `query()` option alongside `resume`.

The `copy.deepcopy(messages)` walkthrough below is what forking looks like conceptually, and is
literally how you'd implement it by hand against the **raw Messages API** (no SDK). When you're
using the Agent SDK or the CLI, `fork_session`/`--fork-session`/`/branch` do this for you.

## How Fork Works

```
Main session (messages):
  [user_task, assistant_step1, tool_result_step1]      <-- 3 messages, saved

Fork = deep copy at this point:
  [user_task, assistant_step1, tool_result_step1]      <-- identical 3 messages

Add diverging instruction to fork:
  [user_task, assistant_step1, tool_result_step1, new_user_instruction]

Run fork separately.
Main session still has 3 messages -- fork cannot modify it.
```

Key property: **the fork shares history up to the branch point, then diverges permanently.**
The original session is unchanged no matter what happens in the fork.

### In code

```python
# Fork = deep copy (shared no references)
fork_messages = copy.deepcopy(main_messages)

# Diverge
fork_messages.append({"role": "user", "content": "Do it differently..."})

# Run fork -- main_messages is untouched
run_loop(fork_messages, label="fork")
```

---

## Session Gotchas (Exam Favourites)

### 1. `--resume` without a session ID does NOT mean "most recent"

This is a common mix-up. `--resume` and `--continue` behave differently:

```bash
claude --resume          # opens the interactive SESSION PICKER (no auto-selection)
claude --resume abc123   # resumes session abc123 specifically (exact ID)
claude --resume "phase6" # opens the picker pre-filtered to sessions matching "phase6"
claude --continue        # resumes the MOST RECENT session directly, no picker
claude -c                # same as --continue
```

`--continue`/`-c` is the "most recent, no questions asked" shortcut. `--resume` (bare) always
hands you a picker — it never silently guesses which session you meant. Always capture and
store the session ID for anything long-running and non-interactive (see Option 1 below).

### 2. Resume re-uses context budget

A resumed session carries all prior messages — they consume context tokens.
A very long session resumed repeatedly will hit the context limit.
Use `/compact` or manual summarisation before resuming if history is large. For summarization in Python-Api, refer Compaction.md file

### 3. Fork does NOT start "fresh" — it inherits the shared prefix's token cost

Easy to get backwards: a fork is **not** zero tokens used. It deep-copies the message history up
to the branch point, so immediately after forking it has **exactly the same context usage** as
the original had at that moment — if the original was at 150K/200K tokens, so is the fork.

What *is* independent is everything **after** the fork: tokens the original accumulates going
forward don't count against the fork's window, and vice versa. The two branches' growth is
tracked separately, but the shared prefix is paid for in full on both sides. ("Independent
budget" means independent going forward, not independent from zero.)

### 4. Session IDs are stable

Resuming is deterministic — you get the exact history, not an approximation.
This is different from RAG or summarisation approaches that reconstruct context approximately.

---

## Finding and Resuming Sessions

### Option 1 -- Pre-assign a known UUID

You control the session ID before the session starts, so there is nothing to discover later.

```bash
# Start with a UUID you chose
claude --session-id "a1b2c3d4-0000-0000-0000-000000000001" -n "phase6-run1"

# Resume it later -- direct, no picker
claude --resume "a1b2c3d4-0000-0000-0000-000000000001"
```

Use this when: scripted pipelines, CI jobs, or any long-running work where you need
non-interactive resume.

---

### Option 2 -- Name the session, find it in the picker

Name the session when you start it. Refer to the name when resuming -- the picker
filters to matching sessions and you select from the results.

```bash
# Start with a meaningful name
claude -n "phase6-run1"

# Resume -- picker opens filtered to sessions matching "phase6"
claude --resume "phase6"
```

Picker shows something like:

```
  Resume session
  > phase6-run1    (2 hours ago)   a1b2c3d4-...
    phase6-run2    (yesterday)     e5f6g7h8-...
```

Arrow-key to the right session, press Enter. No UUID management needed.

Use this when: interactive work where a human is selecting the session to continue.

---

## Prompts vs Resume vs Fork

| | System prompt | `--resume` | `fork_session` |
|---|---|---|---|
| Retains prior tool results? | No | Yes | Yes (up to fork point) |
| Affects original session? | N/A | Yes | No |
| Context budget | Fresh | Carries prior | Carries up to fork point |
| Use case | New task | Interrupted task | Experiment / alternative path |

---

## What We Built

### `agents/session_demo.py`

Three-mode demo script, built against the raw Messages API (`client.messages.create()`) —
so unlike the CLI/Agent SDK, resume and fork are hand-rolled here on purpose, to show what
those primitives actually do under the hood.

**`--mode start`**: starts a 3-step task, interrupts after step 1, saves 3 messages to
`session_state.json`.

**`--mode resume`**: loads the 3 messages, continues from step 2. The model saw the step-1
result in the history and did NOT re-call it.

**`--mode fork`**: deep-copies messages from the saved session, injects a different instruction
(multiply by 100), runs the fork to completion. `session_state.json` stays unchanged — only
`session_fork.json` is written. Fork point defaults to the full saved session, or can be chosen
explicitly:

- `--fork-at N` — fork after the Nth saved message (1-based index)
- `--fork-at-text "..."` — fork after the first saved message containing that text (no index
  counting needed)

Either way, the script refuses to fork at a point that would cut an `assistant` message's
`tool_use` block off from its `tool_result` — that message list isn't valid to resend to the API.

The agentic loop (`run_loop`) also surfaces any `stop_reason` other than `end_turn`/`tool_use`
(e.g. `max_tokens`) instead of silently looping forever on an unresolved turn.

### Observed output

```
-- Start --
compute_step(step=1, value=16)  =>  {"step": 1, "result": 32}
INTERRUPT after tool round 1
Saved 3 messages to session_state.json

-- Resume (from 3 messages) --
compute_step(step=2, value=32)  =>  {"step": 2, "result": 42}
compute_step(step=3, value=42)  =>  {"step": 3, "result": 6.4807}
Final: 16 -> 32 -> 42 -> 6.4807

-- Fork (different instruction, from same 3 messages) --
compute_step(step=2, value=3200)   =>  {"step": 2, "result": 3210}
compute_step(step=3, value=321000) =>  {"step": 3, "result": 566.5686}
Final: 16 -> 32 -> 3200 -> 321000 -> 566.5686 (very different path)

Main session: 3 messages (unchanged)
Fork session: 9 messages (diverged)
```

**The fork produced a completely different result from the same starting point.**
**The main session was never touched.**

(Output above is for the default fork point — no `--fork-at`/`--fork-at-text` passed, so the
fork branches from the full saved session, same as before those flags existed.)

---

## CCA Exam Points

- `--resume` = reload full message history; model continues from exact stop point
- `--resume` **without** a session ID = opens the session picker (does NOT auto-resume most recent — that's `--continue`/`-c`). Easy mistake to make in the wrong direction.
- `--fork-session` (CLI flag, paired with `--resume`/`--continue`), `/branch` (in-session command), and `fork_session`/`forkSession` (Agent SDK option) all do the same conceptual thing: deep-copy the message list at a branch point; original is never modified
- The branch point doesn't have to be "wherever the session currently is" — it can be any earlier point in the history, as long as the cut leaves a valid message list (no `tool_use` block stranded without its `tool_result`)
- Session state = message list (not a summary, not an approximation — exact history)
- Long-resumed sessions consume prior context tokens; plan for compaction (`/compact`)
- Forking is the correct pattern for: A/B exploration, alternative code paths, safe experiments
- Layer matters: the **raw Anthropic Messages API** has no resume/fork primitives — that's plain `client.messages.create()` calls with a saved/copied `messages` list, entirely application-layer. The **Claude Agent SDK** and **Claude Code CLI** DO have native resume/fork primitives (`resume`/`fork_session` SDK options; `--resume`/`--fork-session`/`/branch` CLI commands) — don't conflate the two layers on the exam
