# The `Task` Tool (Claude Agent SDK)

Built in `agents/sdk_coordinator.py` (Day 26, see `AgentSDK.md`). This file uses `coordinator.py`,
which runs on the raw Messages API, as the reference for what the SDK automates.

---

## 1. What it is

In the raw Messages API, delegation is entirely your code: you define a custom tool
(`delegate_to_dataset_checker`), and when Claude calls it, your own `execute_tool`
dispatcher runs `run_dataset_checker()`, which spins up a second, independent
`run_agentic_loop()` --
[coordinator.py:338-353](../coordinator.py#L338-L353).

The **Claude Agent SDK** (and Claude Code, which is built on it) exposes a built-in
tool called `Task` that does this for you. Claude calls:

```
Task(description="...", prompt="...", subagent_type="...")
```

**Naming:** Claude Code 2.1.63 renamed this tool to `Agent`. The exam guide (v1.2, December 2026) still
calls it `Task`, so answer `Task` on the exam and write `Agent` in new code. Existing `Task(...)`
references in settings and agent definitions still work as aliases. In SDK messages, `tool_use` blocks
say `"Agent"` but the `system:init` tools list says `"Task"`, so match both when detecting a spawn.

The harness runs the entire subagent loop internally -- spins up a fresh Claude
instance with its own system prompt and tool allowlist, runs it to completion, and
returns only the final result. You do not write a `run_agentic_loop` equivalent;
the SDK owns it.

| | Raw Messages API (`coordinator.py`) | Agent SDK `Task` tool |
|---|---|---|
| Delegation | Custom tool + `execute_tool` dispatcher | Claude calls `Task(...)` directly |
| Subagent loop | You write `run_agentic_loop()` | SDK runs it internally |
| Context isolation | You control what goes in `user_message` | You control what goes in the `prompt` |
| Capability gate | Tool simply isn't defined if not wanted | `'Task'` must be in `allowedTools` |

---

## 2. The capability gate

> **CCA rule:** A coordinator cannot spawn subagents unless `'Task'` is in its
> `allowedTools`. This is a capability gate, not a suggestion.

That is the exam's rule. In the current SDK, `allowedTools` is a list of pre-approved tools: an
unlisted tool still exists, but its calls need approval from another step (permission mode, a settings
rule or the `canUseTool` callback).

This mirrors `coordinator.py` directly: if `delegate_to_dataset_checker` were never
added to `COORDINATOR_TOOLS` ([coordinator.py:421-456](../coordinator.py#L421-L456)),
Claude could never call it -- it simply wouldn't exist from the model's point of view.
`allowedTools` is the SDK's version of that same fact, applied to the built-in `Task`
tool instead of a custom one.

---

## 3. Context isolation -- identical contract, different layer

This is the core exam concept, and `coordinator.py` already implements it by hand.
`run_dataset_checker` passes the subagent *only*:

```python
f"Verify this image pair is valid.\nLow: {low_path}\nHigh: {high_path}"
```

Not the coordinator's system prompt, not its reasoning, not the user's original
phrasing -- see [coordinator.py:58-79](../coordinator.py#L58-L79) ("CONTEXT ISOLATION").

The `Task` tool enforces the exact same contract at the SDK level: the subagent's
entire world is whatever string goes into the `prompt` argument. It does not inherit
the parent conversation. What you don't put in the prompt, the subagent never sees --
that responsibility doesn't move when you switch from raw API to SDK, it just changes
where you discharge it (your `user_message` string vs. the Task call's `prompt`
string).

---

## 4. What comes back to the orchestrator

`run_agentic_loop` only returns the final `end_turn` text
([coordinator.py:174-178](../coordinator.py#L174-L178)) -- every intermediate tool
call and tool result the subagent produced along the way is discarded, never shown to
the coordinator.

`Task` behaves identically: the orchestrator receives the subagent's final report,
not its internal transcript. This is deliberate context-budget protection -- if a
subagent's tool-call noise leaked back up to the orchestrator, every layer of
delegation would multiply the orchestrator's context usage.

> **Exam trap:** "The orchestrator can see the subagent's tool calls." False -- only
> the final summary comes back, by design, in both the raw-API and SDK approaches.

---

## 5. Knobs `Task` adds that `coordinator.py` doesn't need

Because the SDK owns the subagent loop, `Task` exposes orchestration controls your
manual version has no equivalent for:

| `Task` argument | What it does | Nearest equivalent in `coordinator.py` |
|---|---|---|
| `subagent_type` | Picks a pre-configured role: its own system prompt + tool allowlist, sometimes its own model | `DATASET_CHECKER_SYSTEM`/`_TOOLS` vs `MODEL_EVALUATOR_SYSTEM`/`_TOOLS` -- two fixed, narrow configs |
| `model` | Override which model the subagent runs on, per call | Hardcoded `"claude-haiku-4-5-20251001"` in `run_agentic_loop` -- fixed for every agent |
| `run_in_background` | Foreground (orchestrator blocks for the result) vs. background (orchestrator continues, notified later) | Coordinator always blocks -- calls and waits, every time |
| `isolation: "worktree"` | Subagent edits files in a separate git worktree so parallel coding subagents can't clobber each other | No equivalent -- these subagents never touch the filesystem |

`subagent_type` is not free text -- it must match a type the harness actually has
configured (its own system prompt, tool allowlist, sometimes a pinned model),
analogous to how `coordinator.py` only has two fixed subagent configs and could not
dispatch to a third that was never defined.

---

## CCA Exam Points

| Claim | Correct? | Why |
|---|---|---|
| Subagent inherits the full parent conversation | No | Only the `prompt` string -- same isolation `user_message` already enforces in `coordinator.py` |
| Orchestrator can read the subagent's intermediate tool calls | No | Only the final report comes back, by design |
| Any agent can call `Task` by default | No | Must be explicitly in `allowedTools` -- a capability gate |
| `subagent_type` can be any string you like | No | Must match a configured type; unlisted types aren't valid |
| `Task` requires you to write the subagent's agentic loop | No | That's the whole point -- the SDK runs the loop; you only supply the prompt and type |
| Multi-agent mechanics require the Agent SDK | No | `coordinator.py` proves hub-and-spoke delegation with isolated context works via the raw Messages API -- `Task` is a convenience layer over the same pattern, not a prerequisite for it |
