# Headless Execution (`-p`) in Claude Code

## 1. What Is Headless Mode?

`-p` (short for `--print`) is a **launch-time CLI flag** — it decides the execution mode for the
entire `claude` process before it even starts. Non-interactive: send one prompt, get one
response printed to stdout, process exits. No REPL, no follow-up turns.(REPL - Read Eval Print Loop)

**It only exists as a way to launch a new process.** It is not something you can switch into
from inside an already-running interactive experience:

- The interactive terminal REPL (bare `claude`, no `-p`) and the VS Code extension chat panel
  are both persistent, multi-turn sessions that sit waiting for the next input indefinitely.
  That's structurally incompatible with `-p`'s run-once-and-exit lifecycle.
- To get headless behaviour you must start a **separate, new `claude` process** from a shell —
  it does not run "inside" or alongside a live interactive session.
- Nested exception: an interactive session's Bash tool *can* spawn `claude -p ...` as a child
  process (that's exactly how the examples below were produced). That's still a brand-new,
  independent invocation — the parent session keeps running interactively, unaffected.

---

## 2. Main Advantage

Headless mode turns Claude Code into a scriptable, parseable command instead of a chat partner —
the whole point is automation: CI jobs, cron/scheduled agents, or any pipeline where no human is
sitting at a terminal to read prose and decide what happens next.

**Real example run against this repo:**

```bash
claude -p "List any flake8 violations in src/model.py" --output-format json
```

**Observed output (trimmed):**
```json
{
  "type": "result",
  "subtype": "success",
  "is_error": false,
  "result": "I'm being blocked from running `flake8` directly — it needs your approval via the permission prompt. Could you approve running `python -m flake8 src/model.py`, or would you prefer I just read the file and check it manually...",
  "stop_reason": "end_turn",
  "session_id": "2d0545d8-38d8-4316-9165-8925da2ffc23",
  "total_cost_usd": 0.1649231,
  "permission_denials": [
    {"tool_name": "Bash", "tool_input": {"command": "python -m flake8 src/model.py"}}
  ],
  "terminal_reason": "completed"
}
```

**The advantage isn't just "it prints JSON" — it's how it fails.** Under the default permission
mode, headless Claude tried Bash, found no interactive approver, and **cleanly ended the turn**
with `is_error: false`, `terminal_reason: "completed"`, and a `permission_denials` array explaining
exactly what was blocked — rather than hanging forever waiting on a prompt nobody can answer. A CI
script can parse `permission_denials` and `is_error` deterministically to decide pass/fail/retry.
Note the exit code is still `0` here — a denial is not a process failure, so gate on the JSON fields,
not just `$?`. (Non-zero exit codes are for failures inside the run itself, e.g. missing auth or
SIGTERM → 143.)

**CI tip:** add `--bare` so the run skips auto-discovery of hooks, skills, plugins, MCP servers,
auto memory and CLAUDE.md — same behaviour on every machine. It needs `ANTHROPIC_API_KEY` (no
OAuth/keychain). Without it, `-p` loads this repo's `.claude/settings.json` hooks and `.mcp.json`
servers, even in a folder you've never trusted. The docs say `--bare` will become the default for
`-p` in a future release.

### Permission-mode nuance discovered while testing

**Real example run against this repo:**

```bash
claude -p "Run flake8 on src/model.py" --output-format json --permission-mode acceptEdits
```

**Observed output (trimmed):**
```json
{
  "type": "result",
  "subtype": "success",
  "is_error": false,
  "result": "This command needs your approval to run in the terminal — could you approve the `flake8 src/model.py` prompt? I'm not able to bypass that.",
  "stop_reason": "end_turn",
  "session_id": "86553a23-069f-4f19-b089-71cd3f917957",
  "total_cost_usd": 0.1321249,
  "permission_denials": [
    {"tool_name": "Bash", "tool_input": {"command": "cd \"D:\\Course Docs\\Python\\Smart-Image-Enhancer\" && flake8 src/model.py"}},
    {"tool_name": "Bash", "tool_input": {"command": "flake8 src/model.py"}},
    {"tool_name": "PowerShell", "tool_input": {"command": "flake8 src/model.py"}}
  ],
  "terminal_reason": "completed"
}
```

`--permission-mode acceptEdits` still produced `Bash`/`PowerShell` entries in `permission_denials`
— **`acceptEdits` auto-approves file edits plus a small set of filesystem commands (`mkdir`, `touch`,
`rm`, `rmdir`, `mv`, `cp`, `sed`) inside the working directory, but not arbitrary Bash/PowerShell
commands like `flake8`.** Other shell commands need an explicit allow rule.

To let flake8 run non-interactively in a real CI job, prefer the narrowest option that works:

```bash
claude -p "Run flake8 on src/model.py" --output-format json --allowedTools "Bash(flake8 *)"
```

- `--allowedTools` (permission-rule syntax; trailing ` *` = prefix match) pre-approves just that command.
- `--permission-mode dontAsk` denies everything not pre-approved — a locked-down CI baseline.
- `bypassPermissions` (`--dangerously-skip-permissions`) skips prompts and safety checks broadly; only
  for isolated containers/VMs. Not exercised live in this session.

Since Claude Code v2.1.302, `-p` runs with no permission mode set start in `default` (Manual) mode:
anything needing approval is denied unless an allow rule, hook, or `--permission-prompt-tool`
approves it. `--permission-prompts none` (v2.1.259+) additionally tells Claude not to retry denied
requests — useful for unattended jobs.

### Permission modes available to `-p`

Same permission system as the interactive Shift+Tab modes, set with `--permission-mode <value>`
(or `permissions.defaultMode` in settings). No Shift+Tab in `-p`, and nobody to answer prompts —
anything that would prompt is denied and recorded in `permission_denials`.

| Value | UI label | What runs without asking | Headless use case |
|---|---|---|---|
| `default` (alias `manual`) | Manual | Reads only | Baseline. Since v2.1.302, `-p` runs with no mode set start here |
| `acceptEdits` | Edit automatically | Reads, file edits, and `mkdir`/`touch`/`rm`/`rmdir`/`mv`/`cp`/`sed` inside the working directory | Automated refactors / lint fixes; other shell commands still need `--allowedTools` |
| `plan` | Plan | Reads only; writes a plan file, no source edits | Propose-only PR-comment bot (section 3) |
| `auto` | Auto | Everything, with a classifier reviewing each action | Unattended runs where listing every command is impractical; pair with `--permission-prompts none` |
| `dontAsk` | (not in Shift+Tab cycle) | File reads in working dirs + pre-approved tools; everything else denied | Locked-down CI, deterministic |
| `bypassPermissions` | Bypass permissions | Everything except `ask` rules, `AskUserQuestion`, critical-path `rm` | Isolated containers/VMs only; deny rules still apply, allow rules have no effect |

**Related flags:** `--allowedTools "Bash(cmd *)"` pre-approves specific commands without changing
the mode (usually the best CI choice); `--dangerously-skip-permissions` = `bypassPermissions`;
`--permission-prompts none` (v2.1.259+) denies prompts and tells Claude not to retry.

**`acceptEdits` vs `auto`:** `acceptEdits` is a fixed, deterministic rule list scoped to the working
directory; `auto` has a classifier judge each action (any command, not directory-limited, but a model
makes the call so it can vary). A bare `Bash` entry in `--allowedTools` is dropped under `auto`.
Use specific patterns like `Bash(flake8 *)` instead. Not tested live in this repo.

**Interactive vs headless:** `dontAsk` is outside the Shift+Tab cycle; `bypassPermissions` only
appears there if enabled at launch. Interactive plan mode ends with an approve/choose step; headless
plan mode writes the plan file and ends.

---

## 3. Use Cases of `-p`

| Use case | What it looks like |
|---|---|
| CI lint/status gate | `claude -p "..." --output-format json`, parse `is_error` to pass/fail the job |
| Scheduled/cron agent | Backing mechanism for this project's `/loop` and `schedule` skills — no human present at trigger time |
| Read-only PR-comment bot | Headless + **plan mode** (below) — proposes without ever holding write access |
| Piping into other tools | `--output-format text` (default) for simple shell pipelines |

### Headless + Plan Mode -> PR Comment Pattern

**Real example run against this repo:**

```bash
claude -p "Sketch a one-paragraph plan for adding a --dry-run flag to train.py. Do not implement it." \
  --output-format json --permission-mode plan
```

**Observed:**
- `permission_denials: []` — no denial recorded for the plan-approval gate itself (unlike the Bash
  case above; the underlying mechanism differs, but the practical effect is the same).
- Claude explored `train.py` (`num_turns: 7`), then **wrote a plan file to disk** —
  `~/.claude/plans/sketch-a-one-paragraph-plan-squishy-pancake.md` (confirmed present afterward,
  1706 bytes) — and stopped there on its own: `stop_reason: "end_turn"`, `terminal_reason:
  "completed"`.
- `result` field: *"I've saved the plan sketch to the plan file... No code was changed — this is
  sketch-only, per your request."*

**What this creates, concretely:** nothing gets implemented — only a plan file plus a JSON
envelope whose `result` field holds a plain-text summary. In a real CI pipeline this maps directly
to a **PR-comment bot**:

```mermaid
flowchart LR
    A["CI trigger: PR opened"] --> B["claude -p '...' --permission-mode plan --output-format json"]
    B --> C["Plan file written to disk\n(no code touched)"]
    B --> D["jq -r .result from stdout"]
    D --> E["Post result text as PR comment"]
    E --> F["Human reviews comment /\nedits plan file"]
    F --> G["Separate step: claude -p 'implement the plan in &lt;file&gt;'\n--permission-mode acceptEdits (fresh session, no --resume)"]
```

The safety property survives the move from interactive to headless: the approval gate that would
normally be a UI prompt becomes "a human reads the PR comment / edits the plan file" instead. The
second step deliberately does **not** `--resume` the first session — feeding the (possibly
human-edited) plan file fresh avoids the model's in-context memory of its own draft overriding what
a human actually approved.

---

## 4. Output Formats

| Format | Shape | When to use |
|---|---|---|
| `text` (default) | Bare string, nothing else | Quick shell pipelines, no metadata needed |
| `json` | One JSON object after the full turn completes | CI steps that need `result`, `is_error`, `session_id`, cost/usage — parse once |
| `stream-json` | Line-delimited JSON events, emitted incrementally | Long-running CI jobs wanting live progress instead of a blank wait. Requires `--verbose`; add `--include-partial-messages` for token-level `stream_event` deltas |

**`json` — real captured field list (this session):**
```
result, subtype, is_error, stop_reason, session_id, total_cost_usd,
usage {input_tokens, output_tokens, cache_*}, permission_denials[], terminal_reason
```
Also present when applicable: `num_turns`, a per-model cost breakdown, and `structured_output`
(only with `--json-schema`). Note `stop_reason` in this envelope is a top-level headless-CLI field,
distinct from the Messages-API `stop_reason` covered in Week 1 — same name, different contract, easy
to conflate.

**`json` — simple worked example** (hand-constructed for clarity, not a live capture — the real
capture above is the flake8 run, which is noisier):

```bash
claude -p "What shape is ImageEnhancerCNN's output tensor?" --output-format json
```
```json
{
  "type": "result",
  "subtype": "success",
  "is_error": false,
  "result": "Same shape as the input -- (N, C, H, W) -- every ConvBNReLU block preserves spatial dimensions.",
  "session_id": "7e21f9a0-3b44-4c2e-9a11-8f2d6c0b5e77",
  "num_turns": 2,
  "total_cost_usd": 0.0183,
  "usage": {"input_tokens": 1240, "output_tokens": 38, "cache_read_input_tokens": 9800},
  "permission_denials": [],
  "terminal_reason": "completed"
}
```
One object, printed once, after everything finished. A CI script does exactly one `json.loads()`.

**`stream-json` — simple worked example** (illustrative, not executed live this session — same
prompt as above, but showing the *incremental* shape instead of the batched one). Note how the
pieces relate to each other: `session_id` is identical on every line, the `tool_use` block's `id`
("toolu_01") reappears as `tool_use_id` in the very next line's `tool_result`, and the final
`result` line's `result` text is just the last assistant `text` block surfaced at top level:

```jsonl
{"type":"system","subtype":"init","session_id":"7e21f9a0-3b44-4c2e-9a11-8f2d6c0b5e77","cwd":"D:/Course Docs/Python/Smart-Image-Enhancer"}
{"type":"assistant","session_id":"7e21f9a0-3b44-4c2e-9a11-8f2d6c0b5e77","message":{"content":[{"type":"tool_use","id":"toolu_01","name":"Read","input":{"file_path":"src/model.py"}}]}}
{"type":"user","session_id":"7e21f9a0-3b44-4c2e-9a11-8f2d6c0b5e77","message":{"content":[{"type":"tool_result","tool_use_id":"toolu_01","content":"class ImageEnhancerCNN(nn.Module): ..."}]}}
{"type":"assistant","session_id":"7e21f9a0-3b44-4c2e-9a11-8f2d6c0b5e77","message":{"content":[{"type":"text","text":"Same shape as the input -- (N, C, H, W) -- every ConvBNReLU block preserves spatial dimensions."}]}}
{"type":"result","subtype":"success","is_error":false,"session_id":"7e21f9a0-3b44-4c2e-9a11-8f2d6c0b5e77","result":"Same shape as the input -- (N, C, H, W) -- every ConvBNReLU block preserves spatial dimensions.","total_cost_usd":0.0183,"terminal_reason":"completed"}
```
Five lines instead of one object — a CI consumer reading this live would see the `Read` tool fire
before the answer exists, versus the `json` format where all of that happens invisibly and only
the final blob is ever printed.

**`--json-schema`** was **not executed live this session** — documented here from the Day 14
curriculum notes and confirmed against the current docs, not observed: use it with
`--output-format json`; it adds a `structured_output` field alongside the normal metadata, carrying
the schema-conforming data. If the run ends without valid structured output (e.g. Claude declined),
the field is **absent** — check for it before use. `format` keywords (e.g. `"email"`) are treated as
annotations, not enforced; an invalid schema makes `claude` exit with an error.

---

## CCA Exam Points

- `-p` is a **process-launch flag**, not a mode you enter mid-session — interactive REPL and the
  VS Code panel are structurally incompatible with it (persistent vs. run-once-and-exit)
- Headless failures surface as `permission_denials` + clean `end_turn`, never a hang — this is
  what makes headless mode usable unattended at all
- `acceptEdits` != "run anything" — it covers file edits plus basic filesystem commands (`mkdir`,
  `touch`, `mv`, `cp`, ...) in the working directory, not arbitrary Bash/PowerShell; use
  `--allowedTools "Bash(cmd *)"` for the rest
- Headless `--permission-mode plan` writes the plan file and self-terminates at the approval
  gate with no human present — a legitimate "propose without write access" pattern for
  unattended/CI contexts specifically (not beneficial when a human is already watching the session
  live — then you'd just use plan mode interactively)
- When chaining propose -> human-edit -> implement across two headless invocations, don't
  `--resume` the first session for the second call — pass the edited plan file fresh instead, so
  human edits can't be silently overridden by the model's memory of its own original draft
- Headless JSON envelope's `stop_reason` (top-level, this CLI's own field) is a different concept
  from the Messages API `stop_reason` (`tool_use` vs `end_turn`) from Week 1 — same name, different
  layer, classic exam distractor
