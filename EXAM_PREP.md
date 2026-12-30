# Claude Certified Architect -- Foundations (CCAR-F): Exam Prep Plan

Source of truth: the official **Exam Guide v1.2 (effective December 2026)**, linked from the
[certification page](https://anthropic-partners.skilljar.com/claude-certified-architect-foundations-certification).
Before booking, re-check the page for a newer guide version (see Resources).

`EXAM_PREP_RECAP.md` is the topic -> file index for revision. `CURRICULUM.md` is the ML side of the project.

---

## 1. Exam Facts

| | |
|---|---|
| Exam code | CCAR-F |
| Items | 60 scenario-based multiple-choice items |
| Structure | 4 scenarios, drawn at random from a bank of 6 |
| Duration | 120 minutes |
| Passing score | Scaled 720 on a 100-1,000 scale |
| Score report | Pass/fail, scaled score, percent-correct per domain |
| Fee | $125 USD (partner discount applied at Pearson checkout) |
| Validity | 12 months. On-time renewal = free, non-proctored assessment on the Partner Academy. Lapsed = full exam at full fee |
| Retakes | Wait 14 days after the 1st fail, 30 after the 2nd, 90 after the 3rd. Max 4 attempts per rolling 12 months, fee per attempt |
| Delivery | Pearson VUE: OnVUE online proctoring or a test centre. Reschedule/cancel up to 1 h before (online) or 48 h before (test centre) |
| Exam day | Government photo ID; the name must match the registration exactly |

## 2. Domains

| # | Domain | Weight |
|---|---|---|
| 1 | Agentic Architecture & Orchestration | 27% |
| 2 | Tool Design & MCP Integration | 18% |
| 3 | Claude Code Configuration & Workflows | 20% |
| 4 | Prompt Engineering & Structured Output | 20% |
| 5 | Context Management & Reliability | 15% |

## 3. Scenarios (4 of these 6 appear)

| # | Scenario | Primary domains | Closest project work |
|---|---|---|---|
| 1 | Customer Support Resolution Agent -- Agent SDK + MCP tools (`get_customer`, `lookup_order`, `process_refund`, `escalate_to_human`), 80%+ first-contact resolution | 1, 2, 5 | Days 8-9, 22, 26-27 |
| 2 | Code Generation with Claude Code -- slash commands, CLAUDE.md, plan mode vs direct execution | 3, 5 | Days 11-14, 30 |
| 3 | Multi-Agent Research System -- coordinator + search / document-analysis / synthesis / report subagents, cited reports | 1, 2, 5 | Days 3-4, 20, 23, 25 |
| 4 | Developer Productivity with Claude -- Agent SDK, built-in tools, MCP servers | 2, 3, 1 | Days 9, 26, 28 |
| 5 | Claude Code for CI/CD -- automated review, test generation, PR feedback, few false positives | 3, 4 | Days 14, 19, 29 |
| 6 | Structured Data Extraction -- JSON schema, validation, edge cases, downstream integration | 4, 5 | Days 17-18, 24 |

## 4. Scope

**Explicitly in scope:**
- Claude Code CLI: `-p`/`--print`, `--output-format json`, `--json-schema`
- Claude API: `tool_use` with JSON schemas, `tool_choice` (`"auto"`, `"any"`, forced), `stop_reason`, `max_tokens`, system prompts
- Message Batches API: 50% cost saving, up to 24 h window, `custom_id`, polling, no multi-turn tool calling
- JSON Schema: required vs optional, enums, nullable fields, `"other"` + detail string, strict mode
- Pydantic validation and validation-retry loops
- Built-in tools: Read, Write, Edit, Bash, Grep, Glob
- Few-shot prompting, prompt chaining
- Context windows: token budgets, progressive summarisation, lost-in-the-middle, scratchpad files, **sliding windows, tool-definition size**
- Sessions: resumption, `fork_session`, named sessions, context isolation
- Confidence: field-level scores, calibration on labelled sets, stratified sampling
- Agentic loops, multi-agent orchestration, subagent context, crash recovery via manifests
- Tool and MCP design: descriptions, splitting vs consolidating tools, naming, **resources for catalogues, tools for actions**
- MCP configuration: project vs user scope, env var expansion, several servers at once
- Error handling: structured errors, transient / validation / business / permission, local recovery before escalation
- Escalation: explicit criteria, honouring the customer's request, policy gaps
- CLAUDE.md hierarchy, `@import`, `.claude/rules/` globs
- **Claude Code enforcement and CI/CD controls: settings permissions, hooks, turn and spend limits, system-prompt flags, REVIEW.md**
- Commands and skills (scope, `context: fork`, `allowed-tools`, `argument-hint`); plan mode vs direct execution
- Iterative refinement: input/output examples, test-driven iteration, interview pattern
- Human review workflows; information provenance

**Out of scope:** fine-tuning or training models; API authentication, billing, account management;
language/framework detail beyond tool and schema config; deploying or hosting MCP servers; Claude's
internals, training, RLHF or Constitutional AI; embeddings and vector databases; computer use;
**vision/image analysis; streaming / server-sent events**; rate limits, quotas, pricing maths; OAuth
and key rotation; cloud-provider specifics; benchmarking; prompt caching beyond knowing it exists;
token-counting algorithms.

> Project features such as Vision or streaming in `CURRICULUM.md` Phase 6 are portfolio work, not exam prep.

---

## 5. Progress

| Week | Days | Focus | Status |
|---|---|---|---|
| 1 | 1-5 | Agentic loops, multi-agent orchestration | `[DONE]` (Day 1 script not yet run) |
| 2 | 6-10 | Hooks, sessions, tool design, MCP | `[DONE]` |
| 3 | 11-15 | Claude Code configuration, CI, Batch API | `[DONE]` |
| 4 | 16-20 | Prompt engineering, structured output | `[DONE]` |
| 5 | 21-25 | Context management and reliability (Domain 5) | `[DONE]` |
| 6 | 26-30 | Gap closure: uncovered task statements and v1.2 additions | `[NEXT]` |
| 7 | 31-36 | Official samples, mock exams, final review | `[ ]` |

### Task statement coverage

`Y` = covered, `~` = partly covered (the remaining part is scheduled), `-` = not yet covered.

| Task | Statement | Days | Status |
|---|---|---|---|
| 1.1 | Agentic loops for autonomous task execution | 1, 2 | Y |
| 1.2 | Multi-agent systems with coordinator-subagent patterns | 3, 4 | Y |
| 1.3 | Subagent invocation, context passing, spawning | 3, 4, 26 | Y |
| 1.4 | Multi-step workflows with enforcement and handoff | 27 | Y |
| 1.5 | Agent SDK hooks for tool call interception and data normalisation | 6, 27 | Y |
| 1.6 | Task decomposition strategies | 20 | Y |
| 1.7 | Session state, resumption, forking | 7, 26 | Y |
| 2.1 | Tool interfaces with clear descriptions and boundaries | 8, 20 | Y |
| 2.2 | Structured error responses for MCP tools | 8, 9 | Y |
| 2.3 | Distribute tools across agents, configure `tool_choice` | 17 -> 28 | ~ tool distribution |
| 2.4 | Integrate MCP servers into Claude Code and agents | 9 -> 28 | ~ MCP resources, user scope |
| 2.5 | Built-in tools (Read, Write, Edit, Bash, Grep, Glob) | 28 | - |
| 3.1 | CLAUDE.md hierarchy, scoping, modular organisation | 11 -> 29 | ~ permissions vs hooks vs CLAUDE.md |
| 3.2 | Custom slash commands and skills | 12, 13 | Y |
| 3.3 | Path-specific rules | 11 | Y |
| 3.4 | Plan mode vs direct execution | 14 | Y |
| 3.5 | Iterative refinement techniques | 30 | - |
| 3.6 | Claude Code in CI/CD | 14 -> 29 | ~ turn/spend limits, system-prompt flags, REVIEW.md |
| 4.1 | Explicit criteria to improve precision | 16 | Y |
| 4.2 | Few-shot prompting | 16 | Y |
| 4.3 | Structured output with tool use and JSON schemas | 17 | Y |
| 4.4 | Validation, retry and feedback loops | 18 | Y |
| 4.5 | Batch processing strategies | 15, 19 | Y |
| 4.6 | Multi-instance and multi-pass review | 19 | Y |
| 5.1 | Preserve critical information across long interactions | 21 | Y |
| 5.2 | Escalation and ambiguity resolution | 22 | Y |
| 5.3 | Error propagation across multi-agent systems | 23 | Y |
| 5.4 | Context in large codebase exploration | 25 | Y |
| 5.5 | Human review workflows, confidence calibration | 24 | Y |
| 5.6 | Information provenance in multi-source synthesis | 25 | Y |

### Open project items
- Run `agents/loop_basics.py` once (Day 1).
- `agents/hook_guard_path.py` exits with code 1 and prints to stdout, so it does **not** block. Fix on Day 29.
- `agents/hyperparam_advisor.py` calls `sys.stdout.reconfigure()` before its imports (5x flake8 E402). Move it after the imports, as `image_eval_loop.py` does.
- `InstructionsLoaded` experiment (`CLAUDE_AND_RULES.md` section 8): `nested_traversal` and `compact` loads not observed yet.

---

## 6. Study Log and Plan

Each day: **Built** (files), **Know** (exam facts), **Observed** (what the real runs showed),
**Anti-patterns**. Practice = 10 Claude-generated scenario questions unless stated.

### Week 1 -- Agentic Loops + Multi-Agent Orchestration `[DONE]`

#### Day 1 -- Minimal agentic loop (1.1) `[DONE]`, script not yet run
**Built:** `agents/loop_basics.py` (one `add_numbers` tool), `agents/agents_docs/loop_basics_explanation.md`.

**Know:**
- Continue while `stop_reason == "tool_use"`; any other value ends the loop. `end_turn` and
  `stop_sequence` are normal finishes; `max_tokens` (truncated) and `refusal` (declined) also end it,
  and the app may want to handle them separately.
- Never decide termination by parsing the assistant's text.
- Iteration caps are a safety backstop, not the primary stopping mechanism.

**Expected run:** a call that needs the tool gives `tool_use` then `end_turn`; a call that doesn't
gives `end_turn` immediately.

#### Day 2 -- Real tools: PSNR and SSIM (1.1) `[DONE]`
**Built:** `agents/image_eval_loop.py` -- `evaluate_psnr` / `evaluate_ssim` wrap `src/metrics.py`.

**Know:**
- A tool definition has `name`, `description`, `input_schema`.
- The loop is a fixed pattern; what changes per agent is tools, system prompt and context.
- `execute_tool(tool_name, tool_input)` receives `block.name` / `block.input`; the result goes back as a
  string (`json.dumps` for dicts) in a `tool_result` block.
- Message order per round: user -> assistant (`tool_use` blocks) -> user (`tool_result` blocks).

**Observed (pair 0000.png, noise_std=30):** Claude called both tools in one response (parallel tool
calls). PSNR 18.73 dB, SSIM 0.14 -- both "poor".

**Project note:** on Windows, `sys.stdout.reconfigure(encoding="utf-8")` (after the imports) avoids
crashes when Claude's output contains emoji.

#### Days 3-4 -- Coordinator + subagents (1.2, 1.3) `[DONE]`
**Built:** `agents/coordinator.py` (diagram: `agents/agents_docs/coordinator_BD.md`). Coordinator with
two delegation tools; Dataset Checker (file exists, image info) and Model Evaluator (PSNR, SSIM)
subagents; one shared `run_agentic_loop()`.

**Know:**
- Hub-and-spoke: the coordinator routes all communication, error handling and information flow.
- Subagents get only task-relevant context, passed explicitly in their prompt. They never inherit the
  coordinator's history.
- Parallel subagents = several delegation (`Task`) calls in **one** coordinator response.
- In the Agent SDK, `"Task"` must be in the coordinator's `allowedTools` or it cannot spawn subagents
  (see `TaskTool.md`).
- Keep each agent's tool set small and role-specific.

**Observed:** coordinator 3 iterations (check -> evaluate -> synthesise); Dataset Checker 3 (parallel
calls, then `end_turn`); Model Evaluator 2. Subagents never saw coordinator messages.

**Anti-patterns:** passing the full coordinator history to subagents; checking assistant text to end a loop.

#### Day 5 -- Practice: Domain 1 `[DONE]`

### Week 2 -- Hooks, Sessions, Tool Design, MCP `[DONE]`

#### Day 6 -- Hooks: deterministic enforcement (1.5, 3.1) `[DONE]`
**Built:** `.claude/settings.json` -- `PostToolUse` logger (`agents/hook_logger.py` ->
`agents/tool_call_log.txt`), `PreToolUse` path guards via `agents/hook_guard_path.py` (Write/Edit on
`C:\Program Files`, Read on `C:\ProgramData`), `InstructionsLoaded` logger. Reference: `Hooks.md`.

**Know:**
- Hooks are deterministic; prompt instructions are probabilistic. Business rules that must hold use hooks.
- Hooks run in the harness, outside the model and its message history.
- `matcher`: `"*"` / empty = all tools; plain names = exact match, `|` lists several (`"Edit|Write"`);
  any other character makes it a regex (`"mcp__image-enhancer__.*"`).
- Exit codes: `0` = proceed; `2` = block, **stderr** goes to Claude; any other code = non-blocking
  error, the action still runs. A `PreToolUse` hook can also block with JSON
  (`permissionDecision: "deny"` + reason).
- A blocked call reaches Claude as a tool error, not a crash.
- `PostToolUse` cannot prevent the call (the tool already ran). It can feed back to Claude, and in the
  Agent SDK it can transform the tool result before the model sees it (Day 27).
- Claude Code hooks fire for Claude Code's own tools, including MCP tools (`mcp__<server>__<tool>`).
  They do **not** fire for tool calls inside your own API scripts -- enforce those in your own
  `execute_tool` or with Agent SDK hooks.

**Observed:** the log captured `Write`, `TodoWrite`, `Edit`, `Bash`; the API-level tool calls inside
`coordinator.py` did not appear.

**Anti-patterns:** critical rules only in the system prompt; using `raise` or exit 1 to block (the
harness reads exit code 2 only); expecting `PostToolUse` to block.

#### Day 7 -- Session management (1.7) `[DONE]`
**Built:** `agents/session_demo.py` (modes `start`, `resume`, `fork`), `agents/agents_docs/Session.md`.

**Know:**
- A session is the message list: resume = reload it; fork = copy it and diverge.
- Resume gives the exact history, not a summary.
- Claude Code CLI: `--resume <id or name>` resumes that session; bare `--resume` opens a picker;
  `--continue` / `-c` loads the most recent session in the current directory (it skips `-p` and
  Agent SDK sessions); `--fork-session` (with `--resume` or `--continue`) creates a new session ID and
  leaves the original untouched.
- Serialise SDK content blocks with `.model_dump()` before storing them as JSON.

**Observed:** `start` saved 3 messages after step 1 (16 -> 32). `resume` continued 32 -> 42 -> 6.4807
without re-running step 1. `fork` from the same 3 messages produced 3210 -> 566.5686; the main session
stayed at 3 messages, the fork had 9.

**Anti-patterns:** relying on "most recent session" in pipelines (use an explicit ID or name);
re-summarising by hand when the exact history can be resumed.

#### Day 8 -- Tool descriptions + structured errors (2.1, 2.2) `[DONE]`
**Built:** `agents/image_eval_loop.py` -- rewritten descriptions, file-not-found / shape-mismatch / NaN
guards, 5 error tests.

**Know:**
- Descriptions are the main input to tool selection. Five parts: what it does (with thresholds);
  input format; a concrete example with its return value; edge cases; when **not** to use it (name
  the alternative tool).
- Structured error: `isError`, `errorCategory`, `isRetryable`, plus a human-readable
  description/context.
- Guide error categories: **transient** (timeouts, service unavailable -> retryable),
  **validation** (bad input), **business** (policy violation -> `retriable: false` plus a
  customer-friendly explanation), **permission**. The project's tools use finer labels (`not_found`,
  `invalid_input`, `processing_error`); on the exam, think in the guide's four.
- Access failure (`isError: true`) vs valid empty result (`isError: false`, no data) -- never conflate.
- Too many tools (e.g. 18 instead of 4-5) degrades selection.

**Observed:** all 5 tests pass -- missing file -> `not_found`, not retryable; 64x64 vs 128x128 ->
`invalid_input`, not retryable, both shapes in the context; NaN tensors make `psnr()` return `nan`, so
the `math.isnan` guard returns a non-retryable `processing_error`.

**Anti-patterns:** bare exception strings; `isError: false` on an access failure; `isRetryable: true`
for bad input.

#### Day 9 -- MCP integration (2.2, 2.4) `[DONE]`
**Built:** `agents/mcp_server.py` (FastMCP, stdio) exposing `get_psnr`, `get_ssim`,
`get_training_status`, `suggest_hyperparams` (later `get_recent_history`), each with the Day 8
description and error format; `.mcp.json`; `agents/mcp_test_agent.py`; `MCP_simple_example.md`,
`MCP_deep_dive.md`.

**Know:**
- Scopes: **project** = `.mcp.json` at the repo root, committed, shared; **user** = `~/.claude.json`,
  personal, all projects; **local** (the default for `claude mcp add`) = `~/.claude.json` under this
  project's path, personal. Same name in several scopes: no error, the highest-precedence definition
  is used whole (local > project > user).
- Secrets: `${VAR}` or `${VAR:-default}` expansion in `.mcp.json`, never literal tokens.
- Transports: `stdio` (local process), `http` (remote, recommended); `sse` is deprecated.
- Tools from all configured servers are discovered at connection time and available together.

**Observed:** `get_psnr` / `get_ssim` on pair 0000 -> 18.7343 dB / 0.1442 ("poor");
`get_training_status` read `outputs/last_checkpoint.pth` (epoch 30, best PSNR 30.6709);
`suggest_hyperparams` -> `on_track`; missing files -> `not_found`, not retryable.

**Project notes:** `@mcp.tool()` returns the original function, so it can be unit-tested directly.
FastMCP serialises results into `TextContent`; the client reads `json.loads(result.content[0].text)`.

**Anti-patterns:** a client that skips the `isError` check and assumes every call succeeded; literal
secrets in `.mcp.json`.

#### Day 10 -- Practice: Domains 1-2 `[DONE]`
20/20 (10 Domain 2, 10 mixed). Points worth keeping:
- A subagent's internal iterations don't count against the coordinator's budget; only its final
  result returns.
- Conditional hooks (e.g. env-var-gated path blocks) are a more realistic exam pattern than blanket
  blocks.

### Week 3 -- Claude Code Configuration + CI/CD `[DONE]`

#### Day 11 -- CLAUDE.md hierarchy + rules (3.1, 3.3) `[DONE]`
**Built:** root `CLAUDE.md` split into `.claude/rules/` (`conventions.md`, `linting.md` -> `**/*.py`;
`diagrams.md` -> `**/*.md`; `github-workflow.md` unscoped; later `skill-frontmatter.md`), plus
`src/CLAUDE.md` and `scripts/CLAUDE.md`. Reference: `CLAUDE_AND_RULES.md`.

**Know:**
- Levels: user (`~/.claude/CLAUDE.md`, not shared), project (`./CLAUDE.md` or `.claude/CLAUDE.md`,
  shared via git), directory (subdirectory `CLAUDE.md`). Files are additive; the more specific one
  wins on conflict.
- `.claude/rules/*.md` are auto-discovered. With no `paths:` they load at launch; with `paths:` globs
  they load only when Claude works with a matching file.
- Directory `CLAUDE.md` files load on demand, when Claude works in that directory.
- `@import` organises a file but loads the imported file at launch unconditionally, so it saves no
  context. Context is saved by `paths:` rules and directory files.
- Glob rules beat directory files for conventions spread across the tree (e.g. all test files).
- Diagnosing "a teammate doesn't get the instructions": they are in user-level, not project-level, config.
- Guide answer for "which memory files are loaded?": `/memory`. In practice `/context` shows
  launch-time files and their tokens, and the `InstructionsLoaded` hook traces lazy loads.

**Distractor (missed in Day 15 practice):** "`@import` is the only way to force a rule to load at
launch" -- false; a rule file without `paths:` already does. Watch for "true fact, false exclusivity".

#### Day 12 -- Custom slash commands (3.2) `[DONE]`
**Built:** `.claude/commands/verify.md` -- `/verify [lint|dataset|augmentation|smoke|<file>]`, fixed
run order, dataset failure skips augmentation, PASS/FAIL/SKIP summary.

**Know:**
- Project commands in `.claude/commands/` are shared via git; user commands in `~/.claude/commands/`
  are personal.
- A command is a prompt template; arguments arrive as `$ARGUMENTS` plain text.
- `argument-hint` only shows a usage hint; `[...]` optional / `<...>` required is convention only.

**Observed:** command files are picked up at session start -- a file created mid-session works only in
the next session. In a fresh session the project `/verify` took precedence over the built-in one.

#### Day 13 -- Skills with forked context (3.2) `[DONE]`
**Built:** `.claude/skills/review-model/SKILL.md` -- `context: fork`,
`allowed-tools: Read, Grep, Glob, Write(outputs/*.csv)`; checks `src/model.py` and
`src/checkpoint.py` against the code conventions; writes `outputs/review_results.csv` from
`assets/review_results_template.csv`.

**Know:**
- `SKILL.md` frontmatter: `context: fork` (isolated sub-agent context), `agent` (which agent type runs
  the fork, e.g. `Explore`), `allowed-tools`, `argument-hint`.
- `context: fork` works for commands too. Choose a skill for progressive disclosure (`references/`,
  `scripts/`, `assets/` loaded lazily), `user-invocable: false`, or a multi-file package.
- Skills = on-demand workflows; CLAUDE.md = always-loaded universal standards.
- Personal variants go in `~/.claude/skills/` under a different name, so teammates are unaffected.

**Observed:** like commands, a new skill -- or an edit to `SKILL.md` -- took effect only in the next
session. `/context` before and after -- the main context grew only by the final result. A
deliberate `bias=True` at `src/model.py:30` was flagged FAIL with the right reason; reverting gave
10/10 PASS. Overwriting an existing CSV still asked for approval despite the scoped `Write`
permission; the skill failed safe and left the file untouched.

#### Day 14 -- Plan mode + headless CLI (3.4, 3.6) `[DONE]`
**Built:** plan for the Phase 5.3 inference script (`~/.claude/plans/refactored-wobbling-torvalds.md`);
`PlanMode.md`; `CI_headless_notes.md` (real `claude -p` runs).

**Know:**
- Plan mode: large or multi-file changes, several valid approaches, architectural decisions. Direct
  execution: simple, well-scoped changes (a single-file fix with a clear stack trace). Common
  combination: plan to investigate, then execute directly.
- The Explore subagent isolates verbose discovery and returns a summary.
- `-p` / `--print` = non-interactive (no hang waiting for input).
- `--output-format text | json | stream-json`. The JSON envelope has `result`, `session_id`,
  `total_cost_usd`, usage, `is_error`, `permission_denials` and a CLI-level `stop_reason` (a different
  layer from the Messages API field).
- `--json-schema` puts the validated result in `structured_output`. Check that it exists and that
  `is_error` is false before using it.
- `--permission-mode`: `default`, `acceptEdits`, `plan`, `auto`, `dontAsk`, `bypassPermissions`.
  `acceptEdits` auto-approves file edits, not arbitrary commands; pre-approve commands with
  `--allowedTools "Bash(flake8 *)"`.
- Headless `--permission-mode plan` = an unattended "propose without writing" job. Implement an
  approved plan in a fresh run that is given the (possibly human-edited) plan file; don't `--resume`
  the planning session.
- Plan files live in `~/.claude/plans/<slug>.md` and persist after the session.

**Observed:** without permission, headless runs stop cleanly with `permission_denials` populated (no
hang); `acceptEdits` still denied `flake8` under Bash. A plan-mode rejection can be a real change
request or just a question -- the harness doesn't tell them apart.

#### Day 15 -- Batch API + practice (4.5) `[DONE]`
**Built:** `agents/batch_eval_demo.py` (10 requests, `custom_id="pair-0000".."pair-0009"`, poll, match
results), `BatchAPI.md`.

**Know:**
- 50% cost saving; up to 24 h to process; no webhook -- poll `processing_status`.
- Each request = `custom_id` + normal Messages params; streaming is rejected; no multi-turn tool
  calling inside a request.
- Not for blocking work (pre-merge checks, CI gates); use it for non-blocking work such as a nightly
  evaluation.

**Observed:** batch of 10 -> 10/10 succeeded in about 75 s. Results came back **out of order**
(`pair-0008` first) -- `custom_id` matching is mandatory.

**Practice:** 9/10 -- the miss was the `@import` exclusivity distractor (Day 11).

### Week 4 -- Prompt Engineering + Structured Output `[DONE]`

#### Day 16 -- Explicit criteria + few-shot (4.1, 4.2) `[DONE]`
**Built:** `agents/hyperparam_advisor.py` -- async agentic loop whose tools run over MCP stdio; adds
`get_recent_history(n)` to `mcp_server.py`; `ExplicitCriteria_FewShot.md`.

**Know:**
- Explicit, checkable criteria ("val_psnr gain < 0.1 dB over 3 epochs AND val_loss not rising ->
  `reduce_lr`") raise precision; vague instructions ("be conservative") don't.
- Criteria only work if a tool returns the raw numbers to check them against, not just a verdict or a
  single latest value.
- 2-4 targeted few-shot examples; show the **reasoning** for ambiguous cases, not just the label.
- When two signals can disagree (the advisor's 0.1 dB rule vs `suggest_hyperparams`' 0.05 dB rule), the
  prompt must say how to handle it (here: name the mismatch).

**Observed:** the real checkpoint gave `on_track` (+2.22 dB over 3 epochs). A decelerating-but-still-
improving synthetic curve was called `on_track` with an explicit reference to the "still improving"
example -- the reasoning examples work. A flat curve gave `reduce_lr`; a diverging one gave
`increase_augmentation`.

#### Day 17 -- Structured output: tool use, JSON schema, `tool_choice` (4.3, 2.3) `[DONE]`
**Built:** `agents/quality_reporter.py` (metrics computed locally, then one forced
`report_image_quality` call); `agents/tool_choice_experiments.py`; `StructuredOutput_ToolChoice.md`.

**Know:**
- `tool_choice`: `"auto"` (may answer in text), `"any"` (must call a tool, model picks which),
  `{"type": "tool", "name": ...}` (must call that tool).
- Action tool (run it to get the output) vs structured-output tool (`tool_use.input` **is** the
  answer). A `tool_use` block is a request, never a result.
- Schema rules: `required` is a top-level array beside `properties`; a tool has only `name`,
  `description`, `input_schema` (no output schema); `enum` goes with `"type": "string"`. Optional = left
  out of `required`; nullable = the type allows `null`, so the model can say "absent" instead of
  inventing a value; `"other"` + a detail string keeps enums extensible; strict mode removes syntax
  errors.
- Schemas guarantee **structure, not semantics** (e.g. line items that don't sum to the total still pass).
- If `max_tokens` truncates a forced call, a complete `tool_use` block may not exist.

**Observed:** pair 0000 -> 18.7343 dB, 0.1442, verdict "poor". Forced `get_psnr` on a weather question
fired anyway with made-up arguments; `"any"` picked the zero-argument `get_training_status`; `"auto"`
answered in plain text. A prompt claiming 12.4 dB / 0.11 were "outstanding" still got "poor" --
thresholds in the tool description resisted the framing. A hand-built
`{"psnr_db": 12.4, "ssim": 0.11, "verdict": "excellent"}` passed `jsonschema.validate`.

#### Day 18 -- Validation, retry, feedback loops (4.4) `[DONE]`
**Built:** `validate()` + capped retry loop in `quality_reporter.py`.

**Know:**
- Retry with the **specific** error: the failed values and the violated rule, not "invalid, try again".
- Retries fix format and consistency errors; they can't fix information missing from the source.
- Cap retries and give a clear terminal error. Success and terminal failure return different shapes,
  so the caller checks `isError` first.
- Fields used for failure tracking (`detected_pattern`) come from a deterministic check, not the
  model's self-assessment.
- Self-correction designs: extract `calculated_total` beside `stated_total` and flag mismatches.

**Observed (mocked Claude):** wrong verdict -> retry prompt with the values and expected tier ->
corrected on attempt 2 (`detected_pattern: "none"`). Never-correcting model -> exactly 3 calls, then
`isError: true`, `processing_error`, `detected_pattern: "verdict_too_optimistic"`.

**Anti-patterns:** generic retry prompts; uncapped retries; self-reported confidence as the audit signal.

#### Day 19 -- Batch strategy + multi-instance / multi-pass review (4.5, 4.6) `[DONE]`
**Built:** `select_failed_requests()` + `resubmit_failed()` in `batch_eval_demo.py`; an independent
review of a real advisor verdict.

**Know:**
- Result types: `succeeded`, `errored`, `canceled`, `expired` (the last three aren't billed). Resubmit
  `expired`, `canceled` and transient errors unchanged, matched by `custom_id`;
  `invalid_request_error` must be fixed first, never blindly resubmitted.
- Most batches finish within an hour, but only 24 h is guaranteed and expirations rise under load. For
  an SLA of S hours, submit early enough to leave time to resubmit failures (e.g. a 30 h SLA leaves 6 h).
- Self-correction chains (draft -> critique -> refine) improve output. **Auditing** a decision needs an
  independent instance that sees only the final output, not the generator's reasoning.
- Multi-pass review: per-file local passes plus a separate cross-file integration pass.
- Project split: sync API for pre-merge checks; batch for nightly evaluation.

**Observed:** the advisor said `on_track` and dismissed an epoch-29 spike as "atypical". An isolated
reviewer (raw metrics + criteria + verdict only) agreed "with reservations": val_loss x6, val_psnr
-6 dB, val_ssim 0.74 -> 0.63 -- instability that the 3-way taxonomy has no category for.

#### Day 20 -- Task decomposition + review (1.6, 2.1) `[DONE]`
**Built:** `TaskDecomposition.md`.

**Know:**
- Prompt chaining (fixed sequence, set at design time) suits predictable multi-aspect reviews; dynamic
  decomposition (the plan adapts to what each step finds) suits open-ended investigation.
- Open-ended tasks: map the structure, find high-impact areas, then a prioritised plan that adapts.
- Delegation mechanics and decomposition strategy are independent. `coordinator.py` delegates but is a
  fixed chain, only because of its numbered system prompt. Distractor: "it uses subagents, therefore
  it is dynamic".
- Overlapping tools (`analyze_content` vs `analyze_document`) confuse selection; `get_psnr` /
  `get_ssim` avoid it with distinct metrics, units and thresholds in their descriptions.

**Practice:** 10 Domain 4 questions, wrong answers traced to their task statements.

---

### Week 5 -- Context Management & Reliability (Domain 5) `[DONE]`

#### Day 21 -- Long-interaction context (5.1) `[DONE]`
**Built:** `agents/experiment_logger.py` (Phase 6.4), step by step:
1. Fetch `get_training_status` + `get_recent_history` over MCP and look at the raw output.
2. `trim()` -- reduce both to epochs trained, best epoch, best val PSNR, SSIM at the best epoch, and
   the last 5 val_loss values keyed by epoch.
3. 6 scripted turns sending the full history (`--full`).
4. Sliding window -- only the last 2 exchanges are sent.
5. Case facts block -- built once by code, first in the system prompt every turn, SHA-256 checked.
6. Placement test -- facts at the top vs in the middle of a padded prompt (`--pad`, `--placement`).

**Know:**
- Progressive summarisation loses numbers, percentages, dates and stated expectations.
- Lost in the middle: start and end of a long input are used reliably; the middle may be missed. Put
  key findings first and use explicit section headers.
- Tool results pile up in context out of proportion to their relevance (40+ fields when 5 matter):
  trim to the relevant fields **before** they enter the conversation; after that they are re-sent
  every turn.
- Each API request must carry the full conversation history. The API is stateless: what is not in this
  request does not exist for the model.
- Full history: each request grows linearly, the session's total input cost grows quadratically.
- **Sliding windows** bound the request size but silently drop early facts. Also count the context
  that **tool definitions** consume on every request.
- Case facts block: transactional facts (amounts, dates, IDs, statuses) kept in every prompt, outside
  the summarised history, never re-summarised. For multi-issue sessions, keep structured per-issue data
  in a separate layer.
- Put the block in the system prompt: it sits outside `messages`, so the window can't drop it; it is
  at the start of context; a stable prefix is cacheable. Trade-off: facts that change mid-session mean
  rebuilding the block (and losing the cache).
- Prove "unchanged" by hashing what is actually **sent** (sliced from the outgoing request), not the
  variable it was built from; fail loudly on a mismatch.
- A "say UNKNOWN, never guess" rule turns a lost fact into a visible gap instead of a confident
  hallucination.
- Subagents return structured facts plus metadata (dates, sources, method), not long reasoning, when
  the downstream budget is tight.

**Observed (last_checkpoint.pth: best epoch 25, PSNR 30.6709 dB, SSIM 0.7503):**
- Trimming: 1,328 chars of raw tool output -> 180 chars. `get_training_status` pairs `best_psnr`
  (epoch 25) with `latest.val_ssim` 0.7714 (epoch 30) -- reporting them together mixes two epochs.
  SSIM at the best epoch is 0.7503, so `latest` was dropped.
- Full history: input tokens 196 -> 280 -> 344 -> 389 -> 434 -> 505; cumulative 2,148. Recall PASS.
- Window of 2: capped at 5 messages, ~207-231 tokens after turn 3; cumulative 1,486. Turn 6 recall
  `UNKNOWN` -- turn 1 had slid out.
- Window, turn 5: "**Phase 7** training executed on CPU" -- the planned UNet (turn 4) blended with the
  CPU note while both were still in the window. Not seen again in 6 later runs: a random slip, so judge
  from several trials, not one.
- Window + facts: hash identical on all 6 turns, recall PASS. Cumulative 2,451 -- **more** than full
  history, because the block adds ~140 tokens a turn. Window + facts only pays off in long sessions;
  choose by expected session length.
- Placement at ~12k tokens (300 synthetic archive lines with near-identical numbers): top 3/3, middle
  3/3. No difference because 12k is small for a 200k window **and** the block has a unique header
  that the question matches ("CURRENT RUN"). The header alone protected it. Not run (cost): unlabelled
  facts in the middle, or ~120k tokens, which are the conditions where middle placement should fail.

**Anti-patterns:** raw tool output kept in history; letting Claude rewrite or re-summarise the facts
block; facts only in an early user message (the window drops them); pairing values from different
epochs/records; unlabelled key facts buried in the middle of a long prompt; trend labels ("falling")
without the numbers behind them; concluding from a single run.

#### Day 22 -- Escalation and ambiguity (5.2) `[DONE]`
**Built:** `escalate` verdict in `agents/hyperparam_advisor.py`, step by step:
1. `check_escalation()` -- plain-code rule: val_loss more than X% above its best-so-far for N epochs
   in a row. Constants `ESCALATE_RISE_PCT` / `ESCALATE_EPOCHS`.
2. Threshold tuned on the real run: 50%/3 -> 100%/3 (at least double the best, 3 epochs in a row).
3. `SYNTHETIC_RUNS` -- `mild` (1.55-1.85x) and `severe` (2.10-2.90x). Same 7 healthy epochs, then
   train falling + val rising, so both match criterion 2; only the size of the rise differs.
4. System prompt: criterion 4 (escalate), checked **first** and overriding 1-3; one-spike exception;
   Examples 4-6 (recovered spike -> on_track, 1.93x -> increase_augmentation, 2.4x+ -> escalate).
5. `--test` mode: each run saved as a temp checkpoint; `checkpoint_path` forced into every tool call
   so the **real** MCP tools read it.
6. `computed` block in `mcp_server.get_recent_history` -- best_val_loss/epoch and last-3 slices and
   ratios, calculated in code over the whole run. Prompt says use them as given.
7. `submit_verdict` tool (`strict: true`, enum verdict, criterion, justification, handoff) replaces
   the `VERDICT:` text line. Local tool: the loop catches it; it never goes to the MCP server.

Side changes: `sys.stdout.reconfigure()` moved below the imports (E402 fixed). The `computed` block
makes `get_recent_history` output longer, so Day 21's 1,328-char "before trim" figure is now higher.

**Know:**
- Valid triggers: the customer asks for a human (honour it immediately, no investigation first);
  policy is ambiguous or silent on the request; no meaningful progress.
- If the issue is in scope, acknowledge frustration and offer to resolve; escalate if the customer
  repeats the request.
- Sentiment and self-reported confidence are not reliable complexity signals.
- Several matches -> ask for another identifier; never pick heuristically.
- Put explicit escalation criteria with few-shot examples in the system prompt.
- A threshold needs **size and duration**. Size alone fires on one-off spikes.
- **Over-escalation is a failure too.** Alerts that fire on normal noise get ignored. Tune the line
  against real data, not numbers that sound reasonable.
- When two criteria match, the prompt must state the order. Escalate is checked first, or the model
  stops at the milder fix.
- The model can only choose verdicts the prompt lists. A verdict that exists only in code does
  nothing.
- Few-shot examples should sit close to the line on both sides, and must **not** copy the test data.
  Otherwise a pass only shows the model can copy.
- Hand off with a self-contained structured summary: the human never saw the conversation.
- Prompt instructions are guidance (followed most of the time). Code is enforcement: a hook, a gate
  or a post-check, for rules that must always hold.
- **Calculations in code, reasoning in the model.** Slicing, ratios and thresholds are computed by a
  deterministic tool; the model interprets the results.
- Output that code reads -> `tool_use` + JSON schema with `strict: true` (Domain 4.3). Without
  `strict`, an enum is only a hint. `strict` guarantees the **shape**, not that the answer is
  **correct**. With `tool_choice: auto` the call itself is not guaranteed, so handle "no call".

**Observed:**
- Real run (val set = 20 images, val_loss jumps 2-6x epoch to epoch) under 50%/3: fired at epochs 4,
  5, 12, 28, 29 on a healthy run (best at 25, ended 0.0010). 100%/3: no alarms. Epoch-29 spike
  (7.05x) sits between 1.91x and 1.10x, so duration blocks it.
- Run 1 (text verdict): both PASS, but in `mild` the model's "last 3 epochs" were wrong -- train_loss
  from epochs 7-9, val_loss from 7, 8 and 10. The verdict was right only because criterion 2 needs
  direction, not exact values. The criterion-4 ratios were right (the prompt walked through them).
- Run 2 (`computed` block): `mild` numbers all correct, but `mild` FAILED -- `**VERDICT:
  \`increase_augmentation\`**` with backticks broke the regex. A format instruction held 3 of 4 times.
- Run 3 (`submit_verdict`): both PASS, verdict read from a field. `severe` still wrote "26.99 -> 22.37
  dB over epochs 8-10 (4.62 dB)" -- 26.99 is epoch 7; the real drop is 1.40 dB. PSNR change is not
  in `computed`, so the model worked it out itself and was off by one epoch again.
- `severe` escalated even though its own tool `suggest_hyperparams` said `increase_augmentation`.
- Gaps: one escalate-side example (Example 6), not 2-3. The 2.0 threshold lives in two places
  (`ESCALATE_RISE_PCT` and the prompt text) and can drift. `handoff` is one free-text string, not
  an object with fields. Each case was run once per variant, not repeated.

**Anti-patterns:** threshold on size alone; picking thresholds without testing them on real data; a
new verdict only in code, not in the prompt; criteria with no stated order; few-shot examples that
copy the test cases; asking the model to slice lists or divide numbers that decide the verdict;
parsing a verdict out of free text; trusting a PASS that checks only the final word; a guard that
silently fixes the model while you are evaluating the prompt.

#### Day 23 -- Error propagation across agents (5.3) `[DONE]`
**Built:** structured error propagation in `agents/coordinator.py`, step by step:
1. Offline demo (fake client, no API cost): a network error inside the Dataset Checker went up
   through `execute_tool` and crashed the whole coordinator. A `max_tokens` stop returned the bare
   string `"(loop exited unexpectedly)"` as if it were the report.
2. `run_agentic_loop` records every tool call in `attempted`. `failure()` returns structured error
   context: `status`, `agent`, `error` (type, detail, `isRetryable`), `impact`, `attempted`,
   `partial_results`, `alternatives`. API exceptions are caught after the SDK's own 2 retries.
3. Fix: `alternatives` contradicted `isRetryable` ("retry" offered on a non-retryable error).
   Subagents now list only their domain alternatives; `failure()` adds "retry" only if retryable.
4. Coordinator prompt: "couldn't check" is not "found a problem"; retry once if retryable, then
   pick from `alternatives`; a checker failure does not block the evaluator; never fill a gap with a
   guess; Coverage section with COMPLETE / UNAVAILABLE / SKIPPED.
5. `tool_result` sets `is_error: true` for a subagent `status: "error"` or a tool `isError`.
6. Test hooks: `--simulate network` (the checker's 2nd API call fails, after real tool calls) and
   `--simulate missing` (the high image does not exist: a real finding, not a failure).
7. `impact` field per subagent; the gap line is built by code (`SUBAGENT_LAST`, latest result per
   subagent, so a successful retry clears the gap) and placed on line 1 of the report.

Side change: E402 and trailing-whitespace lint errors in `coordinator.py` fixed.

**Know:**
- Structured error context = failure type, what was attempted, partial results, alternatives. It lets
  the coordinator choose a recovery.
- Generic statuses ("search unavailable") hide that context.
- Both are anti-patterns: suppressing errors as empty success, and killing the whole workflow on one
  failure.
- Subagents recover locally from transient errors and propagate only what they can't fix, with partial
  results.
- Synthesis output carries coverage annotations: which findings are well supported, which areas have
  gaps.
- A plain exception propagates up and kills everything unless something catches it and turns it into
  data. Catch at the subagent boundary.
- **Stop vs continue** depends on dependency: stop when the next step needs the failed result or
  acting without it is unsafe or irreversible; continue with a gap when it is independent. Here the
  checker is a pre-check, not an input to the evaluator.
- Three outcomes, kept apart: **couldn't check** (gap), **checked and found a problem** (finding),
  **checked and found nothing** (clean). A tool-level `isError` (not_found) inside a completed
  subagent is a finding, not a failure.
- Every field of an error must point the same way: `isRetryable: false` with "retry" as an
  alternative makes the coordinator retry something that cannot succeed.
- `detail` says what broke; `impact` says what it means for the caller. The caller needs both.
- Put the gap where it can't be missed: line 1, next to the verdict (Day 21's "key findings first").
  If its position must be guaranteed, code adds it: code already knows which subagent failed.

**Observed:**
- `--simulate network` (run 1): retried once (isRetryable), then continued to the evaluator (PSNR
  18.73 dB, SSIM 0.1442). Partial results carried: both files exist; dimensions not claimed. But the
  headline verdict "Significant Quality Degradation" had no caveat; the gap was only in the last
  table.
- `--simulate missing`: checker COMPLETE ("pair invalid"), evaluator SKIPPED. The model invented
  SKIPPED itself; it was then added to the prompt.
- Normal run: both COMPLETE, no gap line. A clean result was not reported as a failure.
- Prompt rule "line 1 must start with COVERAGE GAP:": gap moved from the last table to line 3 of 20
  (after `---` and a heading, in bold). Intent followed, exact format not -- a strict check failed.
- Code-built gap line: line 1 PASS. But the model still wrote "Both files are readable" --
  `get_image_info` never ran, so readability was a guess presented as a fact. It also added its own
  `## COVERAGE GAP` heading despite "do not write that line yourself".
- Order varies between runs: once retry-then-evaluate, once evaluate-then-retry. Both allowed.

**Anti-patterns:** no try/except at the subagent boundary; a bare status string passed on as if it
were the report; treating every tool `isError` as a subagent failure; stopping the whole workflow
when the next step is independent; error fields that contradict each other; a coverage note only at
the end; reading more into partial results than the tools actually confirmed.

#### Day 24 -- Human review and confidence calibration (5.5) `[DONE]`
**Built:** `scripts/segment_eval.py`, step by step (offline, no API cost, images generated in memory):
1. 100 labelled images at three noise levels (std 15 / 30 / 60; 45 / 45 / 10 images), run through
   `best_model.pth`. Pass = PSNR of 28 dB or higher (chosen for the exercise). Aggregate only.
2. Per-segment breakdown next to the aggregate.
3. `estimate_noise()` -- noise estimated from the input alone, as a stand-in for confidence. The CNN
   gives no confidence score, and PSNR needs the clean image, which a real photo doesn't have.
4. `calibrate()` -- pass rate per estimated-noise band on 400 other labelled images; the cutoff is
   where the pass rate first drops below 98%.
5. Routing by cutoff, then a stratified random sample (5 per segment) of the accepted images.

**Know:**
- Aggregate accuracy (e.g. 97%) can hide a bad document type or field: break results down by segment
  before reducing human review. Keep the segment label with every result.
- An aggregate only holds for the mix it was measured on.
- Stratified random sampling of high-confidence outputs measures error rates and finds new error
  patterns. Simple random sampling follows volume, so small groups get few checks.
- Reviewing only low-confidence outputs never finds confident-but-wrong ones.
- Field-level confidence must be calibrated on a labelled validation set before it routes review.
- **Confidence** is what the model claims; **accuracy** is how often it was right. "98% required" is
  an accuracy rule; calibration turns it into a confidence cutoff, one per field.
- Route low-confidence or contradictory-source cases to humans first; reviewer time is scarce. High
  confidence never cancels a contradiction.
- Reduce review to a sample, never to zero. Findings feed back: fix the cause, then recalibrate.

**Example A -- invoice reading (invented numbers):** 1,000 invoices, 97.0% correct overall.

| Type | Invoices | Errors | Accuracy | Decision |
|---|---|---|---|---|
| Typed PDF | 700 | 4 | 99.4% | Accept, spot-check a sample |
| Scanned | 250 | 6 | 97.6% | Route by field confidence, spot-check a sample |
| Handwritten | 50 | 20 | 60.0% | Review all |

- If handwritten grows to 300 of 1,000, the overall figure falls to about 87% with the same model.
- Confident but wrong: a new supplier's `03/04/2026` read as 3 April instead of March 4. The random
  sample can catch it; the confidence score can't. Fix: use the supplier's known format, else flag
  it. Make "new supplier" its own group, because a small sample can miss a rare supplier.

| Model's confidence | Total: correct | Date: correct | Date after a prompt fix |
|---|---|---|---|
| 95-100% | 99% | 88% | 99% |
| 85-94% | 98% | 74% | 93% |
| Below 85% | 81% | 52% | 70% |

- With 98% accuracy required: total skips review at 85+ confidence; date is always reviewed, and at
  95+ after the fix (so a date at 91% goes to review).
- Stated total 1,250 but line items add up to 1,150: a person checks it, even at 97% confidence.
- Review order: handwritten -> contradiction -> field below its cutoff -> else accept and sample.

**Example B -- image model (measured):**

| Segment | Images | PSNR | SSIM | Pass |
|---|---|---|---|---|
| ALL | 100 | 30.89 dB | 0.7752 | 90% |
| light | 45 | 32.29 dB | 0.8857 | 100% |
| medium | 45 | 30.96 dB | 0.7515 | 100% |
| heavy | 10 | 24.22 dB | 0.3841 | **0%** |

- Calibration: every band below an estimated noise of 40 passed 100%; 40-45 passed 32.1%; above 45,
  0%. Cutoff: review at 40 or higher.
- Routing: 10 to review (all 10 failures, all heavy), 90 accepted (0 failures). Sample: 0 failures
  in 5 light and 5 medium.
- This is cleaner than real life: noise is the only thing that varies. Blur or darkness would not
  raise the noise estimate, so only the random sample could reveal those failures.
- 0 failures in a sample of 5 is weak evidence; a real error-rate estimate needs a larger sample.

**How they map:** invoice type = noise level; correct value = PSNR of 28 dB or higher; known answers =
clean target image; field confidence = estimated noise (reversed: higher means less trust).

**Anti-patterns:** cutting review on the aggregate alone; reviewing only low-confidence outputs;
using a confidence score that was never calibrated; one cutoff for all fields; using the required
accuracy as the confidence cutoff; stopping spot checks once accuracy looks good.

#### Day 25 -- Codebase context, provenance, Week 5 review (5.4, 5.6) `[DONE]`
**Built:** `agents/agents_docs/ContextMgmt_Provenance.md` and source tracking in `agents/coordinator.py`,
step by step:
1. Subagents return `report` + `sources` (id, tool, input, result), recorded by code.
2. Coordinator prompt: cite a source id after every fact; "Findings" (measured) kept apart from
   "Interpretation" (the model's reasoning).
3. `check_citations()` -- flags unknown ids, uncited or mismatched decimals, uncited findings.
4. `check_file_exists` description fixed (it promised "readable" but only checked existence); the
   PSNR/SSIM tools now return their thresholds.

**Know (5.4):**
- Long sessions degrade: answers drift to "typical patterns" instead of the specific classes found earlier.
- Scratchpad files persist key findings across context boundaries.
- Subagents (e.g. "find all test files") isolate verbose exploration; summarise one phase before
  spawning the next.
- Crash recovery: each agent exports state to a known location; the coordinator loads a manifest on
  resume and injects it into the prompts.
- `/compact` reclaims context during long exploration.

**Know (5.6):**
- Summaries lose attribution unless claim-source mappings (URL, document, excerpt) travel with every claim.
- Conflicting figures from credible sources: keep both, annotated with their sources; let the
  coordinator reconcile.
- Carry publication or collection dates so time differences aren't read as contradictions.
- Separate well-established from contested findings; match the format to the content (tables for
  financial data, prose for narrative, lists for technical findings).

**Observed (details in `ContextMgmt_Provenance.md`):**
- A citation shows where to look, not that the claim is true: "heavily compressed" cited a real SSIM
  result, but SSIM can't show the cause (it was noise).
- After the Findings / Interpretation split, every finding was cited; the 4 flags were numbers
  repeated in Interpretation without an id. Two real runs, so an observation, not proof.
- Gap: `coordinator.py` has no state files or manifest, so a crash loses all finished results.

**Practice:** 8/10 on Domain 5. Both misses were 5.2 (escalation), one in each direction:
- Customer asks for a human -> escalate **immediately**. Missed by asking for the reason first.
- Customer is angry but doesn't ask for a human, and the issue is in scope -> **acknowledge and offer
  to fix it**. Missed by escalating because of the anger.
- Rule: the trigger is the **request** for a human, not the emotion. Escalate if they then ask.

**Anti-patterns:** adding sources at the end; treating a cited claim as verified; mixing measurements
and guesses; averaging conflicting figures; relying on `/compact` for exact values.

---

### Week 6 -- Gap Closure `[NEXT]`

#### Day 26 -- Agent SDK coordinator + sessions (1.3, 1.7) `[DONE]`
**Built:** `agents/sdk_coordinator.py` and `agents/agents_docs/AgentSDK.md`, step by step:
1. Image tools from `coordinator.py` wrapped with `@tool`, served by an in-process MCP server.
2. Two `AgentDefinition`s, each limited to its own tools.
3. Coordinator with a goal-based prompt, spawning both subagents in one response.
4. `--ask` with `--session` (resume) and `--fork`.

**Know:**
- `AgentDefinition`: description, system prompt and tool restrictions per subagent type.
- Exam answer (guide v1.2, Dec 2026): `allowedTools` must include `"Task"` for a coordinator to invoke
  subagents.
- Code today: the tool was renamed `Agent` in Claude Code 2.1.63. Write `"Agent"` in `allowed_tools`;
  `Task` still works as an alias in settings and agent definitions. `tool_use` blocks say `"Agent"`,
  the `system:init` tools list still says `"Task"`, so match both when detecting a spawn.
- In the current SDK `allowed_tools` pre-approves tools; it does not define which tools exist.
- Subagents share no memory between invocations: pass prior findings in full in the prompt, with
  content separated from metadata (source, document, page).
- Coordinator prompts state goals and quality criteria, not step-by-step procedures.
- Iterative refinement: the coordinator checks the synthesis for gaps, re-delegates targeted queries,
  and re-runs synthesis until coverage is enough.
- Sessions: `--resume <session-name>` for named investigations; `fork_session` to branch from a shared
  baseline; after files change, tell the resumed agent what changed; if earlier tool results are
  stale, a new session with a structured summary beats resuming.

**Observed (details in `AgentSDK.md`; 4 Haiku runs, $0.0157 in total):**
- Both `Agent` calls had the same message id, so they were spawned in parallel.
- The coordinator left the image tools to its subagents, but only the prompt stopped it.
- Two forks got new ids; the resumed original kept its id and knew nothing about them.
- `setting_sources=[]` did not keep auto-memory out. It is now switched off in `env`, not yet
  confirmed with a live run.
- Gap: iterative refinement was discussed, not built.

**Practice:** 4/4 on 1.3 and 1.7. On the 5.2 re-check, the first two were missed (same swap as Day 25)
and the next two were right. Look for the words asking for a human, not the tone.

**Anti-patterns:** agent names in `allowedTools` instead of `Task`; "the pair we just checked" in a
subagent prompt; one `Task` call per response for independent work; forking after one idea has already
been discussed; resuming without saying which files changed.

#### Day 27 -- Enforcement, hooks, handoff (1.4, 1.5) `[DONE]`
**Built:** in `agents/sdk_coordinator.py`, step by step (reference: `AgentSDK.md` section 7):
1. Prerequisite gate (`PreToolUse`): no PSNR/SSIM until both images are verified with the same size.
2. Recorder (`PostToolUse`) that stores what the Dataset Checker really read; the gate uses only that.
3. Threshold block (`PreToolUse`): over 50 epochs in total is denied and redirected to `escalate_to_human`.
4. Structured handoff: required fields from Claude, plus the ID and limits added by code.
5. Normaliser (`PostToolUse`): Unix/ISO times and exit codes become UTC and `success`/`failed`.

**Know:**
- Prompt instructions have a non-zero failure rate. When order must be guaranteed (identity check
  before a refund), use a programmatic prerequisite gate.
- Agent SDK `PreToolUse` hooks block policy-violating calls (e.g. refunds over $500) and redirect to
  another workflow (human escalation).
- `PostToolUse` hooks normalise mixed formats from different tools (Unix timestamps, ISO 8601, numeric
  status codes) before the model sees them.
- Escalation handoff = structured summary (customer ID, root cause, amount, recommended action) for a
  human who can't see the transcript.
- Multi-concern requests: split into items, investigate in parallel with shared context, synthesise
  one resolution.

- A denial reason says three things: what was blocked and why, what not to do (reduce, split), and where
  to go instead. The agent must also have the escalation tool.
- Root cause = the customer's underlying problem (item arrived damaged), not the rule that blocked the agent.
- One blocked item does not stop the others in a multi-concern request.

**Observed (3 Haiku runs, $0.0060 in total):**
- Hooks set on the coordinator also ran for the subagents' tool calls.
- 200 epochs: denied, then Claude escalated without trying a smaller run. Only the denial is guaranteed.
- `updatedToolOutput` replaced the result: Claude read the converted values.
- Three-part request: two status checks in parallel, then training (denied), escalation, one combined answer.
- `background=False` did not make the coordinator wait for its subagents; cause not known.
- Gaps: the pair gate's denial is tested offline only; a human's approval is not stored, so a retry
  after approval would still be denied.

**Practice:** 4/4 on 1.4 and 1.5.

**Anti-patterns:** a stronger prompt or few-shot examples where the order must be guaranteed; spawning
dependent subagents in one response; "Blocked: over the limit" with no next step; running 50 epochs when
200 were asked for; handing over the full transcript or a free-text note.

#### Day 28 -- Tool distribution, MCP resources, built-in tools (2.3, 2.4, 2.5) `[ ]`
**Know:**
- Give each agent only its role's tools; out-of-role tools get misused (a synthesis agent searching
  the web). Allow narrow cross-role tools for frequent needs (`verify_fact`) and route complex cases
  through the coordinator.
- Replace generic tools with constrained ones (`fetch_url` -> `load_document` that validates URLs).
- Forced `tool_choice` to make a specific tool run first (`extract_metadata`), then continue in later
  turns; `"any"` to guarantee a tool call.
- MCP resources expose catalogues (issue summaries, doc trees, DB schemas) so the agent doesn't
  explore with tool calls. Resources for content, tools for actions.
- Prefer community MCP servers for standard integrations (Jira); build custom ones for team-specific
  workflows. Detailed descriptions stop the agent preferring Grep over a better MCP tool.
- Shared servers in project `.mcp.json` with `${TOKEN}` expansion; personal or experimental servers in
  user `~/.claude.json`.
- Built-in tools: Grep searches **content** (callers, error messages, imports); Glob matches **paths**
  (`**/*.test.tsx`); Read/Write = whole files; Edit = targeted change on unique text -- if the anchor
  isn't unique, Read + Write. Explore incrementally: Grep for entry points, then Read along imports;
  for wrappers, list the exported names and Grep each.

**Build:** add an MCP resource to `mcp_server.py` (catalogue of checkpoints and dataset pairs); add a
personal experimental server in user scope and confirm both servers' tools are available together.

#### Day 29 -- Claude Code enforcement + CI controls (3.1, 3.6) `[ ]`
**Know:**
- Choose the mechanism by requirement type: **preference** -> CLAUDE.md; **prohibition** -> settings
  permission rules; **action that must run every time** -> hook.
- Permission rules: `Tool` or `Tool(specifier)`, e.g. `Bash(npm run test *)`, `Read(./.env)`.
  Evaluation order deny -> ask -> allow; the first match wins regardless of specificity.
- `--max-turns` (agentic turns) and `--max-budget-usd` (estimated spend) cap non-interactive runs.
- `--system-prompt` replaces the default system prompt; `--append-system-prompt` extends it.
- `REVIEW.md` at the repo root = instructions for code review only (what to flag, severity, what to
  skip). CLAUDE.md gives project context to CI-invoked Claude (testing standards, fixtures, review criteria).
- Re-reviews after new commits: include the earlier findings and report only new or unaddressed issues.
- Test generation: include the existing tests so scenarios aren't duplicated.

**Build:** fix `agents/hook_guard_path.py` (exit 2, reason on stderr) and confirm it blocks; express
the same rule as a deny permission rule and compare; run a headless review with `--max-turns`,
`--max-budget-usd`, `--append-system-prompt` and a `REVIEW.md`; finish the `InstructionsLoaded`
experiment.

#### Day 30 -- Iterative refinement + gap practice (3.5) `[ ]`
**Know:**
- When prose is read inconsistently, 2-3 concrete input/output examples work best.
- Test-driven iteration: write tests (behaviour, edge cases, performance) first, then iterate by
  sharing the failures.
- Interview pattern: have Claude ask questions first, to surface considerations (cache invalidation,
  failure modes) in unfamiliar domains.
- Interacting issues -> one detailed message; independent issues -> fix them one at a time.

**Build:** implement the Phase 5.3 inference script (`scripts/enhance_image.py`, plan from Day 14)
test-first, starting with an interview session.

**Practice:** 10 questions on Days 26-30.

---

### Week 7 -- Official Samples + Mock Exams `[ ]`

| Day | Task |
|---|---|
| 31 | Official guide: 12 sample questions (Section 9) and the 4 preparation exercises (Section 8) as a checklist against this project |
| 32 | Mock exam 1 -- 60 single-answer questions, 120 min, 4 random scenarios |
| 33 | Review every wrong answer: why the right one is right and why the distractor tempted you |
| 34 | Targeted review of the two weakest domains |
| 35 | Mock exam 2 (timed) |
| 36 | Anti-patterns and key numbers review; re-check the guide version; book the exam |

---

## 7. Anti-Patterns (Common Wrong Answers)

| Anti-pattern | Correct approach |
|---|---|
| Parsing assistant text to end a loop | Check `stop_reason` |
| Iteration caps as the primary stopping mechanism | `stop_reason`; caps only as a backstop |
| Prompt-only enforcement of critical rules or ordering | Hooks, prerequisite gates, permission rules |
| Self-reported confidence for escalation or auditing | Objective, explicit criteria |
| Sentiment-based escalation | Explicit request, policy gap, no progress |
| Picking one of several matches heuristically | Ask for another identifier |
| Generic error messages | Structured error: category, retryable, what was tried, partial results |
| Returning access failures as empty success | Distinguish failure from a valid empty result |
| Killing the whole workflow on one subagent failure | Local recovery, propagate with partial results, annotate coverage |
| Too many tools per agent (18) | 4-5 role-specific tools |
| Same session generates and reviews | Independent review instance |
| Aggregate accuracy only | Per document type / field / category |
| Passing the full history to subagents | Only task-relevant context, explicitly in the prompt |
| Silently resolving conflicting sources | Keep both values with their sources |
| Resuming with stale tool results after code changes | Tell the agent what changed, or start fresh with a summary |
| Batch API for blocking checks | Sync API for blocking; batch for non-blocking |

## 8. Key Numbers

| Fact | Value |
|---|---|
| Tools per agent | 4-5 (18 is too many) |
| Few-shot examples | 2-4 targeted |
| Input/output examples for transformations | 2-3 |
| Batch API | 50% cheaper, up to 24 h, no multi-turn tool calling |
| Exam | 60 items, 120 min, pass 720 on 100-1,000 |
| Scenarios | 4 of 6 |
| Validity | 12 months |
| Retake waits | 14 / 30 / 90 days, max 4 attempts per 12 months |
| Fee | $125 |

## 9. Resources

- [Certification page (exam guide, terms, policy)](https://anthropic-partners.skilljar.com/claude-certified-architect-foundations-certification)
- [Certifications FAQ](https://anthropic-partners.skilljar.com/page/faq-certifications)
- [Exam Guide v1.2 PDF](https://cc.sj-cdn.net/instructor/34hhd92iyp94a0gtbr15cy5jk/public/1796944047/Claude+Certified+Architect+-+Foundations+Exam+Guide+%28v1.2%29.pdf)
- [Pearson VUE -- scheduling and policies](https://www.pearsonvue.com/us/en/anthropic.html)
- [Anthropic Academy (free courses)](https://anthropic.skilljar.com)
- [Claude Code docs](https://code.claude.com/docs) -- hooks, CLI reference, MCP, settings, code review
- [Claude Platform docs](https://platform.claude.com/docs) -- tool use, structured output, batch processing

> Skilljar pages refuse Claude's web-fetch tool (HTTP 403) but load in a browser or with
> `curl -A "Mozilla/5.0"`. New guide versions get new PDF URLs, so take the link from the certification page.
