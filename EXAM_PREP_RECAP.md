# CCAR-F Exam Prep -- Revision Index

Topic -> file map for revision, by official task statement. Status, plan, anti-patterns and key
numbers are in `EXAM_PREP.md`. Docs are in `agents/agents_docs/` unless a path is given.

## Domain 1 -- Agentic Architecture & Orchestration (27%)

| Task | Topic | Files |
|---|---|---|
| 1.1 | Agentic loop, `stop_reason`, tool definition, message order | `loop_basics_explanation.md`, `agents/loop_basics.py` |
| 1.1 | Real tools, parallel tool calls (model-parallel vs Python-sequential execution) | `agents/image_eval_loop.py`, `notable_points.md` |
| 1.2, 1.3 | Coordinator + subagents, context isolation, hub-and-spoke | `agents/coordinator.py`, `coordinator_BD.md` |
| 1.3 | Agent SDK `Task` tool, `allowedTools` capability gate | `TaskTool.md` |
| 1.3 | `AgentDefinition`, parallel spawning, `tools` vs `allowed_tools`, `@tool` handlers | `AgentSDK.md`, `agents/sdk_coordinator.py` |
| 1.4 | Prerequisite gate, threshold block with redirect, structured handoff | `AgentSDK.md` section 7, `agents/sdk_coordinator.py` |
| 1.5 | Agent SDK hooks: deny with a reason, normalise results | `AgentSDK.md` section 7, `agents/sdk_coordinator.py` |
| 1.5 | Hooks (Claude Code level) | `Hooks.md`, `.claude/settings.json`, `agents/hook_guard_path.py`, `agents/hook_logger.py` |
| 1.6 | Prompt chaining vs dynamic decomposition | `TaskDecomposition.md` |
| 1.7 | Resume, continue, fork | `Session.md`, `agents/session_demo.py` |
| 1.7 | Agent SDK `resume` and `fork_session` | `AgentSDK.md`, `agents/sdk_coordinator.py` (`--session`, `--fork`) |

## Domain 2 -- Tool Design & MCP Integration (18%)

| Task | Topic | Files |
|---|---|---|
| 2.1, 2.2 | Five-part tool descriptions, structured errors | `agents/image_eval_loop.py`, `agents/mcp_server.py` |
| 2.3 | Tool count limit (selection quality, not an API limit) | `notable_points.md` |
| 2.1 | Overlapping tools and naming | `EXAM_PREP.md` Day 20 |
| 2.3 | `tool_choice` experiments | `agents/tool_choice_experiments.py`, `StructuredOutput_ToolChoice.md` |
| 2.4 | MCP server, `.mcp.json`, scopes, transports | `agents/mcp_server.py`, `.mcp.json`, `MCP_simple_example.md`, `MCP_deep_dive.md` |
| 2.4 | MCP client tests | `agents/mcp_test_agent.py` |

## Domain 3 -- Claude Code Configuration & Workflows (20%)

| Task | Topic | Files |
|---|---|---|
| 3.1, 3.3 | CLAUDE.md hierarchy, rules with `paths:`, `@import`, `/memory`, `/context`, `InstructionsLoaded` | `CLAUDE_AND_RULES.md`, `CLAUDE.md`, `src/CLAUDE.md`, `scripts/CLAUDE.md`, `.claude/rules/` |
| 3.2 | Commands vs skills, frontmatter | `skills_and_commands.md`, `.claude/commands/verify.md`, `.claude/skills/review-model/SKILL.md`, `.claude/rules/skill-frontmatter.md` |
| 3.4 | Plan mode | `PlanMode.md` |
| 3.6 | Headless `-p`, `--output-format`, permission modes | `CI_headless_notes.md` |

## Domain 4 -- Prompt Engineering & Structured Output (20%)

| Task | Topic | Files |
|---|---|---|
| 4.1, 4.2 | Explicit criteria, few-shot with reasoning | `ExplicitCriteria_FewShot.md`, `agents/hyperparam_advisor.py` |
| 4.3 | Tool use + JSON schema, `tool_choice` | `StructuredOutput_ToolChoice.md`, `agents/quality_reporter.py` |
| 4.4 | Validation + capped retry, `detected_pattern` | `agents/quality_reporter.py` (`validate()`) |
| 4.5 | Batch API, failure resubmission by `custom_id` | `BatchAPI.md`, `agents/batch_eval_demo.py` |
| 4.6 | Self-correction vs independent review, multi-pass review | `EXAM_PREP.md` Day 19 |

## Domain 5 -- Context Management & Reliability (15%)

| Task | Topic | Files |
|---|---|---|
| 5.1 | Manual compaction / summarisation | `Compaction.md` |
| 5.1 | Trimming, sliding window, case facts block, placement | `agents/experiment_logger.py`, `EXAM_PREP.md` Day 21 |
| 5.2 | Escalation threshold, criteria order, few-shot near the line, structured handoff | `agents/hyperparam_advisor.py` (`--test`), `EXAM_PREP.md` Day 22 |
| 4.3 | Verdict via `strict` tool_use instead of parsed text | `agents/hyperparam_advisor.py` (`submit_verdict`) |
| 5.2 | Calculations in code (`computed` block), reasoning in the model | `agents/mcp_server.py` (`get_recent_history`) |
| 5.3 | Structured error context, partial results, stop vs continue, coverage gap on line 1 | `agents/coordinator.py` (`--simulate network/missing`), `EXAM_PREP.md` Day 23 |
| 5.5 | Per-segment accuracy, calibration, review cutoff, stratified sampling | `scripts/segment_eval.py`, `EXAM_PREP.md` Day 24 |
| 5.4 | Scratchpad, Explore, state files + manifest | `ContextMgmt_Provenance.md` |
| 5.6 | Claim-source mapping, citation check, findings vs interpretation | `agents/coordinator.py` (`check_citations()`), `ContextMgmt_Provenance.md` |
| 5.1-5.6 | Week 5 work (Days 21-25) | `EXAM_PREP.md` Week 5 |
