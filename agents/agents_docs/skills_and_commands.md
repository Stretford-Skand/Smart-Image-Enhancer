# Skills and Commands

## Introduction

### Skills

A skill is a folder at `.claude/skills/<name>/SKILL.md` that packages instructions for a particular kind of task.

- The folder can hold supporting files too (scripts, templates, reference docs).
- The `SKILL.md` frontmatter controls how it behaves (`name`, `description`, `context`, `agent`, ...).
- Only the short `description` is always visible to Claude. The full body loads when the skill is used.
- It can be triggered by you (`/name`) or by Claude on its own, when the description matches the task.

Examples in this repo: `/verify` and `/review-model`.

### Commands

A custom command is a single markdown file at `.claude/commands/<name>.md`.

- The file's text is injected as a prompt when you type `/name`.
- It is the older format and still works.

## Difference between skills and commands

They have been merged. A file at `.claude/commands/deploy.md` and a skill at `.claude/skills/deploy/SKILL.md` both create `/deploy` and work the same way.

| | Command | Skill |
|---|---|---|
| Location | `.claude/commands/x.md` | `.claude/skills/x/SKILL.md` |
| Structure | Single file | Folder with supporting files |
| Triggered by | You, with `/x` | You, or Claude automatically via the description |
| Frontmatter | Same fields as skills, except `name` and `paths` | Full set |
| Runs in | Current conversation context (default) | Current conversation context (default) |

- Skills add optional features: a directory for supporting files, frontmatter to control who can invoke them, and automatic loading when relevant.
- If a skill and a command share a name, **the skill wins**.
- Neither runs in an isolated subprocess by default. Isolation is opt-in (next section).

## Skill loading (an advantage of skills)

Skills load in stages, so long reference material costs almost nothing until it is needed.

| Stage | What is in context |
|---|---|
| Session start | Only the skill `description` (capped at about 1,536 characters in the listing) |
| Skill invoked | The rendered `SKILL.md` body enters the conversation as a single message and stays there on later turns |
| Supporting files | Read only when needed, usually when `SKILL.md` points to them |
| Scripts | Executed, not loaded. Only the output enters context. |

Example layout from the docs:

```text
my-skill/
├── SKILL.md      (required - overview and navigation)
├── reference.md  (detailed API docs - loaded when needed)
├── examples.md   (usage examples - loaded when needed)
└── scripts/
    └── helper.py (utility script - executed, not loaded)
```

Tips:

- Keep `SKILL.md` under 500 lines. Move detailed reference material into separate files.
- Reference each supporting file from `SKILL.md` and say when to read it, for example `For complete API details, see [reference.md](reference.md)`. Without a pointer, Claude does not know the file is useful.
- Be concise. Once the body loads it stays in context, so every line is a recurring token cost.
- "Loaded when needed" is Claude's judgement based on your pointers. Nothing loads automatically.

Why this favours skills over commands: a command is a single file, so any reference material has to live inside that one prompt. A skill can split it into a short `SKILL.md` plus on-demand files and scripts.

Note: the docs do not explicitly say when a `.claude/commands/` file's body is loaded. They only say commands and skills "work the same way", so loading timing is not a confirmed difference. The confirmed advantage is the supporting-file structure.

## `context: fork`

Adding `context: fork` to the frontmatter makes the skill (or command) run in a separate subagent instead of the current conversation.

```yaml
---
name: deep-research
description: Research a topic thoroughly
context: fork
agent: Explore
---

Research $ARGUMENTS thoroughly:

1. Find relevant files using Glob and Grep
2. Read and analyze the code
3. Summarize findings with specific file references
```

- `context` is optional. `fork` is the only documented value.
- `agent` picks the subagent type. It only takes effect when `context: fork` is set.
- Forked skills run in the background by default. Set `background: false` to wait for the result in the same turn.
- It works in both skills and `.claude/commands/` files.

> **Important: the subagent does NOT see your conversation.**
> Despite the name, `context: fork` does not fork the current conversation. The subagent starts with a fresh context window and receives only the skill body as its prompt. The instructions must be self-contained, and `context: fork` only makes sense for skills with explicit instructions. If the task depends on earlier discussion, fork the conversation instead of using `context: fork`.

## Agent types used by skills with `context: fork`

The `agent` field accepts a built-in type (`Explore`, `Plan`, `general-purpose`) or any custom agent in `.claude/agents/`. If omitted, it defaults to `general-purpose`.

### Permitted tools

| Agent | Tools | Purpose |
|---|---|---|
| **Explore** | Read-only (Write and Edit denied) | Fast file discovery, code search, codebase exploration |
| **Plan** | Read-only (Write and Edit denied) | Codebase research to design an implementation plan |
| **general-purpose** (default) | Every tool available to subagents | Complex research, multi-step operations, code changes |

When to use each, with examples from this repo:

- **Explore**: "Find every caller of `psnr()` and `ssim()`." It returns a short summary and keeps file dumps out of the main context.
- **Plan**: "Plan how to add a UNet without breaking `train.py`, `checkpoint.py` and the CI smoke tests." It produces a plan and cannot implement it.
- **general-purpose**: "Run `generate_sample_data.py`, then `verify_dataset.py`, and fix any failures." It needs to run commands and edit files.

Rule of thumb: only reads, use Explore. Reads and ends in a plan, use Plan. Writes or runs things, use general-purpose.

### What context a subagent starts with

A subagent does not see conversation history, invoked skills, or files already read.

| Item | general-purpose | Explore / Plan |
|---|---|---|
| Own system prompt (not the full Claude Code prompt) plus environment details | Yes | Yes |
| The task prompt (the skill body) | Yes | Yes |
| CLAUDE.md hierarchy (user, project, local, managed, AGENTS.md) | Yes | **No** |
| Git status snapshot | Yes | **No** |
| Preloaded skills | No (only those named in a `skills` field) | No |
| Auto-memory (`MEMORY.md`) | No | No |
| Output style | No | No |

- Explore and Plan skip CLAUDE.md and git status "to keep research fast and inexpensive".
- Even for Explore and Plan, a subdirectory's CLAUDE.md and matching path-scoped rules still load when they work with files there. In this repo, `src/CLAUDE.md` would load when they read files in `src/`, but the root `CLAUDE.md` would not.
- Custom subagents can opt out of CLAUDE.md with `omitClaudeMd` in their definition.
- Because of all this, anything a forked skill needs (conventions, repo layout, constraints) must be written into the skill body itself.
- The docs do not say whether `.claude/rules/` files load for Explore and Plan beyond the CLAUDE.md wording, so do not rely on it.

## Other frontmatter fields: tools, invocation and hooks

These fields work in skills and in `.claude/commands/` files (commands accept the same frontmatter except `name` and `paths`).

| Field | Default | What it does |
|---|---|---|
| `allowed-tools` | Not set | Tools Claude can use **without asking permission** while the skill is active |
| `disallowed-tools` | Not set | Tools **removed** from Claude's available pool while the skill is active |
| `disable-model-invocation` | `false` | `true` stops Claude from loading the skill by itself |
| `user-invocable` | `true` | `false` hides the skill from you and leaves it to Claude |
| `hooks` | Not set | Hooks registered when the skill is invoked |

### `allowed-tools`

- Accepts a space- or comma-separated string, or a YAML list.
- It is a **permission grant, not a restriction**. When it is not set, the field does not restrict tools and every tool remains callable. Tools not listed are still callable, but Claude may have to ask permission.
- The grant covers only the turn that invokes the skill. It clears when you send your next message, although the skill's instructions stay in context.
- If managed settings set `allowManagedPermissionRulesOnly`, Claude Code ignores this field in project and personal skills.

```yaml
---
name: commit
description: Stage and commit the current changes
disable-model-invocation: true
allowed-tools: Bash(git add *) Bash(git commit *) Bash(git status *)
---
```

### `disallowed-tools`

- Same syntax as `allowed-tools`.
- Removes the listed tools from Claude's pool while the skill is active. The docs suggest it for autonomous skills that should never call certain tools, such as `AskUserQuestion` in a background loop.
- The restriction clears when you send your next message.
- For a block that applies to all skills and prompts, add deny rules in your permission settings instead.

```yaml
---
name: nightly-check
description: Run the checks without waiting for input
disallowed-tools: AskUserQuestion
---
```

The docs give no example for this field, so the YAML above is my own illustration.

### `disable-model-invocation`

- Set to `true` for workflows you want to trigger manually with `/name`, such as deploys or commits.
- Claude cannot load the skill, and its description is not in context. If Claude tries anyway, Claude Code blocks the call.
- It also stops the skill from being preloaded into subagents and from running when a session-scoped scheduled task fires with the skill as its prompt.
- You can still run it with `/name`.
- This is also the fix when a skill triggers too often.

```yaml
---
name: deploy
description: Deploy the application to production
disable-model-invocation: true
---
```

### `user-invocable`

- Set to `false` for background knowledge that only Claude should use. The skill is hidden from the `/` menu and typing `/name` does not run it.
- Claude can still invoke it. To block Claude as well, add `disable-model-invocation: true`.

```yaml
---
name: legacy-system-context
description: Background on the legacy system. Use when working on its integrations.
user-invocable: false
---
```

The docs describe this use case but give no YAML, so the example above is my own illustration.

Combining the two invocation fields:

| Setting | You (`/name`) | Claude (automatic) |
|---|---|---|
| Defaults | Yes | Yes |
| `disable-model-invocation: true` | Yes | No |
| `user-invocable: false` | No | Yes |

### `hooks`

- Hooks that Claude Code registers when the skill is invoked. They keep running for the rest of the session, including turns after the skill's own turn.
- They use the same structure as hooks in settings files: an event name, a list of matcher groups, and a `hooks` list of handlers. Handler `type` can be `command`, `http`, `mcp_tool`, `prompt` or `agent`.
- Use a hook instead of skill text for a rule that must hold every time. Claude may stop following instructions later in a long session, but a hook runs whenever its event occurs.
- `once: true` on a hook removes it after its first successful run. It is honoured only in skill frontmatter.
- Limits: each skill source can register at most 1,024 hooks per session. Project skill hooks follow the same workspace trust rule as hooks in settings files. Under the `strictPluginOnlyCustomization` managed setting, only plugin, bundled and managed skills keep their frontmatter hooks.
- In subagent frontmatter, hooks run only while that subagent is running. A `Stop` hook there is converted to `SubagentStop`.

Example from the docs. This skill runs a validation script before every `Bash` command:

```yaml
---
name: secure-operations
description: Perform operations with security checks
hooks:
  PreToolUse:
    - matcher: "Bash"
      hooks:
        - type: command
          command: "./scripts/security-check.sh"
---
```

I did not read the full list of events supported in frontmatter hooks, so check the hooks docs before using an event other than `PreToolUse`.

## Sources

- https://code.claude.com/docs/en/skills
- https://code.claude.com/docs/en/slash-commands
- https://code.claude.com/docs/en/sub-agents
- https://code.claude.com/docs/en/hooks (section "Hooks in skills and agents")
