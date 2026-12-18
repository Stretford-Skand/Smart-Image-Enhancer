---
paths:
  - ".claude/skills/**/*.md"
  - ".claude/commands/**/*.md"
---

# SKILL.md / Command Frontmatter Reference

Commands (`.claude/commands/*.md`) and skills (`.claude/skills/<name>/SKILL.md`) share the same frontmatter fields. All fields are optional.

## name

Display name in skill listings. Defaults to the directory/file name.

```yaml
---
name: review-model
---
```

## description

What it does and when to use it — drives Claude's auto-invoke decision.

```yaml
---
description: This skill should be used when the user asks to "review the model code" or "check model conventions".
---
```

## when_to_use

Extra trigger phrases, appended to `description`.

```yaml
---
description: Reviews src/model.py against project conventions.
when_to_use: Use when the user says "review model", "check conventions", or after editing model.py.
---
```

## argument-hint

Autocomplete hint for expected arguments. Cosmetic only — enforces nothing.

```yaml
---
argument-hint: "[lint|dataset|augmentation|smoke ...] [file.py]"
---
```

## arguments

Named positional arguments for `$name` substitution (instead of plain `$ARGUMENTS`/`$1`).

```yaml
---
arguments: [issue, branch]
---
Fix issue $issue on branch $branch.
```

## disable-model-invocation

User-only invocation — Claude can never trigger this itself. Use for side-effecting or destructive actions.

```yaml
---
disable-model-invocation: true
---
```

## user-invocable

Set `false` to hide from the `/` menu — Claude-only, for background knowledge.

```yaml
---
user-invocable: false
---
```

## allowed-tools

Pre-approves listed tools for the turn that invokes this command — skips the permission prompt. Does NOT restrict which tools are available; every other tool is still callable and governed by normal permission settings.

```yaml
---
allowed-tools: Bash(python -m flake8 *) Bash(python scripts/smoke_test.py)
---
```

## disallowed-tools

Removes listed tools from Claude's available pool while this command is active. This is the actual restriction mechanism (unlike `allowed-tools`).

```yaml
---
disallowed-tools: Edit, Write, WebFetch
---
```

## model

Overrides which model runs this command, for that turn only; the session model resumes afterward.

```yaml
---
model: haiku
---
```

## effort

Overrides reasoning effort for this command's turn. Options: `low`, `medium`, `high`, `xhigh`, `max`.

```yaml
---
effort: high
---
```

## context

Set to `fork` to run in an isolated subagent — only the final result returns to the main session.

```yaml
---
context: fork
---
```

## agent

Which subagent type to use when `context: fork` is set. Defaults to `general-purpose` if omitted.

```yaml
---
context: fork
agent: Explore
---
```

## paths

Glob patterns limiting when this skill auto-activates. Same format as this file's own frontmatter.

```yaml
---
paths:
  - "**/*.py"
---
```

## hooks

Hooks scoped to just this skill's lifecycle — can intercept specific tool calls with custom logic, more granular than `allowed-tools`/`disallowed-tools`.

```yaml
---
hooks:
  PreToolUse:
    - matcher: Bash
      hooks:
        - type: command
          command: "echo 'about to run bash' >> log.txt"
---
```

## shell

Shell used for `` !`command` `` and ` ```! ` inline injection blocks. `bash` (default) or `powershell`.

```yaml
---
shell: powershell
---
```
