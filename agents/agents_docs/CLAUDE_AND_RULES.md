# CLAUDE.md, Rules, Memory, Context and the InstructionsLoaded Hook

CCA Domain 3 study notes. Source: session discussion plus the official docs
([memory](https://code.claude.com/docs/en/memory), [hooks](https://code.claude.com/docs/en/hooks)).

Items marked **(unverified)** came from general knowledge, not from the docs pages read in this session.

---

## 1. CLAUDE.md files

CLAUDE.md is a markdown file of instructions that Claude Code loads into context. It is **guidance, not enforcement**: Claude follows it most of the time, but nothing guarantees it. For rules that must never be broken, use a hook (for example `PreToolUse`).

### Two memory systems

| | CLAUDE.md | Auto-memory |
|---|---|---|
| Written by | You | Claude |
| Holds | Instructions, conventions, commands | Preferences and facts Claude learned |
| Location | Project, user, or `.claude/rules/` | `~/.claude/projects/<project>/memory/` |
| Shared via git | Yes (project files) | No, local only |
| Loaded | CLAUDE.md at launch (subdirectories on demand) | `MEMORY.md` index at launch (first 200 lines or 25KB); topic files read on demand |

### Hierarchy

| Level | Location | Shared? | Loaded |
|---|---|---|---|
| Managed policy | OS-level path, deployed by IT **(unverified path)** | Whole org | Always |
| User | `~/.claude/CLAUDE.md` | Just you, all projects | At launch |
| Project | `./CLAUDE.md` or `./.claude/CLAUDE.md` | Team, via git | At launch |
| Local | `./CLAUDE.local.md` (gitignored) | Just you, this project | At launch |
| Directory | `src/CLAUDE.md` and similar | Team, via git | **On demand**, when Claude works in that directory |

Rules of thumb:
- Files are **additive**: they are concatenated into context, not replaced.
- CLAUDE.md files in directories **above** the working directory load at launch.
- Files in **subdirectories** load lazily, when Claude reads a file there.
- More specific files win on conflicts, but avoid conflicts rather than relying on that.

### Example structure (general monorepo)

```mermaid
flowchart TD
    U["~/.claude/CLAUDE.md<br/>personal preferences, all projects"]
    R["acme-platform/CLAUDE.md<br/>team-wide: commands, branching, PR rules"]
    L["CLAUDE.local.md<br/>my sandbox URLs (gitignored)"]
    RU[".claude/rules/*.md<br/>topic rules"]
    A["services/api/CLAUDE.md<br/>REST conventions"]
    B["services/billing/CLAUDE.md<br/>money as integer cents"]
    W["web/CLAUDE.md<br/>React and a11y patterns"]

    U -->|"at launch"| CTX(("Claude's context"))
    R -->|"at launch"| CTX
    L -->|"at launch"| CTX
    RU -->|"no paths: -> at launch<br/>paths: glob -> when matching file touched"| CTX
    A -->|"on demand"| CTX
    B -->|"on demand"| CTX
    W -->|"on demand"| CTX
```

```
~/.claude/CLAUDE.md
acme-platform/
|-- CLAUDE.md                  team-wide (~80 lines)
|-- CLAUDE.local.md            personal, gitignored
|-- .claude/rules/
|   |-- testing.md             paths: ["**/*.test.ts"]
|   `-- security.md            paths: ["services/auth/**"]
|-- services/
|   |-- api/CLAUDE.md
|   `-- billing/CLAUDE.md
`-- web/CLAUDE.md
```

This repo's own example: root `CLAUDE.md`, `src/CLAUDE.md`, `scripts/CLAUDE.md`, and five files in `.claude/rules/`.

---

## 2. The 200-line rule

- The docs say: **target under 200 lines per CLAUDE.md file.** Longer files consume more context and reduce adherence.
- It is a **per-file guideline**, not a hard cap. Claude Code skips a file over 4 MiB.
- If you exceed it, **split, don't trim what you need**:
  - topic rules go in `.claude/rules/` (path-scoped if possible),
  - directory-specific notes go in subdirectory CLAUDE.md files,
  - procedures go in skills or commands.
- `MEMORY.md` (auto-memory) has its own limit: first 200 lines or 25KB load at launch.

---

## 3. Rules (`.claude/rules/*.md`)

Rule files are modular instruction files. Behavior depends on frontmatter:

| Frontmatter | Loads |
|---|---|
| none | At launch, always |
| `paths:` with globs | Only when Claude works with a matching file |

Observed in this repo:

| Rule file | `paths:` | Loads when |
|---|---|---|
| `github-workflow.md` | none | at launch |
| `conventions.md`, `linting.md` | `**/*.py` | a `.py` file is read |
| `diagrams.md` | `**/*.md` | a `.md` file is read |
| `skill-frontmatter.md` | `.claude/skills/**/*.md`, `.claude/commands/**/*.md` | a skill or command file is read |

Frontmatter format:

```markdown
---
paths:
  - "src/**/*.py"
---
# Rule title
- The rule text
```

Use path-scoped rules for conventions that follow **file type across the tree** (all tests, all `.py` files). A directory CLAUDE.md can't express that.

---

## 4. Modular files with `@import`

A CLAUDE.md can pull in other files:

```markdown
@docs/architecture.md
@.claude/rules/git-workflow.md
```

Key point from the docs: imports **help organize a long file but do not reduce its context cost**, because imported files also load at launch.

| Goal | Use |
|---|---|
| Organize a long file | `@path` import |
| Actually save context | Path-scoped rules (`paths:`) or subdirectory CLAUDE.md |

Import depth is limited (5 hops, **unverified**).

---

## 5. Best practices

1. Keep each file **under about 200 lines**.
2. Be **specific and verifiable**: "Use 2-space indentation", not "format code properly".
3. Document what Claude **can't infer from code**: exact build, test and lint commands, non-obvious conventions, gotchas.
4. Use **headers and bullets**. Structured text is followed better than dense paragraphs.
5. Put each rule at the **right scope**: personal in user or `CLAUDE.local.md`, team in project, module in a directory file.
6. Use **path-scoped rules** for cross-cutting conventions.
7. Don't **contradict** yourself across levels.
8. Treat it like code: review it in PRs, prune stale rules.
9. **Never put secrets** in it. It's committed and sent to the model.
10. Use **hooks, not CLAUDE.md**, for rules that must be enforced.
11. In large monorepos, `claudeMdExcludes` can skip irrelevant files **(unverified)**.
12. Use `/init` to bootstrap a first draft.

Compaction: the **project-root CLAUDE.md survives `/compact`** (re-read from disk). Nested CLAUDE.md files and `paths:` rules reload on demand. An instruction given only in conversation can vanish after compaction, so put it in CLAUDE.md.

---

## 6. `/memory` command

**What it is:** a file picker and editor, not a report of what's loaded.

From the docs: it lists your CLAUDE.md, CLAUDE.local.md and other memory file locations across user and project scopes (including ones that don't exist yet), lets you toggle auto memory on or off, and opens the auto-memory folder. Selecting a file opens it in your editor, and selecting a missing one creates it.

Uses:
- Edit CLAUDE.md or `~/.claude/CLAUDE.md`.
- Toggle auto memory (saved as `autoMemoryEnabled` in `~/.claude/settings.json`).
- Browse, edit or delete what Claude saved in the auto-memory folder.

Observed in this repo:
- **Terminal** `/memory` showed: Project memory (`./CLAUDE.md`), `github-workflow.md`, User memory, and the auto-memory folder.
- **VS Code extension** `/memory` showed only the auto-memory files (`MEMORY.md` and topic files).
- Lazy-loaded files (`src/CLAUDE.md`, path-scoped rules) did **not** appear in either list.

Other notes:
- Ask Claude to "remember X" and it saves to **auto-memory**. To put something in CLAUDE.md, say "add this to CLAUDE.md" or edit the file yourself.
- A GUI editor (VS Code) opens the file in a separate window.

---

## 7. `/context` command

**What it is:** a report of what is in the context window right now.

Sections seen in this session:
- Totals and percentage of the window used.
- Categories: system prompt, system tools, MCP server instructions, **Memory files**, Skills, Messages, free space, autocompact buffer.
- MCP tools (loaded on demand), Skills list with token costs.
- `/context all` expands every list.

**Use cases:**
- **Verify a CLAUDE.md or rule loaded at launch.** Check **Memory files**. If a file is missing there, Claude can't see it.
- **See token cost** of memory files, skills and MCP tools (here: root CLAUDE.md 918 tokens, `github-workflow.md` 92, `MEMORY.md` 225).
- Diagnose a context that is filling up.

**Limit:** it lists **launch-time** memory files. Lazy-loaded files (subdirectory CLAUDE.md, `paths:` rules) are not shown there. When one loads, a `Loaded` line with its path appears in the terminal.

### `/memory` vs `/context`

| Question | Command |
|---|---|
| Edit a memory or CLAUDE.md file | `/memory` |
| Toggle auto memory | `/memory` |
| What loaded at launch, and how many tokens? | `/context` |
| When and why did a lazy file load? | `InstructionsLoaded` hook |

---

## 8. `InstructionsLoaded` hook

**Purpose:** log every CLAUDE.md or rules file as it enters context, including lazy loads that `/context` doesn't show.

**When it fires:** at session start for eagerly loaded files, and again for lazy loads (nested CLAUDE.md, `paths:` rule matches, `@import` includes, reloads after compaction).

**Input** (JSON on stdin):

| Field | Meaning |
|---|---|
| `file_path` | Absolute path of the file loaded |
| `memory_type` | `User`, `Project`, `Local` or `Managed` |
| `load_reason` | `session_start`, `nested_traversal`, `path_glob_match`, `include`, `compact` |
| `globs` | The `paths:` patterns (only for `path_glob_match`) |
| `trigger_file_path` | File whose access caused a lazy load |
| `parent_file_path` | Including file (for `include`) |

**Matcher:** runs against `load_reason`.
- `"session_start"` for launch-time files only.
- `"path_glob_match|nested_traversal"` for lazy loads only.

**Limits:** no blocking, no decision control. Exit codes and JSON output are ignored. It runs asynchronously, for observability, audit and debugging only.

### How the harness calls it

```mermaid
sequenceDiagram
    participant S as settings.json
    participant H as Claude Code (harness)
    participant M as Model
    participant P as hook script

    H->>S: read hooks at session start
    M->>H: read src/metrics.py
    H->>H: load src/CLAUDE.md and matching rules into context
    H->>P: spawn "python agents/hook_instructions_logger.py"
    H->>P: JSON event on stdin
    P->>P: append line to log file
    Note over M,P: the model never calls or sees the hook
```

The harness, not the model, runs the script. The model can't see it or skip it. This is what makes hooks deterministic.

### Setup in this repo

`.claude/settings.json`:

```json
{
  "hooks": {
    "InstructionsLoaded": [
      {
        "hooks": [
          { "type": "command",
            "command": "python agents/hook_instructions_logger.py" }
        ]
      }
    ]
  }
}
```

Script: `agents/hook_instructions_logger.py`. It reads stdin, parses the JSON, and appends
`[time] load_reason -- file_path (trigger: ..., globs: ...)` to `agents/instructions_loaded_log.txt`.

Notes:
- The event name must be exact. A typo (for example `InstructionLoaded`) silently never fires.
- Hook config is read at session start, so start a fresh session after adding it.
- Omit `matcher` to log everything.

### Experiment plan

1. Start a fresh session, do nothing: expect `session_start` for root `CLAUDE.md` and `github-workflow.md`.
2. Read `src/metrics.py`: expect `nested_traversal` for `src/CLAUDE.md` and `path_glob_match` for `conventions.md` and `linting.md`.
3. Read a `.md` file: expect `path_glob_match` for `diagrams.md`.
4. Read a file under `.claude/skills/`: expect `skill-frontmatter.md`.
5. Run `/compact`, then read a `.py` file: expect `compact` reloads.

### Hook events compared

| Event | Fires | Can block? | Use |
|---|---|---|---|
| `PreToolUse` | before a tool call | Yes | enforcement (for example `hook_guard_path.py`) |
| `PostToolUse` | after a tool call | No | logging (for example `hook_logger.py`) |
| `InstructionsLoaded` | a CLAUDE.md or rule loads | No | audit and debugging of context |

---

## 9. Exam takeaways

- CLAUDE.md is **context, not enforcement**. Enforcement needs hooks.
- Under **200 lines** per file. Split with rules, directory files and skills.
- **Imports organize, they don't save context.** Path-scoped rules do.
- Subdirectory CLAUDE.md and `paths:` rules are **lazy**. Launch-time files are eager.
- `/memory` **edits**. `/context` **reports launch-time loading**. `InstructionsLoaded` **traces lazy loading**.
- Root CLAUDE.md **survives `/compact`**. Conversation-only instructions don't.
- Hooks run in the **harness**, outside the model.
