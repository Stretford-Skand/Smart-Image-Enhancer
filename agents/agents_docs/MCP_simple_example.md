# MCP -- Simple Example & Transport Reference

## What is MCP?

**MCP (Model Context Protocol)** is an open standard that defines how an AI
application (the *client*, e.g. Claude Code) talks to external tools and data
sources (the *servers*). Instead of writing custom integration code for every
tool, any MCP server can be plugged into any MCP-aware client through one
common protocol (JSON-RPC messages).

Think of it as "USB-C for AI tools": one connector shape, many devices.

```mermaid
flowchart LR
    A[Claude Code<br/>MCP client] <-->|JSON-RPC over stdio or HTTP| B[MCP server]
    B --> C[Jira / GitHub / DB]
    B --> D[Local scripts / files]
```

### What a server can expose

- **Tools** -- functions Claude can call (e.g. `get_issue`, `get_psnr`). Each has
  a `name`, `description`, and `input_schema`.
- **Resources** -- read-only data Claude can load into its context (files, DB
  rows, docs).
- **Prompts** -- reusable prompt templates the server offers to the user.

### Why it matters

- **Dynamic discovery** -- the client asks the server what tools it has at
  connect time; tool schemas are not hardcoded in the client.
- **Reuse** -- one server works across many clients and projects.
- **Credentials stay out of the model's view** -- the server holds the backend
  credentials (passed in via `env` or auth headers in the client config); Claude
  only sees the tool interface. There are two auth hops: server -> backend
  (e.g. MCP server -> Jira, uses the Jira token) and client -> server (usually
  none for local `stdio`; auth headers/OAuth for remote `http`).
  Example: Claude calls `get_issue("PROJ-1")` and gets the issue back, but never
  sees `JIRA_TOKEN`.

### In this project

`agents/mcp_server.py` is an MCP server exposing image-enhancer tools
(`get_psnr`, `get_ssim`, `get_training_status`, `suggest_hyperparams`, ...),
registered in `.mcp.json` (as a `stdio` server) so Claude Code can call them
directly. `.mcp.json` also registers the remote GitHub MCP server over `http`,
with its token passed as `Authorization: Bearer ${MCP_TOKEN}`.

> **Version note:** `mcp_server.py` uses the v1 Python SDK
> (`from mcp.server.fastmcp import FastMCP`). SDK v2 (spec 2026-07-28) renames
> `FastMCP` to `MCPServer` and makes the protocol stateless (no
> `initialize` handshake, no session ID). Keep `requirements.txt` pinn ed to
> `mcp<2` until the server is migrated.

---

## Example: Jira MCP Server Entry

```json
"mcpServers": {
  "jira": {
    "command": "npx",
    "args": ["@company/jira-mcp-server"],
    "env": {
      "JIRA_URL": "${JIRA_URL}",
      "JIRA_TOKEN": "${JIRA_TOKEN}"
    }
  }
}
```

### Field-by-field

- **`"jira"`** -- the server name. This is the identifier Claude Code uses to refer
  to the server, and is also the name checked for collisions between project-level
  (`.mcp.json`) and user-level (`~/.claude.json`) configs.

- **`command` + `args`** -- how the server process gets launched.
  `npx @company/jira-mcp-server` is run as a child process. Together these define a
  `stdio` transport (see below). The package presumably exposes tools like
  `get_issue`, `create_ticket`, `search_issues`, etc.

- **`env`** -- the secrets-handling pattern (exam favorite):
  `${JIRA_URL}` / `${JIRA_TOKEN}` use `${ENV_VAR}` expansion -- values are pulled
  from the shell environment at launch time and **never written into the JSON
  file**. Each team member sets their own env vars locally.

### Exam notes

- This is the **correct** pattern for `.mcp.json` (project-level, committed to
  git) -- no real credentials touch version control.
- Anti-pattern: hardcoding `"JIRA_TOKEN": "abc123xyz"` directly in the config --
  this is a wrong-answer distractor.
- If `JIRA_URL` / `JIRA_TOKEN` aren't set in the environment, the server fails at
  startup -- likely surfaces as an auth error on first tool call
  (a `permission` error in the guide's categories, see Day 8 error format).
- This entry only describes **how to start the server and what env to give it**.
  The tool schemas (`name`, `description`, `input_schema` for `get_issue` etc.)
  live inside `@company/jira-mcp-server`'s code and are discovered dynamically
  once Claude Code connects.

---

## Transport: `stdio` vs `http` (Streamable HTTP)

Transport = how Claude Code communicates with the MCP server process. MCP
defines two standard transports: `stdio` and **Streamable HTTP** (`"type":
"http"` in `.mcp.json`). The older standalone `sse` transport is **deprecated**
(superseded by Streamable HTTP in spec 2025-03-26); Claude Code still accepts
`"type": "sse"` for legacy servers, but new remote servers should use `http`.
Streamable HTTP still *can* use SSE internally to stream responses.

### `stdio` (standard input/output)

- Claude Code **launches the server as a local child process** (using `command`
  + `args`, e.g. `npx @company/jira-mcp-server`)
- Communication happens by writing JSON-RPC messages to the process's `stdin`
  and reading responses from its `stdout`
- The server's lifecycle is tied to Claude Code -- it starts the process when
  needed and can stop it
- Used for: local tools, anything that runs on your machine (filesystem access,
  local scripts, e.g. `agents/mcp_server.py`)

### `http` (Streamable HTTP)

- The MCP server is **already running somewhere else** -- a separate process, a
  remote machine, a cloud service
- Claude Code connects over **HTTP**: requests are sent as HTTP POST to a single
  endpoint, and the server replies with either a plain JSON response or an SSE
  stream
- Config looks different -- instead of `command`/`args`, you specify
  `"type": "http"` and a `url` (+ auth headers typically), e.g. this project's
  GitHub entry
- Used for: shared/centralized servers (e.g. a company-wide Jira MCP server many
  people connect to without each running their own copy), or servers that need
  to run continuously independent of any single Claude Code session

### Comparison

| | `stdio` | `http` (Streamable HTTP) |
|---|---|---|
| Where it runs | Local child process, spawned by Claude Code | Remote/already-running, Claude Code connects to it |
| Config fields | `command`, `args`, `env` | `type: "http"`, `url` (+ `headers` typically) |
| Lifecycle | Tied to Claude Code session | Independent -- runs continuously |

> `agents/mcp_server.py` uses `stdio` -- Claude Code starts the Python script
> directly (`mcp.run(transport="stdio")`).
