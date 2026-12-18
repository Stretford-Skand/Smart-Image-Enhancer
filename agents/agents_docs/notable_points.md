# Notable Points

Insights that came up during practice reviews and are not covered elsewhere.

---

## Parallel Tool Calls -- Python vs Model Perspective

When Claude requests multiple tools in a single response, the word "parallel" means
different things at two layers. Getting this distinction wrong is a common exam trap.

### What Python actually does

The `for` loop in `run_agentic_loop` processes tool calls one after another:

```python
tool_results = []
for block in response.content:           # sequential in Python
    if block.type == "tool_use":
        result = execute_tool(block.name, block.input)
        tool_results.append(...)

messages.append({"role": "user", "content": tool_results})  # all results sent at once
```

Python calls `execute_tool` for the first block, waits for it to finish, then calls
it for the second. There is no Python-level concurrency here.

### What the model experiences

All results are bundled into a **single user message** and sent back together. Claude
reads both results simultaneously in its next turn and reasons about them as one unit.
From Claude's perspective there is no "I saw result A, then later saw result B" --
it sees both in the same context window position.

This is what "parallel" means in the CCA exam: the model receives all tool results in
one batch and can cross-reference them when forming its response.

### Why each wrong answer is wrong

| Option | Correct? | Why |
|---|---|---|
| "Python runs both tools at the same time" | No | The for loop is sequential |
| "The model sees both results simultaneously" | Yes | One user message, both results |
| "`parallel=True` enables this" | No | No such parameter -- this is always the default |
| "Only one tool result can be sent per turn" | No | A user message can contain a list of `tool_result` blocks |

### What this looked like in our code

`image_eval_loop.py` (Day 2): Claude called `evaluate_psnr` and `evaluate_ssim` in the
same response. Python ran them sequentially in the for loop, but both results went back
in one user message -- Claude wrote its verdict having seen both scores at once.

`coordinator.py` (Day 4): The coordinator called the two delegation tools in separate
iterations, not one shot. That was Claude following the system prompt ("validate before
evaluating"). If the system prompt had not imposed that order, Claude might have called
both in a single iteration -- Python would still run them sequentially, but the model
would see both subagent reports in one batch.

> **CCA rule:** When Claude calls multiple tools in one response, all results go back in
> a single user message. Python runs them sequentially; the model sees them as one batch.
> No API flag needed -- it is the default behaviour.

---

## Tool Count Limit -- Quality, Not API Rejection

The documented limit is **4-5 tools per agent**. The reason is model behaviour, not
an API enforcement rule.

- The API does **not** reject calls with more than 10 (or any fixed number of) tools
- Beyond 4-5 tools, the model's ability to choose the right tool degrades -- boundaries
  between tools become ambiguous and wrong selections increase
- This is a soft quality limit, not a hard technical cap

> **Exam trap:** Questions may offer "the API rejects calls with more than N tools" as
> a distractor. The correct answer is always about selection quality degradation.

---

## The `Task` Tool (Claude Agent SDK)

Moved to its own file: [TaskTool.md](TaskTool.md).
