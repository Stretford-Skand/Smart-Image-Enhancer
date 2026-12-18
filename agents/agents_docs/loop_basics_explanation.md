# loop_basics.py -- Explanation

---

## 1. Tool Definition

```python
TOOLS = [
    {
        "name": "add_numbers",
        "description": (
            "Adds two numbers together and returns the result. "
            "Use this when you need to compute a sum."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "a": {"type": "number", "description": "First number"},
                "b": {"type": "number", "description": "Second number"},
            },
            "required": ["a", "b"],
        },
    }
]
```

`TOOLS` is a list of dictionaries -- one dictionary per tool. Each tool has three fields:

### `name`
The identifier Claude uses to refer to the tool. When Claude decides to call it, the
response will contain `"name": "add_numbers"`. Your code reads this name and routes to
the right Python function.

### `description`
**The most important field.** Claude reads this to decide *when* and *whether* to use
the tool. It gets no other information about what the tool does.

- A weak description -- Claude picks the wrong tool or skips it entirely
- A strong description -- Claude calls it correctly and knows when *not* to call it

Good descriptions include:
- What the tool does
- What format the inputs should be in
- When to use it
- When *not* to use it (edge cases)

> **CCA exam rule:** Tool selection quality is determined entirely by how well the
> description is written. The exam flags vague descriptions like "searches for stuff"
> as wrong answers.

### `input_schema`
A JSON Schema that defines exactly what arguments Claude must provide when calling
the tool.

| Field | Purpose |
|---|---|
| `"type": "object"` | The input is always an object (key-value pairs) |
| `"properties"` | Defines each argument -- its type and what it means |
| `"required"` | Which arguments Claude must always include |

For `add_numbers`, Claude must send `{"a": <number>, "b": <number>}`.

### How the tool definition connects to your Python function

The tool definition is what **Claude sees**. The Python function is what **your code runs**.
They are connected by the `execute_tool` router:

```python
# Claude sees this (the contract)
TOOLS = [{"name": "add_numbers", "input_schema": {...}}]

# Your code runs this (the implementation)
def add_numbers(a, b):
    return a + b

# The bridge between them
def execute_tool(tool_name, tool_input):
    if tool_name == "add_numbers":
        result = add_numbers(**tool_input)  # tool_input = {"a": 347, "b": 528}
```

Claude never sees your Python function. It only sees the description and schema,
decides to call the tool, and hands back `{"a": 347, "b": 528}` -- your code does
the rest.

---

## 2. The Agentic Loop

```python
messages = [{"role": "user", "content": user_message}]

while True:
    response = client.messages.create(...)

    if response.stop_reason == "end_turn":
        ...return final text...

    if response.stop_reason == "tool_use":
        ...execute tools, append results, loop again...
```

The conversation starts as a list with just the user's message. This list **grows with
every iteration** -- it is the full conversation history Claude needs to stay in context.

### Loop flow

```
User message
     |
     v
[Send to Claude]
     |
     v
stop_reason == 'tool_use'?  -->  Execute tool --> Append result --> [Send to Claude again]
     |
stop_reason == 'end_turn'?  -->  Extract text --> Return --> DONE
```

Claude drives the loop. Your code just reacts to `stop_reason`.

### Iteration 1 -- First call to Claude

Claude receives the user message and the tool list. It decides it needs to call
`add_numbers`. Response comes back with `stop_reason == 'tool_use'`.

**Handling `tool_use`:**

```python
# Step 1: Append Claude's response (contains the tool call request)
messages.append({"role": "assistant", "content": response.content})

# Step 2: Execute every tool Claude requested
for block in response.content:
    if block.type == "tool_use":
        result = execute_tool(block.name, block.input)
        tool_results.append({
            "type":        "tool_result",
            "tool_use_id": block.id,   # links result back to the specific request
            "content":     result,
        })

# Step 3: Send all results back as a user message
messages.append({"role": "user", "content": tool_results})
```

A single response can contain **multiple tool calls** -- the `for` loop handles all of
them before sending results back.

### Iteration 2 -- Second call to Claude

Claude reads the full conversation history (all 3 messages), sees the result `875`,
and composes a final answer. This time `stop_reason == 'end_turn'` -- the loop exits.

**Handling `end_turn`:**

```python
final_text = next(
    (block.text for block in response.content if hasattr(block, "text")),
    "(no text in response)"
)
return final_text
```

Pulls the text block out of the response and returns it. The `next(..., default)`
pattern handles the edge case where no text block exists.

> **CCA exam rule:** `stop_reason` is the ONLY valid termination signal. Never parse
> Claude's text content, never use iteration caps as the primary stopping mechanism.

### `end_turn` is not the only way out

`add_numbers` always finishes cleanly, so the two-way split (`tool_use` continues,
`end_turn` returns) is all this example ever exercises. In general `stop_reason` has
three more terminal values, and they don't all mean the same thing:

| `stop_reason` | Continues the loop? | What it means |
|---|---|---|
| `tool_use` | Yes -- the only continuing value | Claude wants to call a tool |
| `end_turn` | No | Clean, intended completion -- the success case |
| `stop_sequence` | No | Also intended -- output hit a stop string *you* configured |
| `max_tokens` | No | Response got **truncated** at the token cap -- may be incomplete/unusable |
| `refusal` | No | Claude declined to continue (typically safety-related) |

So it is not a clean "`end_turn` = success, everything else = error" binary. `end_turn`
and `stop_sequence` are both designed-for, non-error stops. `max_tokens` and `refusal`
are also terminal (the loop still exits -- it never retries on its own) but represent
something the calling code should notice and may want to handle differently, e.g.
re-running with a higher `max_tokens`, or surfacing a refusal instead of treating it
like a normal answer.

The loop should treat **any non-`tool_use` value** as "stop", not just `end_turn`.
[loop_basics.py:124-127](agents/loop_basics.py#L124-L127) already does this correctly with a defensive
`else` branch that surfaces the unexpected `stop_reason` and breaks instead of silently
looping forever or crashing on a missing case:

```python
if response.stop_reason == "tool_use":
    ...execute tools, append results, loop again...
else:
    # Covers end_turn, stop_sequence, max_tokens, refusal -- anything
    # that isn't "Claude wants to call a tool" means the loop is done.
    print(f"Unexpected stop_reason: {response.stop_reason}")
    break
```

> **CCA exam rule:** the binary framing ("`tool_use` continues, `end_turn` terminates,
> nothing else") only holds for toy examples where nothing ever truncates, hits a stop
> sequence, or gets refused. The correct production check is
> `if stop_reason == "tool_use": continue else: stop` -- then branch further on
> `max_tokens` / `refusal` if your application needs to react to those differently.

### Why the messages list keeps growing

Claude has no memory between API calls -- the entire conversation must be re-sent
every time. The growing `messages` list is how continuity works.

| After | `messages` contains |
|---|---|
| Start | user message |
| After iter 1 | + Claude's tool_use response |
| After iter 1 | + your tool_result |
| After iter 2 | Claude reads all 3, writes final answer |

---

## 3. Message Order in the Loop

The API enforces strict role alternation: `user` --> `assistant` --> `user` --> `assistant`...

After iteration 1, `messages` contains exactly 3 items before the second API call:

### Message 1 -- Original user message
```python
{"role": "user", "content": "What is 347 plus 528? Use the add_numbers tool to calculate it."}
```
Set at the very start, before the loop.

### Message 2 -- Claude's tool call request
```python
{"role": "assistant", "content": [
    TextBlock(text="I'll calculate that for you."),   # Claude's preamble (optional)
    ToolUseBlock(
        id="toolu_01XYZ...",
        name="add_numbers",
        input={"a": 347, "b": 528}
    )
]}
```
Claude is saying: *"I want to call `add_numbers` with these inputs."*
Appended by your code with:
```python
messages.append({"role": "assistant", "content": response.content})
```

### Message 3 -- Your tool result
```python
{"role": "user", "content": [
    {
        "type":        "tool_result",
        "tool_use_id": "toolu_01XYZ...",   # matches Message 2's id
        "content":     "875"
    }
]}
```
Your code executed `add_numbers(347, 528)`, got `875`, and sent it back.
`tool_use_id` ties this result to the exact request in Message 2.

### Summary table

| # | Role | What it is |
|---|---|---|
| 1 | `user` | Original question |
| 2 | `assistant` | Claude's tool call request |
| 3 | `user` | Your tool result |

Claude reads all three, sees that `add_numbers(347, 528)` returned `875`, and now has
everything it needs to write the final answer -- `stop_reason == 'end_turn'`.

---

## 4. The `execute_tool` Function

The function signature is fixed -- it must match what the loop gives you:

```python
def execute_tool(tool_name: str, tool_input: dict)
#                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#                block.name and block.input from the SDK
```

The loop always calls it like this:

```python
result = execute_tool(block.name, block.input)
```

So the arguments must match `block.name` (string) and `block.input` (dict). That is
the only constraint imposed by the loop.

**Everything inside the function is yours to implement:**

```python
def execute_tool(tool_name: str, tool_input: dict) -> str:
    if tool_name == "evaluate_psnr":
        result = evaluate_psnr(**tool_input)  # your logic
        return json.dumps(result)             # your format
```

The routing style, the function it calls, the error handling -- all your choice.
Common alternatives:

| Style | When to use |
|---|---|
| `if/elif` chain | Few tools, simple routing |
| Dictionary dispatch (`TOOL_MAP`) | Many tools, cleaner to maintain |
| Inline in the loop | Throwaway scripts, no reuse needed |
| Class methods + `getattr` | Tools share state or configuration |

**One constraint on the return value:** it ends up in `"content": result` of the
`tool_result` message. The SDK expects a string there. So whatever your implementation
does, it must return a string -- which is why both files use `json.dumps()` to
serialise the result dict before returning it.

---

## 5. The Loop is a Fixed Pattern

The agentic loop is not something you design -- it is a fixed pattern you apply.

```
while True:
    response = client.messages.create(...)
    if stop_reason == 'end_turn'  -> return
    if stop_reason == 'tool_use'  -> execute, append, continue
```

Every agent you build -- image evaluator, coordinator, subagents -- uses this exact
same loop. The `run_agent` function in `loop_basics.py` and `image_eval_loop.py` is
structurally identical. The only differences between files are the tools, the system
prompt, and the context passed in. The loop itself is boilerplate.

What you actually design when building an agent:

| You design | The loop handles |
|---|---|
| The `TOOLS` list (capabilities) | `while True` structure |
| The system prompt (role) | `stop_reason` check |
| The context each agent receives | Message append pattern |
| The `execute_tool` routing | `tool_use_id` linkage |

This is why the exam penalises adding logic inside the loop to control termination --
it means you don't trust the pattern. The loop terminates when Claude says it's done
(`end_turn`), not when your code decides it should be.

---

## 6. Design Summary Tables

### Tool definition -- the three fields

| Field | Type | Purpose |
|---|---|---|
| `name` | string | Identifier Claude sends back when calling the tool; your router matches on this |
| `description` | string | Only thing Claude uses to decide *when*/*whether* to call the tool |
| `input_schema` | object | JSON Schema for the arguments Claude must supply |

### `input_schema` -- the three keys

| Key | Value | Purpose |
|---|---|---|
| `type` | always `"object"` | Input is always key-value pairs |
| `properties` | dict of arg name -> `{type, description}` | Defines each argument and its type |
| `required` | list of arg names | Args Claude must always include |

### Message object -- the two fields

| Field | Value | Notes |
|---|---|---|
| `role` | `"user"` or `"assistant"` | Strict alternation; tool results are `"user"`, never `"assistant"` |
| `content` | string, or list of blocks | Text, `tool_use` blocks, or `tool_result` blocks |

### `execute_tool` -- fixed contract

| Aspect | Constraint |
|---|---|
| Signature | `execute_tool(tool_name: str, tool_input: dict)` -- fixed, must match what the loop passes (`block.name`, `block.input`) |
| `tool_input` | Always a dict of arguments, e.g. `{"a": 347, "b": 528}` |
| Argument name matching | The keys in `tool_input` come straight from `input_schema["properties"]` -- Claude names them exactly as the schema defines. If you call your function via `**tool_input`, those keys must match the function's parameter names exactly, or the unpacking raises a `TypeError` |
| Return value | Must be a **string** -- it goes directly into `tool_result["content"]`. Dicts/objects must be serialised first (`json.dumps(result)`) |
| Everything else (routing style, error handling) | Your choice -- not constrained by the loop |

---

## Key CCA Exam Rules from this file

| Rule | Detail |
|---|---|
| Loop termination | `stop_reason` only -- never parse text, never use iteration caps |
| Non-`tool_use` stop reasons | `end_turn`/`stop_sequence` = clean stop; `max_tokens`/`refusal` = also terminal, but flag for handling |
| Tool descriptions | Quality of description determines selection quality |
| Message order | Strict alternation: user / assistant / user / assistant |
| Tool results role | Always sent as `"user"` role, never `"assistant"` |
| Multiple tool calls | One response can request multiple tools -- handle all of them |
| `tool_use_id` | Every result must reference the id of the request that triggered it |
