# Structured Output: Tool Use, JSON Schema, tool_choice

Domain 4 task 4.3 (also closes the Week 3 remediation item on `tool_choice`, Domain 2 Task 2.3).
Day 17 theory + hands-on (`agents/quality_reporter.py`, `agents/tool_choice_experiments.py`).

---

## 1. `tool_choice` -- three modes, two different guarantees

`tool_choice` controls *whether* a tool is called and *which* one -- these are separate
guarantees.

| Mode | Guarantees a tool is called? | Guarantees *which* tool? |
|---|---|---|
| `{"type": "auto"}` | No -- model may reply in plain text | N/A |
| `{"type": "any"}` | Yes | No -- model picks among all provided tools |
| `{"type": "tool", "name": "..."}` | Yes | Yes -- forced to that exact tool |

### Empirical results (`agents/tool_choice_experiments.py`, against `mcp_server.py`'s 5 tools)

Same irrelevant prompt (`"What's the weather like today?"`) except for Test 3:

| Test | tool_choice | stop_reason | Result |
|---|---|---|---|
| 1. Forced `get_psnr` | `{"type":"tool","name":"get_psnr"}` | `tool_use` | `get_psnr('weather', 'today')` -- fired regardless of relevance, **fabricated** arguments since none were real |
| 2. `"any"` | `{"type":"any"}` | `tool_use` | Picked `get_training_status({})` -- the one tool needing zero arguments, easiest to satisfy blind |
| 3. `"auto"` (no-tool prompt) | `{"type":"auto"}` | `end_turn` | Plain-text answer, no tool call at all |

**Takeaways confirmed by running it, not just reading the docs:**
- Forced `tool_choice` guarantees *which* tool, never that the arguments are meaningful --
  Test 1 proves this: Claude didn't refuse or hedge, it invented plausible-looking strings to
  satisfy required schema fields.
- Under `"any"`, the model gravitates toward whichever tool is *easiest to call* given what it
  actually has (a zero-argument tool, when the prompt gives it nothing useful) -- not a random
  pick among all candidates.
- `"auto"` is the only mode where a no-tool-call `end_turn` reply is possible at all.

### `tool_use` block vs. the tool's actual output

A `tool_use` block is **a request**, not a result. `response.content[0].input` for Test 1 is
just `{'low_path': 'weather', 'high_path': 'today'}` -- the arguments Claude chose. Getting a real
result (or a structured error) requires a separate execution step (`await
session.call_tool(...)` for an MCP tool, same as `mcp_test_agent.py` / `hyperparam_advisor.py`'s
`execute_tool`). `tool_choice_experiments.py` deliberately skips execution -- the point was
observing *selection* behavior, not completing a round trip.

This is why `quality_reporter.py`'s forced call is a genuine exception, not a contradiction:
see [Section 3](#3-action-tool-vs-structured-output-tool) below.

---

## 2. Schema design: required, nullable, enum + "other"

**Required vs. optional/nullable:** don't mark a field required if the source data can be
genuinely absent -- a required field with nothing to fill forces the model to fabricate a
plausible-looking value just to satisfy the schema. `required` is a **schema-level array**,
sibling to `properties` -- not a per-property boolean:

```python
"input_schema": {
    "type": "object",
    "properties": { ... },
    "required": ["psnr_db", "ssim", "verdict"],   # verdict_detail omitted -> optional
}
```

There is no `"nullable"` keyword in this schema dialect (that's an OpenAPI-only convention) --
omitting a field from `required` is how you make it optional here.

**Enum + `"other"` escape hatch:** a closed enum breaks the moment a real case doesn't fit any
bucket. Pair the enum with a free-text detail field for the escape case:

```python
"verdict": {"type": "string", "enum": ["excellent", "good", "acceptable", "poor", "other"]},
"verdict_detail": {"type": "string", "description": "Required when verdict='other'."},
```

`"type": "enum"` is **not valid** -- `type` must be `string`/`number`/`object`/etc.; `enum` is a
separate keyword paired with `"type": "string"`.

### Real mistakes made building `report_image_quality`'s schema, and the fixes

The first draft of this tool definition had every one of these bugs at once -- worth keeping as a
checklist:

1. `"required": true` written **inside each property** -- not part of the JSON Schema spec at
   all; an API validating against JSON Schema silently ignores it. Fix: move to a top-level
   `"required": [...]` array.
2. A separate `"output_schema"` key on the tool definition -- **doesn't exist** in the Anthropic
   tool spec. A tool definition only has `name`, `description`, `input_schema` (+ optional
   `cache_control`). Whatever "output" you want from Claude has to live in `input_schema`, because
   from the API's point of view there is only one schema per tool: the arguments Claude fills in
   when it calls it.
3. `"type": "enum"` -- invalid `type` value, see above.
4. Bare `true` / `nullable` as literal tokens in a Python dict -- `True` (capitalized) is the only
   valid boolean; `nullable` isn't a defined name anywhere, `NameError` waiting to happen.
5. Missing commas between adjacent dict entries -- straightforward `SyntaxError`.

None of these are exotic -- they're the direct result of mentally modeling "the tool's output"
as a separate concept the API tracks for you. It doesn't. See Section 3.

---

## 3. Action tool vs. structured-output tool

Two of this project's tools look similar (both take numeric/string arguments) but serve opposite
purposes, and that difference decides whether a `tool_use` block is a request or the final
answer:

| | `get_psnr` (action/compute tool) | `report_image_quality` (structured-output tool) |
|---|---|---|
| `input_schema` describes | Arguments to work **not yet done** (`low_path`, `high_path`) | The answer **itself** (`psnr_db`, `ssim`, `verdict`, `verdict_detail`) |
| Real computation happens | After the tool call, via `execute_tool` / `session.call_tool` | Before the tool call, in `compute_metrics()` -- fed to Claude as plain text in the prompt |
| Is `tool_use.input` the final output? | No -- it's a request; you still have to run the function | Yes -- there's nothing left to execute, the arguments are the deliverable |
| Tool description says | What the tool computes and from what inputs | "Do NOT use this to compute PSNR/SSIM yourself -- the values are already given to you" |

This is why `quality_reporter.py`'s `report_image_quality()` can end with

```python
tool_call = next(block for block in response.content if block.type == "tool_use")
return tool_call.input
```

with no `execute_tool` step at all, while `tool_choice_experiments.py`'s forced `get_psnr` test
explicitly does **not** try to treat `tool_use.input` as a real PSNR value -- doing so would
return `{'low_path': 'weather', 'high_path': 'today'}` and call it a score, which is meaningless.

**Rule of thumb:** if the schema names *inputs to work you still need to do* -> execute it, the
`tool_use` block is a request. If the schema names *the answer itself* (a verdict, a
classification, an extracted field) -> the `tool_use` block already **is** the output, because
real computation was front-loaded into the prompt before the call.

---

## 4. Schema guarantees structure, not semantics

Tool use + JSON schema eliminates **syntax** errors (trailing commas, missing fields, wrong
types) -- the API validates shape before your code ever sees it. It does **not** guarantee
**semantic** correctness: `{"psnr_db": 12.4, "ssim": 0.11, "verdict": "excellent"}` is perfectly
schema-valid and factually wrong (12.4 dB is deep in "poor" territory per the project's own
thresholds). Catching that is Day 18's job (a `validate()` step + retry-with-specific-feedback
loop) -- Day 17 only needed to demonstrate the schema layer stays silent on it.

---

## 5. `stop_reason` -- full list

Six possible values (Week 1 established only the first two as the loop-continuation signal):

| Value | Meaning |
|---|---|
| `"end_turn"` | Natural stopping point, no tool call |
| `"tool_use"` | Model is invoking one or more tools |
| `"max_tokens"` | Cut off by the `max_tokens` limit -- can truncate a tool call mid-arguments |
| `"stop_sequence"` | Matched a custom `stop_sequences` value |
| `"pause_turn"` | Server-side tools only (web search, computer use) -- turn incomplete, continue with another request |
| `"refusal"` | Model declined to generate content for safety reasons |

`max_tokens` is a real (if unlikely at `max_tokens=1024` for a 4-field schema) failure mode for
`quality_reporter.py`'s forced call: a truncated response could leave no complete `tool_use`
block, and `next(block for block in response.content if block.type == "tool_use")` would raise
`StopIteration` instead of returning a result.

---

## CCA Exam Points

- 4.3 / 2.3: `tool_choice` has three modes -- `"auto"` (tool call optional), `"any"` (a tool call
  is mandatory, model picks which), forced single-tool (mandatory AND which tool is fixed).
  Forcing a tool never guarantees its arguments are meaningful.
- 4.3: `input_schema` is the *only* schema a tool definition has -- there is no `output_schema`
  field in the Anthropic tool spec. For a structured-output tool, the "output" you want IS the
  `input_schema`.
- 4.3: `required` is a top-level array (sibling of `properties`), not a per-property flag. There
  is no `"nullable"` keyword in this schema dialect -- omit a field from `required` to make it
  optional.
- 4.3: enums should pair with an `"other"` + free-text-detail field so a genuinely unclassifiable
  case doesn't force a wrong bucket.
- 4.3: tool use + JSON schema guarantees valid **structure**, never validates **semantics** --
  a schema-conforming response can still be factually self-contradictory.
- Distinguish an **action tool** (schema = arguments to work not yet done, needs execution after
  the call) from a **structured-output tool** (schema = the answer itself, front-loaded
  computation before the call, no execution step needed) -- the same-looking `tool_use` block
  means something different depending on which kind of tool it belongs to.
- `stop_reason` has 6 values total; only `tool_use`/`end_turn` govern loop continuation, but
  `max_tokens` can truncate a tool call mid-arguments -- a real robustness concern, not just an
  exam trivia value.
