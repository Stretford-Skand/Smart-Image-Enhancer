# Context Compaction in the Python API

## The Problem

Every `client.messages.create()` call sends the full `messages` list as input tokens.
A long agentic session accumulates messages fast:

```
[user_task]
[assistant: tool_use]
[user: tool_result]
[assistant: tool_use]
[user: tool_result]
... repeat for every tool round ...
[assistant: final answer]
```

Eventually this hits the model's context limit and the next API call fails.

---

## What `/compact` Does in the CLI

The Claude Code CLI `/compact` command:
1. Sends the full conversation to the model
2. Asks it to produce a compressed prose summary (preserving key results)
3. Replaces the full message history with that summary
4. Context budget resets — the session can continue

It does NOT re-run tools or recompute results. The summary is the new starting point.

---

## Python API Equivalent

There is no built-in `compact()` in the Anthropic SDK. Implement it manually:

```python
def compact_session(client, messages: list, model: str = "claude-haiku-4-5-20251001") -> list:
    """
    Summarise the message history and return a compacted 2-message list.
    The original messages list is not modified.
    """
    summary_response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=(
            "Summarise this conversation concisely. "
            "Preserve all tool results, computed values, decisions, and any state "
            "needed to continue the task. Write in plain prose."
        ),
        messages=messages
    )

    summary_text = summary_response.content[0].text

    # Replace full history with the summary as a clean starting point
    return [
        {"role": "user",      "content": f"[Prior session summary]\n{summary_text}"},
        {"role": "assistant", "content": "Understood. I will continue from that point."}
    ]
```

### Usage pattern

```python
import anthropic

client = anthropic.Anthropic()

# ... agentic loop accumulates messages ...

# Check if approaching context limit before the next call
if len(messages) > 30:                   # tune threshold to your use case
    messages = compact_session(client, messages)

# Continue the loop with the compacted history
run_loop(messages)
```

---

## Tradeoffs

| | Full history (resume) | Compacted history |
|---|---|---|
| Token cost per call | Grows with every round | Resets after compaction |
| Exact tool results | Yes -- verbatim | No -- summarised prose |
| Determinism | Exact replay | Model may paraphrase |
| Context budget | Consumed by prior messages | Freed |

---

## When to Compact

- Before a session grows so large it hits the context limit
- After a natural checkpoint (e.g. end of one training run, before starting the next)
- Whenever you care more about continuing than preserving verbatim tool records

## When NOT to Compact

- When downstream steps depend on exact prior tool outputs being in the message list
  (e.g. a tool result that a later tool call must reference by ID)
- When you need a reproducible, auditable log — save the full history to JSON first,
  then compact the working copy

---

## Resume vs Compact vs Restart

| Situation | Right move |
|---|---|
| Session interrupted mid-task | Resume (load session JSON, call run_loop) |
| Session approaching context limit | Compact, then continue |
| Session hit context limit and can't even load | Compact the saved JSON offline, then resume |
| Results are wrong and you need a clean slate | Restart (accept the re-computation cost) |

---

## CCA Exam Points

- No built-in compact() in the SDK -- must implement manually as a summarisation call
- Compaction replaces message history with prose summary -- exact tool records are lost
- The correct pre-compaction step is to save the full history to JSON as an audit trail
- Compaction and resuming are complementary: resume recovers interrupted work, compaction keeps long sessions alive
- See [[Session]] for resume and fork patterns
