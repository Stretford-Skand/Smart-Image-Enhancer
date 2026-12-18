"""
agents/loop_basics.py
----------------------
Day 1 -- Minimal agentic loop.

Goal: understand how stop_reason drives the loop lifecycle.
The tool itself (add_numbers) is trivial on purpose -- all focus goes
to the loop mechanics, not the business logic.

CCA exam rule:
    Loop continues while stop_reason == 'tool_use'.
    Loop terminates on stop_reason == 'end_turn'.
    Never parse text content to decide termination.
"""

import json
import anthropic

# ---------------------------------------------------------------------------
# Tool definition -- what Claude sees
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Tool implementation -- what your code executes
# ---------------------------------------------------------------------------

def add_numbers(a: float, b: float) -> float:
    return a + b


def execute_tool(tool_name: str, tool_input: dict) -> str:
    """Route a tool call to its implementation and return a string result."""
    if tool_name == "add_numbers":
        result = add_numbers(**tool_input)
        return str(result)
    return f"Unknown tool: {tool_name}"


# ---------------------------------------------------------------------------
# Agentic loop
# ---------------------------------------------------------------------------

def run_agent(user_message: str) -> str:
    """
    Run the agentic loop until stop_reason == 'end_turn'.

    Loop structure:
        1. Send messages to Claude
        2. Check stop_reason
           - 'tool_use'  --> execute tools, append results, loop again
           - 'end_turn'  --> extract final text, return it
    """
    client   = anthropic.Anthropic()
    messages = [{"role": "user", "content": user_message}]

    print(f"\nUser: {user_message}")
    print("-" * 50)

    iteration = 0

    while True:
        iteration += 1
        print(f"\n[Iteration {iteration}] Sending {len(messages)} message(s) to Claude...")

        response = client.messages.create(
            model="claude-haiku-4-5-20251001",   # fast + cheap for practice
            max_tokens=1024,
            tools=TOOLS,
            messages=messages,
        )

        print(f"[Iteration {iteration}] stop_reason = '{response.stop_reason}'")

        # -- KEY EXAM RULE: stop_reason is the ONLY valid termination signal --
        if response.stop_reason == "end_turn":
            # Extract the text from the final response
            final_text = next(
                (block.text for block in response.content if hasattr(block, "text")),
                "(no text in response)"
            )
            print(f"\nClaude: {final_text}")
            return final_text

        if response.stop_reason == "tool_use":
            # Append Claude's response (which contains the tool_use block)
            messages.append({"role": "assistant", "content": response.content})

            # Execute every tool Claude requested in this turn
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"[Iteration {iteration}] Tool call: {block.name}({block.input})")
                    result = execute_tool(block.name, block.input)
                    print(f"[Iteration {iteration}] Tool result: {result}")

                    tool_results.append({
                        "type":        "tool_result",
                        "tool_use_id": block.id,
                        "content":     result,
                    })

            # Append all tool results as a single user message
            messages.append({"role": "user", "content": tool_results})

        else:
            # Unexpected stop_reason -- surface it rather than silently looping
            print(f"[Iteration {iteration}] Unexpected stop_reason: {response.stop_reason}")
            break

    return "(loop exited unexpectedly)"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Ask Claude something that requires using the tool
    run_agent("What is 347 plus 528? Use the add_numbers tool to calculate it.")

    print("\n" + "=" * 50)

    # Ask something that does NOT require the tool -- observe end_turn immediately
    run_agent("What is the capital of France? Answer in one sentence.")
