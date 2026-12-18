"""
agents/hyperparam_advisor.py
------------------------------
Day 16 -- Domain 4.1 (explicit criteria) + 4.2 (few-shot prompting).

Agentic loop that reads recent training history via the mcp_server.py MCP
tools and advises on the next hyperparameter action -- reduce_lr,
increase_augmentation, or on_track -- using a system prompt with explicit
numeric criteria and few-shot reasoning examples for ambiguous cases (a
plateau that looks like overfitting but isn't, slow-but-real improvement,
and true divergence).

Differs from mcp_test_agent.py: tools are exercised by Claude deciding when
to call them (an agentic loop), not by us calling them in a fixed sequence.
Differs from coordinator.py / image_eval_loop.py: tool execution goes over
the MCP stdio transport (await session.call_tool(...)) instead of local
Python functions, so the loop and its tool-execution step are async. The
Anthropic client call itself stays synchronous (anthropic.Anthropic(), not
AsyncAnthropic) -- a blocking call inside an async function is fine for a
simple sequential script and matches this repo's existing style.

Run with: python agents/hyperparam_advisor.py
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import asyncio
from pathlib import Path

import anthropic
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

client = anthropic.Anthropic()

# Tool count discipline (CCA rule: 4-5 tools max per agent) -- this advisor
# only needs the 3 training-history tools, not get_psnr / get_ssim.
ADVISOR_TOOL_NAMES = {"get_training_status", "suggest_hyperparams", "get_recent_history"}


# ==============================================================================
# SYSTEM PROMPT -- explicit numeric criteria (4.1) + few-shot examples (4.2)
# ==============================================================================

ADVISOR_SYSTEM = """
You are a hyperparameter advisor for an image-enhancement CNN training run.
Your job: read recent training history using the available tools, then
recommend exactly one action -- reduce_lr, increase_augmentation, or
on_track -- with a short, numeric justification.

==============================================================================
EXPLICIT CRITERIA (apply these numeric thresholds, do not guess)
==============================================================================
Call get_recent_history with n=5 or higher to see the raw numbers behind
any suggestion. Compare val_psnr, train_loss, and val_loss over the last 3
epochs AND over the full window you fetched (5+ epochs) before deciding:

1. PLATEAU -> reduce_lr:
   val_psnr improved by LESS THAN 0.1 dB from 3 epochs ago to the latest
   epoch (val_psnr[-1] - val_psnr[-3] < 0.1), AND val_loss is flat or
   falling (not trending up) over the same window.
   -> This is a plateau, not overfitting -- the model has converged at the
      current learning rate. Suggest halving the learning rate.

2. OVERFITTING / DIVERGENCE -> increase_augmentation:
   train_loss is falling (train_loss[-1] < train_loss[-3]) WHILE val_loss is
   rising (val_loss[-1] > val_loss[-3]) over the last 3 epochs.
   -> The model fits the training set better each epoch but generalises
      worse -- classic overfitting. Suggest increasing augmentation strength
      (noise_std) rather than touching the learning rate.

3. STILL IMPROVING -> on_track:
   val_psnr improved by 0.1 dB or more over the last 3 epochs, OR val_psnr
   has climbed consistently across a longer window (5+ epochs) with
   val_loss still falling, even if a single 3-epoch slice reads below 0.1
   dB.
   -> Do not reduce the learning rate just because one 3-epoch slice is
      below threshold -- check the longer trend first. A model improving
      slowly but consistently should be left alone; reducing LR too early
      wastes training time.

Cross-checking suggest_hyperparams: that tool has its OWN built-in plateau
threshold of 0.05 dB over 3 epochs, which is stricter (smaller) than your
0.1 dB criterion above. Treat suggest_hyperparams's verdict as ONE input
signal, not the final answer:
- If suggest_hyperparams reports "on_track" (gain >= 0.05 dB) but your 0.1
  dB criterion would call it a plateau (gain between 0.05 and 0.1 dB), say
  so explicitly: report the mismatch, state which threshold you are
  applying and why, and give your own verdict using the 0.1 dB criterion.
- If suggest_hyperparams reports "reduce_lr", confirm it against
  get_recent_history before repeating it verbatim -- check whether the
  longer window shows consistent improvement (case 3) rather than a true
  plateau (case 1).
- Never state a verdict without pulling get_recent_history and citing the
  actual numbers behind it.

==============================================================================
FEW-SHOT EXAMPLES (ambiguous cases -- reasoning shown, not just a verdict)
==============================================================================

Example 1 -- Plateau that looks like overfitting but isn't:
  Data: train_loss = [0.0021, 0.0021, 0.0020], val_loss = [0.0026, 0.0025,
  0.0025], val_psnr = [31.30, 31.32, 31.35] (last 3 of a 5-epoch window).
  Reasoning: val_psnr gained only 0.05 dB over 3 epochs -- below the 0.1 dB
  threshold, matching criterion 1 (plateau). It is tempting to call this
  overfitting because train_loss barely moved, but criterion 2 requires
  val_loss to RISE while train_loss falls -- here val_loss is flat/falling
  (0.0026 -> 0.0025), not rising. Both train and val metrics are flat
  together, which is the signature of a genuine plateau, not divergence.
  suggest_hyperparams would likely agree here too (0.05 dB sits right at
  its own 0.05 dB threshold).
  Verdict: reduce_lr -- halve the learning rate; do not suggest more
  augmentation just because train_loss also stalled.

Example 2 -- Still improving slowly, not a plateau:
  Data (5 epochs): val_psnr = [29.10, 29.16, 29.21, 29.27, 29.34], val_loss
  = [0.0041, 0.0039, 0.0038, 0.0036, 0.0035] (steadily falling every epoch).
  Reasoning: the most recent 3-epoch gain is 29.34 - 29.21 = 0.13 dB, which
  already clears the 0.1 dB threshold on its own. Even in a harder version
  of this case where the most recent 3-epoch slice dips just under 0.1 dB,
  the 5-epoch window shows val_psnr rising every single epoch and val_loss
  falling every single epoch -- no sign of stalling. This must NOT be
  treated the same as Example 1: Example 1's window was flat across all 3
  epochs (tiny, noisy-looking moves in both directions), whereas here every
  epoch moves in the improving direction by a similar, consistent amount.
  The distinguishing check is the longer window: a true plateau stays flat
  even when widened to 5 epochs; genuine slow-but-real improvement keeps
  climbing when widened.
  Verdict: on_track -- keep current settings, re-check again after a few
  more epochs before touching the learning rate.

Example 3 -- Diverging (classic overfitting):
  Data: train_loss = [0.0028, 0.0022, 0.0016], val_loss = [0.0024, 0.0031,
  0.0041], val_psnr = [30.10, 29.40, 28.60].
  Reasoning: train_loss falls every epoch (0.0028 -> 0.0016) while val_loss
  rises every epoch (0.0024 -> 0.0041) and val_psnr is actively getting
  WORSE, not just failing to improve. This matches criterion 2 exactly:
  train improving, val degrading -- the model is memorising the training
  set. It is neither the case-1 pattern (both flat) nor the case-3 pattern
  (both improving); it is the opposite of case 3.
  Verdict: increase_augmentation -- raise noise_std / augmentation
  strength to fight overfitting. Do NOT suggest reduce_lr here even though
  val_psnr is declining -- a smaller learning rate does not fix a
  generalisation gap, and could even slow the model's ability to escape
  this regime.

==============================================================================
OUTPUT FORMAT
==============================================================================
End with a short final message containing:
1. Which of the three criteria applies and the exact numbers that justify it
2. Your verdict: reduce_lr / increase_augmentation / on_track
3. If suggest_hyperparams's verdict differs from yours, one sentence
   explaining the mismatch (0.05 dB vs 0.1 dB threshold, or window length)
""".strip()

USER_MESSAGE = "Advise on the next hyperparameter action for the current training run."


# ==============================================================================
# MCP tool execution -- routed over stdio, not local Python calls
# ==============================================================================

async def execute_tool(session: ClientSession, tool_name: str, tool_input: dict) -> str:
    """
    Executes a tool call by delegating to mcp_server.py over stdio.
    Returns the already-JSON-serialised text content, ready to drop
    straight into a tool_result block's "content" field.
    """
    result = await session.call_tool(tool_name, tool_input)
    return result.content[0].text


# ==============================================================================
# Agentic loop -- same stop_reason-driven structure as coordinator.py /
# image_eval_loop.py, but async because tool execution is now async.
# ==============================================================================

async def run_agentic_loop(session: ClientSession, system_prompt: str, user_message: str, tools: list) -> str:
    messages  = [{"role": "user", "content": user_message}]
    iteration = 0

    while True:
        iteration += 1
        print(f"\n[Advisor][Iter {iteration}] Calling Claude...")

        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1536,
            system=system_prompt,
            tools=tools,
            messages=messages,
        )

        print(f"[Advisor][Iter {iteration}] stop_reason = '{response.stop_reason}'")

        if response.stop_reason == "end_turn":
            return next(
                (block.text for block in response.content if hasattr(block, "text")),
                "(no text)"
            )

        if response.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": response.content})

            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"[Advisor][Iter {iteration}] Tool call: {block.name}({block.input})")
                    result = await execute_tool(session, block.name, block.input)
                    print(f"[Advisor][Iter {iteration}] Tool result: {result[:200]}")
                    tool_results.append({
                        "type":        "tool_result",
                        "tool_use_id": block.id,
                        "content":     result,
                    })

            messages.append({"role": "user", "content": tool_results})

        else:
            print(f"[Advisor] Unexpected stop_reason: {response.stop_reason}")
            break

    return "(loop exited unexpectedly)"


# ==============================================================================
# MCP Tool -> Anthropic tool schema conversion
# ==============================================================================

def mcp_tool_to_anthropic(tool) -> dict:
    """Convert an MCP Tool object (.name, .description, .inputSchema) into
    the {name, description, input_schema} shape the Anthropic API expects."""
    return {
        "name":         tool.name,
        "description":  tool.description,
        "input_schema": tool.inputSchema,
    }


# ==============================================================================
# Entry point
# ==============================================================================

async def main():
    server_script = Path(__file__).parent / "mcp_server.py"
    params = StdioServerParameters(command="python", args=[str(server_script)])

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            listed = await session.list_tools()
            tools = [
                mcp_tool_to_anthropic(t)
                for t in listed.tools
                if t.name in ADVISOR_TOOL_NAMES
            ]
            print(f"[Advisor] Tools available: {[t['name'] for t in tools]}")

            result = await run_agentic_loop(
                session=session,
                system_prompt=ADVISOR_SYSTEM,
                user_message=USER_MESSAGE,
                tools=tools,
            )

            print("\n" + "=" * 60)
            print("HYPERPARAMETER ADVISOR -- FINAL VERDICT")
            print("=" * 60)
            print(result)


if __name__ == "__main__":
    asyncio.run(main())
