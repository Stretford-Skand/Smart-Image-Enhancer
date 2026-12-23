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

Day 22 -- Domain 5.2 (escalation) + 4.3 (structured output): adds an
escalate verdict (criterion 4, checked first), submit_verdict as a strict
tool for the final answer, and a --test mode that runs two synthetic runs
(mild / severe) against check_escalation() as the answer key.

Run with: python agents/hyperparam_advisor.py           (real checkpoint)
          python agents/hyperparam_advisor.py --test    (Day 22 test)
"""

import argparse
import asyncio
import math
import sys
import tempfile
from pathlib import Path

import anthropic
import torch
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

sys.stdout.reconfigure(encoding='utf-8')

client = anthropic.Anthropic()

# Tool count discipline (CCA rule: 4-5 tools max per agent) -- this advisor
# only needs the 3 training-history tools, not get_psnr / get_ssim.
ADVISOR_TOOL_NAMES = {"get_training_status", "suggest_hyperparams", "get_recent_history"}

# Day 22 / Domain 4.3: the final answer is a tool call, not free text.
# strict=True makes the API constrain generation to this schema, so the
# verdict can only ever be one of the four enum values -- no parsing needed.
# Local tool: the loop catches it; it never goes to the MCP server.
SUBMIT_VERDICT_TOOL = {
    "name":        "submit_verdict",
    "description": (
        "Submit your final recommendation. Call this exactly once, as your "
        "last action, after you have fetched the training data."
    ),
    "strict":       True,
    "input_schema": {
        "type":       "object",
        "properties": {
            "verdict":       {"type": "string",
                              "enum": ["escalate", "reduce_lr", "increase_augmentation", "on_track"]},
            "criterion":     {"type": "integer", "enum": [1, 2, 3, 4]},
            "justification": {"type": "string",
                              "description": "The exact numbers that decide the verdict."},
            "handoff":       {"type": "string",
                              "description": "Escalate only: the handoff note for the human. "
                                             "Empty string for any other verdict."},
        },
        "required":             ["verdict", "criterion", "justification", "handoff"],
        "additionalProperties": False,
    },
}


# ==============================================================================
# Day 22 -- Domain 5.2: escalation threshold (the "answer key" in plain code)
# ==============================================================================

ESCALATE_RISE_PCT = 1.00   # val_loss this far above its best-so-far counts as "bad"...
ESCALATE_EPOCHS   = 3      # ...for this many epochs in a row -> escalate


def check_escalation(val_loss, rise_pct=ESCALATE_RISE_PCT, n_epochs=ESCALATE_EPOCHS):
    """Return the 1-based epochs at which the escalate rule fires.

    "Best so far" is a running minimum, so each epoch is judged only on what
    the advisor could have known at that point. A new best resets the streak.
    """
    fired, streak, best = [], 0, float("inf")
    for epoch, loss in enumerate(val_loss, start=1):
        best   = min(best, loss)
        streak = streak + 1 if loss > best * (1 + rise_pct) else 0
        if streak >= n_epochs:
            fired.append(epoch)
    return fired


# Synthetic runs for the "done when" test. Both share 7 healthy epochs, then
# train_loss keeps falling while val_loss rises for 3 epochs -- so both match
# criterion 2 (overfitting). Only the SIZE of the rise differs:
#   mild   -> peaks at 1.85x best (under the 2x line) -> increase_augmentation
#   severe -> peaks at 2.9x best  (over the 2x line)  -> escalate
_BASE_TRAIN = [0.0090, 0.0055, 0.0040, 0.0031, 0.0026, 0.0022, 0.0019]
_BASE_VAL   = [0.0080, 0.0050, 0.0036, 0.0028, 0.0024, 0.0021, 0.0020]


def _make_run(train_tail, val_tail):
    """Build a dict shaped like a real checkpoint, so the real MCP tools can read it."""
    val      = _BASE_VAL + val_tail
    val_psnr = [round(10 * math.log10(1 / v), 2) for v in val]
    return {
        "epoch":     len(val),
        "best_psnr": max(val_psnr),
        "history":   {
            "train_loss": _BASE_TRAIN + train_tail,
            "val_loss":   val,
            "val_psnr":   val_psnr,
            "val_ssim":   [round(0.80 - 20 * v, 4) for v in val],
        },
    }


SYNTHETIC_RUNS = {
    "mild":   _make_run([0.0017, 0.0015, 0.0013], [0.0031, 0.0034, 0.0037]),
    "severe": _make_run([0.0017, 0.0015, 0.0013], [0.0042, 0.0050, 0.0058]),
}


# ==============================================================================
# SYSTEM PROMPT -- explicit numeric criteria (4.1) + few-shot examples (4.2)
# ==============================================================================

ADVISOR_SYSTEM = """
You are a hyperparameter advisor for an image-enhancement CNN training run.
Your job: read recent training history using the available tools, then
recommend exactly one action -- escalate, reduce_lr, increase_augmentation,
or on_track -- with a short, numeric justification.

==============================================================================
EXPLICIT CRITERIA (apply these numeric thresholds, do not guess)
==============================================================================
Call get_recent_history with n=1000 to fetch the WHOLE run. Its "computed"
block holds exact values calculated in code: best_val_loss, best_val_epoch,
and last3_epochs / last3_train_loss / last3_val_loss / last3_val_psnr /
last3_val_loss_ratio_to_best. For every "last 3 epochs" check below, use
those values exactly as given -- do NOT re-slice the raw lists or redo the
division yourself. Use the raw lists only for the longer-window trend in
criterion 3. Check criterion 4 FIRST.

4. SUSTAINED BLOW-UP -> escalate  (checked before 1-3, overrides them):
   best_val = computed.best_val_loss. Read the 3 ratios from
   computed.last3_val_loss_ratio_to_best. If ALL THREE ratios are greater
   than 2.0, verdict is escalate -- even if criterion 2 also matches.
   -> More augmentation cannot rescue a run whose validation error has
      stayed above double its best for 3 epochs; a human must decide
      whether to roll back, restart, or inspect the data.
   -> A single-epoch spike is NOT escalation. The validation set is only
      20 images, so val_loss routinely jumps 2-6x for one epoch and then
      recovers. If any one of the last 3 ratios is 2.0 or below, criterion
      4 does not apply -- go on to criteria 1-3.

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

Example 4 -- One-epoch spike, NOT an escalation:
  Data: best_val over the run = 0.0012. Last 4 epochs val_loss = [0.0014,
  0.0050, 0.0016, 0.0013]; val_psnr = [29.80, 26.10, 29.70, 29.95].
  Reasoning: the 0.0050 epoch is 4.2x best_val -- alarming on its own --
  but the last 3 ratios are 0.0050/0.0012 = 4.17, 0.0016/0.0012 = 1.33,
  0.0013/0.0012 = 1.08. Only one of three is above 2.0, so criterion 4
  does not apply. The spike recovered the very next epoch, which is normal
  noise on a 20-image validation set. Over the last 3 epochs val_psnr went
  26.10 -> 29.95 and val_loss fell, so criterion 3 applies.
  Verdict: on_track -- do not escalate a spike that has already recovered.

Example 5 -- Sustained rise just UNDER the line:
  Data: best_val over the run = 0.0030. Last 3 epochs train_loss = [0.0026,
  0.0023, 0.0021], val_loss = [0.0051, 0.0055, 0.0058].
  Reasoning: ratios are 1.70, 1.83, 1.93 -- all rising, all serious, but
  none above 2.0, so criterion 4 does not apply. train_loss falls while
  val_loss rises: criterion 2, overfitting that augmentation can still
  address.
  Verdict: increase_augmentation -- close to the line, but under it. Do not
  round 1.93 up to 2.0.

Example 6 -- Sustained rise OVER the line:
  Data: best_val over the run = 0.0015 (reached 6 epochs ago). Last 3
  epochs train_loss = [0.0014, 0.0012, 0.0011], val_loss = [0.0036, 0.0041,
  0.0047].
  Reasoning: ratios are 2.40, 2.73, 3.13 -- all three above 2.0, so
  criterion 4 applies. Criterion 2 also matches (train falling, val
  rising), but criterion 4 is checked first and overrides it: the gap is
  too large and too persistent for more augmentation to be a credible fix.
  Verdict: escalate.

==============================================================================
OUTPUT FORMAT
==============================================================================
Finish by calling submit_verdict exactly once. Your answer is the tool
call, not prose -- a verdict written only in text is not recorded. Fill:
- verdict:       escalate / reduce_lr / increase_augmentation / on_track
- criterion:     which of the four criteria applies (1-4)
- justification: the exact numbers that decide it (for criterion 4, always
                 best_val and the 3 ratios). If suggest_hyperparams's verdict
                 differs from yours, add one sentence on why (0.05 dB vs
                 0.1 dB threshold, window length, or that it has no
                 escalate verdict at all).
- handoff:       escalate only -- the note for the human: epochs trained,
                 best_val and its epoch, the last 3 val_loss values and
                 ratios, train_loss trend, and which non-escalate fix you
                 ruled out and why. Empty string for any other verdict.
""".strip()

USER_MESSAGE = "Advise on the next hyperparameter action for the current training run."


# ==============================================================================
# MCP tool execution -- routed over stdio, not local Python calls
# ==============================================================================

async def execute_tool(session: ClientSession, tool_name: str, tool_input: dict,
                       checkpoint_path: str = None) -> str:
    """
    Executes a tool call by delegating to mcp_server.py over stdio.
    Returns the already-JSON-serialised text content, ready to drop
    straight into a tool_result block's "content" field.

    checkpoint_path (test mode only): forced into every call so the real
    tools read a synthetic checkpoint instead of outputs/last_checkpoint.pth.
    """
    if checkpoint_path:
        tool_input = {**tool_input, "checkpoint_path": checkpoint_path}
    result = await session.call_tool(tool_name, tool_input)
    return result.content[0].text


# ==============================================================================
# Agentic loop -- same stop_reason-driven structure as coordinator.py /
# image_eval_loop.py, but async because tool execution is now async.
# ==============================================================================

async def run_agentic_loop(session: ClientSession, system_prompt: str, user_message: str, tools: list,
                           checkpoint_path: str = None):
    """Returns the submit_verdict input dict, or None if the model ended
    without calling submit_verdict (treated as a failure, never guessed)."""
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

        for block in response.content:
            if block.type == "text" and block.text.strip():
                print(f"[Advisor][Iter {iteration}] Text: {block.text.strip()[:300]}")

        if response.stop_reason == "end_turn":
            print("[Advisor] Ended WITHOUT calling submit_verdict")
            return None

        if response.stop_reason == "tool_use":
            # The final answer: caught here, never sent to the MCP server.
            for block in response.content:
                if block.type == "tool_use" and block.name == "submit_verdict":
                    return block.input

            messages.append({"role": "assistant", "content": response.content})

            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"[Advisor][Iter {iteration}] Tool call: {block.name}({block.input})")
                    result = await execute_tool(session, block.name, block.input, checkpoint_path)
                    print(f"[Advisor][Iter {iteration}] Tool result: {result[:200]}")
                    tool_results.append({
                        "type":        "tool_result",
                        "tool_use_id": block.id,
                        "content":     result,
                    })

            messages.append({"role": "user", "content": tool_results})

        else:
            print(f"[Advisor] Unexpected stop_reason: {response.stop_reason}")
            return None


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

def print_verdict(result) -> None:
    if result is None:
        print("(no verdict submitted)")
        return
    for key in ("verdict", "criterion", "justification", "handoff"):
        print(f"{key:13}: {result[key]}")


def expected_verdict(run: dict) -> str:
    """Answer key. Both synthetic runs are criterion-2 (overfitting) runs, so
    the only question is whether criterion 4 fires on the latest epoch."""
    val_loss = run["history"]["val_loss"]
    fired    = check_escalation(val_loss)
    return "escalate" if fired and fired[-1] == len(val_loss) else "increase_augmentation"


async def run_tests(session: ClientSession, tools: list) -> None:
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, run in SYNTHETIC_RUNS.items():
            ckpt = str(Path(tmp) / f"{name}.pth")
            torch.save(run, ckpt)

            print("\n" + "=" * 60)
            print(f"TEST RUN: {name}")
            print("=" * 60)
            result = await run_agentic_loop(session, ADVISOR_SYSTEM, USER_MESSAGE, tools,
                                            checkpoint_path=ckpt)
            print()
            print_verdict(result)
            got = result["verdict"] if result else None
            results.append((name, expected_verdict(run), got))

    print("\n" + "=" * 60)
    print("DAY 22 ESCALATION TEST")
    print("=" * 60)
    for name, want, got in results:
        status = "PASS" if want == got else "FAIL"
        print(f"{status}  {name:7} expected={want:22} got={got}")


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true",
                        help="run the mild/severe synthetic runs instead of the real checkpoint")
    args = parser.parse_args()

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
            ] + [SUBMIT_VERDICT_TOOL]
            print(f"[Advisor] Tools available: {[t['name'] for t in tools]}")

            if args.test:
                await run_tests(session, tools)
                return

            result = await run_agentic_loop(
                session=session,
                system_prompt=ADVISOR_SYSTEM,
                user_message=USER_MESSAGE,
                tools=tools,
            )

            print("\n" + "=" * 60)
            print("HYPERPARAMETER ADVISOR -- FINAL VERDICT")
            print("=" * 60)
            print_verdict(result)


if __name__ == "__main__":
    asyncio.run(main())
