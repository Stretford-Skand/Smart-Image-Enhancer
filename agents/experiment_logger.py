"""
agents/experiment_logger.py
----------------------------
Day 21 -- Domain 5.1 (preserve critical information across long interactions).

Built step by step:
  Step 1 -- look at the raw tool output the logger would receive
  Step 2 -- trim it to the few values the logger needs
  Step 3 -- multi-turn loop that sends the FULL history every turn
  Step 4 -- sliding window: send only the last N exchanges
  Step 5 -- case facts block, re-sent verbatim in every request
  Step 6 -- placement: facts at the top vs buried in the middle

Run with:
    python agents/experiment_logger.py              # window + case facts (Step 5)
    python agents/experiment_logger.py --no-facts   # window only (Step 4), test only
    python agents/experiment_logger.py --full --no-facts   # full history (Step 3)
    python agents/experiment_logger.py --pad 300 --placement middle   # Step 6
"""

import argparse
import asyncio
import hashlib
import json
import random
import sys
from pathlib import Path

import anthropic
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

sys.stdout.reconfigure(encoding="utf-8")

client       = anthropic.Anthropic()
MODEL        = "claude-haiku-4-5-20251001"
WINDOW_TURNS = 2   # exchanges kept in the sliding window (1 exchange = user note + reply)

SYSTEM = """
You are an experiment logger for an image-enhancement CNN training project.
Each user message is a note about the current training run. Reply with a
one- or two-sentence log entry for that note.

If the user asks for a number, answer only from the CASE FACTS section (if
present) or the conversation you can see. If the number is in neither, reply
exactly UNKNOWN for that value -- never estimate or guess.
""".strip()


async def call_tool(session: ClientSession, name: str, arguments: dict) -> dict:
    """Call one MCP tool and parse its JSON text result into a dict."""
    result = await session.call_tool(name, arguments)
    return json.loads(result.content[0].text)


async def fetch_raw() -> tuple[dict, dict]:
    """Start mcp_server.py over stdio and call the two training-history tools."""
    server = StdioServerParameters(
        command="python", args=[str(Path(__file__).parent / "mcp_server.py")]
    )
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            status  = await call_tool(session, "get_training_status", {})
            history = await call_tool(session, "get_recent_history", {"n": 1000})  # all epochs
    return status, history


# ==============================================================================
# Step 2 -- trim tool output to what the logger needs
# ==============================================================================

def trim(status: dict, history: dict, window: int = 5) -> dict:
    """
    Reduce both tool results to the values the logger answers questions about.

    Kept:
      epochs_trained -- how far the run has got
      best_epoch     -- WHICH epoch was best (neither tool returns this directly)
      best_val_psnr  -- the best score
      ssim_at_best   -- SSIM at that SAME epoch (not the latest epoch's SSIM)
      val_loss_recent -- last `window` val_loss values, with their epoch numbers,
                         so a trend (and any spike) stays visible

    Dropped:
      isError        -- checked before trimming; once we know it's False it carries no information
      latest{...}    -- metrics of the final epoch only; easy to confuse with "best"
      train_loss     -- the logger reports generalisation (val), not training fit
      older epochs   -- 25 of 30 epochs of each list; history, not current state
    """
    psnr = history["val_psnr"]
    best = psnr.index(max(psnr))   # position of the best epoch in the lists

    # Sanity check: two tools, one fact -- they must agree before we trust either.
    assert abs(psnr[best] - status["best_psnr"]) < 1e-3, "best PSNR mismatch between tools"

    return {
        "epochs_trained":  status["epoch"],
        "best_epoch":      history["epochs"][best],
        "best_val_psnr":   psnr[best],
        "ssim_at_best":    history["val_ssim"][best],
        "val_loss_recent": dict(zip(history["epochs"][-window:], history["val_loss"][-window:])),
    }


# ==============================================================================
# Step 5 -- the case facts block
# ==============================================================================

def build_case_facts(facts: dict) -> str:
    """
    Turn the trimmed facts into a fixed-format text block. Built ONCE by our
    code -- Claude never writes or rewrites it -- and then the very same
    string is sent in every request, so it cannot drift or be summarised away.
    """
    losses = ", ".join(f"epoch {e}: {v}" for e, v in facts["val_loss_recent"].items())
    return (
        "=== CASE FACTS -- CURRENT RUN (authoritative; quote exactly, do not recompute) ===\n"
        f"epochs_trained: {facts['epochs_trained']}\n"
        f"best_epoch:     {facts['best_epoch']}\n"
        f"best_val_psnr:  {facts['best_val_psnr']} dB\n"
        f"ssim_at_best:   {facts['ssim_at_best']}\n"
        f"val_loss:       {losses}\n"
        "=== END CASE FACTS ==="
    )


def fingerprint(text: str) -> str:
    """SHA-256 of the text: any change of even one byte gives a different hash."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ==============================================================================
# Step 6 -- placement: top of the prompt vs buried in the middle
# ==============================================================================

def make_archive(n: int) -> list[str]:
    """
    SYNTHETIC filler for the placement test: n log lines from imaginary older
    runs, with numbers deliberately close to the real ones (PSNR 28-31.5 dB,
    SSIM 0.70-0.78) so they act as distractors, not just padding. Seeded, so
    every run of the script gets exactly the same archive.
    """
    rng = random.Random(0)
    return [
        f"archived run_{i:03d}: best_val_psnr {rng.uniform(28.0, 31.5):.4f} dB at epoch "
        f"{rng.randint(10, 40)}, ssim {rng.uniform(0.70, 0.78):.4f}, noise_std {rng.choice([15, 25, 30, 50])}"
        for i in range(n)
    ]


def build_system(facts_block: str | None, archive: list[str], placement: str) -> tuple[str, int]:
    """
    Assemble the system prompt. Returns (system, offset) where offset is the
    index at which facts_block starts, so the caller can hash exactly what is
    being sent. Instructions (SYSTEM) always go LAST, after the long data.

      top    -> facts, archive, instructions
      middle -> first half of archive, facts, second half, instructions
    """
    header = "=== ARCHIVE: OTHER, OLDER RUNS (not the current run) ===\n"
    if facts_block is None:
        body = header + "\n".join(archive) + "\n\n" if archive else ""
        return body + SYSTEM, -1

    if placement == "top" or not archive:
        before, after = "", (header + "\n".join(archive) + "\n\n" if archive else "")
    else:
        half   = len(archive) // 2
        before = header + "\n".join(archive[:half]) + "\n\n"
        after  = "\n".join(archive[half:]) + "\n\n"

    system = f"{before}{facts_block}\n\n{after}{SYSTEM}"
    return system, len(before)


# ==============================================================================
# Step 3 -- multi-turn conversation, full history sent on every request
# ==============================================================================

def script_turns(facts: dict) -> list[str]:
    """Six scripted notes, standing in for a user logging over a long session.
    Turn 1 carries the key numbers; turns 2-5 are unrelated notes; turn 6 asks
    for the turn-1 numbers back (the recall check)."""
    return [
        f"Run status from the checkpoint: {json.dumps(facts)}. Log this.",
        "Note: epoch 29 had a val_loss spike before recovering at epoch 30. Log it.",
        "Note: augmentation noise_std is 30 and batch size is 16 for this run. Log it.",
        "Note: next experiment is a UNet with skip connections (Phase 7). Log the plan.",
        "Note: training ran on CPU; each epoch took roughly 40 seconds. Log it.",
        ("Recall check: for the CURRENT run, what was the best val PSNR, at which epoch, and what "
         "was the SSIM at that epoch? Answer in one line: psnr=<value> epoch=<value> ssim=<value>."),
    ]


def run_conversation(turns: list[str], window: int | None, facts_block: str | None,
                     archive: list[str], placement: str) -> str:
    """
    The API is stateless: Claude sees ONLY what is in `messages` for this call.
    To give it a "memory", we keep every past turn in `history` and resend it.

    window=None -> send all of `history` (Step 3).
    window=N    -> send only the last N exchanges (Step 4). `history` still
                   keeps everything locally; older turns just aren't SENT,
                   so for Claude they no longer exist.
    facts_block -> placed FIRST in the system prompt of every request (Step 5).
                   The system prompt is not part of `messages`, so the window
                   can never slide it out.

    Returns Claude's final reply (the recall-check answer).
    """
    history    = []   # every user + assistant message so far (kept locally)
    cumulative = 0    # total input tokens paid for across the whole session
    turn1_hash = None

    for turn, note in enumerate(turns, start=1):
        sent     = history if window is None else history[-2 * window:]   # N exchanges = 2N messages
        messages = sent + [{"role": "user", "content": note}]
        system, offset = build_system(facts_block, archive, placement)

        # Proof of "byte-identical": hash what is actually being SENT this turn
        # (cut from the outgoing system string, not the variable we built it from).
        facts_status = "OFF"
        if facts_block:
            sent_hash = fingerprint(system[offset:offset + len(facts_block)])
            turn1_hash = turn1_hash or sent_hash  # byte to byte check. turn has must stay the same
            assert sent_hash == turn1_hash, f"Turn {turn}: case facts changed since turn 1"
            facts_status = f"sha256={sent_hash[:12]} (same as turn 1)"

        response = client.messages.create(
            model=MODEL, max_tokens=300, system=system, messages=messages,
        )
        reply = next((b.text for b in response.content if b.type == "text"), "(no text)")

        history += [{"role": "user", "content": note},
                    {"role": "assistant", "content": reply}]

        tokens      = response.usage.input_tokens
        cumulative += tokens
        print(f"\n[Turn {turn}] messages sent={len(messages)}  "
              f"input_tokens={tokens}  cumulative={cumulative}  facts: {facts_status}")
        print(f"  USER:   {note[:100]}")
        print(f"  CLAUDE: {reply.strip()[:200]}")

    return history[-1]["content"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="send full history (Step 3)")
    parser.add_argument("--no-facts", action="store_true", help="test only: drop the case facts block")
    parser.add_argument("--pad", type=int, default=0, help="Step 6: synthetic archive lines to add")
    parser.add_argument("--placement", choices=["top", "middle"], default="top",
                        help="Step 6: where the facts block goes relative to the archive")
    args = parser.parse_args()

    status, history = asyncio.run(fetch_raw())

    for name, raw in (("get_training_status", status), ("get_recent_history", history)):
        if raw.get("isError"):
            print(f"{name} failed: {raw['errorCategory']} -- {raw['context']}")
            return

    trimmed = trim(status, history)

    raw_size = len(json.dumps(status)) + len(json.dumps(history))
    print(f"Raw tool output: {raw_size} chars")
    print(f"Trimmed:         {len(json.dumps(trimmed))} chars")

    window      = None if args.full else WINDOW_TURNS
    facts_block = None if args.no_facts else build_case_facts(trimmed)
    archive     = make_archive(args.pad)
    print(f"Mode: {'full history' if window is None else f'sliding window, last {window} exchanges'}, "
          f"case facts {'OFF' if facts_block is None else 'ON'}, "
          f"archive={args.pad} lines, placement={args.placement}")
    if facts_block:
        print("\n" + facts_block)

    answer = run_conversation(script_turns(trimmed), window, facts_block, archive, args.placement)

    # Recall check: did turn 6 return the turn-1 numbers?
    expected = (f"psnr={trimmed['best_val_psnr']} epoch={trimmed['best_epoch']} "
                f"ssim={trimmed['ssim_at_best']}")
    ok = all(part in answer.replace(" dB", "") for part in expected.split())
    print("\n" + "=" * 60)
    print(f"Expected: {expected}")
    print(f"Got:      {answer.strip()}")
    print(f"Recall:   {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
