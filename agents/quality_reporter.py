"""
agents/quality_reporter.py
---------------------------
Day 17 -- Structured output via tool use: report_image_quality.

Real PSNR/SSIM are computed locally (same functions as image_eval_loop.py)
so Claude never has to guess the numbers. Claude is then forced -- via
tool_choice -- to call report_image_quality with a verdict, so the response
comes back as schema-valid structured JSON instead of free text.

This is a single forced tool call, not a multi-turn agentic loop: Claude's
tool call IS the final answer, so there is no tool_result round-trip and
no execute_tool dispatcher (contrast with image_eval_loop.py / coordinator.py,
where the tool result has to be sent back so Claude can keep reasoning).

CCA exam rule reinforced:
    Tool use + JSON schema guarantees structure, not semantics. A forced
    tool call can still return a verdict that contradicts the numbers.
"""

import json
import math
import sys
from pathlib import Path

import anthropic
import image_eval_loop as image_eval


# ---------------------------------------------------------------------------
# Local metric computation -- no LLM involved yet
# ---------------------------------------------------------------------------

def compute_metrics(low_path: str, high_path: str) -> dict:
    """Real PSNR/SSIM, computed locally so Claude never has to guess the numbers."""
    try:
        low  = image_eval.load_image_tensor(low_path)
        high = image_eval.load_image_tensor(high_path)

        if low.shape != high.shape:
            return {
                "isError":       True,
                "errorCategory": "invalid_input",
                "isRetryable":   False,
                "context":       f"Shape mismatch: low={tuple(low.shape)}, high={tuple(high.shape)}",
            }

        psnr_score = image_eval.psnr(low, high).item()
        ssim_score = image_eval.ssim(low, high).item()

        if math.isnan(psnr_score) or math.isnan(ssim_score):
            return {
                "isError":       True,
                "errorCategory": "processing_error",
                "isRetryable":   False,
                "context":       "PSNR/SSIM returned NaN -- images may be degenerate",
            }

        return {
            "isError": False,
            "psnr_db": round(psnr_score, 4),
            "ssim":    round(ssim_score, 4),
        }

    except FileNotFoundError as e:
        return {
            "isError":       True,
            "errorCategory": "not_found",
            "isRetryable":   False,
            "context":       str(e),
        }


# ---------------------------------------------------------------------------
# Tool definition -- what Claude must fill in when forced to call it.
# Note: psnr_db/ssim ARE the input_schema here, because this tool exists to
# make Claude EMIT a structured verdict, not retrieve or compute anything.
# ---------------------------------------------------------------------------

REPORT_TOOL = [
    {
        "name": "report_image_quality",
        "description": (
            # What it does
            "Records a structured quality verdict for an already-evaluated image pair. "
            "You are given real, precomputed psnr_db and ssim values in the prompt -- "
            "restate them exactly and assign a verdict using the thresholds below. "
            "PSNR thresholds: <30 dB = poor, 30-35 = acceptable, 35-40 = good, >40 = excellent. "
            "SSIM thresholds: <0.5 = poor, 0.5-0.7 = acceptable, 0.7-0.9 = good, >0.9 = excellent. "
            "If PSNR and SSIM disagree, weigh SSIM more heavily -- it correlates better with "
            "human perception.\n"
            # Input format
            "Input format: psnr_db (number, dB), ssim (number, 0-1), verdict (one of the enum "
            "values), verdict_detail (free text; required when verdict='other', optional "
            "otherwise).\n"
            # Concrete example
            "Example: given psnr_db=18.73, ssim=0.14 in the prompt, call with "
            "{\"psnr_db\": 18.73, \"ssim\": 0.14, \"verdict\": \"poor\"}.\n"
            # Edge cases
            "Edge cases: if PSNR and SSIM verdicts land in different tiers, or the pair is "
            "otherwise ambiguous, use verdict='other' and explain why in verdict_detail.\n"
            # When NOT to use
            "Do NOT use this to compute PSNR/SSIM yourself -- the values are already given to "
            "you in the prompt; this tool only records your verdict on them."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "psnr_db": {
                    "type":        "number",
                    "description": "Peak Signal-to-Noise Ratio in decibels, as given in the prompt.",
                },
                "ssim": {
                    "type":        "number",
                    "description": "Structural Similarity Index in [0, 1], as given in the prompt.",
                },
                "verdict": {
                    "type":        "string",
                    "enum":        ["excellent", "good", "acceptable", "poor", "other"],
                    "description": "Overall quality verdict based on the PSNR/SSIM thresholds.",
                },
                "verdict_detail": {
                    "type":        "string",
                    "description": (
                        "Free-text explanation. Required when verdict='other', optional otherwise."
                    ),
                },
            },
            "required": ["psnr_db", "ssim", "verdict"],
        },
    }
]


# ---------------------------------------------------------------------------
# Semantic validation -- schema guarantees structure, not that verdict
# actually matches the thresholds stated in the tool's own description.
# Plain deterministic Python, no LLM call.
# ---------------------------------------------------------------------------

def _psnr_tier(psnr_db: float) -> str:
    if psnr_db > 40:
        return "excellent"
    elif psnr_db >= 35:
        return "good"
    elif psnr_db >= 30:
        return "acceptable"
    return "poor"


def _ssim_tier(ssim: float) -> str:
    if ssim > 0.9:
        return "excellent"
    elif ssim >= 0.7:
        return "good"
    elif ssim >= 0.5:
        return "acceptable"
    return "poor"


_TIER_RANK = {"poor": 0, "acceptable": 1, "good": 2, "excellent": 3}


def validate(result: dict) -> tuple[str | None, str | None]:
    """Check verdict against the PSNR/SSIM thresholds from REPORT_TOOL's own description.

    Returns (None, None) if consistent. Otherwise returns (pattern, message):
    pattern is a short label for tracking repeat failure modes across runs
    ("verdict_too_optimistic" / "verdict_too_pessimistic"); message is a
    specific mismatch description (concrete values + violated rule) meant to
    be carried into a retry prompt.
    """
    verdict = result["verdict"]
    if verdict == "other":
        return None, None  # explicit escape hatch for ambiguous cases -- nothing to check

    psnr_tier = _psnr_tier(result["psnr_db"])
    ssim_tier = _ssim_tier(result["ssim"])
    # Tool description: "If PSNR and SSIM disagree, weigh SSIM more heavily."
    expected = ssim_tier if psnr_tier != ssim_tier else psnr_tier

    if verdict != expected:
        pattern = (
            "verdict_too_optimistic" if _TIER_RANK[verdict] > _TIER_RANK[expected]
            else "verdict_too_pessimistic"
        )
        message = (
            f"Mismatch: psnr_db={result['psnr_db']} -> '{psnr_tier}' tier, "
            f"ssim={result['ssim']} -> '{ssim_tier}' tier (SSIM weighted more heavily per "
            f"policy), expected verdict='{expected}', but got verdict='{verdict}'."
        )
        return pattern, message
    return None, None


# ---------------------------------------------------------------------------
# Forced tool call, now wrapped in a capped validate-retry loop. Each attempt
# is still a single forced call (Claude's tool call IS the final answer) --
# only the prompt changes between attempts: on failure, validate()'s own
# mismatch message is carried into the next prompt, since it already states
# the concrete values and the violated rule. detected_pattern is stamped
# onto whatever gets returned so repeat failure modes can be tracked across
# runs later -- it's assigned by validate() (deterministic), never by Claude.
# ---------------------------------------------------------------------------

def report_image_quality(low_path: str, high_path: str, max_retries: int = 2) -> dict:
    metrics = compute_metrics(low_path, high_path)
    if metrics.get("isError"):
        return metrics

    client = anthropic.Anthropic()
    prompt = (
        f"Image pair evaluated. psnr_db={metrics['psnr_db']}, ssim={metrics['ssim']}. "
        "Call report_image_quality with your verdict."
    )

    for attempt in range(max_retries + 1):
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1024,
            tools=REPORT_TOOL,
            tool_choice={"type": "tool", "name": "report_image_quality"},
            messages=[{"role": "user", "content": prompt}],
        )

        # tool_choice is forced, so exactly one tool_use block is guaranteed here (no
        # StopIteration risk like there would be under "auto"); .input is already
        # schema-validated by the API -- validate() checks semantics, not shape.
        tool_call = next(block for block in response.content if block.type == "tool_use")
        result = tool_call.input

        pattern, mismatch = validate(result)
        if mismatch is None:
            result["detected_pattern"] = "none"
            return result

        if attempt == max_retries:
            # Retrying can't fix a value that's genuinely absent/wrong at the source --
            # cap the loop and fail with the specific reason instead of spinning forever.
            return {
                "isError":          True,
                "errorCategory":    "processing_error",
                "isRetryable":      False,
                "detected_pattern": pattern,
                "context":          (
                    f"Verdict failed semantic validation after {max_retries + 1} "
                    f"attempt(s): {mismatch}"
                ),
            }

        prompt = "Your last iteration returned a mismatch. The result is as follows - " + mismatch


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    data_dir  = Path(__file__).parent.parent / "data" / "train"
    low_path  = str((data_dir / "low"  / "0000.png").resolve())
    high_path = str((data_dir / "high" / "0000.png").resolve())

    if len(sys.argv) > 2:
        low_path, high_path = sys.argv[1], sys.argv[2]

    result = report_image_quality(low_path, high_path)
    print(json.dumps(result, indent=2))
