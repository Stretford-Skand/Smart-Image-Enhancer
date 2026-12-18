"""
agents/image_eval_loop.py
--------------------------
Day 2 -- Real tools: PSNR and SSIM as Claude tools.

Wraps src/metrics.py so Claude can call image quality evaluation
functions inside an agentic loop.

Learning focus (vs Day 1):
- Tool descriptions are richer: format, output meaning, when to use each
- Tools do real work (load images, compute metrics) not just arithmetic
- Same loop pattern -- stop_reason still drives everything

CCA exam rule reinforced:
    Tool selection quality is determined by how well the description is written.
"""

import sys
import json
import math
import os
import tempfile
from pathlib import Path
import cv2
import numpy as np
import torch
import anthropic

sys.stdout.reconfigure(encoding='utf-8')  # Windows: force UTF-8 before any print output

sys.path.insert(0, str(Path(__file__).parent.parent))  # make src/ importable from any cwd
from src.metrics import psnr, ssim  # noqa: E402

# ---------------------------------------------------------------------------
# Image loading helper
# ---------------------------------------------------------------------------


def load_image_tensor(path: str) -> torch.Tensor:
    """
    Load a grayscale PNG from disk and return a (1, 1, H, W) float32 tensor
    with pixel values normalised to [0, 1].
    """
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    arr = img.astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def evaluate_psnr(low_path: str, high_path: str) -> dict:
    """Python implementation -- called by execute_tool."""
    try:
        low  = load_image_tensor(low_path)
        high = load_image_tensor(high_path)

        if low.shape != high.shape:
            return {
                "isError":       True,
                "errorCategory": "invalid_input",
                "isRetryable":   False,
                "context":       f"Shape mismatch: low={tuple(low.shape)}, high={tuple(high.shape)}",
            }

        score = psnr(low, high).item()

        if math.isnan(score) or math.isinf(score):
            return {
                "isError":       True,
                "errorCategory": "processing_error",
                "isRetryable":   False,
                "context":       f"PSNR returned a non-finite value ({score}) -- images may be degenerate",
            }

        return {
            "isError":  False,
            "psnr_db":  round(score, 4),
            "verdict":  (
                "poor"       if score < 30 else
                "acceptable" if score < 35 else
                "good"       if score < 40 else
                "excellent"
            ),
        }
    except FileNotFoundError as e:
        return {
            "isError":       True,
            "errorCategory": "not_found",
            "isRetryable":   False,
            "context":       str(e),
        }
    except Exception as e:
        return {
            "isError":       True,
            "errorCategory": "processing_error",
            "isRetryable":   True,
            "context":       str(e),
        }


def evaluate_ssim(low_path: str, high_path: str) -> dict:
    """Python implementation -- called by execute_tool."""
    try:
        low  = load_image_tensor(low_path)
        high = load_image_tensor(high_path)

        if low.shape != high.shape:
            return {
                "isError":       True,
                "errorCategory": "invalid_input",
                "isRetryable":   False,
                "context":       f"Shape mismatch: low={tuple(low.shape)}, high={tuple(high.shape)}",
            }

        score = ssim(low, high).item()

        if math.isnan(score):
            return {
                "isError":       True,
                "errorCategory": "processing_error",
                "isRetryable":   False,
                "context":       "SSIM returned NaN -- images may be constant or degenerate",
            }

        return {
            "isError":  False,
            "ssim":     round(score, 4),
            "verdict":  (
                "poor"        if score < 0.5 else
                "acceptable"  if score < 0.7 else
                "good"        if score < 0.9 else
                "excellent"
            ),
        }
    except FileNotFoundError as e:
        return {
            "isError":       True,
            "errorCategory": "not_found",
            "isRetryable":   False,
            "context":       str(e),
        }
    except Exception as e:
        return {
            "isError":       True,
            "errorCategory": "processing_error",
            "isRetryable":   True,
            "context":       str(e),
        }


# ---------------------------------------------------------------------------
# Tool definitions -- what Claude sees
# Note: descriptions are richer than Day 1's trivial add_numbers tool.
# Claude uses these to decide WHICH tool to call and WHEN.
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "name": "evaluate_psnr",
        "description": (
            # What it does
            "Measures Peak Signal-to-Noise Ratio (PSNR) between a degraded (low-quality) "
            "image and its clean (high-quality) reference. Returns a score in decibels (dB) "
            "-- higher is better. Thresholds: <30 dB = poor, 30-35 = acceptable, "
            "35-40 = good, >40 = excellent.\n"
            # Input format
            "Input format: two absolute file paths to grayscale PNG images. "
            "Both images must have identical pixel dimensions (H x W).\n"
            # Concrete example
            "Example: evaluate_psnr('.../data/train/low/0000.png', '.../data/train/high/0000.png') "
            "returns {\"psnr_db\": 18.73, \"verdict\": \"poor\"}.\n"
            # Edge cases
            "Edge cases: if images are identical, PSNR is ~100 dB (clamped, not infinity). "
            "If dimensions differ, returns isError=true with errorCategory='invalid_input'.\n"
            # When NOT to use
            "Do NOT use to: check file existence (use a filesystem check instead), "
            "compare colour images, or assess perceptual quality -- "
            "use evaluate_ssim when human perception matters."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "low_path": {
                    "type":        "string",
                    "description": "Absolute path to the degraded (low-quality / noisy) image.",
                },
                "high_path": {
                    "type":        "string",
                    "description": "Absolute path to the clean (high-quality / reference) image.",
                },
            },
            "required": ["low_path", "high_path"],
        },
    },
    {
        "name": "evaluate_ssim",
        "description": (
            # What it does
            "Measures Structural Similarity Index (SSIM) between a degraded (low-quality) "
            "image and its clean (high-quality) reference. Returns a score in [0, 1] -- "
            "higher is better. Thresholds: <0.5 = poor, 0.5-0.7 = acceptable, "
            "0.7-0.9 = good, >0.9 = excellent. "
            "Models luminance, contrast, and structure -- correlates better with human "
            "perception than PSNR.\n"
            # Input format
            "Input format: two absolute file paths to grayscale PNG images. "
            "Both images must have identical pixel dimensions (H x W).\n"
            # Concrete example
            "Example: evaluate_ssim('.../data/train/low/0000.png', '.../data/train/high/0000.png') "
            "returns {\"ssim\": 0.14, \"verdict\": \"poor\"}.\n"
            # Edge cases
            "Edge cases: identical images return 1.0. "
            "If dimensions differ, returns isError=true with errorCategory='invalid_input'. "
            "SSIM and PSNR often disagree on sharpened or compressed images -- use both "
            "when ambiguous.\n"
            # When NOT to use
            "Do NOT use to: check file existence (use a filesystem check instead), "
            "compare colour images, or measure pixel-level fidelity -- "
            "use evaluate_psnr when exact pixel accuracy is the metric."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "low_path": {
                    "type":        "string",
                    "description": "Absolute path to the degraded (low-quality / noisy) image.",
                },
                "high_path": {
                    "type":        "string",
                    "description": "Absolute path to the clean (high-quality / reference) image.",
                },
            },
            "required": ["low_path", "high_path"],
        },
    },
]


# ---------------------------------------------------------------------------
# Tool router
# ---------------------------------------------------------------------------

def execute_tool(tool_name: str, tool_input: dict) -> str:
    if tool_name == "evaluate_psnr":
        result = evaluate_psnr(**tool_input)
    elif tool_name == "evaluate_ssim":
        result = evaluate_ssim(**tool_input)
    else:
        result = {"isError": True, "errorCategory": "unknown_tool", "context": tool_name}
    return json.dumps(result)


# ---------------------------------------------------------------------------
# Agentic loop -- identical structure to loop_basics.py
# ---------------------------------------------------------------------------

def run_agent(user_message: str) -> str:
    client   = anthropic.Anthropic()
    messages = [{"role": "user", "content": user_message}]

    print(f"\nUser: {user_message}")
    print("-" * 60)

    iteration = 0

    while True:
        iteration += 1
        print(f"\n[Iteration {iteration}] Sending {len(messages)} message(s) to Claude...")

        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1024,
            tools=TOOLS,
            messages=messages,
        )

        print(f"[Iteration {iteration}] stop_reason = '{response.stop_reason}'")

        if response.stop_reason == "end_turn":
            final_text = next(
                (block.text for block in response.content if hasattr(block, "text")),
                "(no text in response)"
            )
            print(f"\nClaude: {final_text}")
            return final_text

        if response.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": response.content})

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

            messages.append({"role": "user", "content": tool_results})

        else:
            print(f"[Iteration {iteration}] Unexpected stop_reason: {response.stop_reason}")
            break

    return "(loop exited unexpectedly)"


# ---------------------------------------------------------------------------
# Error scenario tests
# ---------------------------------------------------------------------------

def run_error_tests():
    """Deliberately trigger each error type and verify the structured response."""
    print("\n=== ERROR SCENARIO TESTS ===\n")

    # 1. not_found -- file does not exist; must NOT be retried
    result = json.loads(execute_tool("evaluate_psnr", {
        "low_path":  "does_not_exist_low.png",
        "high_path": "does_not_exist_high.png",
    }))
    ok = result["isError"] and result["errorCategory"] == "not_found" and not result["isRetryable"]
    print(f"[{'PASS' if ok else 'FAIL'}] not_found (psnr):      {result}")

    result = json.loads(execute_tool("evaluate_ssim", {
        "low_path":  "does_not_exist_low.png",
        "high_path": "does_not_exist_high.png",
    }))
    ok = result["isError"] and result["errorCategory"] == "not_found" and not result["isRetryable"]
    print(f"[{'PASS' if ok else 'FAIL'}] not_found (ssim):      {result}")

    # 2. invalid_input (shape mismatch) -- two images with different dimensions
    with tempfile.TemporaryDirectory() as tmpdir:
        small_path = os.path.join(tmpdir, "small.png")
        large_path = os.path.join(tmpdir, "large.png")
        cv2.imwrite(small_path, np.zeros((64,  64),  dtype=np.uint8))
        cv2.imwrite(large_path, np.zeros((128, 128), dtype=np.uint8))

        result = json.loads(execute_tool("evaluate_psnr", {
            "low_path":  small_path,
            "high_path": large_path,
        }))
        ok = result["isError"] and result["errorCategory"] == "invalid_input" and not result["isRetryable"]
        print(f"[{'PASS' if ok else 'FAIL'}] shape_mismatch (psnr): {result}")

        result = json.loads(execute_tool("evaluate_ssim", {
            "low_path":  small_path,
            "high_path": large_path,
        }))
        ok = result["isError"] and result["errorCategory"] == "invalid_input" and not result["isRetryable"]
        print(f"[{'PASS' if ok else 'FAIL'}] shape_mismatch (ssim): {result}")

    # 3. NaN result -- inject a NaN-filled tensor at the metric level to verify the guard
    #    PNG cannot store NaN, so this path is only reachable via degenerate computation.
    #    We call psnr() directly to confirm the guard would fire.
    nan_tensor = torch.full((1, 1, 16, 16), float("nan"))
    raw = psnr(nan_tensor, nan_tensor).item()
    if math.isnan(raw) or math.isinf(raw):
        print(f"[PASS] nan_guard (psnr): raw metric = {raw} -- isNaN/isInf guard would block this")
    else:
        print(f"[NOTE] nan_guard (psnr): raw metric = {raw} -- clamping prevented NaN (guard still in place)")

    print("\n=== ALL TESTS COMPLETE ===\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Part 1: trigger every error type without API calls -- verify structured responses
    run_error_tests()

    # Part 2: full agentic loop with valid image pair
    data_dir  = Path(__file__).parent.parent / "data" / "train"
    low_path  = str((data_dir / "low"  / "0000.png").resolve())
    high_path = str((data_dir / "high" / "0000.png").resolve())

    run_agent(
        f"Evaluate the quality of this image pair using both PSNR and SSIM metrics, "
        f"then give me an overall verdict on whether the degradation is acceptable.\n"
        f"Low-quality image:  {low_path}\n"
        f"High-quality image: {high_path}"
    )
