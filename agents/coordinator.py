"""
agents/coordinator.py
----------------------
Day 3 (architecture) + Day 4 (implementation) -- Multi-agent orchestration.

Pattern: Hub-and-spoke
    - One coordinator agent holds the plan and delegates work
    - Specialised subagents each do one focused task
    - Coordinator synthesises subagent results into a final verdict

CCA exam rules applied here:
    - Each subagent receives ONLY the context relevant to its task
    - Delegation is done via tool calls (not by the coordinator writing instructions) NOTE:CCA
    - Each subagent has its own tool set (4-5 tools max) NOTE:CCA
    - Parallel subagent calls: coordinator can call multiple delegation tools
      in one response -- they run concurrently NOTE: CCA 

==============================================================================
ARCHITECTURE
==============================================================================

User request
    |
    v
COORDINATOR AGENT
    Tools available to coordinator:
        - delegate_to_dataset_checker(low_path, high_path)
        - delegate_to_model_evaluator(low_path, high_path)

    The coordinator calls one or both delegation tools.
    Your Python code intercepts each delegation call and
    runs a full subagent loop inside it.
    |
    +---> SUBAGENT A: Dataset Checker
    |         Context it receives:
    |             low_path, high_path -- ONLY these two paths
    |             NOT the coordinator's conversation history
    |         Tools:
    |             - check_file_exists(path)
    |             - get_image_info(path)
    |         Returns:
    |             { files_exist, readable, dimensions_match, details }
    |
    +---> SUBAGENT B: Model Evaluator
              Context it receives:
                  low_path, high_path -- ONLY these two paths
                  NOT the coordinator's conversation history
              Tools:
                  - evaluate_psnr(low_path, high_path)
                  - evaluate_ssim(low_path, high_path)
              Returns:
                  { psnr_db, ssim, overall_verdict }

    Coordinator receives both subagent results as tool results.
    Coordinator synthesises them into a final verdict.

==============================================================================
CONTEXT ISOLATION -- what each agent knows
==============================================================================

    Coordinator knows:
        - The user's original request
        - The image paths
        - The results returned by each subagent (after they run)
        - NOT the internal reasoning of any subagent

    Dataset Checker knows:
        - low_path and high_path
        - Nothing about what the coordinator asked or why

    Model Evaluator knows:
        - low_path and high_path
        - Nothing about what the coordinator asked or why
        - Nothing about the dataset checker's findings

WHY THIS MATTERS (exam anti-pattern): NOTE:CCA 
    Passing the full coordinator history to a subagent causes context pollution.
    The subagent is distracted by irrelevant information and may reason incorrectly.
    It also wastes tokens and increases cost.

==============================================================================
IMPLEMENTATION PLAN (Day 4)
==============================================================================

Step 1: Subagent tool implementations
    - check_file_exists(path) -> dict
    - get_image_info(path) -> dict  (dimensions, channels, file size)
    - evaluate_psnr / evaluate_ssim -> reuse from image_eval_loop.py

Step 2: Subagent runners
    - run_dataset_checker(low_path, high_path) -> str (JSON result)
        Spins up a fresh agentic loop with dataset-checker tools only
    - run_model_evaluator(low_path, high_path) -> str (JSON result)
        Spins up a fresh agentic loop with evaluator tools only

Step 3: Coordinator delegation tools
    - delegate_to_dataset_checker(low_path, high_path)
        Calls run_dataset_checker() and returns its result
    - delegate_to_model_evaluator(low_path, high_path)
        Calls run_model_evaluator() and returns its result

Step 4: Coordinator agent loop
    - Tools: the two delegation tools above
    - System prompt: explains the coordinator role
    - Runs the standard while True / stop_reason loop
    - Receives both subagent results, synthesises final verdict
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import json
import cv2
import numpy as np
import torch
from pathlib import Path
import anthropic

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.metrics import psnr, ssim

client = anthropic.Anthropic()


# ==============================================================================
# SHARED HELPER -- image loader
# ==============================================================================

def load_image_tensor(path: str) -> torch.Tensor:
    """Load a grayscale PNG and return a (1, 1, H, W) float32 tensor in [0, 1]."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    arr = img.astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)


# ==============================================================================
# SHARED HELPER -- agentic loop
# The loop pattern is identical across all three agents.
# What differs: system_prompt, tools, and the context passed in.
# ==============================================================================

def run_agentic_loop(system_prompt: str, user_message: str, tools: list, label: str) -> str:
    """
    Standard agentic loop used by coordinator and both subagents.

    Args:
        system_prompt : Role and instructions for this agent
        user_message  : The task -- contains ONLY what this agent needs
        tools         : Tool definitions available to this agent
        label         : Display label for debug output e.g. '[Coordinator]'

    Returns:
        The agent's final text response (stop_reason == 'end_turn').
    """
    messages  = [{"role": "user", "content": user_message}]
    iteration = 0

    while True:
        iteration += 1
        print(f"\n{label} [Iter {iteration}] Calling Claude...")

        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1024,
            system=system_prompt,
            tools=tools,
            messages=messages,
        )

        print(f"{label} [Iter {iteration}] stop_reason = '{response.stop_reason}'")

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
                    print(f"{label} [Iter {iteration}] Tool call: {block.name}({block.input})")
                    result = execute_tool(block.name, block.input)
                    print(f"{label} [Iter {iteration}] Tool result: {result[:100]}...")
                    tool_results.append({
                        "type":        "tool_result",
                        "tool_use_id": block.id,
                        "content":     result,
                    })

            messages.append({"role": "user", "content": tool_results})

        else:
            print(f"{label} Unexpected stop_reason: {response.stop_reason}")
            break

    return "(loop exited unexpectedly)"


# ==============================================================================
# STEP 1 -- Tool implementations
# ==============================================================================

def _check_file_exists(path: str) -> dict:
    p = Path(path)
    if p.exists() and p.is_file():
        return {"isError": False, "exists": True, "size_bytes": p.stat().st_size}
    return {
        "isError":       True,
        "errorCategory": "not_found",
        "isRetryable":   False,
        "context":       f"File not found: {path}",
    }


def _get_image_info(path: str) -> dict:
    try:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            return {
                "isError":       True,
                "errorCategory": "not_found",
                "isRetryable":   False,
                "context":       f"Could not read image: {path}",
            }
        h, w     = img.shape[:2]
        channels = 1 if img.ndim == 2 else img.shape[2]
        return {
            "isError":    False,
            "height":     h,
            "width":      w,
            "channels":   channels,
            "size_bytes": Path(path).stat().st_size,
        }
    except Exception as e:
        return {"isError": True, "errorCategory": "processing_error", "isRetryable": True, "context": str(e)}


def _evaluate_psnr(low_path: str, high_path: str) -> dict:
    try:
        score = psnr(load_image_tensor(low_path), load_image_tensor(high_path)).item()
        return {
            "isError": False,
            "psnr_db": round(score, 4),
            "verdict": "poor" if score < 30 else "acceptable" if score < 35 else "good" if score < 40 else "excellent",
        }
    except FileNotFoundError as e:
        return {"isError": True, "errorCategory": "not_found",        "isRetryable": False, "context": str(e)}
    except Exception as e:
        return {"isError": True, "errorCategory": "processing_error", "isRetryable": True,  "context": str(e)}


def _evaluate_ssim(low_path: str, high_path: str) -> dict:
    try:
        score = ssim(load_image_tensor(low_path), load_image_tensor(high_path)).item()
        return {
            "isError": False,
            "ssim":    round(score, 4),
            "verdict": "poor" if score < 0.5 else "acceptable" if score < 0.7 else "good" if score < 0.9 else "excellent",
        }
    except FileNotFoundError as e:
        return {"isError": True, "errorCategory": "not_found",        "isRetryable": False, "context": str(e)}
    except Exception as e:
        return {"isError": True, "errorCategory": "processing_error", "isRetryable": True,  "context": str(e)}


# ==============================================================================
# TOOL ROUTER -- single execute_tool handles all agents
# ==============================================================================

def execute_tool(tool_name: str, tool_input: dict) -> str:
    dispatch = {
        "check_file_exists":             lambda: _check_file_exists(**tool_input),
        "get_image_info":                lambda: _get_image_info(**tool_input),
        "evaluate_psnr":                 lambda: _evaluate_psnr(**tool_input),
        "evaluate_ssim":                 lambda: _evaluate_ssim(**tool_input),
        "delegate_to_dataset_checker":   lambda: run_dataset_checker(**tool_input),
        "delegate_to_model_evaluator":   lambda: run_model_evaluator(**tool_input),
    }
    fn = dispatch.get(tool_name)
    if fn:
        result = fn()
        return result if isinstance(result, str) else json.dumps(result)
    return json.dumps({"isError": True, "errorCategory": "unknown_tool", "context": tool_name})


# ==============================================================================
# STEP 2 -- Subagent runners
# Each spins up a fresh loop with isolated context (low_path + high_path ONLY).
# ==============================================================================

DATASET_CHECKER_TOOLS = [
    {
        "name": "check_file_exists",
        "description": (
            "Checks whether a file exists at the given path and is readable. "
            "Returns file size in bytes. "
            "Use this before loading an image to avoid processing errors. "
            "Do NOT use this to read or analyse image content."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute path to the file."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "get_image_info",
        "description": (
            "Loads an image and returns its height, width, channel count, and file size. "
            "Use this to verify that a low/high image pair has matching dimensions. "
            "Returns an error if the file cannot be read as an image."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute path to the image file."},
            },
            "required": ["path"],
        },
    },
]

DATASET_CHECKER_SYSTEM = """
You are a dataset quality checker. Verify that the image pair is valid:
1. Both files exist and are readable
2. Both images have matching dimensions
Report your findings concisely. Do not perform any quality analysis.
""".strip()


def run_dataset_checker(low_path: str, high_path: str) -> str:
    """
    Subagent A -- fresh loop, receives ONLY low_path and high_path.
    No coordinator history is passed.
    """
    print("\n  -- Spawning Dataset Checker subagent --")
    return run_agentic_loop(
        system_prompt=DATASET_CHECKER_SYSTEM,
        user_message=(
            f"Verify this image pair is valid.\n"
            f"Low:  {low_path}\n"
            f"High: {high_path}"
        ),
        tools=DATASET_CHECKER_TOOLS,
        label="  [DatasetChecker]",
    )


MODEL_EVALUATOR_TOOLS = [
    {
        "name": "evaluate_psnr",
        "description": (
            "Measures Peak Signal-to-Noise Ratio (PSNR) in decibels between a degraded "
            "and reference image. Higher is better. "
            "Below 30 dB = poor, 30-35 = acceptable, 35-40 = good, above 40 = excellent. "
            "Inputs must be absolute paths to grayscale PNG images of the same size."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "low_path":  {"type": "string", "description": "Absolute path to the degraded image."},
                "high_path": {"type": "string", "description": "Absolute path to the reference image."},
            },
            "required": ["low_path", "high_path"],
        },
    },
    {
        "name": "evaluate_ssim",
        "description": (
            "Measures Structural Similarity Index (SSIM) between a degraded and reference image. "
            "Score is 0-1, higher is better. "
            "Below 0.5 = poor, 0.5-0.7 = acceptable, 0.7-0.9 = good, above 0.9 = excellent. "
            "Inputs must be absolute paths to grayscale PNG images of the same size."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "low_path":  {"type": "string", "description": "Absolute path to the degraded image."},
                "high_path": {"type": "string", "description": "Absolute path to the reference image."},
            },
            "required": ["low_path", "high_path"],
        },
    },
]

MODEL_EVALUATOR_SYSTEM = """
You are an image quality evaluator. Measure degradation between a low and high quality image
using PSNR and SSIM. Run both metrics and give a concise verdict. Assume files are valid.
""".strip()


def run_model_evaluator(low_path: str, high_path: str) -> str:
    """
    Subagent B -- fresh loop, receives ONLY low_path and high_path.
    No coordinator history is passed.
    """
    print("\n  -- Spawning Model Evaluator subagent --")
    return run_agentic_loop(
        system_prompt=MODEL_EVALUATOR_SYSTEM,
        user_message=(
            f"Evaluate image quality degradation for this pair.\n"
            f"Low:  {low_path}\n"
            f"High: {high_path}"
        ),
        tools=MODEL_EVALUATOR_TOOLS,
        label="  [ModelEvaluator]",
    )


# ==============================================================================
# STEP 3 + 4 -- Coordinator
# ==============================================================================

COORDINATOR_TOOLS = [
    {
        "name": "delegate_to_dataset_checker",
        "description": (
            "Delegates dataset validation to a specialised subagent. "
            "The subagent checks that both files exist, are readable, and have matching dimensions. "
            "Use this BEFORE running quality metrics to avoid processing invalid files. "
            "Returns the subagent's validation report."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "low_path":  {"type": "string", "description": "Absolute path to the low-quality image."},
                "high_path": {"type": "string", "description": "Absolute path to the high-quality image."},
            },
            "required": ["low_path", "high_path"],
        },
    },
    {
        "name": "delegate_to_model_evaluator",
        "description": (
            "Delegates image quality evaluation to a specialised subagent. "
            "The subagent computes PSNR and SSIM and returns a quality verdict. "
            "Only use this after confirming the image pair is valid. "
            "Returns the subagent's evaluation report."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "low_path":  {"type": "string", "description": "Absolute path to the low-quality image."},
                "high_path": {"type": "string", "description": "Absolute path to the high-quality image."},
            },
            "required": ["low_path", "high_path"],
        },
    },
]

COORDINATOR_SYSTEM = """
You are an image analysis coordinator. Orchestrate two specialised subagents to produce
a complete quality report for an image pair.

Workflow:
1. Delegate to the dataset checker to confirm the pair is valid
2. If valid, delegate to the model evaluator to measure image quality
3. Synthesise both reports into a clear final verdict

You do not run any checks yourself -- delegate all work to subagents.
""".strip()


def run_coordinator(low_path: str, high_path: str) -> str:
    print("\n" + "=" * 60)
    print("COORDINATOR starting")
    print("=" * 60)

    result = run_agentic_loop(
        system_prompt=COORDINATOR_SYSTEM,
        user_message=(
            f"Analyse this image pair and produce a complete quality report.\n"
            f"Low:  {low_path}\n"
            f"High: {high_path}"
        ),
        tools=COORDINATOR_TOOLS,
        label="[Coordinator]",
    )

    print("\n" + "=" * 60)
    print("FINAL REPORT")
    print("=" * 60)
    print(result)
    return result


# ==============================================================================
# ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    data_dir  = Path(__file__).parent.parent / "data" / "train"
    low_path  = str((data_dir / "low"  / "0000.png").resolve())
    high_path = str((data_dir / "high" / "0000.png").resolve())

    run_coordinator(low_path, high_path)
