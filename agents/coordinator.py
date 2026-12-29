"""
agents/coordinator.py
----------------------
Day 3 (architecture) + Day 4 (implementation) -- Multi-agent orchestration.
Day 23 (Domain 5.3) -- error propagation: subagents return structured error
context instead of crashing; the coordinator retries, continues and reports
a coverage gap (line 1, built by code).
    python agents/coordinator.py                     normal run
    python agents/coordinator.py --simulate network  checker fails mid-run
    python agents/coordinator.py --simulate missing  high image missing (a finding)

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

import json
import re
import sys
from pathlib import Path

import anthropic
import cv2
import httpx
import numpy as np
import torch

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.metrics import psnr, ssim  # noqa: E402 -- needs the sys.path line above

client = anthropic.Anthropic()

SIMULATE = None   # Day 23 test hook, set by --simulate (see entry point)
SUBAGENT_LAST = {}   # Day 23: delegate tool name -> that subagent's latest result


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

def run_agentic_loop(system_prompt: str, user_message: str, tools: list, label: str,
                     alternatives: list = None, impact: str = None,
                     with_sources: bool = False) -> str:
    """
    Standard agentic loop used by coordinator and both subagents.

    Args:
        system_prompt : Role and instructions for this agent
        user_message  : The task -- contains ONLY what this agent needs
        tools         : Tool definitions available to this agent
        label         : Display label for debug output e.g. '[Coordinator]'
        alternatives  : Day 23 -- recovery options this agent offers its caller on failure
        impact        : Day 23 -- what this agent's failure means for the caller's result
        with_sources  : Day 25 -- return the report plus the tool results behind it

    Returns:
        The agent's final text response (stop_reason == 'end_turn'), or on
        failure a JSON structured error context (Day 23, task 5.3).
    """
    messages  = [{"role": "user", "content": user_message}]
    iteration = 0
    attempted = []   # Day 23: every tool call + result, so a failure can report partial results

    def failure(error_type: str, detail: str, retryable: bool) -> str:
        """Structured error context: failure type, what was attempted,
        partial results, alternatives -- enough for the caller to choose a recovery."""
        return json.dumps({
            "status":          "error",
            "agent":           label.strip(" []"),
            "error":           {"type": error_type, "detail": detail, "isRetryable": retryable},
            "impact":          impact or "unknown -- the caller must treat this agent's result as missing",
            "attempted":       [f"{a['tool']}({a['input']})" for a in attempted],
            "partial_results": [a for a in attempted if not a["result"].get("isError")],
            # "retry" is offered only when retrying can help -- never contradict isRetryable
            "alternatives":    (["retry the same request"] if retryable else []) + (alternatives or []),
        })

    while True:
        iteration += 1
        print(f"\n{label} [Iter {iteration}] Calling Claude...")

        try:
            # TEST HOOK (--simulate network): the dataset checker's 2nd API call
            # fails, after its first real tool call -- so there are partial results.
            if SIMULATE == "network" and "DatasetChecker" in label and iteration == 2:
                raise anthropic.APIConnectionError(
                    request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
            response = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=1024,
                system=system_prompt,
                tools=tools,
                messages=messages,
            )
        except anthropic.APIError as e:
            # The SDK has already retried connection / 5xx errors twice -- that
            # is the local recovery. What it couldn't fix goes up, with context.
            retryable = isinstance(e, (anthropic.APIConnectionError,
                                       anthropic.RateLimitError,
                                       anthropic.InternalServerError))
            print(f"{label} [Iter {iteration}] API error: {type(e).__name__}")
            return failure(type(e).__name__, str(e), retryable)

        print(f"{label} [Iter {iteration}] stop_reason = '{response.stop_reason}'")

        if response.stop_reason == "end_turn":
            text = next(
                (block.text for block in response.content if hasattr(block, "text")),
                "(no text)"
            )
            if not with_sources:
                return text
            # Day 25 (5.6): the sources come from the recorded tool calls, not from
            # the model's text, so they show what actually ran.
            return json.dumps({
                "status":  "ok",
                "agent":   label.strip(" []"),
                "report":  text,
                "sources": attempted,
            })

        if response.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": response.content})

            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"{label} [Iter {iteration}] Tool call: {block.name}({block.input})")
                    result = execute_tool(block.name, block.input)
                    print(f"{label} [Iter {iteration}] Tool result: {result[:100]}...")
                    try:
                        parsed = json.loads(result)
                    except json.JSONDecodeError:
                        parsed = {"text": result}
                    parsed = parsed if isinstance(parsed, dict) else {"value": parsed}
                    attempted.append({
                        "id":     f"{label.strip(' []')}#{len(attempted) + 1}",  # Day 25: citable
                        "tool":   block.name,
                        "input":  block.input,
                        "result": parsed,
                    })
                    tool_results.append({
                        "type":        "tool_result",
                        "tool_use_id": block.id,
                        "content":     result,
                        # API-level failure flag: a subagent that could not finish
                        # (status=error) or a tool that errored (isError) is flagged.
                        "is_error":    parsed.get("status") == "error" or bool(parsed.get("isError")),
                    })

            messages.append({"role": "user", "content": tool_results})

        else:
            # e.g. max_tokens: the answer was cut off. Retrying the same request
            # gives the same result, so not retryable as-is.
            print(f"{label} Unexpected stop_reason: {response.stop_reason}")
            return failure("incomplete_response", f"stop_reason={response.stop_reason}", False)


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


# Day 25: returned with every score, so a report that quotes a threshold can cite it.
PSNR_THRESHOLDS = {"poor_below": 30.0, "acceptable_below": 35.0, "good_below": 40.0}
SSIM_THRESHOLDS = {"poor_below": 0.5, "acceptable_below": 0.7, "good_below": 0.9}


def _verdict(score: float, thresholds: dict) -> str:
    """Return the first band whose upper limit is above the score."""
    for band, limit in thresholds.items():
        if score < limit:
            return band.removesuffix("_below")
    return "excellent"


def _evaluate_psnr(low_path: str, high_path: str) -> dict:
    try:
        score = psnr(load_image_tensor(low_path), load_image_tensor(high_path)).item()
        return {
            "isError": False,
            "psnr_db": round(score, 4),
            "verdict": _verdict(score, PSNR_THRESHOLDS),
            "thresholds": PSNR_THRESHOLDS,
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
            "verdict": _verdict(score, SSIM_THRESHOLDS),
            "thresholds": SSIM_THRESHOLDS,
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
        result = result if isinstance(result, str) else json.dumps(result)
        if tool_name.startswith("delegate_to_"):
            # Day 23: keep each subagent's LATEST result -- a successful retry
            # overwrites an earlier failure, so it no longer counts as a gap.
            try:
                parsed = json.loads(result)
            except json.JSONDecodeError:
                parsed = None   # plain-text report = the subagent completed
            SUBAGENT_LAST[tool_name] = parsed if isinstance(parsed, dict) else {"status": "ok"}
        return result
    return json.dumps({"isError": True, "errorCategory": "unknown_tool", "context": tool_name})


# ==============================================================================
# STEP 2 -- Subagent runners
# Each spins up a fresh loop with isolated context (low_path + high_path ONLY).
# ==============================================================================

DATASET_CHECKER_TOOLS = [
    {
        "name": "check_file_exists",
        "description": (
            "Checks whether a file exists at the given path. "
            "Returns file size in bytes. "
            "Use this before loading an image to avoid processing errors. "
            "Does NOT open the file, so it does not show that the image is readable: "
            "use get_image_info for that."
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
        with_sources=True,
        alternatives=[
            "continue with model evaluation only and report the dataset check as a coverage gap",
        ],
        impact=(
            "Pair validity unknown: anything not confirmed in partial_results (existence, "
            "readability, dimension match) is unverified. PSNR/SSIM are only meaningful if "
            "both images exist and their dimensions match."
        ),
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
        with_sources=True,
        alternatives=[
            "report dataset validity only, with no quality verdict",
        ],
        impact="No PSNR/SSIM were measured: no quality verdict is possible for this pair.",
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
2. Delegate to the model evaluator to measure image quality -- unless the
   dataset checker COMPLETED and found the pair invalid (then skip it)
3. Synthesise both reports into a clear final verdict

You do not run any checks yourself -- delegate all work to subagents.

Subagent failures (a result with "status": "error"):
- "Couldn't check" is NOT "checked and found a problem". A completed check
  that reports a missing file or mismatched dimensions is a real finding: the
  pair is invalid. Only a "status": "error" result is a failure to check.
- If error.isRetryable is true, retry that subagent ONCE. If it fails again,
  or isRetryable is false, choose from its "alternatives" -- do not retry more.
- A dataset checker failure does NOT block the model evaluator: its result
  is not an input to the evaluation. Continue, and report the gap.
- Never fill a gap with a guess. Use "partial_results" for what was
  confirmed before the failure, and say plainly what was not checked.

Sources (every subagent result carries "sources", or "partial_results" if it failed):
- After every fact, cite the id of the tool result that shows it, in square
  brackets, e.g. [ModelEvaluator#1]. Use only ids you were given.
- Cite a source only if its "result" shows the fact. The subagent's "report"
  is its own wording, not evidence.
- If the report states something that no source shows, call it "unconfirmed"
  and do not cite anything for it.

Final report:
- Put what the tools showed under "## Findings": bullets only, one fact per
  bullet, each with its source id.
- Put your own reasoning under "## Interpretation": likely causes, and what the
  findings mean for training. The reader must be able to tell that no tool
  measured it, so word it as a possibility ("may", "suggests").
- If ANY subagent is UNAVAILABLE, code adds a "COVERAGE GAP:" line above
  your report. Do not write that line yourself, but make your verdict
  consistent with it: do not state the verdict as if all checks passed.
- End with a "Coverage" section listing each subagent with exactly one status:
    COMPLETE    -- it ran and returned a result (including "found a problem")
    UNAVAILABLE -- it failed ("status": "error"); a gap in the evidence
    SKIPPED     -- deliberately not run, because a completed check found the
                   pair invalid; not a gap
  For an UNAVAILABLE one, give the error type, whether a retry was tried,
  what was confirmed before the failure, and what was not checked. State
  which subagents the verdict is based on.
""".strip()


def check_citations(report: str) -> list:
    """
    Day 25 (5.6): compare the report's citations with the recorded tool results.

    Finds unknown source ids, decimal numbers that are uncited or do not match the
    cited result, and lines under "Findings" that cite nothing.

    It can't tell whether a sentence means what its source shows
    ("readable" citing a file-exists check passes), and it skips whole numbers.
    """
    sources = {
        s["id"]: s["result"]
        for last in SUBAGENT_LAST.values()
        for s in last.get("sources") or last.get("partial_results") or []
    }
    problems = []
    findings_level = 0      # heading level of "Findings" while inside it, else 0
    has_findings = False
    for line in report.splitlines():
        heading = re.match(r"(#+)\s*(.+)", line)
        if heading:
            level = len(heading[1])
            if heading[2].strip(" *:").lower() == "findings":
                findings_level, has_findings = level, True
            elif level <= findings_level:
                findings_level = 0
            continue
        cited = re.findall(r"\w+#\d+", line)
        problems += [f"unknown source {c}: {line.strip()}" for c in cited if c not in sources]
        values = []
        for c in cited:
            result = sources.get(c, {})
            values += [*result.values(), *result.get("thresholds", {}).values()]
        values = [v for v in values if isinstance(v, float)]
        numbers = re.findall(r"\d+\.\d+", line)
        if findings_level and not cited and not numbers and re.search(r"\w", line):
            problems.append(f"finding has no source: {line.strip()}")
        for number in numbers:
            places = len(number.split(".")[1])
            if not cited:
                problems.append(f"{number} has no source: {line.strip()}")
            elif not any(f"{v:.{places}f}" == number for v in values):
                problems.append(f"{number} is not in the cited source: {line.strip()}")
    if not has_findings:
        problems.append("the report has no Findings section")
    return problems


def run_coordinator(low_path: str, high_path: str) -> str:
    SUBAGENT_LAST.clear()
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

    # Day 25: problems go above the report, where they can't be missed.
    problems = check_citations(result)
    print(f"\nCitation check: {len(problems)} problem(s)")
    if problems:
        result = "CITATION PROBLEMS:\n" + "\n".join(f"- {p}" for p in problems) + f"\n\n{result}"

    # Day 23: the gap line is built by CODE from the subagents' own structured
    # errors, so it is always line 1 -- the model cannot forget or move it.
    gaps = [r for r in SUBAGENT_LAST.values() if r.get("status") == "error"]
    if gaps:
        notes = " ".join(
            f"{g['agent']} unavailable ({g['error']['type']}). {g['impact']}" for g in gaps
        )
        result = f"COVERAGE GAP: {notes}\n\n{result}"

    print("\n" + "=" * 60)
    print("FINAL REPORT")
    print("=" * 60)
    print(result)
    return result


# ==============================================================================
# ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--simulate", choices=["network", "missing"],
        help="Day 23: 'network' = dataset checker's API fails mid-run (a failure to check); "
             "'missing' = high image does not exist (a real finding, NOT a failure)")
    SIMULATE = parser.parse_args().simulate

    data_dir  = Path(__file__).parent.parent / "data" / "train"
    low_path  = str((data_dir / "low"  / "0000.png").resolve())
    high_name = "does_not_exist.png" if SIMULATE == "missing" else "0000.png"
    high_path = str((data_dir / "high" / high_name).resolve())

    run_coordinator(low_path, high_path)
