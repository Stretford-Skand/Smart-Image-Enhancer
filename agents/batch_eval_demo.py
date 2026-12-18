"""
agents/batch_eval_demo.py
--------------------------
Day 15 -- Batch API: submit/poll/retrieve, one request per image pair.

Computes PSNR/SSIM locally for 10 sample image pairs (src/metrics.py -- same
approach as agents/image_eval_loop.py), then submits ONE Message Batch
containing 10 requests -- one per pair, each asking Claude for a one-sentence
verdict from the already-computed scores. No tool use inside the batch: tool
calls would need pause_turn continuation handling, unnecessary complexity for
a demo whose point is batch mechanics, not tool use.

CCA exam rules reinforced (see agents/agents_docs/BatchAPI.md for full theory):
- custom_id ("pair-0000" .. "pair-0009") is the only reliable way to match a
  result back to its request -- batch result order is NOT guaranteed.
- Polling is the ONLY status-check mechanism. The Batches API has no webhook
  or callback; you must call client.messages.batches.retrieve(batch_id) on a
  loop and check processing_status yourself until it reads "ended".
- 50% cost saving vs synchronous pricing; batches can take up to 24 hours,
  though this 10-request batch should finish in well under a minute.

CI GOTCHA -- do NOT wire this into .github/workflows/ci.yml:
    A merge-blocking CI check that could theoretically wait up to 24 hours
    for a Batch API result is unacceptable -- CI jobs are expected to resolve
    in minutes. This script belongs in a separate, non-blocking, SCHEDULED
    job (e.g. a nightly cron workflow that batch-evaluates PSNR/SSIM across
    every saved checkpoint in outputs/), never a required PR check.
"""

import sys
import time
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

sys.stdout.reconfigure(encoding='utf-8')  # Windows: force UTF-8 before any print output

sys.path.insert(0, str(Path(__file__).parent.parent))  # make src/ importable from any cwd
from src.metrics import psnr, ssim  # noqa: E402

MODEL      = "claude-haiku-4-5-20251001"
NUM_PAIRS  = 10
POLL_EVERY = 5  # seconds -- small batch, short poll interval is fine


# ---------------------------------------------------------------------------
# Local score computation (identical approach to image_eval_loop.py)
# ---------------------------------------------------------------------------

def load_image_tensor(path: Path) -> torch.Tensor:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    arr = img.astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)


def compute_scores(data_dir: Path, num_pairs: int) -> list[dict]:
    """Compute PSNR/SSIM locally for the first num_pairs image pairs."""
    scores = []
    for i in range(num_pairs):
        low_path  = data_dir / "low"  / f"{i:04d}.png"
        high_path = data_dir / "high" / f"{i:04d}.png"

        low  = load_image_tensor(low_path)
        high = load_image_tensor(high_path)

        psnr_val = psnr(low, high).item()
        ssim_val = ssim(low, high).item()
        psnr_val = round(psnr_val, 2) if not math.isnan(psnr_val) else None
        ssim_val = round(ssim_val, 4) if not math.isnan(ssim_val) else None

        scores.append({"index": i, "psnr": psnr_val, "ssim": ssim_val})
    return scores


# ---------------------------------------------------------------------------
# Batch submit / poll / retrieve
# ---------------------------------------------------------------------------

def build_requests(scores: list[dict]) -> list[Request]:
    requests = []
    for s in scores:
        prompt = (
            f"Image pair {s['index']:04d} was evaluated with PSNR={s['psnr']} dB "
            f"and SSIM={s['ssim']}. In one sentence, give a plain-language verdict "
            f"on the enhancement quality."
        )
        requests.append(
            Request(
                custom_id=f"pair-{s['index']:04d}",
                params=MessageCreateParamsNonStreaming(
                    model=MODEL,
                    max_tokens=100,
                    temperature=0.2,
                    system="You are a terse image-quality reviewer. One sentence only.",
                    messages=[{"role": "user", "content": prompt}],
                ),
            )
        )
    return requests


def submit_batch(client: anthropic.Anthropic, requests: list[Request]):
    batch = client.messages.batches.create(requests=requests)
    print(f"Submitted batch {batch.id} -- processing_status = {batch.processing_status}")
    return batch


def poll_until_ended(client: anthropic.Anthropic, batch_id: str) -> None:
    """The only way to detect batch completion -- no webhook exists, only polling.
    Caller already knows batch_id; nothing from the final poll is needed beyond
    the fact that processing_status is now "ended", so nothing is returned."""
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        print(f"  poll: processing_status = {batch.processing_status}  "
              f"(counts: {batch.request_counts})")
        if batch.processing_status == "ended":
            return
        time.sleep(POLL_EVERY)


def select_failed_requests(requests: list[Request], results: list) -> list[Request]:
    """Filter `requests` down to only the ones that need resubmitting, matched by
    custom_id against `results` (as returned by client.messages.batches.results()).

    Day 19 rule: `errored` is not one bucket. errored + invalid_request_error means
    the request body itself is wrong -- resubmitting unchanged will fail again the
    same way, so those are reported and skipped rather than retried. Any other
    errored/canceled/expired result has nothing wrong with the request and is safe
    to resubmit as-is. custom_id is the only correlation key because batch result
    order is not guaranteed (confirmed live on Day 15).
    """
    retry_ids = set()
    for result in results:
        if result.result.type == "succeeded":
            continue
        if result.result.type == "errored" and result.result.error.error.type == "invalid_request_error":
            print(f"[resubmit] {result.custom_id}: invalid_request_error -- fix the request "
                  f"body before resending, not resubmitting unchanged")
            continue
        retry_ids.add(result.custom_id)
    return [req for req in requests if req["custom_id"] in retry_ids]


def resubmit_failed(client: anthropic.Anthropic, batch_id: str, requests: list[Request]):
    """Pull the finished batch's results, select only the failed/errored/expired
    subset via select_failed_requests(), and resubmit just those as a new batch.
    Returns None if there was nothing to resubmit."""
    results = list(client.messages.batches.results(batch_id))
    retry_requests = select_failed_requests(requests, results)

    if not retry_requests:
        print("\nNo failed/errored/expired requests to resubmit -- all succeeded.")
        return None

    retry_ids = [r["custom_id"] for r in retry_requests]
    print(f"\nResubmitting {len(retry_requests)} failed request(s): {retry_ids}")
    return submit_batch(client, retry_requests)


def retrieve_results(client: anthropic.Anthropic, batch_id: str, scores: list[dict]) -> None:
    """Stream results and match each one back to its request via custom_id --
    result order is not guaranteed by the API. `scores` is read-only lookup
    data produced earlier by compute_scores(); this function only consumes it
    to annotate output, so there is nothing to return."""
    scores_by_id = {f"pair-{s['index']:04d}": s for s in scores}

    print("\n=== BATCH RESULTS (order as received, not submission order) ===\n")
    for result in client.messages.batches.results(batch_id):
        custom_id = result.custom_id
        source    = scores_by_id.get(custom_id, {})

        if result.result.type == "succeeded":
            text = next(
                (block.text for block in result.result.message.content if hasattr(block, "text")),
                "(no text)"
            )
            print(f"[{custom_id}] PSNR={source.get('psnr')} SSIM={source.get('ssim')} -- {text}")
        elif result.result.type == "errored":
            print(f"[{custom_id}] ERRORED -- {result.result.error}")
        elif result.result.type == "expired":
            print(f"[{custom_id}] EXPIRED -- did not complete within the 24h window")
        else:
            print(f"[{custom_id}] {result.result.type}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    data_dir = Path(__file__).parent.parent / "data" / "train"

    print(f"Computing PSNR/SSIM locally for {NUM_PAIRS} image pairs...")
    scores = compute_scores(data_dir, NUM_PAIRS)
    for s in scores:
        print(f"  pair-{s['index']:04d}: PSNR={s['psnr']} SSIM={s['ssim']}")

    client   = anthropic.Anthropic()
    requests = build_requests(scores)

    print(f"\nSubmitting batch of {len(requests)} requests (model={MODEL})...")
    batch = submit_batch(client, requests)

    print("\nPolling for completion (no webhook exists -- this is the only mechanism)...")
    poll_until_ended(client, batch.id)

    retrieve_results(client, batch.id, scores)
    resubmit_failed(client, batch.id, requests)
