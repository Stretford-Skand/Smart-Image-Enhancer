# Message Batches API

## 1. What Is the Batch API?

The **Message Batches API** is Anthropic's asynchronous, bulk-processing mode for the Messages
API. Instead of one request -> one held-open connection -> one immediate response, you submit a
**list** of requests together. The system processes each one independently in the background, and
you poll for completion and download results later.

It exists for workloads where an answer isn't needed *right now* but cost and throughput matter:
large-scale evaluations, bulk content generation, offline analysis of many items at once.

Official docs: [Claude Platform Docs -- Batch processing](https://platform.claude.com/docs/en/build-with-claude/batch-processing)
(API reference: `/docs/en/api/messages/batches/create`). Last reviewed against the live docs on
2026-10-28.

---

## 2. Core Mechanics

```mermaid
flowchart TD
    A[Create batch: list of requests, each with custom_id] --> B[processing_status: in_progress]
    B --> C{ended or 24h elapsed?}
    C -->|no, keep polling| B
    C -->|yes| D[processing_status: ended]
    D --> E[Stream/download results via results_url]
    E --> F[Match each result back to its request by custom_id]
```

| Aspect | Detail |
|---|---|
| Size limit | 100,000 requests **or** 256 MB per batch(file size, in case of json is used to specify request), whichever hits first |
| Timing | Most batches finish in under 1 hour |
| Availability | Results become available once **all requests finish, or 24 hours pass** -- whichever comes first |
| Expiry | Any request not completed within 24 hours **expires** and is not billed |
| Result retention | Downloadable for 29 days after creation |
| Cost | Flat **50% discount** vs. synchronous pricing, on both input and output tokens |
| Tracking | Each request carries a caller-supplied `custom_id` (1-64 chars, `^[a-zA-Z0-9_-]{1,64}$`) |
| Result order | **Not guaranteed** to match submission order -- always key off `custom_id` |
| Result types | `succeeded`, `errored`, `canceled`, `expired` |
| Supported | Vision, tool use, system prompts, multi-turn, extended thinking, prompt caching -- almost everything the synchronous API supports |
| Not supported | `stream: true`, Fast mode `speed`, `fallbacks` (server-side fallback; see the docs' "Refusals in Message Batches" for retrying refusals), `max_tokens: 0` (cache pre-warming -- every batched request needs `max_tokens >= 1`; the create API reference still shows `minimum: 0`, but the guide says 0 is rejected) |
| Scope | Batches are scoped to a Workspace; all batches created in that Workspace are visible |
| Cancel | The cancel endpoint moves the batch to `canceling`, then `ended`, possibly with partial results |
| Spend limit | Batches may slightly exceed the Workspace spend limit because of concurrent processing |
| Extended output | Beta header `output-300k-2026-03-24` raises `max_tokens` to 300,000 for batches on supported models (e.g. Opus 5.5, Sonnet 5.5, Haiku 5.5) |
| Caching tip | Batches can outlast the 5-minute cache TTL -- use the **1-hour cache duration** for shared prefixes |

**Polling is the only status-check mechanism.** Confirmed against the official docs' own FAQ
("monitor batch processing status regularly") and troubleshooting sections -- there is no
webhook, callback, or push notification anywhere in the Batches API. The sole way to learn a
batch has finished is to call `client.messages.batches.retrieve(batch_id)` and check
`processing_status` yourself, on a loop, until it reads `ended`.

---

## 3. Core Rules, With a Project Example

Scenario: summarising PSNR/SSIM for every image pair in `data/train/` via Claude, instead of
looping through 200 synchronous calls (this is the shape of the planned
`agents/batch_eval_demo.py`):

```python
requests = [
    Request(
        custom_id=f"pair-{i:04d}",        # unique id, used to re-match results later
        params=MessageCreateParamsNonStreaming(
            model="claude-haiku-4-5-20251001",  # same model as agents/batch_eval_demo.py
            max_tokens=200,
            messages=[{"role": "user", "content": f"Summarize PSNR={psnr}, SSIM={ssim} for pair {i:04d}"}],
        ),
    )
    for i, (psnr, ssim) in enumerate(scores)
]
batch = client.messages.batches.create(requests=requests)
```

- **50% cost saving:** all 200 requests are billed at half the normal synchronous token price --
  compounds fast once this runs per checkpoint, per epoch.
- **24-hour window:** no immediate answer. Poll `batch.processing_status` until `ended`; could
  take minutes, could take up to 24 hours before any unfinished requests are marked `expired`.
- **`custom_id`:** results can stream back as `pair-0007` before `pair-0002`. Without `custom_id`
  there is no reliable way to know which summary belongs to which image pair -- never assume
  submission order.

---

## 4. The `Request` SDK Type

`Request` is a real typed structure in the installed SDK (`anthropic==0.94.0`), not just
documentation shorthand -- confirmed by inspecting it directly:

```python
# anthropic.types.messages.batch_create_params.Request
class Request(TypedDict, total=False):
    custom_id: Required[str]   # unique per request; the only way to match a result back later
    params:    Required[MessageCreateParamsNonStreaming]  # same shape as messages.create()
```

It's a plain `TypedDict` with exactly two required keys -- `custom_id` and `params`. Everything
about the actual model call (model, prompt, etc.) lives inside `params`.

`params` is `MessageCreateParamsNonStreaming`: the same parameter set as a normal
`client.messages.create()` call, except `stream` is pinned to `Literal[False]` at the type
level -- this is *why* `stream: true` is structurally impossible in a batch, not merely a
runtime-rejected value.

**Important and most used** (relevant to this project's batch requests):

| Param | Purpose |
|---|---|
| `model` (required) | e.g. `"claude-haiku-4-5-20251001"` (used by the demo); newer options include `claude-haiku-5-5`, `claude-sonnet-5-5`, `claude-opus-5-5` -- all active models support batches |
| `max_tokens` (required) | cap on generated tokens |
| `messages` (required) | conversation turns -- one `user` message per image pair, carrying its PSNR/SSIM scores |
| `system` | system prompt for consistent verdict phrasing across all requests in the batch |
| `temperature` | 0.0-1.0; low values (e.g. 0.2) suit consistent, non-creative verdicts. Not listed in the current create-batch reference -- newer models may restrict sampling params, so verify before relying on it |

**Less used / advanced** (not needed for `batch_eval_demo.py`):

| Param | Purpose |
|---|---|
| `tools` / `tool_choice` | client/server tool definitions -- unused here, scores are computed locally before submission |
| `thinking` | `adaptive`, `enabled` (with `budget_tokens`) or `disabled` -- overkill for a one-sentence verdict |
| `output_config` | `effort` (low to max) and `format` (JSON-schema structured output) -- could enforce a structured verdict, not needed for the demo |
| `diagnostics` | `previous_message_id` to get a `cache_miss_reason` -- cache debugging only |
| `stop_sequences` | custom stop strings |
| `top_k` / `top_p` | alternative sampling controls, mutually exclusive with tuning `temperature` |
| `cache_control` | top-level prompt-caching marker -- only pays off with large shared prefixes |
| `service_tier` | `auto` or `standard_only` -- org/billing-level concern |
| `container` | container-reuse identifier -- unrelated to text-only requests |
| `inference_geo` | geographic routing override -- workspace default is fine |
| `metadata` | arbitrary request metadata (e.g. `user_id`) -- not needed for a demo script |

---

## 5. Exam Gotcha: Unsuitable for CI Gating

Wiring the Batch API into `.github/workflows/ci.yml` as a required, merge-blocking check would
mean a PR could sit un-mergeable for up to 24 hours for reasons unrelated to the code -- CI jobs
are expected to resolve in minutes, not risk a full day's wait.

| | CI smoke test (e.g. `scripts/smoke_test.py`) | Batch API evaluation |
|---|---|---|
| Trigger | `on: pull_request` / `on: push` | Scheduled (nightly cron) |
| Blocking? | Yes -- gates merge | No -- runs offline |
| Latency tolerance | Minutes | Up to 24 hours |
| Fits this project as | Existing CI checks (lint, dataset, augmentation, smoke) | A separate nightly job batch-evaluating PSNR/SSIM across all saved checkpoints in `outputs/` |

**Rule of thumb:** Batch API = large, non-blocking, offline workloads (e.g. nightly evaluation of
many checkpoints). Synchronous API = anything a human or a CI gate is waiting on.

---

## CCA Exam Points

- Batch API core numbers: **50% cost saving**, **24-hour processing window**, results retained
  **29 days**, size cap **100k requests / 256 MB**.
- `custom_id` is the only reliable way to match a result to its originating request -- **batch
  result order is not guaranteed**.
- Four result types: `succeeded`, `errored`, `canceled`, `expired`. Errored/canceled/expired
  requests are **not billed**.
- Exam gotcha: the 24-hour window makes the Batch API **unsuitable for CI gating** (a job a human
  or merge is waiting on). It fits large, non-blocking, offline workloads instead -- e.g. a
  scheduled nightly evaluation job, never a required PR check.
- Unsupported inside a batch request: `stream: true`, `speed` (Fast mode), `fallbacks`
  (server-side fallback), `max_tokens: 0`. Including any returns a validation error.
- Batches outlast the 5-minute cache TTL -- use the 1-hour cache duration for shared prefixes.
- Cancel -> `canceling` -> `ended`, with possible partial results.
- **No webhook/callback exists** -- polling `retrieve()` for `processing_status` is the only
  way to detect batch completion, confirmed against the official FAQ.
- `Request` is a `TypedDict` (`custom_id` + `params`); `params` reuses the normal Messages API
  parameter set via `MessageCreateParamsNonStreaming`, with `stream` structurally fixed to
  `False`.
