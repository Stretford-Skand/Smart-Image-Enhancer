# Task Decomposition: Prompt Chaining vs. Dynamic Decomposition

Domain 1 Task 1.6. Day 20 remediation item -- not covered during Week 1/2 when
`agents/coordinator.py` was built; closed here using that file as the reference
architecture, no rebuild.

---

## 1. Definitions

**Prompt chaining** -- the sequence of LLM calls is fixed at design time. Each call's
output feeds the next call's input, in a predetermined order the developer chose in
advance. The LLM does the work of each step; it doesn't decide which steps happen.

**Dynamic decomposition** (Anthropic's own docs call the general pattern
**orchestrator-workers**) -- an orchestrator LLM inspects the *specific* incoming
request at runtime and decides which subtasks are actually needed, how many, and in
what order. The breakdown isn't known in advance -- it's a judgment call made fresh
per request.

| | Prompt chaining | Dynamic decomposition |
|---|---|---|
| Who decides the steps | Developer, in advance | The orchestrator, per request |
| Predictability | High -- same steps every run | Lower -- plan varies with input |
| Handles varying complexity | No -- always runs the full pipeline | Yes -- can skip/add steps |
| Cost/latency | Lower (no planning overhead) | Higher (orchestrator reasons about what's needed) |
| Testability | Easy | Harder -- the plan itself needs validating |

---

## 2. `coordinator.py` today: fixed chain wearing multi-agent mechanics

`coordinator.py` is hub-and-spoke -- a coordinator delegates to isolated subagents via
tool calls (Day 3/4). That *mechanics* looks like orchestrator-workers. But the
mechanics and the decomposition strategy are separate concerns, and today's
decomposition strategy is a fixed prompt chain:

```
Workflow:
1. Delegate to the dataset checker to confirm the pair is valid
2. If valid, delegate to the model evaluator to measure image quality
3. Synthesise both reports into a clear final verdict
```

-- `COORDINATOR_SYSTEM`, [coordinator.py:461-465](../coordinator.py#L461-L465)

Every run does dataset-check -> model-eval -> synthesise, regardless of what's
actually being asked.

**The important detail: nothing in the code enforces this order.** The two
delegation tools (`delegate_to_dataset_checker`, `delegate_to_model_evaluator`,
[coordinator.py:421-456](../coordinator.py#L421-L456)) are simply available --
`execute_tool`'s dispatch and `run_agentic_loop` place no constraint on which gets
called, how many times, or in what sequence. The model is mechanically free to call
just one, call them in either order, or call both in parallel in a single iteration
(exactly as it already does with `evaluate_psnr` + `evaluate_ssim` elsewhere in this
codebase).

The only thing pinning this to a fixed chain is the numbered list in the system
prompt text. **The architecture is identical either way** -- prompt chaining and
dynamic decomposition aren't different structures here, they're different
*instructions* layered on the same hub-and-spoke structure.

---

## 3. Sketch: what a dynamic version would look like

No change to tools, dispatch, or the loop -- only `COORDINATOR_SYSTEM` changes:

```
You are an image analysis coordinator. You have two subagents available:
- dataset checker: confirms a pair is valid (files exist, dimensions match)
- model evaluator: measures quality degradation (PSNR, SSIM)

Inspect the request. Delegate to the dataset checker only if validity is in
question. Delegate to the model evaluator only if a quality assessment is
actually being asked for. Call either, both, or neither, in whatever order the
request implies. Do not run a check that the request doesn't call for.
```

Under this prompt, a request like *"just tell me if these two files are even the
same size"* should produce exactly one delegation call (dataset checker only) and
skip the evaluator entirely -- something the current fixed-workflow prompt cannot
do, since step 2 always fires after step 1 succeeds.

---

## 4. Flow comparison

```mermaid
flowchart LR
    subgraph Fixed["Prompt chaining (today)"]
        direction TB
        A1[Any request] --> A2[dataset checker]
        A2 --> A3[model evaluator]
        A3 --> A4[synthesise]
    end

    subgraph Dynamic["Dynamic decomposition (sketch)"]
        direction TB
        B1[Request] --> B2{Orchestrator inspects request}
        B2 -->|validity in question| B3[dataset checker]
        B2 -->|quality asked for| B4[model evaluator]
        B2 -->|neither needed| B5[skip straight to answer]
        B3 --> B6[synthesise]
        B4 --> B6
    end
```

---

## CCA Exam Points

- Multi-agent mechanics (hub-and-spoke, tool-based delegation, isolated subagent
  context) and decomposition *strategy* (fixed chain vs. dynamic per-request
  planning) are orthogonal. A system can have full multi-agent delegation and still
  be a fixed prompt chain, or have a single agent with no subagents at all that
  dynamically re-plans its own steps.
- Distractor shape to watch for: "this system uses delegation + tool calls +
  isolated subagents, therefore it's dynamic decomposition." Check whether the step
  sequence is written as a fixed numbered workflow in the prompt, or left to the
  model to determine from the request -- that's the real signal, not the presence of
  subagents.
- In a tool-calling agent, the fixed-vs-dynamic choice is very often a pure
  *prompting* decision (what the system prompt tells the orchestrator to do with its
  available tools), not an architectural one requiring new code.
