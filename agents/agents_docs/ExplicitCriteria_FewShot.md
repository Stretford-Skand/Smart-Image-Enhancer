# Explicit Criteria + Few-Shot Prompting

Domain 4 tasks: 4.1 (explicit criteria), 4.2 (few-shot prompting). Day 16 theory.

---

## 1. Explicit Criteria vs. Vague Instructions

**Core idea:** precision comes from measurable thresholds, not adjectives.

A vague instruction hands the model a free parameter it has to guess -- and it will guess
differently run to run, because the boundary was never actually defined. An explicit criterion
removes the guess: it's phrased as a comparison against a concrete, checkable value, so there's
no interpretation step left.

**Example -- support ticket triage:**

| Version | Instruction |
|---|---|
| Vague | "Flag urgent tickets so they can be escalated quickly." |
| Explicit | "Flag as urgent if the ticket mentions a full service outage, OR the customer's plan tier is Enterprise AND no reply has been sent in 2+ hours." |

"Urgent" alone has no fixed meaning -- one pass might flag an angry-but-minor complaint, another
pass might miss a genuinely broken integration because the tone was calm. The explicit version
gives two checkable conditions (keyword/category match, tier + elapsed time) with no room for the
model to substitute its own sense of what "urgent" means.

**Rule of thumb:** if two people -- or two separate runs of the same model -- could read an
instruction and reasonably *disagree* about whether it applies to a given input, it isn't explicit
yet. Disagreement is the symptom of ambiguity: an explicit instruction is one where any reasonable
reader converges on the same verdict for the same input. Rewrite until the instruction resolves to
a comparison against a concrete value (a number, an enum, a boolean condition), not a judgment
call.

This is the same shape as the structured tool-error convention from
[Hooks.md](Hooks.md) / Day 8 (`isRetryable` tied to a fixed `errorCategory`, never a judgment
call) -- applied to reasoning instructions instead of error handling. Explicit criteria are what
directly reduce **false positives**: "flag functions exceeding 50 lines" only fires on the thing
you actually meant, where "flag suspicious functions" fires on anything merely unusual.

---

## 2. Few-Shot Prompting

Explicit criteria handle most cases, but some situations stay genuinely ambiguous even with a
good threshold -- no single rule cleanly separates every case sitting right at the boundary. Few-
shot examples are the fix **once explicit instructions alone still produce inconsistent verdicts
on edge cases** -- not a first resort, an escalation.

**Mechanics:**
- **2-4 examples is the sweet spot.** Beyond ~6, returns diminish -- you're adding tokens without
  adding new signal, and risk the model pattern-matching your examples' surface wording instead of
  the underlying rule.
- **At least one example must be a genuine edge case, and it must show the reasoning, not just the
  verdict.** An example that's just `(input) -> label` teaches surface pattern-matching. An
  example that's `(input) -> "X looks like A on the surface, but B is present, which actually
  means C, because ..."` teaches the model *how* to resolve the ambiguity -- which generalizes to
  inputs that don't look exactly like the example.
- Few-shot works *with* explicit criteria, not instead of them: the criteria set the general rule,
  the examples calibrate judgment exactly where the rule alone is underdetermined.

### General example (not from this project): review sentiment classification

Task: classify a customer review as `positive`, `negative`, or `neutral`.

An explicit-criteria-only prompt ("negative = expresses dissatisfaction with the product") does
fine on plain cases but breaks on **sarcasm**, where the literal words look positive:

> "Wow, it broke after exactly one day. Truly impressive craftsmanship."

Read for surface sentiment (positive-sounding words: "wow", "impressive"), a model without
guidance can mislabel this `positive`. No threshold fixes this -- there's no numeric boundary
between sincere and sarcastic praise. This is exactly the kind of case few-shot reasoning
examples exist for:

```text
Review: "Wow, it broke after exactly one day. Truly impressive craftsmanship."
Reasoning: The words ("wow", "impressive") sound positive, but the fact described
  (broke after one day) is a serious failure. Praising language paired with a bad
  outcome is sarcasm, not genuine praise.
Label: negative

Review: "Shipping took 2 weeks, longer than I'd like, but the product itself works great."
Reasoning: One negative detail (slow shipping) and one positive detail (product
  works great) are both present. The review is about the product overall, and the
  core experience (the product) was positive, so the negative aside doesn't flip it.
Label: positive

Review: "It's fine. Does what it says, nothing more, nothing less."
Reasoning: No strong positive or negative signal either way -- explicitly average,
  not a mild version of either extreme.
Label: neutral
```

None of these three examples is the exact review the model will see at inference time -- that's
the point. They demonstrate three different *reasoning moves* (detect sarcasm by
words-vs-facts mismatch; weigh a mixed review by what it's fundamentally about; recognize genuine
neutrality instead of forcing a lean) that transfer to new, unseen reviews containing the same
underlying ambiguity, even with completely different wording.

---

## CCA Exam Points

- 4.1: explicit, measurable criteria (checkable against a concrete value) raise precision; vague
  adjectives ("be conservative", "flag suspicious ones") don't, because they leave the boundary
  undefined and answers drift run to run.
- 4.2: few-shot is the *escalation* once explicit criteria alone still leave ambiguous cases
  unresolved -- not the default first move.
- 4.2: 2-4 examples is optimal; more than ~6 gives diminishing returns.
- 4.2: at least one example must cover a genuine edge case, and must show **reasoning**, not just
  the final label/verdict -- reasoning is what generalizes to unseen inputs, a bare label teaches
  surface pattern-matching instead.
