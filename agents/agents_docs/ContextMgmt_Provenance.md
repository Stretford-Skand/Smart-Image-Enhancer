# Codebase Context and Provenance

Day 25, task statements 5.4 and 5.6. Examples come from this project.

---

## 1. Context in a large codebase (5.4)

**Symptom:** after many file reads, answers drift to "typical patterns" ("models like this usually
have a Trainer class") instead of what was found (`ImageEnhancerCNN` in `src/model.py`).

| Technique | Use it when | In this project |
|---|---|---|
| Scratchpad file | Findings must survive compaction or a new session | "Observed" notes in `EXAM_PREP.md` |
| Explore subagent | The search output is large and only the conclusion matters | Documented only (`PlanMode.md`, `skills_and_commands.md`) |
| Phase summary | The next subagent needs what the last phase found | Not used: the evaluator gets only the two paths |
| State files + manifest | Completed work must survive a crash | Partly: `last_checkpoint.pth`, `session_state.json`; no manifest |
| `/compact` | Context is nearly full mid-session | `Compaction.md` |

- **Scratchpad vs Explore:** a scratchpad keeps findings; Explore keeps bulk out. They work together:
  Explore returns a summary, and the key facts go into the scratchpad.
- **Scratchpad vs `/compact`:** `/compact` summarises, so exact values can be lost. Write key findings
  to the scratchpad first, then compact.

### Crash recovery

A state file holds one agent's finished result. The manifest is the index: which agents ran, their
status, and where each state file is. On resume, the coordinator reads the manifest and puts the
relevant state into the prompts.

```json
{"pair": "0030",
 "dataset_checker": {"status": "done",    "state_file": "state/0030_checker.json"},
 "model_evaluator": {"status": "running", "state_file": null}}
```

- Status is per agent, so a resume reruns only the evaluator. `running` after a crash means not done.
- Save finished results, not the whole conversation.
- **Gap:** `coordinator.py` writes nothing to disk. A crash at pair 30 of 50 would lose all 30.

---

## 2. Provenance (5.6)

A fact is rewritten at each step, and its source can disappear on the way:

```mermaid
flowchart LR
    T["evaluate_psnr<br/>psnr_db: 18.7343"] --> E["Model Evaluator<br/>report + sources"]
    E --> C["Coordinator<br/>Findings with ids"]
    C --> K["check_citations()<br/>compares with sources"]
```

**Claim-source mapping:** every claim carries its source and evidence, created by the subagent and
kept through synthesis. Sources added at the end are guesses.

### What `coordinator.py` does

1. Each subagent returns `report` plus `sources`: id (`ModelEvaluator#1`), tool, input, result.
2. The coordinator cites an id after every fact.
3. "Findings" holds what the tools showed. "Interpretation" holds the model's own reasoning.
4. `check_citations()` puts any problems above the report.

**Why code attaches the sources:** they are a record of the calls that really ran. A model asked to
list its sources can forget one or invent one.

### What the check can and can't catch

| Case | Caught? |
|---|---|
| Unknown source id | Yes |
| Decimal number that is uncited or not in the cited result | Yes |
| Line in Findings with no source | Yes |
| "Readable", citing a file-exists check | No: real id, wrong meaning |
| "SSIM 0.1442 shows heavy compression" | No: right number, invented cause |
| "SSIM is 0.5" (the threshold, not the score) | No: 0.5 is in the evidence |
| Whole numbers (dimensions, bytes) | No: skipped |

A citation shows where to look, not that the claim is true. The rest needs a person or a second model.

### When sources disagree

- **Real conflict** (same thing, same conditions, different values): keep both, name each source, mark
  the claim as contested. Don't average or silently pick one.
- **Not a conflict** (different date or conditions): carry the date or conditions with each value.
  SSIM 0.7503 and 0.7714 are the same run at epoch 25 and epoch 30.

---

## 3. Observed (two real runs, Haiku 4.5)

- The old `check_file_exists` description said it checks that a file "is readable", but the code only
  checks that it exists. This probably led to Day 23's unsupported "Both files are readable". With
  the description fixed, the checker called `get_image_info` in both runs.
- Run 1: the check flagged the 0.5 threshold. It was correct, but came from the tool description, not
  a result. Fix: the tools now return their thresholds.
- Run 1: "heavily compressed" was cited to the SSIM result. The images were degraded with noise.
- Run 2 (after the Findings / Interpretation prompt): every Findings bullet was cited, and the
  compression guess moved to Interpretation. All 4 flags were numbers repeated in Interpretation
  without an id.
- Run 2: "indicates heavy quantization loss" was not worded as a possibility, although the prompt
  asked for that.
- Run 1 called both subagents in the same turn; run 2 called them in order. A prompt doesn't
  guarantee order (Day 27: gates).

## 4. Anti-patterns

- Relying on `/compact` to keep exact values.
- A manifest with one status for the whole job.
- Asking the final agent to add the sources.
- Treating a cited claim as a verified claim.
- Mixing measurements and guesses in one section.
- Averaging conflicting figures, or reporting them without dates or conditions.
- A tool description that promises more than the code does.
