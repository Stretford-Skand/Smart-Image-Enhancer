---
name: review-model
description: This skill should be used when the user asks to "review the model code", "check model conventions", "run /review-model", or wants src/model.py and src/checkpoint.py checked against this project's Code Conventions rules.
argument-hint: "[file.py ...]"
context: fork
allowed-tools: Read, Grep, Glob, Write(outputs/*.csv)
---

Review target files against this project's Code Conventions (`.claude/rules/conventions.md`).

Target files: $ARGUMENTS -- if empty, review `src/model.py` and `src/checkpoint.py`.

Checklist to apply per file:
- `bias=False` on every `Conv2d` that is immediately followed by `BatchNorm2d` (BN's beta replaces the bias)
- Every file save/load path uses `Path(__file__).parent / "..."` -- no relative or hardcoded paths
- `num_workers=0` on every `DataLoader`
- No non-ASCII characters (e.g. `->`) in `print()` statements -- Windows terminal uses cp1252 and raises `UnicodeEncodeError`
- Every `model.eval()` call is paired with a `torch.no_grad()` block, and vice versa

Read each target file in full. Use Grep to locate `Conv2d`, `BatchNorm2d`, `DataLoader`, `eval()`, `no_grad()`, and `print(` occurrences to confirm each checklist item.

Result format: use the CSV template at `assets/review_results_template.csv` (header: `file,rule,verdict,location,reason`). Append one row per (file, rule) pair -- `verdict` is `PASS` or `FAIL`, `location` is a `file:line` reference (or blank if not applicable), `reason` is a one-line reason for any FAIL (blank for PASS). Write the populated CSV to `outputs/review_results.csv` (create the `outputs/` directory if missing) and also print the CSV content in the response. End with a total pass/fail count. Do not edit any of the reviewed source files.
