---
argument-hint: "[lint|dataset|augmentation|smoke ...] [file.py]"
allowed-tools: Bash(python -m flake8 *) Bash(python scripts/verify_dataset.py) Bash(python scripts/verify_augmentation.py) Bash(python scripts/smoke_test.py)
disallowed-tools: Edit, Write, WebFetch
---

Run pre-commit verification checks for this project.

**Arguments:** `$ARGUMENTS` is a space-separated string. Parse it as follows:
- Tokens matching `lint`, `dataset`, `augmentation`, `smoke` are step names.
- Any other token is treated as a file path for targeted linting.
- If a file path is present, `lint` is implied — no need to also specify `lint` explicitly.
- If `$ARGUMENTS` is empty, run `lint` only (on all default files).

**Fixed run order:** Always execute the requested steps in this order, regardless of the order typed: lint → dataset → augmentation → smoke.

**Steps and their commands:**

- `lint` (no file path) → `python -m flake8 src/ scripts/ train.py --max-line-length=100 --exclude=__pycache__ --ignore=E501,W503,E221,E241,E272`
- `lint` (with file path) → `python -m flake8 <file> --max-line-length=100 --ignore=E501,W503,E221,E241,E272`
- `dataset` → `python scripts/verify_dataset.py`
- `augmentation` → `python scripts/verify_augmentation.py`
- `smoke` → `python scripts/smoke_test.py`

If a file path is provided but does not exist, let flake8 report the error — mark the lint step FAIL.

**Failure behaviour:**
- If `dataset` fails and `augmentation` was requested, skip augmentation and mark it SKIPPED (reason: augmentation depends on the dataset infrastructure).
- All other steps always run regardless of whether a previous step failed.

**Output:** After all steps complete, print a summary table:

```
PASS   lint
FAIL   dataset
SKIP   augmentation  (dataset failed)
PASS   smoke
```

Report the number of passed, failed, and skipped steps.
