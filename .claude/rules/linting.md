---
paths:
  - "**/*.py"
---

# Linting

- flake8 with `--max-line-length=100 --ignore=E501,W503,E221,E241,E272`
- E221/E241/E272 are ignored intentionally — column-aligned assignments and spaced inline `if` keywords are used throughout for readability.
- Run before every commit: `python -m flake8 src/ scripts/ train.py --max-line-length=100 --exclude=__pycache__ --ignore=E501,W503,E221,E241,E272`
