---
paths:
  - "**/*.py"
---

# Code Conventions

- All file save paths must use `Path(__file__).parent / "filename"` so scripts can be run from any working directory.
- Always set `num_workers=0` in `DataLoader` — Windows multiprocessing causes errors with any other value.
- Avoid `->` and other non-ASCII characters in `print()` statements — Windows terminal uses cp1252 and will throw `UnicodeEncodeError`. Use `--` or `->` instead.
- `bias=False` on `Conv2d` when followed by `BatchNorm2d` — BN's beta replaces the bias.
- Always call `model.eval()` + `torch.no_grad()` together for inference and validation.
