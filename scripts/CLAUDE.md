# scripts/ -- Verification Script Notes

- All verification scripts (`verify_dataset.py`, `verify_augmentation.py`, `smoke_test.py`) assume synthetic data already exists under `data/` -- run `generate_sample_data.py` first if it doesn't.
- Each script uses a local `check(condition, label)` helper that prints a pass/fail line and contributes to a final exit code -- new checks should use the same helper rather than raising directly, so CI gets one clear summary.
- Scripts must be runnable from any working directory (project root or `scripts/`) -- use `Path(__file__).parent` for all data/output paths, per root conventions.
- `smoke_test.py` covers forward pass, save/load roundtrip, and a short training sanity run -- keep new model/checkpoint smoke checks here rather than adding a new top-level script.
