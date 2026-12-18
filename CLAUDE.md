# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Goal
Build a deep learning model that improves image quality (brightness, denoising, or super-resolution), trained end-to-end using PyTorch.

## Stack
- Python
- PyTorch
- OpenCV
- NumPy
- flake8 (linting)

## Architecture
- `ImageEnhancerCNN` — residual CNN with `ConvBNReLU` blocks, trained on paired low/high quality images
- Optional upgrade path: UNet (Phase 7), SRGAN (Phase 8)

## Repository Structure

```
src/
  dataset.py       -- ImagePairDataset: loads paired low/high images from disk
  augmentation.py  -- PairedAugmentation: crop, flip, noise for training
  model.py         -- ImageEnhancerCNN: the enhancement model
  metrics.py       -- psnr() and ssim() for evaluation
  checkpoint.py    -- save_checkpoint() and load_checkpoint()
scripts/
  generate_sample_data.py  -- creates synthetic paired images for testing
  verify_dataset.py        -- sanity-checks the dataset pipeline
  verify_augmentation.py   -- sanity-checks the augmentation pipeline
  smoke_test.py            -- model forward pass, save/load, training checks
  explore_dataset.py       -- visual walkthrough of the dataset
train.py                   -- full training loop (run from project root)
data/                      -- gitignored, never committed
outputs/                   -- gitignored, never committed
```

- Phase learning directories (`phase1_foundations/`, `phase2_pytorch/`, `phase3_cnn/`) are gitignored and stay local only.

## Running the Project

```bash
# Generate synthetic training data
python scripts/generate_sample_data.py

# Train from scratch
python train.py

# Resume an interrupted run
python train.py --resume

# Run all CI checks locally
python scripts/verify_dataset.py
python scripts/verify_augmentation.py
python scripts/smoke_test.py
```

## Curriculum
See `CURRICULUM.md` for the full phase-by-phase learning plan and current progress. Read it at the start of each session to know where we are and what comes next.

## Exam Prep
See `EXAM_PREP.md` for the CCA (Claude Certified Architect) exam preparation plan. Read it alongside CURRICULUM.md at the start of each session.

## Commits
- Do not add co-author tags to commit messages.
- Keep commit messages short and descriptive — one line is preferred.
