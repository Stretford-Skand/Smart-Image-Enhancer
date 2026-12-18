# src/ -- Module Notes

- `model.py` -- `ImageEnhancerCNN` is built from `ConvBNReLU` and `ResidualBlock`. New blocks should follow the same `bias=False` + `BatchNorm2d` pattern (see root conventions).
- `dataset.py` -- `ImagePairDataset` returns tensors normalized to `[0, 1]`; keep new transforms consistent with that range.
- `augmentation.py` -- `PairedAugmentation` composes `RandomCrop`, `RandomHorizontalFlip`, `RandomVerticalFlip`, `AddGaussianNoise`. Any new augmentation must apply identically to both the low and high image in a pair.
- `metrics.py` -- `psnr()` and `ssim()` expect `pred`/`target` tensors in `[0, 1]` with matching shapes; mismatched shapes should raise rather than silently broadcast.
- `checkpoint.py` -- `save_checkpoint()` / `load_checkpoint()` use a fixed dict schema (`epoch`, `model`, `optimizer`, `best_psnr`, `history`). Keep new fields additive so old checkpoints still load.
