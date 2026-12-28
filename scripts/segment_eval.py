"""
scripts/segment_eval.py
-----------------------
Evaluates the trained model on a labelled, mixed-noise image set.
CCA exam Day 24 (task statement 5.5): what an aggregate score hides, and which
outputs a person should review.

1. Aggregate score, then the same score per segment.
2. Calibration: estimate the noise from the input alone (no clean image needed) and
   measure the real pass rate per band on a separate labelled set. This gives a cutoff.
3. Routing: images above the cutoff go to review, the rest are accepted.
4. Stratified random sample of the accepted images, for spot checks.

The images are generated in memory, so data/ is not touched.

Usage:
    python scripts/segment_eval.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from scripts.generate_sample_data import IMG_SIZE, add_noise, make_clean_image  # noqa: E402
from src.metrics import psnr, ssim  # noqa: E402
from src.model import ImageEnhancerCNN  # noqa: E402

SEED       = 7
CHECKPOINT = ROOT / "outputs" / "best_model.pth"
PASS_PSNR  = 28.0    # dB; an output below this counts as an error

# name: (noise std out of 255, number of images)
# The model was trained on noise std 30 only.
SEGMENTS = {
    "light":  (15, 45),
    "medium": (30, 45),
    "heavy":  (60, 10),
}

CALIBRATION_SEED  = 99     # different images from the ones being routed
CALIBRATION_COUNT = 400
BAND_WIDTH        = 5      # width of one estimated-noise band
REQUIRED_ACCURACY = 0.98   # a band may skip review only at this pass rate or above
SAMPLE_PER_GROUP  = 5


def to_tensor(img):
    """uint8 (H, W) to float32 (1, 1, H, W) in [0, 1]."""
    return torch.from_numpy(img.astype("float32") / 255.0)[None, None]


def load_model():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = ImageEnhancerCNN(in_channels=1, num_features=32, num_blocks=4)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def estimate_noise(img):
    """Estimate the noise std from one noisy image (Immerkaer's method).

    The kernel cancels smooth content, so what is left is mostly noise.
    """
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    residual = cv2.filter2D(img.astype(np.float32), -1, kernel)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(residual).mean() / 6)


def evaluate_one(model, rng, segment, std):
    """Generate one labelled image, enhance it and score the result."""
    clean = make_clean_image(rng, IMG_SIZE)
    noisy = add_noise(clean, rng, std)
    target = to_tensor(clean)
    with torch.no_grad():
        pred = model(to_tensor(noisy))
    score = psnr(pred, target).item()
    return {
        "segment":   segment,
        "est_noise": estimate_noise(noisy),
        "psnr":      score,
        "ssim":      ssim(pred, target).item(),
        "passed":    score >= PASS_PSNR,
    }


def evaluate_images(model):
    """Return one record per image in SEGMENTS."""
    rng = np.random.default_rng(SEED)
    return [
        evaluate_one(model, rng, segment, std)
        for segment, (std, count) in SEGMENTS.items()
        for _ in range(count)
    ]


def calibrate(model):
    """Print the pass rate per estimated-noise band and return the review cutoff."""
    rng = np.random.default_rng(CALIBRATION_SEED)
    records = [
        evaluate_one(model, rng, "calibration", rng.uniform(5, 70))
        for _ in range(CALIBRATION_COUNT)
    ]
    bands = {}
    for r in records:
        bands.setdefault(int(r["est_noise"] // BAND_WIDTH), []).append(r["passed"])

    cutoff = 0
    still_ok = True
    for band in sorted(bands):
        passed = bands[band]
        rate = sum(passed) / len(passed)
        # Stop at the first failing band: a lucky band after it must not be trusted
        still_ok = still_ok and rate >= REQUIRED_ACCURACY
        if still_ok:
            cutoff = (band + 1) * BAND_WIDTH
        low = band * BAND_WIDTH
        print(f"  noise {low:>2}-{low + BAND_WIDTH:<2}  n={len(passed):<3} "
              f"pass {rate:6.1%}  {'skip review' if still_ok else 'review'}")
    return cutoff


def stratified_sample(records, per_group):
    """Pick per_group random records from every segment."""
    rng = np.random.default_rng(SEED)
    sample = {}
    for segment in SEGMENTS:
        group = [r for r in records if r["segment"] == segment]
        if group:
            picks = rng.choice(len(group), size=min(per_group, len(group)), replace=False)
            sample[segment] = [group[i] for i in picks]
    return sample


def summarise(name, records):
    n = len(records)
    mean_psnr = sum(r["psnr"] for r in records) / n
    mean_ssim = sum(r["ssim"] for r in records) / n
    pass_rate = sum(r["passed"] for r in records) / n
    print(f"{name:<10} n={n:<4} PSNR {mean_psnr:6.2f} dB   SSIM {mean_ssim:.4f}   pass {pass_rate:6.1%}")


def main():
    model = load_model()
    records = evaluate_images(model)
    print("1. Aggregate and per segment")
    summarise("ALL", records)
    for segment in SEGMENTS:
        summarise(segment, [r for r in records if r["segment"] == segment])

    print(f"\n2. Calibration on {CALIBRATION_COUNT} other labelled images "
          f"(need {REQUIRED_ACCURACY:.0%})")
    cutoff = calibrate(model)
    print(f"  Cutoff: review when estimated noise is {cutoff} or higher")

    review   = [r for r in records if r["est_noise"] >= cutoff]
    accepted = [r for r in records if r["est_noise"] < cutoff]
    print(f"\n3. Routing the {len(records)} images")
    for name, group in (("review", review), ("accepted", accepted)):
        counts = {seg: sum(r["segment"] == seg for r in group) for seg in SEGMENTS}
        failures = sum(not r["passed"] for r in group)
        print(f"  {name:<9} n={len(group):<4} failures {failures:<3} {counts}")

    print(f"\n4. Stratified sample of accepted images ({SAMPLE_PER_GROUP} per segment)")
    for segment, group in stratified_sample(accepted, SAMPLE_PER_GROUP).items():
        failures = sum(not r["passed"] for r in group)
        print(f"  {segment:<9} checked {len(group)}   failures {failures}")


if __name__ == "__main__":
    main()
