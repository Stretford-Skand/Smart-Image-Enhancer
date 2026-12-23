"""
agents/mcp_server.py
---------------------
Day 9 -- MCP server exposing image-quality tools over stdio transport.

Currently exposes:
    get_psnr -- Peak Signal-to-Noise Ratio between a low/high quality image pair

Run with: python agents/mcp_server.py
Register in .mcp.json (project root) using the stdio transport so
Claude Code can call get_psnr the same way it calls a built-in tool.
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from mcp.server.fastmcp import FastMCP

DEFAULT_CHECKPOINT = Path(__file__).parent.parent / "outputs" / "last_checkpoint.pth"

sys.path.insert(0, str(Path(__file__).parent.parent))  # make src/ importable from any cwd
from src.metrics import psnr, ssim  # noqa: E402

mcp = FastMCP("image-enhancer")


def load_image_tensor(path: str) -> torch.Tensor:
    """Load a grayscale PNG and return a (1, 1, H, W) float32 tensor in [0, 1]."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    arr = img.astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)


@mcp.tool()
def get_psnr(low_path: str, high_path: str) -> dict:
    """
    Measure Peak Signal-to-Noise Ratio (PSNR) between a degraded (low-quality)
    image and its clean (high-quality) reference. Returns a score in decibels
    (dB) -- higher is better. Thresholds: <30 dB = poor, 30-35 = acceptable,
    35-40 = good, >40 = excellent.

    Input: two absolute file paths to grayscale PNG images. Both images must
    have identical pixel dimensions (H x W).

    Example: get_psnr('.../data/train/low/0000.png', '.../data/train/high/0000.png')
    returns {"isError": False, "psnr_db": 18.73, "verdict": "poor"}.

    Edge cases: if dimensions differ, returns isError=True with
    errorCategory='invalid_input'. If a path does not exist, returns
    isError=True with errorCategory='not_found'.
    """
    try:
        low  = load_image_tensor(low_path)
        high = load_image_tensor(high_path)

        if low.shape != high.shape:
            return {
                "isError":       True,
                "errorCategory": "invalid_input",
                "isRetryable":   False,
                "context":       f"Shape mismatch: low={tuple(low.shape)}, high={tuple(high.shape)}",
            }

        score = psnr(low, high).item()

        if math.isnan(score) or math.isinf(score):
            return {
                "isError":       True,
                "errorCategory": "processing_error",
                "isRetryable":   False,
                "context":       f"PSNR returned a non-finite value ({score}) -- images may be degenerate",
            }

        return {
            "isError":  False,
            "psnr_db":  round(score, 4),
            "verdict":  (
                "poor"       if score < 30 else
                "acceptable" if score < 35 else
                "good"       if score < 40 else
                "excellent"
            ),
        }
    except FileNotFoundError as e:
        return {
            "isError":       True,
            "errorCategory": "not_found",
            "isRetryable":   False,
            "context":       str(e),
        }
    except Exception as e:
        return {
            "isError":       True,
            "errorCategory": "processing_error",
            "isRetryable":   True,
            "context":       str(e),
        }


@mcp.tool()
def get_ssim(low_path: str, high_path: str) -> dict:
    """
    Measure Structural Similarity Index (SSIM) between a degraded (low-quality)
    image and its clean (high-quality) reference. Returns a score in [0, 1] --
    higher is better. Thresholds: <0.5 = poor, 0.5-0.7 = acceptable,
    0.7-0.9 = good, >0.9 = excellent. Correlates better with human perception
    than PSNR.

    Input: two absolute file paths to grayscale PNG images. Both images must
    have identical pixel dimensions (H x W).

    Example: get_ssim('.../data/train/low/0000.png', '.../data/train/high/0000.png')
    returns {"isError": False, "ssim": 0.14, "verdict": "poor"}.

    Edge cases: if dimensions differ, returns isError=True with
    errorCategory='invalid_input'. If a path does not exist, returns
    isError=True with errorCategory='not_found'.
    """
    try:
        low  = load_image_tensor(low_path)
        high = load_image_tensor(high_path)

        if low.shape != high.shape:
            return {
                "isError":       True,
                "errorCategory": "invalid_input",
                "isRetryable":   False,
                "context":       f"Shape mismatch: low={tuple(low.shape)}, high={tuple(high.shape)}",
            }

        score = ssim(low, high).item()

        if math.isnan(score):
            return {
                "isError":       True,
                "errorCategory": "processing_error",
                "isRetryable":   False,
                "context":       "SSIM returned NaN -- images may be constant or degenerate",
            }

        return {
            "isError":  False,
            "ssim":     round(score, 4),
            "verdict":  (
                "poor"       if score < 0.5 else
                "acceptable" if score < 0.7 else
                "good"       if score < 0.9 else
                "excellent"
            ),
        }
    except FileNotFoundError as e:
        return {
            "isError":       True,
            "errorCategory": "not_found",
            "isRetryable":   False,
            "context":       str(e),
        }
    except Exception as e:
        return {
            "isError":       True,
            "errorCategory": "processing_error",
            "isRetryable":   True,
            "context":       str(e),
        }


@mcp.tool()
def get_training_status(checkpoint_path: str = None) -> dict:
    """
    Report progress of the most recent training run from a checkpoint file.

    Returns the last completed epoch, the best validation PSNR seen so far,
    and the most recent train/val loss and val PSNR/SSIM values.

    Input: optional absolute path to a checkpoint .pth file. If omitted,
    defaults to outputs/last_checkpoint.pth in the project root.

    Example: get_training_status() returns
    {"isError": False, "epoch": 12, "best_psnr": 31.4,
     "latest": {"train_loss": 0.0021, "val_loss": 0.0025,
                "val_psnr": 31.4, "val_ssim": 0.91}}.

    Edge cases: if the checkpoint file does not exist (e.g. training has not
    started yet), returns isError=True with errorCategory='not_found'. If the
    file exists but cannot be loaded (corrupted), returns isError=True with
    errorCategory='processing_error' and isRetryable=False.
    """
    path = Path(checkpoint_path) if checkpoint_path else DEFAULT_CHECKPOINT

    if not path.exists():
        return {
            "isError":       True,
            "errorCategory": "not_found",
            "isRetryable":   False,
            "context":       f"Checkpoint not found: {path}",
        }

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)

        epoch     = checkpoint["epoch"]
        best_psnr = checkpoint["best_psnr"]
        history   = checkpoint["history"]

        latest = {key: round(values[-1], 4) for key, values in history.items() if values}

        return {
            "isError":   False,
            "epoch":     epoch,
            "best_psnr": round(best_psnr, 4),
            "latest":    latest,
        }
    except Exception as e:
        return {
            "isError":       True,
            "errorCategory": "processing_error",
            "isRetryable":   False,
            "context":       str(e),
        }


@mcp.tool()
def suggest_hyperparams(checkpoint_path: str = None, current_lr: float = 1e-3) -> dict:
    """
    Suggest a hyperparameter adjustment based on recent training trends in a
    checkpoint's history.

    Looks at the last 3 epochs of val_psnr, train_loss, and val_loss to detect
    two patterns:
      - Plateau (val PSNR barely improving) -> suggest halving the learning rate.
      - Overfitting (train_loss falling while val_loss rises) -> suggest
        increasing noise_std / augmentation strength.
      - Otherwise -> "on_track", keep current settings.

    Input: optional absolute path to a checkpoint .pth file (defaults to
    outputs/last_checkpoint.pth) and the current learning rate (default 1e-3),
    used to compute the suggested new value.

    Example: suggest_hyperparams(current_lr=1e-3) returns
    {"isError": False, "suggestion": "reduce_lr",
     "new_lr": 0.0005, "reason": "val_psnr improved by 0.02 dB over 3 epochs"}.

    Edge cases: if the checkpoint has fewer than 3 epochs of history, returns
    isError=True with errorCategory='invalid_input' and isRetryable=True
    (retry once more epochs have been trained). If the checkpoint file does
    not exist, returns isError=True with errorCategory='not_found'.
    """
    path = Path(checkpoint_path) if checkpoint_path else DEFAULT_CHECKPOINT

    if not path.exists():
        return {
            "isError":       True,
            "errorCategory": "not_found",
            "isRetryable":   False,
            "context":       f"Checkpoint not found: {path}",
        }

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        history    = checkpoint["history"]

        val_psnr   = history["val_psnr"]
        train_loss = history["train_loss"]
        val_loss   = history["val_loss"]
        if len(val_psnr) < 3:
            return {
                "isError":       True,
                "errorCategory": "invalid_input",
                "isRetryable":   True,
                "context":       f"Need at least 3 epochs of history, found {len(val_psnr)}",
            }

        psnr_gain  = val_psnr[-1]   - val_psnr[-3]
        train_drop = train_loss[-1] - train_loss[-3]
        val_drop   = val_loss[-1]   - val_loss[-3]

        if train_drop < 0 and val_drop > 0:
            return {
                "isError":    False,
                "suggestion": "increase_augmentation",
                "reason":     (
                    f"train_loss fell by {abs(train_drop):.4f} while val_loss rose "
                    f"by {val_drop:.4f} over 3 epochs -- signs of overfitting"
                ),
            }

        if psnr_gain < 0.05:
            return {
                "isError":    False,
                "suggestion": "reduce_lr",
                "new_lr":     round(current_lr / 2, 6),
                "reason":     f"val_psnr improved by only {psnr_gain:.4f} dB over 3 epochs -- plateau",
            }

        return {
            "isError":    False,
            "suggestion": "on_track",
            "reason":     f"val_psnr improved by {psnr_gain:.4f} dB over 3 epochs -- keep current settings",
        }
    except Exception as e:
        return {
            "isError":       True,
            "errorCategory": "processing_error",
            "isRetryable":   False,
            "context":       str(e),
        }


@mcp.tool()
def get_recent_history(n: int = 5, checkpoint_path: str = None) -> dict:
    """
    Return the last n epochs of raw training metrics from a checkpoint's
    history, with no suggestion or verdict attached -- use this when you
    need the underlying numbers behind a trend (e.g. checking more than 3
    epochs at once) that get_training_status and suggest_hyperparams do not
    expose.

    Returns four parallel lists (train_loss, val_loss, val_psnr, val_ssim),
    each truncated to the most recent n entries, plus an epochs list giving
    the matching epoch number for each index so values can be read as
    (epoch, metric) pairs.

    Also returns a "computed" block, calculated in code over the WHOLE run
    (not just the last n): best_val_loss and best_val_epoch, plus the last 3
    epochs' train_loss, val_loss, val_psnr and val_loss/best_val_loss ratios.
    Use these values as given -- they are exact; do not re-slice or
    recompute them from the raw lists.

    Input: n -- number of most recent epochs to return (default 5, must be
    >= 1). checkpoint_path -- optional absolute path to a checkpoint .pth
    file. If omitted, defaults to outputs/last_checkpoint.pth.

    Example: get_recent_history(n=5) returns
    {"isError": False, "epochs": [26, 27, 28, 29, 30],
     "train_loss": [0.0009, 0.0011, 0.0026, 0.002, 0.0015],
     "val_loss": [0.0015, 0.0031, 0.0017, 0.0061, 0.001],
     "val_psnr": [28.5366, 25.2942, 28.055, 22.3371, 30.2737],
     "val_ssim": [0.7315, 0.7442, 0.7414, 0.6335, 0.7714]}.

    Edge cases: n < 1 -> errorCategory='invalid_input'. n larger than the
    number of epochs recorded -> returns all available epochs, no error
    (check len(epochs) against the requested n to detect truncation).
    Missing checkpoint -> errorCategory='not_found'. Corrupted checkpoint
    -> errorCategory='processing_error'.
    """
    if n < 1:
        return {
            "isError":       True,
            "errorCategory": "invalid_input",
            "isRetryable":   False,
            "context":       f"n must be >= 1, got {n}",
        }

    path = Path(checkpoint_path) if checkpoint_path else DEFAULT_CHECKPOINT

    if not path.exists():
        return {
            "isError":       True,
            "errorCategory": "not_found",
            "isRetryable":   False,
            "context":       f"Checkpoint not found: {path}",
        }

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        epoch      = checkpoint["epoch"]
        history    = checkpoint["history"]

        train_loss = history["train_loss"][-n:]
        val_loss   = history["val_loss"][-n:]
        val_psnr   = history["val_psnr"][-n:]
        val_ssim   = history["val_ssim"][-n:]

        count  = len(val_psnr)
        epochs = list(range(epoch - count + 1, epoch + 1))

        # Day 22: arithmetic done in code, not by the model. Always computed
        # over the WHOLE run, whatever n is, so best_val_loss is the true best.
        full_val   = history["val_loss"]
        first_ep   = epoch - len(full_val) + 1
        best_val   = min(full_val)
        best_epoch = first_ep + full_val.index(best_val)
        computed   = {
            "best_val_loss":                round(best_val, 4),
            "best_val_epoch":               best_epoch,
            "last3_epochs":                 list(range(epoch - len(full_val[-3:]) + 1, epoch + 1)),
            "last3_train_loss":             [round(v, 4) for v in history["train_loss"][-3:]],
            "last3_val_loss":               [round(v, 4) for v in full_val[-3:]],
            "last3_val_psnr":               [round(v, 4) for v in history["val_psnr"][-3:]],
            "last3_val_loss_ratio_to_best": [round(v / best_val, 3) for v in full_val[-3:]],
        }

        return {
            "isError":    False,
            "epochs":     epochs,
            "train_loss": [round(v, 4) for v in train_loss],
            "val_loss":   [round(v, 4) for v in val_loss],
            "val_psnr":   [round(v, 4) for v in val_psnr],
            "val_ssim":   [round(v, 4) for v in val_ssim],
            "computed":   computed,
        }
    except Exception as e:
        return {
            "isError":       True,
            "errorCategory": "processing_error",
            "isRetryable":   False,
            "context":       str(e),
        }


if __name__ == "__main__":
    mcp.run(transport="stdio")
