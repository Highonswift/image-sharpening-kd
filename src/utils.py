"""
Utility functions for image sharpening KD project.

Includes: SSIM computation, image save helper, model parameter counter, timer decorator.
"""

from __future__ import annotations

import functools
import time
from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim_skimage


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

RANDOM_SEED = 42


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------


def get_device() -> torch.device:
    """Return CUDA device if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# SSIM
# ---------------------------------------------------------------------------


def compute_ssim(
    img1: Union[torch.Tensor, np.ndarray],
    img2: Union[torch.Tensor, np.ndarray],
    data_range: float = 1.0,
    channel_axis: Optional[int] = None,
) -> float:
    """
    Compute Structural Similarity Index between two images.

    Args:
        img1: First image (H, W, C) or (C, H, W), range [0, data_range].
        img2: Second image, same shape as img1.
        data_range: Max value of the image (1.0 for float [0,1], 255 for uint8).
        channel_axis: Axis for channels. None for (C,H,W), -1 or 2 for (H,W,C).

    Returns:
        SSIM score in [0, 1] (higher is better).
    """
    if isinstance(img1, torch.Tensor):
        img1 = img1.detach().cpu().numpy()
    if isinstance(img2, torch.Tensor):
        img2 = img2.detach().cpu().numpy()

    # Squeeze batch if present
    if img1.ndim == 4:
        img1 = img1.squeeze(0)
        img2 = img2.squeeze(0)

    # (C, H, W) -> (H, W, C) for skimage
    if img1.ndim == 3 and img1.shape[0] in (1, 3):
        img1 = np.transpose(img1, (1, 2, 0))
        img2 = np.transpose(img2, (1, 2, 0))
        channel_axis = -1

    if img1.ndim == 2:
        channel_axis = None

    return float(
        ssim_skimage(
            img1,
            img2,
            data_range=data_range,
            channel_axis=channel_axis,
        )
    )


def compute_ssim_batch(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
) -> torch.Tensor:
    """
    Compute mean SSIM over a batch of images (B, C, H, W).

    Uses skimage per sample; for large batches consider a GPU SSIM implementation.
    """
    b = pred.shape[0]
    scores = []
    for i in range(b):
        s = compute_ssim(pred[i], target[i], data_range=data_range)
        scores.append(s)
    return torch.tensor(scores, device=pred.device, dtype=pred.dtype).mean()


# ---------------------------------------------------------------------------
# Image save
# ---------------------------------------------------------------------------


def save_image(
    tensor: torch.Tensor,
    path: Union[str, Path],
    denorm: bool = False,
    value_range: tuple[float, float] = (0.0, 1.0),
) -> None:
    """
    Save a single image tensor to disk.

    Args:
        tensor: (C, H, W) or (H, W, C), range as in value_range.
        path: Output file path.
        denorm: If True, scale from value_range to [0, 255].
        value_range: (min, max) of current tensor values.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if tensor.dim() == 4:
        tensor = tensor[0]
    arr = tensor.detach().cpu().numpy()
    if arr.shape[0] in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    arr = np.squeeze(arr)

    if denorm:
        lo, hi = value_range
        arr = (arr - lo) / max(hi - lo, 1e-8) * 255.0
    else:
        arr = np.clip(arr * 255.0, 0, 255)
    arr = np.clip(arr, 0, 255).astype(np.uint8)

    try:
        from PIL import Image
        Image.fromarray(arr).save(path)
    except Exception:
        import cv2
        if arr.ndim == 2:
            cv2.imwrite(str(path), arr)
        else:
            cv2.imwrite(str(path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))


# ---------------------------------------------------------------------------
# Model parameter count
# ---------------------------------------------------------------------------


def count_parameters(model: torch.nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_parameters_millions(model: torch.nn.Module) -> float:
    """Return total trainable parameters in millions."""
    return count_parameters(model) / 1e6


# ---------------------------------------------------------------------------
# Timer decorator
# ---------------------------------------------------------------------------


def timer(func: Callable) -> Callable:
    """Decorator that prints function execution time in seconds."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"[timer] {func.__name__} took {elapsed:.4f} s")
        return result

    return wrapper


class Timer:
    """Context manager for timing code blocks."""

    def __init__(self, name: str = "block", verbose: bool = True):
        self.name = name
        self.verbose = verbose
        self.start: float = 0.0
        self.elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args) -> None:
        self.elapsed = time.perf_counter() - self.start
        if self.verbose:
            print(f"[timer] {self.name}: {self.elapsed:.4f} s")
