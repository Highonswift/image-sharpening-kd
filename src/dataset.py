"""
Dataset pipeline for image sharpening with knowledge distillation.

Loads HR images from data/raw, creates synthetic blurred images via
downscale (4x bicubic) + upscale, and returns (blurred, ground_truth) with augmentations.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .utils import RANDOM_SEED, set_seed


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_RAW_DIR = "data/raw"
DEFAULT_SCALE = 4
DEFAULT_CROP_SIZE = 128
DEFAULT_BRIGHTNESS_RANGE = (0.8, 1.2)
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _collect_image_paths(root: Union[str, Path]) -> list:
    root = Path(root)
    if not root.is_absolute():
        root = Path(__file__).resolve().parent.parent / root
    paths = []
    for ext in SUPPORTED_EXTENSIONS:
        paths.extend(root.glob(f"*{ext}"))
    return sorted(paths)


def create_blurred_hr(
    hr_img: np.ndarray,
    scale: int = DEFAULT_SCALE,
    interpolation_down: int = cv2.INTER_AREA,
    interpolation_up: int = cv2.INTER_CUBIC,
) -> np.ndarray:
    """
    Create synthetic blurred image: downscale by scale then upscale back to original size.

    Args:
        hr_img: High-resolution image (H, W, C), uint8 or float.
        scale: Downscale factor (e.g. 4 for 4x).
        interpolation_down: Interpolation for downscaling.
        interpolation_up: Interpolation for upscaling (bicubic).

    Returns:
        Blurred image, same shape and dtype as hr_img.
    """
    h, w = hr_img.shape[:2]
    lr_h, lr_w = h // scale, w // scale
    if lr_h < 1 or lr_w < 1:
        return hr_img.copy()
    lr = cv2.resize(hr_img, (lr_w, lr_h), interpolation=interpolation_down)
    blurred = cv2.resize(lr, (w, h), interpolation=interpolation_up)
    return blurred


def _to_tensor(img: np.ndarray) -> torch.Tensor:
    """Convert HWC uint8 [0,255] to CHW float [0,1]."""
    if img.ndim == 2:
        img = np.expand_dims(img, axis=-1)
    img = img.astype(np.float32) / 255.0
    img = np.clip(img, 0.0, 1.0)
    img = torch.from_numpy(img).permute(2, 0, 1)  # HWC -> CHW
    return img


def random_crop(
    blurred: np.ndarray,
    gt: np.ndarray,
    crop_size: int,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Random crop (blurred, gt) to (crop_size, crop_size)."""
    h, w = gt.shape[:2]
    if h < crop_size or w < crop_size:
        # Center crop or pad; here we pad then crop for simplicity
        pad_h = max(0, crop_size - h)
        pad_w = max(0, crop_size - w)
        blurred = np.pad(blurred, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        gt = np.pad(gt, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        h, w = blurred.shape[:2]
    if seed is not None:
        rng = np.random.default_rng(seed)
        top = int(rng.integers(0, h - crop_size + 1))
        left = int(rng.integers(0, w - crop_size + 1))
    else:
        top = random.randint(0, h - crop_size)
        left = random.randint(0, w - crop_size)
    blurred = blurred[top : top + crop_size, left : left + crop_size]
    gt = gt[top : top + crop_size, left : left + crop_size]
    return blurred, gt


def random_hflip(blurred: np.ndarray, gt: np.ndarray, p: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """Random horizontal flip with probability p."""
    if random.random() < p:
        blurred = np.ascontiguousarray(np.fliplr(blurred))
        gt = np.ascontiguousarray(np.fliplr(gt))
    return blurred, gt


def brightness_augment(
    img: np.ndarray,
    factor_range: Tuple[float, float] = DEFAULT_BRIGHTNESS_RANGE,
) -> np.ndarray:
    """Scale pixel values by a random factor (applied to blurred and GT consistently if same factor)."""
    factor = random.uniform(*factor_range)
    if img.dtype == np.uint8:
        out = (img.astype(np.float32) * factor).clip(0, 255).astype(np.uint8)
    else:
        out = (img * factor).clip(0, 1.0)
    return out


class SharpeningDataset(Dataset):
    """
    Dataset of (blurred_image, ground_truth) for image sharpening.

    Blurred images are created by downscaling HR by scale (default 4x) with bicubic
    then upscaling back. Optionally applies random crop, horizontal flip, and brightness.
    """

    def __init__(
        self,
        raw_dir: Union[str, Path] = DEFAULT_RAW_DIR,
        scale: int = DEFAULT_SCALE,
        crop_size: Optional[int] = DEFAULT_CROP_SIZE,
        train: bool = True,
        brightness_range: Tuple[float, float] = DEFAULT_BRIGHTNESS_RANGE,
        hflip_p: float = 0.5,
    ):
        self.raw_dir = Path(raw_dir)
        if not self.raw_dir.is_absolute():
            self.raw_dir = Path(__file__).resolve().parent.parent / self.raw_dir
        self.scale = scale
        self.crop_size = crop_size
        self.train = train
        self.brightness_range = brightness_range
        self.hflip_p = hflip_p
        self.paths = _collect_image_paths(self.raw_dir)
        if not self.paths:
            raise FileNotFoundError(f"No images found in {self.raw_dir}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path = self.paths[index]
        gt = cv2.imread(str(path))
        if gt is None:
            raise IOError(f"Failed to load {path}")
        gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)

        blurred = create_blurred_hr(gt, scale=self.scale)

        if self.train:
            seed = (index + RANDOM_SEED) % (2**32) if self.crop_size else None
            if self.crop_size:
                blurred, gt = random_crop(blurred, gt, self.crop_size, seed=seed)
            blurred, gt = random_hflip(blurred, gt, p=self.hflip_p)
            factor = random.uniform(*self.brightness_range)
            blurred = (blurred.astype(np.float32) * factor).clip(0, 255).astype(np.uint8)
            gt = (gt.astype(np.float32) * factor).clip(0, 255).astype(np.uint8)

        return _to_tensor(blurred), _to_tensor(gt)


def get_dataloaders(
    raw_dir: Union[str, Path] = DEFAULT_RAW_DIR,
    scale: int = DEFAULT_SCALE,
    crop_size: int = DEFAULT_CROP_SIZE,
    batch_size: int = 16,
    num_workers: int = 0,
    val_ratio: float = 0.1,
) -> Tuple[torch.utils.data.DataLoader, Optional[torch.utils.data.DataLoader]]:
    """
    Create train and optional validation dataloaders.

    Splits dataset by val_ratio (last portion as val). If val_ratio <= 0, returns (train_loader, None).
    """
    train_full = SharpeningDataset(raw_dir=raw_dir, scale=scale, crop_size=crop_size, train=True)
    n = len(train_full)
    if val_ratio > 0 and n > 1:
        n_val = max(1, int(n * val_ratio))
        n_train = n - n_val
        train_ds = torch.utils.data.Subset(train_full, range(n_train))
        val_full = SharpeningDataset(raw_dir=raw_dir, scale=scale, crop_size=None, train=False)
        val_ds = torch.utils.data.Subset(val_full, range(n_train, n))
    else:
        train_ds = train_full
        val_ds = None

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = None
    if val_ds is not None:
        val_loader = torch.utils.data.DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )
    return train_loader, val_loader
