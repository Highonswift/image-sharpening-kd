"""
Evaluation script: compute SSIM and PSNR, save before/after comparison images to results/samples.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.dataset import SharpeningDataset
from src.models import StudentModel
from src.utils import compute_ssim, get_device, save_image


def psnr(pred: np.ndarray, target: np.ndarray, max_val: float = 1.0) -> float:
    mse = np.mean((pred - target) ** 2)
    if mse <= 0:
        return 100.0
    return float(20 * np.log10(max_val / np.sqrt(mse)))


def evaluate_image(
    blurred: torch.Tensor,
    gt: torch.Tensor,
    pred: torch.Tensor,
) -> tuple[float, float]:
    """Return (SSIM, PSNR) for pred vs gt."""
    b, c, h, w = pred.shape
    pred_np = pred[0].detach().cpu().numpy().transpose(1, 2, 0)
    gt_np = gt[0].detach().cpu().numpy().transpose(1, 2, 0)
    ssim = compute_ssim(pred, gt, data_range=1.0)
    psnr_val = psnr(pred_np, gt_np, max_val=1.0)
    return ssim, psnr_val


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", type=str, default="data/raw")
    p.add_argument("--checkpoint", type=str, default="results/checkpoints/best_student.pt")
    p.add_argument("--out-dir", type=str, default="results/samples")
    p.add_argument("--max-images", type=int, default=10)
    p.add_argument("--scale", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    device = get_device()
    raw_dir = _PROJECT_ROOT / args.raw_dir
    out_dir = _PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = _PROJECT_ROOT / args.checkpoint if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)

    dataset = SharpeningDataset(raw_dir=raw_dir, scale=args.scale, crop_size=None, train=False)
    student = StudentModel(in_channels=3, out_channels=3, base_channels=32, depth=4).to(device)
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device)
        student.load_state_dict(state, strict=True)
    student.eval()

    ssims, psnrs = [], []
    n = min(args.max_images, len(dataset))
    for i in range(n):
        blurred_t, gt_t = dataset[i]
        blurred_b = blurred_t.unsqueeze(0).to(device)
        with torch.no_grad():
            pred_b = student(blurred_b)
        s, p = evaluate_image(blurred_b, gt_t.unsqueeze(0).to(device), pred_b)
        ssims.append(s)
        psnrs.append(p)
        # Save comparison: blurred | pred | gt
        save_image(blurred_t, out_dir / f"sample_{i:02d}_blurred.png")
        save_image(pred_b[0], out_dir / f"sample_{i:02d}_sharpened.png")
        save_image(gt_t, out_dir / f"sample_{i:02d}_gt.png")

    print(f"SSIM mean: {np.mean(ssims):.4f} | PSNR mean: {np.mean(psnrs):.2f} dB")
    print(f"Saved comparison images to {out_dir}")


if __name__ == "__main__":
    main()
