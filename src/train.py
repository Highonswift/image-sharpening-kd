"""
Training pipeline for the student model with knowledge distillation.

Supports mixed precision, validation loop, and saving best model by SSIM.
Logs: train loss, val SSIM, epoch time.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

# Add project root for imports
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.dataset import SharpeningDataset, get_dataloaders
from src.losses import DistillationLoss
from src.models import StudentModel, TeacherModel
from src.utils import (
    compute_ssim_batch,
    count_parameters_millions,
    get_device,
    set_seed,
)


def parse_args():
    p = argparse.ArgumentParser(description="Train student with KD")
    p.add_argument("--raw-dir", type=str, default="data/raw", help="Raw images directory")
    p.add_argument("--scale", type=int, default=4, help="Blur scale (down/up)")
    p.add_argument("--crop-size", type=int, default=128, help="Train crop size")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--alpha", type=float, default=1.0, help="L1 (pixel) weight")
    p.add_argument("--beta", type=float, default=1.0, help="KD (MSE to teacher) weight")
    p.add_argument("--gamma", type=float, default=0.5, help="SSIM loss weight")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--save-dir", type=str, default="results/checkpoints")
    p.add_argument("--amp", action="store_true", help="Use mixed precision")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def train_one_epoch(
    student: nn.Module,
    teacher: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
    use_amp: bool,
) -> float:
    student.train()
    teacher.eval()
    total_loss = 0.0
    n = 0
    pbar = tqdm(loader, desc="Train", leave=False)
    for blurred, gt in pbar:
        blurred = blurred.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)
        with torch.no_grad():
            teacher_out = teacher(blurred)
        optimizer.zero_grad(set_to_none=True)
        if use_amp and scaler is not None:
            with torch.amp.autocast(device_type="cuda"):
                pred = student(blurred)
                loss = criterion(pred, gt, teacher_out)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            pred = student(blurred)
            loss = criterion(pred, gt, teacher_out)
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * blurred.size(0)
        n += blurred.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    return total_loss / max(n, 1)


@torch.no_grad()
def validate(
    student: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> float:
    student.eval()
    total_ssim = 0.0
    n = 0
    for blurred, gt in tqdm(loader, desc="Val", leave=False):
        blurred = blurred.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)
        pred = student(blurred)
        ssim = compute_ssim_batch(pred, gt)
        total_ssim += ssim.item() * blurred.size(0)
        n += blurred.size(0)
    return total_ssim / max(n, 1)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    raw_dir = _PROJECT_ROOT / args.raw_dir
    save_dir = Path(args.save_dir)
    if not save_dir.is_absolute():
        save_dir = _PROJECT_ROOT / save_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = get_dataloaders(
        raw_dir=raw_dir,
        scale=args.scale,
        crop_size=args.crop_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_ratio=args.val_ratio,
    )
    if val_loader is None and args.val_ratio > 0:
        print("Warning: no validation set; best model will be last epoch.")

    teacher = TeacherModel(model_name="bicubic", scale=args.scale).to(device)
    student = StudentModel(in_channels=3, out_channels=3, base_channels=32, depth=4).to(device)
    print(f"Student parameters: {count_parameters_millions(student):.2f}M")

    criterion = DistillationLoss(alpha=args.alpha, beta=args.beta, gamma=args.gamma)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr)
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_ssim = -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(
            student, teacher, train_loader, criterion, optimizer, device, scaler, use_amp
        )
        val_ssim = validate(student, val_loader, device) if val_loader else 0.0
        epoch_time = time.perf_counter() - t0
        print(
            f"Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} | val_ssim={val_ssim:.4f} | time={epoch_time:.1f}s"
        )
        if val_ssim > best_ssim and val_loader is not None:
            best_ssim = val_ssim
            torch.save(student.state_dict(), save_dir / "best_student.pt")
        torch.save(student.state_dict(), save_dir / "last_student.pt")
    print("Training done.")


if __name__ == "__main__":
    main()
