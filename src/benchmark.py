"""
Benchmark inference time: single-image latency, FPS for batch inference, teacher vs student.
Outputs a table to console.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models import StudentModel, TeacherModel
from src.utils import count_parameters_millions, get_device


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="results/checkpoints/best_student.pt")
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--runs", type=int, default=50)
    return p.parse_args()


def benchmark_model(
    model: torch.nn.Module,
    device: torch.device,
    h: int,
    w: int,
    batch_size: int,
    warmup: int,
    runs: int,
) -> tuple[float, float]:
    """Returns (mean_latency_ms, fps)."""
    x = torch.rand(batch_size, 3, h, w, device=device, dtype=torch.float32)
    model.eval()
    for _ in range(warmup):
        with torch.no_grad():
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    mean_ms = sum(times) / len(times)
    fps = 1000.0 / mean_ms * batch_size
    return mean_ms, fps


def main():
    args = parse_args()
    device = get_device()
    ckpt = _PROJECT_ROOT / args.checkpoint if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)

    teacher = TeacherModel(model_name="bicubic", scale=4).to(device)
    student = StudentModel(in_channels=3, out_channels=3, base_channels=32, depth=4).to(device)
    if ckpt.exists():
        student.load_state_dict(torch.load(ckpt, map_location=device), strict=True)
    teacher.eval()
    student.eval()

    print("Model parameters:")
    print(f"  Teacher: {count_parameters_millions(teacher):.2f}M")
    print(f"  Student: {count_parameters_millions(student):.2f}M")
    print()
    print(f"Input size: {args.height}x{args.width}")
    print(f"Warmup: {args.warmup}, Runs: {args.runs}")
    print()
    print(f"{'Model':<10} {'Batch':<6} {'Latency (ms)':<14} {'FPS':<10}")
    print("-" * 42)

    for bs in args.batch_sizes:
        t_ms, t_fps = benchmark_model(
            teacher, device, args.height, args.width, bs, args.warmup, args.runs
        )
        s_ms, s_fps = benchmark_model(
            student, device, args.height, args.width, bs, args.warmup, args.runs
        )
        print(f"{'Teacher':<10} {bs:<6} {t_ms:<14.2f} {t_fps:<10.1f}")
        print(f"{'Student':<10} {bs:<6} {s_ms:<14.2f} {s_fps:<10.1f}")
    print("Done.")


if __name__ == "__main__":
    main()
