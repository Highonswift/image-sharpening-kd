# Real-Time Image Sharpening using Knowledge Distillation

A PyTorch project that trains a **lightweight student model** to sharpen low-resolution or blurred images by distilling knowledge from a heavier **teacher model**, suitable for real-time video conferencing and edge deployment.

---

## Problem Statement

In video conferencing and mobile apps, image enhancement (sharpening, super-resolution) is often needed to improve perceived quality. Large pretrained models (e.g. Real-ESRGAN, ESRGAN) produce high-quality results but are too slow for real-time use. This project addresses that by:

1. Using a **teacher** (heavy SR/sharpening model) to generate high-quality targets.
2. Training a **student** (lightweight UNet-style CNN, &lt;2M params) to mimic the teacher’s output.
3. Combining **pixel loss** (L1 vs. ground truth), **KD loss** (L2 vs. teacher), and **SSIM loss** so the student stays close to both GT and teacher.

The result is a small, fast model that sharpens images with quality approaching the teacher and latency suitable for real-time use.

---

## Knowledge Distillation Overview

```
                    ┌─────────────────────────────────────────────────────────┐
                    │                  TRAINING PHASE                           │
                    └─────────────────────────────────────────────────────────┘

     Blurred / LR image
            │
            ├──────────────────────────┬──────────────────────────┐
            ▼                          ▼                          ▼
     ┌─────────────┐            ┌─────────────┐            Ground Truth
     │   TEACHER   │            │   STUDENT   │            (HR image)
     │  (frozen)   │            │ (trainable) │
     └──────┬──────┘            └──────┬──────┘
            │                          │
            │  teacher output          │  student output
            │                          │
            └────────────┬─────────────┘
                         │
                         ▼
              ┌──────────────────────┐
              │   DISTILLATION LOSS  │
              │  • L1(pred, GT)      │
              │  • L2(pred, teacher)│
              │  • (1 - SSIM(pred,GT))│
              └──────────────────────┘

                    ┌─────────────────────────────────────────────────────────┐
                    │                  INFERENCE (Real-Time)                   │
                    └─────────────────────────────────────────────────────────┘

     Blurred / LR frame  ──────►  STUDENT (lightweight)  ──────►  Sharpened output
                                      ~2M params, high FPS
```

- **Teacher**: Pretrained SR model (e.g. bicubic upsampler or Torch Hub ESRGAN); weights frozen; used only to produce soft targets during training.
- **Student**: Small encoder–decoder with depthwise separable convolutions; trained to match both teacher output and ground truth; used at inference time for low latency and high FPS.

---

## Setup

### Requirements

- Python 3.8+
- CUDA-capable GPU (optional; CPU works for small runs)

### Install

Use a virtual environment before installing dependencies:

```bash
cd image_sharpening_kd
python3 -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Data

Place high-resolution images (e.g. JPEG/PNG) in:

```text
image_sharpening_kd/data/raw/
```

The pipeline will create synthetic blurred inputs by 4× downscaling (bicubic) then upscaling back to the original size.

---

## Training

Train the student with knowledge distillation (default: pixel + KD + SSIM loss, mixed precision optional):

```bash
cd image_sharpening_kd
python -m src.train --raw-dir data/raw --epochs 50 --batch-size 16 --amp
```

Important options:

| Option        | Default   | Description                    |
|---------------|-----------|--------------------------------|
| `--raw-dir`   | `data/raw`| Path to HR images              |
| `--epochs`    | 50        | Number of epochs               |
| `--batch-size`| 16        | Batch size                     |
| `--lr`        | 1e-3      | Learning rate                  |
| `--alpha`     | 1.0       | Weight for L1 (pixel) loss     |
| `--beta`      | 1.0       | Weight for KD (MSE) loss       |
| `--gamma`     | 0.5       | Weight for SSIM loss          |
| `--amp`       | off       | Use mixed precision (recommended on GPU) |
| `--save-dir`  | `results/checkpoints` | Where to save best/last student |

Best model (by validation SSIM) is saved as `results/checkpoints/best_student.pt`.

---

## Demo (Gradio UI)

Run the interactive demo (upload image → view sharpened result, SSIM, inference time):

```bash
cd image_sharpening_kd
python demo/app.py
```

Then open **http://localhost:7860** in your browser. The app title is: **Real-Time Image Sharpening using Knowledge Distillation**.

- **Image upload**: Any image; the student runs on it as-is (no synthetic blur applied in the UI).
- **Outputs**: Sharpened image, SSIM (sharpened vs input), and inference time in ms.

---

## Evaluation

Compute SSIM and PSNR on the dataset and save before/after comparison images to `results/samples/`:

```bash
cd image_sharpening_kd
python -m src.evaluate --raw-dir data/raw --checkpoint results/checkpoints/best_student.pt --out-dir results/samples --max-images 10
```

---

## Benchmark

Measure single-image latency and FPS for several batch sizes, and compare teacher vs student:

```bash
cd image_sharpening_kd
python -m src.benchmark --checkpoint results/checkpoints/best_student.pt --height 720 --width 1280 --batch-sizes 1 4 8 16
```

Example output (shape and hardware dependent):

| Model   | Batch | Latency (ms) | FPS   |
|---------|-------|--------------|-------|
| Teacher | 1     | ...          | ...   |
| Student | 1     | ...          | ...   |
| Teacher | 4     | ...          | ...   |
| Student | 4     | ...          | ...   |
| ...     | ...   | ...          | ...   |

The student is designed to be much faster than the teacher at inference time.

---

## Sample Results

After training and evaluation, you can find:

- **Comparison images** in `results/samples/`:
  - `sample_XX_blurred.png` – input (synthetic blurred)
  - `sample_XX_sharpened.png` – student output
  - `sample_XX_gt.png` – ground truth HR

- **Plots**: Save any training curves or visualizations in `results/plots/`.

*(Add your own screenshots or sample images here once you have them.)*

---

## Project Structure

```text
image_sharpening_kd/
├── data/
│   ├── raw/              # Put HR images here
│   └── processed/
├── notebooks/
│   └── dataset_exploration.ipynb
├── src/
│   ├── dataset.py        # Dataset + synthetic blur + augmentations
│   ├── models/
│   │   ├── teacher_model.py
│   │   └── student_model.py
│   ├── losses.py         # Pixel + KD + SSIM loss
│   ├── train.py          # Training script
│   ├── evaluate.py       # SSIM/PSNR + save samples
│   ├── benchmark.py      # Latency & FPS
│   └── utils.py          # SSIM, save image, param count, timer
├── demo/
│   └── app.py            # Gradio demo
├── results/
│   ├── checkpoints/      # best_student.pt, last_student.pt
│   ├── samples/          # Comparison images
│   └── plots/
├── requirements.txt
└── README.md
```

---

## Reproducibility

Training uses a fixed seed by default (`--seed 42`). For full reproducibility, use the same PyTorch/CUDA versions and data order (single worker or fixed worker seed).

---

## License

Use and modify as needed for your project.
