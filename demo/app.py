"""
Gradio demo: Real-Time Image Sharpening using Knowledge Distillation.

Features: image upload, blurred preview, student inference, sharpened output, SSIM, inference time (ms).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import gradio as gr
import torch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models import StudentModel
from src.utils import compute_ssim, get_device


def _load_student(checkpoint_path: Path | None = None):
    device = get_device()
    model = StudentModel(in_channels=3, out_channels=3, base_channels=32, depth=4).to(device)
    ckpt = checkpoint_path or (_PROJECT_ROOT / "results" / "checkpoints" / "best_student.pt")
    if Path(ckpt).exists():
        model.load_state_dict(torch.load(ckpt, map_location=device), strict=True)
    model.eval()
    return model, device


_student, _device = _load_student()


def _preprocess(img):
    if img is None:
        return None
    import numpy as np
    if isinstance(img, np.ndarray):
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return img.unsqueeze(0)
    return None


def _run_inference(input_image):
    if input_image is None:
        return None, None, "Upload an image.", ""
    import numpy as np
    x = _preprocess(input_image)
    if x is None:
        return None, None, "Invalid image.", ""
    x = x.to(_device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = _student(x)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    out_np = out[0].cpu().numpy().transpose(1, 2, 0).clip(0, 1)
    out_np = (out_np * 255).astype(np.uint8)
    # SSIM vs input (blurred) - we use input as "blurred" reference
    inp_t = x
    ssim = compute_ssim(out, inp_t, data_range=1.0)
    return out_np, f"SSIM (sharpened vs input): {ssim:.4f}", f"Inference time: {elapsed_ms:.1f} ms"


def build_ui():
    with gr.Blocks(title="Real-Time Image Sharpening using Knowledge Distillation", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# Real-Time Image Sharpening using Knowledge Distillation")
        gr.Markdown("Upload an image to see a sharpened version from the lightweight student model.")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(label="Input (blurred/low-res)", type="numpy")
                btn = gr.Button("Sharpen", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="Sharpened output", type="numpy")
                ssim_txt = gr.Textbox(label="SSIM score", interactive=False)
                time_txt = gr.Textbox(label="Inference time", interactive=False)
        btn.click(
            fn=_run_inference,
            inputs=[inp],
            outputs=[out_img, ssim_txt, time_txt],
        )
        gr.Markdown("---\n*Student model trained with knowledge distillation for real-time use.*")
    return demo


def main():
    demo = build_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()
