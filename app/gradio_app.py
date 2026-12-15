"""Gradio demo: upload one MRI slice, pick a label and plane, get a prediction and Grad-CAM.

Run from the repo root:  python -m app.gradio_app
"""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from src.gradcam import GradCAM, overlay
from src.model import MRNetClassifier
from src.transforms import val_transforms

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DISCLAIMER = (
    "**Not for clinical use.** This is a student research demo. It must not be used "
    "to diagnose, treat or make decisions about any patient."
)


def preprocess(image: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
    """Turn an uploaded image into a (1, 3, 224, 224) model input.

    Returns the tensor and the grayscale slice used as the overlay background.
    """
    gray = image.astype(np.float32)
    if gray.ndim == 3:
        gray = gray[..., :3].mean(axis=2)  # RGB(A) -> grayscale
    lo, hi = float(gray.min()), float(gray.max())
    gray01 = (gray - lo) / (hi - lo + 1e-8)
    tensor = torch.from_numpy(np.stack([gray01] * 3, axis=0)).float()  # (3, H, W) in [0, 1]
    return val_transforms(tensor).unsqueeze(0), gray


@lru_cache(maxsize=None)
def load_model(label: str, plane: str) -> MRNetClassifier:
    """Load models/best_{label}_{plane}.pth once and reuse it."""
    path = Path("models") / f"best_{label}_{plane}.pth"
    if not path.exists():
        raise FileNotFoundError(f"No checkpoint at {path}. Train this label/plane first.")
    ckpt = torch.load(path, map_location=DEVICE)
    model = MRNetClassifier(pretrained=False).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def predict(image, label: str, plane: str):
    """Returns (Grad-CAM overlay or None, result text)."""
    if image is None:
        return None, "Please upload an MRI slice first."
    try:
        model = load_model(label, plane)
    except FileNotFoundError as e:
        return None, str(e)

    x, gray = preprocess(image)
    prob, heatmap = GradCAM(model).generate(x.to(DEVICE))
    positive = prob >= 0.5
    confidence = prob if positive else 1 - prob
    verdict = "POSITIVE" if positive else "NEGATIVE"
    text = (
        f"### {label} ({plane}): {verdict}\n"
        f"Model confidence: **{confidence:.1%}** (probability of positive = {prob:.3f})\n\n"
        f"{DISCLAIMER}"
    )
    return overlay(gray, heatmap), text


def build_demo():
    import gradio as gr  # imported here so tests don't need gradio

    with gr.Blocks(title="MRI Knee Classifier") as demo:
        gr.Markdown("# MRI Knee Classifier (research demo)")
        gr.Markdown(DISCLAIMER)
        with gr.Row():
            with gr.Column():
                image = gr.Image(label="MRI slice", type="numpy")
                label = gr.Dropdown(["abnormal", "acl", "meniscus"], value="acl", label="Condition")
                plane = gr.Dropdown(["sagittal", "coronal", "axial"], value="sagittal", label="Plane")
                run = gr.Button("Run", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="Grad-CAM overlay")
                out_text = gr.Markdown()
        run.click(predict, [image, label, plane], [out_img, out_text])
        gr.Markdown(DISCLAIMER)
    return demo


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--share", action="store_true", help="public link (use this in Colab)")
    args = p.parse_args()
    build_demo().launch(share=args.share)