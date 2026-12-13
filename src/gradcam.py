"""Grad-CAM for MRNetClassifier, implemented from scratch with PyTorch hooks."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    """Heatmap of the regions that drove the model's prediction.

    Hooks are registered inside generate() and always removed afterwards,
    so creating several GradCAM objects never stacks hooks on the model.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = model.backbone.layer4

    def generate(self, input_tensor: torch.Tensor) -> tuple[float, np.ndarray]:
        """input_tensor: (1, 3, 224, 224), already normalised.

        Returns (probability of the positive class, heatmap of shape (224, 224) in [0, 1]).
        """
        store: dict[str, torch.Tensor] = {}

        def forward_hook(module, inputs, output):
            store["act"] = output.detach()
            # Capture the gradient flowing back into layer4's output.
            output.register_hook(lambda grad: store.__setitem__("grad", grad.detach()))

        handle = self.target_layer.register_forward_hook(forward_hook)
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.enable_grad():
                x = input_tensor.clone().requires_grad_(True)
                logit = self.model(x)  # (1, 1)
                self.model.zero_grad()
                logit[0, 0].backward()
        finally:
            handle.remove()
            self.model.train(was_training)

        prob = torch.sigmoid(logit.detach()).item()

        weights = store["grad"].mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = F.relu((weights * store["act"]).sum(dim=1, keepdim=True))  # (1, 1, h, w)
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return prob, cam.astype(np.float32)


def overlay(slice_2d: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a [0, 1] heatmap (COLORMAP_JET) onto a grayscale slice. Returns RGB uint8."""
    lo, hi = float(slice_2d.min()), float(slice_2d.max())
    gray = ((slice_2d - lo) / (hi - lo + 1e-8) * 255).astype(np.uint8)
    gray = cv2.resize(gray, (heatmap.shape[1], heatmap.shape[0]))
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    colored = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
    blended = cv2.addWeighted(colored, alpha, gray_bgr, 1 - alpha, 0)
    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)