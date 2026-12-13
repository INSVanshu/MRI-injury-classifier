import numpy as np
import torch
from src.gradcam import GradCAM, overlay
from src.model import MRNetClassifier


def test_heatmap_and_probability():
    model = MRNetClassifier(pretrained=False)
    prob, heat = GradCAM(model).generate(torch.randn(1, 3, 224, 224))
    assert 0.0 <= prob <= 1.0
    assert heat.shape == (224, 224)
    assert heat.min() >= 0.0 and heat.max() <= 1.0


def test_hooks_do_not_stack():
    model = MRNetClassifier(pretrained=False)
    for _ in range(3):
        GradCAM(model).generate(torch.randn(1, 3, 224, 224))
    assert len(model.backbone.layer4._forward_hooks) == 0


def test_overlay_shape():
    out = overlay(np.random.rand(256, 256), np.random.rand(224, 224))
    assert out.shape == (224, 224, 3) and out.dtype == np.uint8