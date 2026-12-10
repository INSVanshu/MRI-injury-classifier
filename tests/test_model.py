import torch
from src.model import MRNetClassifier


def test_output_shape():
    model = MRNetClassifier(pretrained=False)
    out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 1)


def test_freeze_and_unfreeze():
    model = MRNetClassifier(pretrained=False)
    assert any(not p.requires_grad for p in model.parameters())
    assert all(p.requires_grad for p in model.head.parameters())
    model.unfreeze_all()
    assert all(p.requires_grad for p in model.parameters())