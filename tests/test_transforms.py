import torch
from src.transforms import train_transforms, val_transforms


def test_output_shapes():
    x = torch.rand(3, 256, 256)  # what MRNetDataset returns
    assert train_transforms(x).shape == (3, 224, 224)
    assert val_transforms(x).shape == (3, 224, 224)