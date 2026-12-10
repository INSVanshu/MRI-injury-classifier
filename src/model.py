"""ResNet50 transfer-learning classifier for MRNet knee MRI slices."""

import torch
import torch.nn as nn
from torchvision.models import resnet50


class MRNetClassifier(nn.Module):
    """ResNet50 backbone (frozen up to layer3) plus a small binary head.

    Input:  (batch, 3, 224, 224)
    Output: raw logits, shape (batch, 1). Apply sigmoid outside the model.
    """

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()

        weights = "IMAGENET1K_V2" if pretrained else None
        self.backbone = resnet50(weights=weights)

        # Freeze the stem and layer1-layer3; only layer4 and the head train.
        frozen = [
            self.backbone.conv1,
            self.backbone.bn1,
            self.backbone.maxpool,
            self.backbone.layer1,
            self.backbone.layer2,
            self.backbone.layer3,
        ]
        for module in frozen:
            for param in module.parameters():
                param.requires_grad = False

        # Remove the ImageNet classifier; backbone now outputs (batch, 2048).
        self.backbone.fc = nn.Identity()

        self.head = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))

    def unfreeze_all(self) -> None:
        """Make every parameter trainable (for full fine-tuning)."""
        for param in self.parameters():
            param.requires_grad = True


if __name__ == "__main__":
    model = MRNetClassifier(pretrained=False)
    out = model(torch.randn(2, 3, 224, 224))
    print("Output shape:", out.shape)  # expect torch.Size([2, 1])