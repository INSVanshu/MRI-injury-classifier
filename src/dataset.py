"""PyTorch Dataset for the Stanford MRNet knee MRI data (best slice per exam)."""

import csv
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class MRNetDataset(Dataset):
    """Loads one MRI exam, picks its highest-variance slice, returns a 3-channel tensor."""

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        plane: str = "sagittal",
        label_type: str = "acl",
        transform: Optional[Callable] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.image_dir = self.data_dir / split / plane
        self.transform = transform

        csv_path = self.data_dir / f"{split}-{label_type}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Label file not found: {csv_path}")

        self.ids: list[int] = []
        self.labels: list[float] = []
        with open(csv_path, newline="") as f:  # no header row
            for row in csv.reader(f):
                if row:
                    self.ids.append(int(row[0]))
                    self.labels.append(float(row[1]))

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, float]:
        path = self.image_dir / f"{self.ids[idx]:04d}.npy"
        if not path.exists():
            raise FileNotFoundError(f"Volume not found: {path}")

        volume = np.load(path).astype(np.float32)  # (slices, H, W)

        # z-score normalise the whole volume
        std = volume.std()
        volume = (volume - volume.mean()) / std if std > 0 else volume - volume.mean()

        # pick the slice with the highest variance
        best = int(np.argmax(volume.reshape(volume.shape[0], -1).var(axis=1)))
        slice_2d = volume[best]

        # scale to uint8, then repeat to 3 channels for ResNet
        lo, hi = slice_2d.min(), slice_2d.max()
        if hi == lo:
            slice_u8 = np.zeros_like(slice_2d, dtype=np.uint8)
        else:
            slice_u8 = ((slice_2d - lo) / (hi - lo) * 255).astype(np.uint8)
        rgb = np.stack([slice_u8] * 3, axis=0)  # (3, H, W)

        tensor = torch.from_numpy(rgb).float() / 255.0
        if self.transform is not None:
            tensor = self.transform(tensor)
        return tensor, self.labels[idx]

    def get_pos_weight(self) -> float:
        """n_neg / n_pos, for BCEWithLogitsLoss(pos_weight=...)."""
        n_pos = sum(1 for y in self.labels if y == 1.0)
        n_neg = len(self.labels) - n_pos
        return float(n_neg / n_pos) if n_pos > 0 else 1.0