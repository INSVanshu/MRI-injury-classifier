import numpy as np
from src.dataset import MRNetDataset


def make_dummy(root):
    (root / "train" / "sagittal").mkdir(parents=True)
    (root / "train-acl.csv").write_text("0,1\n1,0\n2,0\n")
    for i in range(3):
        np.save(root / "train" / "sagittal" / f"{i:04d}.npy",
                np.random.rand(5, 256, 256).astype(np.float32))


def test_dataset(tmp_path):
    make_dummy(tmp_path)
    ds = MRNetDataset(str(tmp_path), "train", "sagittal", "acl")
    assert len(ds) == 3
    x, y = ds[0]
    assert x.shape == (3, 256, 256)
    assert y == 1.0
    assert ds.get_pos_weight() == 2.0