"""Evaluate a trained checkpoint on the MRNet validation set.

Example: python -m src.evaluate --label acl --plane sagittal
Outputs (in reports/): ROC curve PNG, confusion matrix PNG, metrics.csv
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from src.dataset import MRNetDataset
from src.model import MRNetClassifier
from src.transforms import val_transforms


def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Return (probabilities, labels) for every exam in the loader."""
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for images, y in loader:
            logits = model(images.to(device))
            probs.append(torch.sigmoid(logits).cpu().numpy().ravel())
            labels.append(y.numpy().ravel())
    return np.concatenate(probs), np.concatenate(labels).astype(int)


def bootstrap_auc_ci(labels, probs, n_boot: int = 1000, seed: int = 42):
    """95% bootstrap confidence interval for ROC-AUC."""
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(labels), len(labels))
        if len(np.unique(labels[idx])) < 2:  # need both classes to compute AUC
            continue
        aucs.append(roc_auc_score(labels[idx], probs[idx]))
    low, high = np.percentile(aucs, [2.5, 97.5])
    return float(low), float(high)


def compute_metrics(labels, probs, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()

    def safe(a, b):
        return float(a / b) if b else float("nan")

    precision = safe(tp, tp + fp)
    sensitivity = safe(tp, tp + fn)
    f1 = safe(2 * precision * sensitivity, precision + sensitivity)
    low, high = bootstrap_auc_ci(labels, probs)
    return {
        "sensitivity": sensitivity,
        "specificity": safe(tn, tn + fp),
        "precision": precision,
        "f1": f1,
        "auc": float(roc_auc_score(labels, probs)),
        "auc_ci_low": low,
        "auc_ci_high": high,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def save_roc(labels, probs, auc, path: Path, title: str) -> None:
    fpr, tpr, _ = roc_curve(labels, probs)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False positive rate (1 - specificity)")
    plt.ylabel("True positive rate (sensitivity)")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_confusion(m: dict, path: Path, title: str) -> None:
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    plt.figure(figsize=(4, 4))
    plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=14)
    plt.xticks([0, 1], ["Pred neg", "Pred pos"])
    plt.yticks([0, 1], ["True neg", "True pos"])
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True, choices=["abnormal", "acl", "meniscus"])
    p.add_argument("--plane", required=True, choices=["axial", "coronal", "sagittal"])
    p.add_argument("--data-dir", default="data/raw")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path("models") / f"best_{args.label}_{args.plane}.pth"
    ckpt = torch.load(ckpt_path, map_location=device)

    model = MRNetClassifier(pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])

    ds = MRNetDataset(args.data_dir, "valid", args.plane, args.label, val_transforms)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    probs, labels = predict(model, loader, device)
    m = compute_metrics(labels, probs, args.threshold)

    out = Path("reports")
    out.mkdir(exist_ok=True)
    tag = f"{args.label}_{args.plane}"
    title = f"{args.label} ({args.plane})"
    save_roc(labels, probs, m["auc"], out / f"roc_{tag}.png", title)
    save_confusion(m, out / f"confusion_{tag}.png", title)

    # One row per (label, plane); re-running replaces that row.
    row = pd.DataFrame([{"label": args.label, "plane": args.plane, "n": len(labels), **m}])
    csv_path = out / "metrics.csv"
    if csv_path.exists():
        old = pd.read_csv(csv_path)
        old = old[~((old["label"] == args.label) & (old["plane"] == args.plane))]
        row = pd.concat([old, row], ignore_index=True)
    row.to_csv(csv_path, index=False)

    print(f"{title}: AUC {m['auc']:.3f} (95% CI {m['auc_ci_low']:.3f}-{m['auc_ci_high']:.3f}), "
          f"sens {m['sensitivity']:.3f}, spec {m['specificity']:.3f}, "
          f"precision {m['precision']:.3f}, F1 {m['f1']:.3f}")
    print("Saved to reports/")


if __name__ == "__main__":
    main()