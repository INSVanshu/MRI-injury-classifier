"""Train one binary classifier per (label, plane) on MRNet.

Example: python -m src.train --label acl --plane sagittal
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.dataset import MRNetDataset
from src.model import MRNetClassifier
from src.transforms import train_transforms, val_transforms


def compute_metrics(probs: np.ndarray, labels: np.ndarray, loss: float) -> dict:
    """Loss, accuracy, sensitivity, specificity and ROC-AUC from probabilities."""
    preds = (probs >= 0.5).astype(int)
    labels = labels.astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    return {
        "loss": loss,
        "accuracy": (tp + tn) / len(labels),
        "sensitivity": tp / (tp + fn) if (tp + fn) else float("nan"),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "auc": roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else float("nan"),
    }


def run_epoch(model, loader, criterion, device, optimizer=None) -> dict:
    """One pass over the loader. Trains if an optimizer is given, else evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    all_probs, all_labels = [], []

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)  # (B,) -> (B,1)

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            all_probs.append(torch.sigmoid(logits).detach().cpu().numpy().ravel())
            all_labels.append(labels.cpu().numpy().ravel())

    return compute_metrics(
        np.concatenate(all_probs),
        np.concatenate(all_labels),
        total_loss / len(loader.dataset),
    )


def fmt(name: str, m: dict) -> str:
    return (f"{name:5s} loss={m['loss']:.4f} acc={m['accuracy']:.3f} "
            f"sens={m['sensitivity']:.3f} spec={m['specificity']:.3f} auc={m['auc']:.3f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True, choices=["abnormal", "acl", "meniscus"])
    p.add_argument("--plane", required=True, choices=["axial", "coronal", "sagittal"])
    p.add_argument("--data-dir", default="data/raw")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--wandb", action="store_true", help="log metrics to Weights & Biases")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_ds = MRNetDataset(args.data_dir, "train", args.plane, args.label, train_transforms)
    val_ds = MRNetDataset(args.data_dir, "valid", args.plane, args.label, val_transforms)
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_ds, args.batch_size, shuffle=False, num_workers=args.workers)

    model = MRNetClassifier(pretrained=True).to(device)
    pos_weight = torch.tensor([train_ds.get_pos_weight()], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad), lr=1e-4, weight_decay=1e-2
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    if args.wandb:
        import wandb
        wandb.init(project="mri-knee-classifier", name=f"{args.label}_{args.plane}", config=vars(args))

    ckpt_path = Path("models") / f"best_{args.label}_{args.plane}.pth"
    ckpt_path.parent.mkdir(exist_ok=True)
    best_val, bad_epochs = float("inf"), 0

    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, criterion, device, optimizer)
        va = run_epoch(model, val_loader, criterion, device)
        scheduler.step(va["loss"])
        print(f"Epoch {epoch}/{args.epochs}\n  {fmt('train', tr)}\n  {fmt('val', va)}")

        if args.wandb:
            wandb.log({"epoch": epoch,
                       **{f"train/{k}": v for k, v in tr.items()},
                       **{f"val/{k}": v for k, v in va.items()}})

        if va["loss"] < best_val:
            best_val, bad_epochs = va["loss"], 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "val_metrics": va}, ckpt_path)
            print(f"  saved best model -> {ckpt_path}")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    if args.wandb:
        wandb.finish()


if __name__ == "__main__":
    main()