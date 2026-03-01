"""
Training loop: train/val/test split, early stopping, ROC-AUC, checkpointing (model + optimizer).
Mixed precision allowed for ML only (rules.md). Saves full model + optimizer state (rules.md).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
    confusion_matrix,
    average_precision_score,
)

logger = logging.getLogger(__name__)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    criterion: nn.Module,
) -> float:
    model.train()
    total_loss = 0.0
    n = 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X.size(0)
        n += X.size(0)
    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> tuple[float, float, Optional[float], dict]:
    """
    Returns (loss, accuracy, roc_auc, extras).
    extras: precision_recall_curve arrays, confusion_matrix.
    """
    model.eval()
    total_loss = 0.0
    all_logits, all_y = [], []
    n = 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        loss = criterion(logits, y)
        total_loss += loss.item() * X.size(0)
        n += X.size(0)
        all_logits.append(logits.cpu())
        all_y.append(y.cpu())
    logits = torch.cat(all_logits, dim=0)
    y_true = torch.cat(all_y, dim=0)
    probs = torch.softmax(logits, dim=-1)[:, 1].numpy()
    y_np = y_true.numpy()
    loss = total_loss / max(n, 1)
    pred = logits.argmax(dim=-1)
    acc = (pred == y_true).float().mean().item()
    try:
        roc_auc = roc_auc_score(y_np, probs)
    except Exception:
        roc_auc = None
    prec, rec, _ = precision_recall_curve(y_np, probs)
    cm = confusion_matrix(y_np, pred.numpy())
    extras = {"precision": prec.tolist(), "recall": rec.tolist(), "confusion_matrix": cm.tolist()}
    return loss, acc, roc_auc, extras


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    n_epochs: int,
    checkpoint_dir: Path | str,
    early_stopping_patience: int = 10,
    use_amp: bool = False,
) -> dict:
    """
    Train with early stopping on validation ROC-AUC (or loss if ROC-AUC not available).
    Saves full model + optimizer state to checkpoint_dir (rules.md).
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda") if use_amp and device.type == "cuda" else None
    best_metric = -1.0
    best_epoch = 0
    patience = 0
    history = []
    for epoch in range(n_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device, criterion)
        val_loss, val_acc, val_auc, val_extras = evaluate(model, val_loader, device, criterion)
        metric = val_auc if val_auc is not None else -val_loss
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_roc_auc": val_auc,
        })
        logger.info(
            f"Epoch {epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_roc_auc={val_auc}"
        )
        if metric > best_metric:
            best_metric = metric
            best_epoch = epoch
            patience = 0
            state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_roc_auc": val_auc,
                "val_loss": val_loss,
            }
            torch.save(state, checkpoint_dir / "best.pt")
            with open(checkpoint_dir / "val_metrics.json", "w") as f:
                json.dump({"roc_auc": val_auc, "confusion_matrix": val_extras["confusion_matrix"]}, f, indent=2)
        else:
            patience += 1
        if patience >= early_stopping_patience:
            logger.info(f"Early stopping at epoch {epoch}")
            break
    with open(checkpoint_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    return {"best_epoch": best_epoch, "best_metric": best_metric, "history": history}
