"""
ML validation (validation_protocol.mdc Steps 2 and 3).

Step 2: ROC-AUC > 0.8 on simulated test data; precision-recall curve; confusion matrix.
Step 3: Null test — run detector on pure halo; confirm anomaly rate matches FPR expectation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, precision_recall_curve, confusion_matrix

from src.ml.encoder import PhaseSpaceEncoder
from src.ml.detector import SubhaloDetector


def load_detector(
    checkpoint_dir: Path | str,
    device: torch.device,
    embedding_dim: int = 256,
    hidden_dim: int = 512,
    n_layers: int = 6,
) -> SubhaloDetector:
    checkpoint_dir = Path(checkpoint_dir)
    state = torch.load(checkpoint_dir / "best.pt", map_location=device)
    encoder = PhaseSpaceEncoder(
        input_dim=6,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
    )
    model = SubhaloDetector(encoder, hidden_dim=embedding_dim)
    model.load_state_dict(state["model_state_dict"])
    return model.to(device).eval()


def step2_ml_validation(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    min_roc_auc: float = 0.8,
) -> dict:
    """
    Step 2: On simulated test set compute ROC-AUC, precision-recall, confusion matrix.
    Returns dict with pass, roc_auc, precision, recall, confusion_matrix.
    """
    model.eval()
    all_scores, all_y = [], []
    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(device)
            scores = model.anomaly_score(X)
            all_scores.append(scores.cpu().numpy())
            all_y.append(y.numpy())
    scores = np.concatenate(all_scores)
    y_true = np.concatenate(all_y)
    roc_auc = roc_auc_score(y_true, scores) if len(np.unique(y_true)) > 1 else 0.0
    prec, rec, _ = precision_recall_curve(y_true, scores)
    pred = (scores >= 0.5).astype(np.int64)
    cm = confusion_matrix(y_true, pred)
    return {
        "step2_pass": roc_auc >= min_roc_auc,
        "roc_auc": float(roc_auc),
        "precision_recall": {"precision": prec.tolist(), "recall": rec.tolist()},
        "confusion_matrix": cm.tolist(),
    }


def step3_null_test(
    model: torch.nn.Module,
    clean_loader: DataLoader,
    device: torch.device,
    anomaly_threshold: float = 0.95,
    fpr_tolerance: float = 0.1,
) -> dict:
    """
    Step 3: Run detector on pure halo (label 0). Anomaly rate should match 1 - threshold
    as approximate FPR, or we calibrate. Returns pass if observed FPR within tolerance.
    """
    model.eval()
    all_scores = []
    with torch.no_grad():
        for X, _ in clean_loader:
            X = X.to(device)
            scores = model.anomaly_score(X)
            all_scores.append(scores.cpu().numpy())
    scores = np.concatenate(all_scores)
    # Fraction flagged as anomaly (score >= threshold)
    fpr_observed = (scores >= anomaly_threshold).mean()
    # Expected FPR ~ 1 - threshold if scores are well-calibrated
    expected_fpr = 1.0 - anomaly_threshold
    pass_ = abs(fpr_observed - expected_fpr) <= fpr_tolerance or fpr_observed <= expected_fpr + 0.05
    return {
        "step3_pass": bool(pass_),
        "fpr_observed": float(fpr_observed),
        "anomaly_threshold": anomaly_threshold,
    }
