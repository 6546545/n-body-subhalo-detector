#!/usr/bin/env python3
"""Run validation protocol Steps 2 and 3: ML validation and null test."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.data.config import load_config
from src.data.datasets import build_datasets_from_snapshots, load_snapshot_dir, PhaseSpaceDataset
from src.validation.ml_validation import load_detector, step2_ml_validation, step3_null_test


def main():
    cfg = load_config("configs/base_config.yaml")
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    _, _, test_ds, (mean, std) = build_datasets_from_snapshots(
        "output/snapshots", val_frac=0.15, test_frac=0.15, seed=cfg.seed,
    )
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=256)
    # Null test: use only clean (label 0) samples
    X, y = load_snapshot_dir("output/snapshots")
    X_clean = X[y == 0]
    y_clean = y[y == 0]
    if len(X_clean) == 0:
        clean_loader = torch.utils.data.DataLoader(test_ds, batch_size=256)
    else:
        clean_ds = PhaseSpaceDataset(X_clean, y_clean, normalize=True, mean_std=(mean, std))
        clean_loader = torch.utils.data.DataLoader(clean_ds, batch_size=256)

    model = load_detector(
        "output/checkpoints",
        device,
        embedding_dim=cfg.embedding_dim,
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.layers,
    )
    step2 = step2_ml_validation(model, test_loader, device, min_roc_auc=0.8)
    print("Step 2 (ML validation):", step2)
    step3 = step3_null_test(model, clean_loader, device, anomaly_threshold=cfg.anomaly_threshold)
    print("Step 3 (Null test):", step3)
    ok = step2["step2_pass"] and step3["step3_pass"]
    print("Steps 2+3 PASS:", ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
