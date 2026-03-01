#!/usr/bin/env python3
"""
Train subhalo detector: load config, build datasets from snapshots, train with early stopping,
log ROC-AUC, save full model + optimizer state.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.data.config import load_config
from src.data.datasets import build_datasets_from_snapshots
from src.ml.encoder import PhaseSpaceEncoder
from src.ml.detector import SubhaloDetector
from src.ml.training import train, evaluate

logging.basicConfig(level=logging.INFO)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base_config.yaml", help="Path to YAML config")
    parser.add_argument("--snapshots", default="output/snapshots", help="Directory with clean.npz, perturbed.npz")
    parser.add_argument("--checkpoint-dir", default="output/checkpoints", help="Save checkpoints here")
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    train_ds, val_ds, test_ds, (mean, std) = build_datasets_from_snapshots(
        args.snapshots,
        val_frac=0.15,
        test_frac=0.15,
        seed=cfg.seed,
    )
    batch_size = args.batch_size or cfg.batch_size
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=batch_size)

    encoder = PhaseSpaceEncoder(
        input_dim=6,
        embedding_dim=cfg.embedding_dim,
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.layers,
    )
    model = SubhaloDetector(encoder, hidden_dim=cfg.embedding_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    n_epochs = args.epochs or cfg.epochs

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    # Save normalization for inference (reproducibility)
    import numpy as np
    np.savez(checkpoint_dir / "normalization.npz", mean=mean, std=std)
    with open(checkpoint_dir / "config_hash.txt", "w") as f:
        f.write(cfg.config_hash())

    train(
        model,
        train_loader,
        val_loader,
        optimizer,
        device,
        n_epochs=n_epochs,
        checkpoint_dir=checkpoint_dir,
        early_stopping_patience=args.patience,
        use_amp=(device.type == "cuda"),
    )

    # Final test evaluation
    model.load_state_dict(torch.load(checkpoint_dir / "best.pt", map_location=device)["model_state_dict"])
    criterion = torch.nn.CrossEntropyLoss()
    test_loss, test_acc, test_auc, test_extras = evaluate(model, test_loader, device, criterion)
    print(f"Test loss={test_loss:.4f} acc={test_acc:.4f} ROC-AUC={test_auc}")
    print("Confusion matrix:", test_extras["confusion_matrix"])


if __name__ == "__main__":
    main()
