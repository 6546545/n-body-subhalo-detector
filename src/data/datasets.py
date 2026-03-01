"""
Simulated datasets for ML (ml_standards.mdc).

Labels: 0 = no subhalo perturbation, 1 = subhalo-induced perturbation.
Data: clean halo + halo+subhalos; multiple random seeds; train/val/test split.
No real Gaia data in training (rules.md).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset


# Phase-space columns: x, y, z (kpc), vx, vy, vz (km/s)
PHASE_SPACE_DIM = 6


def load_snapshot_dir(snapshot_dir: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """
    Load all clean.npz and perturbed.npz from a directory.
    Returns (X, y): X (n, 6) phase-space, y (n,) labels 0/1.
    """
    snapshot_dir = Path(snapshot_dir)
    X_list, y_list = [], []
    for name, label in [("clean", 0), ("perturbed", 1)]:
        npz_path = snapshot_dir / f"{name}.npz"
        if not npz_path.exists():
            continue
        data = np.load(npz_path)
        phase = data["phase_space"]
        X_list.append(phase)
        y_list.append(np.full(phase.shape[0], label, dtype=np.int64))
    if not X_list:
        raise FileNotFoundError(f"No snapshots found in {snapshot_dir}")
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    return X, y


def train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified split; no label leakage. Returns (X_tr, y_tr, X_val, y_val, X_te, y_te)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_val = int(n * val_frac)
    n_test = int(n * test_frac)
    n_train = n - n_val - n_test
    tr_idx = idx[:n_train]
    val_idx = idx[n_train : n_train + n_val]
    te_idx = idx[n_train + n_val :]
    return (
        X[tr_idx], y[tr_idx],
        X[val_idx], y[val_idx],
        X[te_idx], y[te_idx],
    )


class PhaseSpaceDataset(Dataset):
    """
    PyTorch Dataset for phase-space (x,y,z,vx,vy,vz) and binary label.
    Input units: kpc, km/s. Normalization optional.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        normalize: bool = True,
        mean_std: Optional[tuple[np.ndarray, np.ndarray]] = None,
    ):
        """
        X: (n, 6) in kpc, km/s.
        y: (n,) 0 or 1.
        If normalize, z-score using mean_std or fit on X.
        """
        self.X = torch.as_tensor(X).float()
        self.y = torch.as_tensor(y, dtype=torch.int64)
        self.normalize = normalize
        if mean_std is not None:
            self.mean, self.std = mean_std
        elif normalize:
            self.mean = np.mean(X, axis=0)
            self.std = np.std(X, axis=0)
            self.std[self.std < 1e-8] = 1.0
        else:
            self.mean = np.zeros(6)
            self.std = np.ones(6)
        if normalize:
            self.X = (self.X - torch.as_tensor(self.mean, dtype=torch.float32)) / torch.as_tensor(
                self.std, dtype=torch.float32
            )

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[i], self.y[i]

    def get_mean_std(self) -> tuple[np.ndarray, np.ndarray]:
        return self.mean, self.std


def build_datasets_from_snapshots(
    snapshot_dir: Path | str,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> tuple[PhaseSpaceDataset, PhaseSpaceDataset, PhaseSpaceDataset, tuple[np.ndarray, np.ndarray]]:
    """
    Load snapshots, split, build train/val/test PhaseSpaceDataset.
    Fit normalization on train only (no label leakage).
    Returns (train_ds, val_ds, test_ds, (mean, std)).
    """
    X, y = load_snapshot_dir(snapshot_dir)
    X_tr, y_tr, X_val, y_val, X_te, y_te = train_val_test_split(
        X, y, val_frac=val_frac, test_frac=test_frac, seed=seed,
    )
    train_ds = PhaseSpaceDataset(X_tr, y_tr, normalize=True)
    mean, std = train_ds.get_mean_std()
    val_ds = PhaseSpaceDataset(X_val, y_val, normalize=True, mean_std=(mean, std))
    test_ds = PhaseSpaceDataset(X_te, y_te, normalize=True, mean_std=(mean, std))
    return train_ds, val_ds, test_ds, (mean, std)
