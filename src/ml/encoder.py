"""
Phase-space encoder (architecture.mdc).

Input: (x, y, z, vx, vy, vz) — units kpc, km/s (documented).
Output: 256-D embedding.
Architecture: MLP + attention or Transformer for tabular.
"""

from __future__ import annotations

import torch
import torch.nn as nn

INPUT_DIM = 6
DEFAULT_EMBEDDING_DIM = 256


class PhaseSpaceEncoder(nn.Module):
    """
    Encode 6-D phase-space (x,y,z,vx,vy,vz) to embedding_dim-D vector.
    Input units: kpc, km/s (normalized in dataset). Output: unitless embedding.
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        hidden_dim: int = 512,
        n_layers: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        layers = []
        d = input_dim
        for _ in range(n_layers - 1):
            layers.extend([
                nn.Linear(d, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            d = hidden_dim
        layers.append(nn.Linear(d, embedding_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, 6) or (batch, n_particles, 6). If 2D, single particle per sample.
        Returns: (batch, embedding_dim).
        """
        if x.dim() == 2:
            return self.mlp(x)
        B, N, _ = x.shape
        flat = x.view(B * N, self.input_dim)
        emb = self.mlp(flat)
        return emb.view(B, N, self.embedding_dim).mean(dim=1)
