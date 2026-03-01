"""
Subhalo detector (architecture.mdc).

Consumes encoder embeddings; binary classifier (perturbed vs non-perturbed).
Output: anomaly score or class logits.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from .encoder import PhaseSpaceEncoder, DEFAULT_EMBEDDING_DIM


class SubhaloDetector(nn.Module):
    """
    Binary classifier: 0 = clean halo, 1 = subhalo-perturbed.
    Input: phase-space (batch, 6) or embeddings (batch, embedding_dim).
    Output: logits (batch, 2), anomaly score = P(1) in [0, 1].
    """

    def __init__(
        self,
        encoder: PhaseSpaceEncoder,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = encoder
        emb_dim = encoder.embedding_dim
        self.classifier = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, 6) phase-space. Returns logits (batch, 2)."""
        z = self.encoder(x)
        return self.classifier(z)

    def anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """Returns P(perturbed) in [0, 1]."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=-1)[:, 1]

    def forward_from_embedding(self, z: torch.Tensor) -> torch.Tensor:
        """When encoder is frozen (inference). z: (batch, embedding_dim)."""
        return self.classifier(z)

    def anomaly_score_from_embedding(self, z: torch.Tensor) -> torch.Tensor:
        logits = self.forward_from_embedding(z)
        return torch.softmax(logits, dim=-1)[:, 1]
