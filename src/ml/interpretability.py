"""
Interpretability (ml_standards.mdc): feature importance, saliency maps, phase-space clustering.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def feature_importance_gradient(
    model: nn.Module,
    x: torch.Tensor,
    target_class: int = 1,
) -> np.ndarray:
    """
    Gradient-based feature importance: |d logit[target] / d x|.
    x: (batch, 6) or (1, 6). Returns (6,) or (batch, 6) importance in input space.
    """
    x = x.detach().requires_grad_(True)
    logits = model(x)
    model.zero_grad()
    logits[:, target_class].sum().backward()
    return x.grad.abs().detach().cpu().numpy()


def saliency_map(
    model: nn.Module,
    x: torch.Tensor,
    target_class: int = 1,
) -> np.ndarray:
    """Saliency as gradient of target logit w.r.t. input. Same as feature_importance_gradient."""
    return feature_importance_gradient(model, x, target_class)


def embedding_clustering_weights(embeddings: np.ndarray) -> np.ndarray:
    """
    Placeholder for phase-space clustering maps: return embeddings for UMAP/t-SNE.
    embeddings: (n, 256). Returns same for downstream visualization.
    """
    return embeddings
