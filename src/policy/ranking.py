"""Capacity-constrained prioritization: given scores and a budget K, who to work."""

from __future__ import annotations

import numpy as np


def rank_order(scores: np.ndarray) -> np.ndarray:
    """Indices that sort leads by score, best first. Stable for reproducibility."""

    return np.argsort(-scores, kind="stable")


def top_k_mask(scores: np.ndarray, k: int) -> np.ndarray:
    """Boolean mask selecting the top-K leads by score (the ones the team works)."""

    k = int(min(max(k, 0), len(scores)))
    mask = np.zeros(len(scores), dtype=bool)
    if k > 0:
        mask[rank_order(scores)[:k]] = True
    return mask


__all__ = ["rank_order", "top_k_mask"]
