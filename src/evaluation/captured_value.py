"""Realized value captured by a ranking policy under a capacity limit.

The true expected value of working a lead (from the planted truths) is the
currency. A policy picks the top-K leads by its own score; the value it captures
is the sum of the true values of exactly those leads. The oracle, ranking by true
value, is the ceiling.
"""

from __future__ import annotations

import numpy as np

from ..policy.ranking import rank_order, top_k_mask


def captured_value(true_v: np.ndarray, scores: np.ndarray, k: int) -> float:
    """True value captured by working the top-K leads chosen by ``scores``."""

    return float(true_v[top_k_mask(scores, k)].sum())


def captured_value_curve(true_v: np.ndarray, scores: np.ndarray, ks: list[int]) -> np.ndarray:
    """Captured value at each capacity K, computed efficiently from one sort."""

    order = rank_order(scores)
    cum = np.cumsum(true_v[order])
    out = np.array([cum[min(k, len(cum)) - 1] if k > 0 else 0.0 for k in ks])
    return out


def fraction_of_oracle(true_v: np.ndarray, scores: np.ndarray, ks: list[int]) -> np.ndarray:
    policy = captured_value_curve(true_v, scores, ks)
    ceiling = captured_value_curve(true_v, true_v, ks)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(ceiling != 0, policy / ceiling, np.nan)
    return frac


__all__ = ["captured_value", "captured_value_curve", "fraction_of_oracle"]
