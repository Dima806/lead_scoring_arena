"""Reliability of the conversion probabilities.

A score that will be multiplied by value must be calibrated, not merely well
ranked: if predicted probabilities are systematically off, the expected-value
ranking inherits the error. Reported on pursued leads (where labels exist).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss


def reliability_curve(
    y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10
) -> dict[str, np.ndarray]:
    """Equal-width bins: mean predicted prob vs observed frequency, with counts."""

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p_pred, bins) - 1, 0, n_bins - 1)
    mean_pred = np.full(n_bins, np.nan)
    obs_freq = np.full(n_bins, np.nan)
    counts = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        sel = idx == b
        counts[b] = int(sel.sum())
        if counts[b] > 0:
            mean_pred[b] = p_pred[sel].mean()
            obs_freq[b] = y_true[sel].mean()
    return {"mean_pred": mean_pred, "obs_freq": obs_freq, "counts": counts}


def calibration_metrics(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> dict:
    """Brier score and expected calibration error (count-weighted)."""

    rc = reliability_curve(y_true, p_pred, n_bins)
    counts = rc["counts"].astype(float)
    gap = np.abs(rc["mean_pred"] - rc["obs_freq"])
    valid = counts > 0
    ece = (
        float(np.sum(counts[valid] * gap[valid]) / counts.sum()) if counts.sum() else float("nan")
    )
    return {
        "brier": float(brier_score_loss(y_true, p_pred)),
        "ece": ece,
        "base_rate": float(np.mean(y_true)),
        "mean_pred": float(np.mean(p_pred)),
    }


__all__ = ["calibration_metrics", "reliability_curve"]
