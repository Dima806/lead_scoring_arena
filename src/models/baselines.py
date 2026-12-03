"""Baseline ranking scores for the arena.

Each returns a score per lead; higher = worked sooner. The arena ranks leads by
each score under a capacity limit and measures the realized value captured.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def random_score(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.random(n)


def probability_score(p_convert: np.ndarray) -> np.ndarray:
    """The standard, and flawed, objective: rank by likelihood of a yes."""

    return p_convert


def ltv_score(ltv_conditional: np.ndarray) -> np.ndarray:
    """Rank by predicted value ignoring how likely the lead is to convert."""

    return ltv_conditional


def bant_score(frame: pd.DataFrame) -> np.ndarray:
    """A rule-based score: the BANT qualification score."""

    return frame["qualification_score"].to_numpy()


__all__ = ["bant_score", "ltv_score", "probability_score", "random_score"]
