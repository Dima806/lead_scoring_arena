"""The synthetic funnel generator.

Each module builds one stage and returns a tidy DataFrame; ``funnel.build_funnel``
orchestrates them into a set of linked tables. Everything is driven by a seeded
``numpy`` Generator and the project ``Config`` — no global RNG, no magic numbers.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from numpy.random import Generator


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _as_weight(value: Any, attr: str) -> float:
    return float(getattr(value, attr, value))


def weighted_levels(
    levels: Mapping[str, object], attr: str = "weight"
) -> tuple[list[str], np.ndarray]:
    """Return (names, normalised-probabilities) for a dict of config levels.

    Works for plain ``{name: weight}`` dicts and for dicts of pydantic models
    that expose a ``weight`` attribute.
    """

    names = list(levels.keys())
    weights = np.array([_as_weight(v, attr) for v in levels.values()], dtype=float)
    return names, weights / weights.sum()


def sample_levels(rng: Generator, levels: Mapping[str, object], n: int) -> np.ndarray:
    names, probs = weighted_levels(levels)
    idx = rng.choice(len(names), size=n, p=probs)
    return np.array(names, dtype=object)[idx]


def offset_map(levels: Mapping[str, object], attr: str) -> dict[str, float]:
    return {name: float(getattr(lvl, attr)) for name, lvl in levels.items()}


def map_values(keys: np.ndarray, mapping: Mapping[str, float]) -> np.ndarray:
    return np.array([mapping[k] for k in keys], dtype=float)


def to_frame(records: dict[str, np.ndarray], columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(records)[columns]


__all__ = [
    "map_values",
    "offset_map",
    "sample_levels",
    "sigmoid",
    "to_frame",
    "weighted_levels",
]
