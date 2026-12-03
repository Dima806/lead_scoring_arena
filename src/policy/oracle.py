"""The planted-truth oracle — the ceiling every policy is measured against.

The oracle knows each lead's true propensity and true LTV, so it ranks by the
true expected value of working the lead. No real model can beat it; the arena
asks how close the expected-value policy gets and how far probability ranking
falls short.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import EconomicsCfg


def true_value(frame: pd.DataFrame, econ: EconomicsCfg) -> np.ndarray:
    """Expected value of working each lead, computed from the planted truths."""

    p = frame["true_propensity"].to_numpy()
    ltv = frame["true_ltv"].to_numpy()
    return p * ltv * econ.margin - econ.contact_cost


def oracle_score(frame: pd.DataFrame, econ: EconomicsCfg) -> np.ndarray:
    return true_value(frame, econ)


__all__ = ["oracle_score", "true_value"]
