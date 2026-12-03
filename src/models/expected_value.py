"""The decision score: expected value of working a lead.

    EV = P(convert) * E[LTV | convert] * margin - contact_cost

This is the quantity a capacity-constrained team should rank by. It reduces to
ranking by probability only when value (and cost) are constant across leads —
which, with a heavy-tailed LTV, they never are.
"""

from __future__ import annotations

import numpy as np

from ..config import EconomicsCfg


def expected_value(
    p_convert: np.ndarray,
    ltv_conditional: np.ndarray,
    margin: float,
    contact_cost: float,
) -> np.ndarray:
    return p_convert * ltv_conditional * margin - contact_cost


def expected_value_from_cfg(
    p_convert: np.ndarray, ltv_conditional: np.ndarray, econ: EconomicsCfg
) -> np.ndarray:
    return expected_value(p_convert, ltv_conditional, econ.margin, econ.contact_cost)


__all__ = ["expected_value", "expected_value_from_cfg"]
