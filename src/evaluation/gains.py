"""Cumulative VALUE-gains curves — the right lens for this problem.

A classic gains chart plots cumulative *responses* vs leads worked. Here we plot
cumulative *value* captured vs leads worked, because value, not response count,
is the objective. The oracle curve bends up fastest; a probability curve rises
slowly because it spends early capacity on cheap wins.
"""

from __future__ import annotations

import numpy as np

from ..policy.ranking import rank_order


def gains_curve(true_v: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (fraction_of_leads_worked, fraction_of_total_value_captured).

    Clipped at zero so negative-value leads never count against captured value.
    """

    order = rank_order(scores)
    value = np.clip(true_v[order], 0, None)
    cum = np.cumsum(value)
    total = cum[-1] if cum[-1] > 0 else 1.0
    n = len(true_v)
    x = np.arange(1, n + 1) / n
    return x, cum / total


__all__ = ["gains_curve"]
