"""The planted ease-vs-value misalignment holds, and value is heavy-tailed.

This is the engine of the whole project: if ease and value were aligned, ranking
by probability would already rank by value and there would be nothing to teach.
"""

from __future__ import annotations

from scipy.stats import spearmanr


def test_ease_and_value_are_misaligned(tables):
    p = tables["prospects"]
    rho = spearmanr(p["true_propensity"], p["true_ltv"]).statistic
    assert rho < -0.1, f"expected a negative ease-vs-value correlation, got {rho:.3f}"


def test_value_is_heavy_tailed(tables):
    ltv = tables["prospects"]["true_ltv"]
    assert ltv.quantile(0.99) / ltv.median() > 4.0


def test_size_raises_value_but_lowers_ease(tables):
    p = tables["prospects"].groupby("company_size_band")[["true_propensity", "true_ltv"]].mean()
    assert p.loc["enterprise", "true_ltv"] > p.loc["small", "true_ltv"]
    assert p.loc["enterprise", "true_propensity"] < p.loc["small", "true_propensity"]


def test_truths_are_valid_probabilities_and_values(tables):
    p = tables["prospects"]
    assert p["true_propensity"].between(0, 1).all()
    assert (p["true_ltv"] > 0).all()
