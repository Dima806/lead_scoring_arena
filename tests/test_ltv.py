"""The lifetime-value model recovers the ranking of true value — the term the
standard conversion-only approach leaves out."""

from __future__ import annotations

from scipy.stats import spearmanr


def test_ltv_recovers_true_ranking(arena):
    rho = spearmanr(arena.ltv_hat, arena.test["true_ltv"]).statistic
    assert rho > 0.55, f"LTV model barely recovers the true value ranking: {rho:.3f}"


def test_ltv_predictions_are_positive(arena):
    assert (arena.ltv_hat > 0).all()
