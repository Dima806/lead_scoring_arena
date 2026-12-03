"""The conversion classifier recovers the ranking of true propensity and is
well calibrated — the two things a probability score must get right before it is
multiplied by value."""

from __future__ import annotations

from scipy.stats import spearmanr

from src.evaluation.calibration import calibration_metrics


def test_propensity_recovers_true_ranking(arena):
    rho = spearmanr(arena.p_hat, arena.test["true_propensity"]).statistic
    assert rho > 0.40, f"propensity model barely recovers the true ranking: {rho:.3f}"


def test_propensity_is_calibrated(arena):
    test = arena.test
    pursued = test["pursued"].to_numpy()
    y = test.loc[pursued, "converted"].astype(int).to_numpy()
    cm = calibration_metrics(y, arena.p_hat[pursued])
    assert cm["ece"] < 0.08, f"expected-calibration-error too high: {cm['ece']:.3f}"


def test_predictions_are_probabilities(arena):
    assert (arena.p_hat >= 0).all() and (arena.p_hat <= 1).all()
