"""The showpiece, asserted: under a contact-capacity limit, ranking by expected
value captures more realized value than ranking by probability — at the headline
capacity and at every capacity — while never beating the oracle ceiling."""

from __future__ import annotations

import numpy as np


def test_ev_beats_probability_at_headline(arena):
    s = arena.summary_at()
    ev = s.loc[s["policy"] == "expected_value", "captured_value"].iloc[0]
    prob = s.loc[s["policy"] == "probability", "captured_value"].iloc[0]
    assert ev > prob, f"EV={ev:.0f} did not beat probability={prob:.0f} at headline K"


def test_ev_beats_probability_at_every_capacity(arena):
    ev = arena.captured["expected_value"]
    prob = arena.captured["probability"]
    assert np.all(ev >= prob), "probability ranking out-captured EV at some capacity"
    assert np.any(ev > prob)


def test_oracle_is_the_ceiling(arena):
    oracle = arena.captured["oracle"]
    for name, cap in arena.captured.items():
        assert np.all(oracle >= cap - 1e-6), f"{name} exceeded the oracle"


def test_priority_list_reshuffles(arena):
    share = arena.reshuffle_share(decile=0.10)
    assert share > 0.5, f"only {share:.0%} of the prob top-decile moves; expected a big reshuffle"
