"""Ignoring the rejected-lead censoring biases the estimate.

Because qualification is driven by signals that also raise true propensity, the
pursued (labelled) leads are a biased sample: their true propensity is higher
than the population's, and the conversion rate observed on them overstates the
population's conversion propensity.
"""

from __future__ import annotations


def test_pursued_sample_is_biased_upward(tables):
    p = tables["prospects"]
    pursued = tables["conversion"]["pursued"].to_numpy()
    mean_pursued = p.loc[pursued, "true_propensity"].mean()
    mean_all = p["true_propensity"].mean()
    assert mean_pursued > mean_all * 1.08, (
        f"pursued mean {mean_pursued:.3f} is not meaningfully above population {mean_all:.3f}"
    )


def test_observed_rate_overstates_population(tables):
    p = tables["prospects"]
    conv = tables["conversion"]
    observed_rate = conv.loc[conv["pursued"], "converted"].mean()
    population_true = p["true_propensity"].mean()
    assert observed_rate > population_true


def test_some_leads_are_rejected_and_censored(tables):
    conv = tables["conversion"]
    rejected = ~conv["pursued"].to_numpy()
    assert rejected.any(), "no leads were rejected; there is no selection bias to study"
    # rejected leads never convert and never appear in sales
    assert not conv.loc[rejected, "converted"].any()
    rejected_ids = set(conv.loc[rejected, "lead_id"])
    assert rejected_ids.isdisjoint(set(tables["sales"]["lead_id"]))
