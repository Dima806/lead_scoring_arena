"""Prospect / lead master records + the two PLANTED latent truths.

This is the heart of the arena. Each lead draws firmographics, persona, and an
acquisition source; from those observable attributes we build two latent truths:

* ``true_propensity`` — P(convert) when worked at the standard contact level.
* ``true_ltv``        — expected realized lifetime value (heavy-tailed, lognormal).

They are deliberately MISALIGNED: company size pushes LTV up but propensity down,
so the easy wins are cheap and the valuable accounts are hard. A latent apparent
``promise`` (built from what a rep can see) drives qualification and contact
allocation downstream — the source of selection bias and treatment confounding.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from ..schema import PROSPECT_COLUMNS
from . import map_values, offset_map, sample_levels, sigmoid

_JOB_TITLES = {
    "ic": ["Analyst", "Specialist", "Engineer", "Coordinator"],
    "manager": ["Manager", "Team Lead", "Senior Manager"],
    "director": ["Director", "Head of"],
    "vp": ["VP", "Senior VP"],
    "cxo": ["CTO", "CFO", "COO", "CEO"],
}


def generate_prospects(rng: np.random.Generator, cfg: Config) -> pd.DataFrame:
    n = cfg.n_prospects

    industry = sample_levels(rng, cfg.industries, n)
    size_band = sample_levels(rng, cfg.company_size_bands, n)
    region = sample_levels(rng, cfg.regions, n)
    seniority = sample_levels(rng, cfg.seniorities, n)
    department = sample_levels(rng, cfg.departments, n)
    source = sample_levels(rng, cfg.sources, n)

    size_index = map_values(
        size_band, {k: v.size_index for k, v in cfg.company_size_bands.items()}
    )
    seniority_index = map_values(
        seniority, {k: v.seniority_index for k, v in cfg.seniorities.items()}
    )
    revenue_band = np.array(
        [cfg.company_size_bands[b].revenue_band for b in size_band], dtype=object
    )
    channel = np.array([cfg.sources[s].channel for s in source], dtype=object)

    # engagement: Beta centred on the source's mean engagement.
    eng_mean = map_values(source, {k: v.engagement_mean for k, v in cfg.sources.items()})
    conc = 6.0
    engagement = rng.beta(eng_mean * conc, (1 - eng_mean) * conc)

    ind_prop = map_values(industry, offset_map(cfg.industries, "prop_offset"))
    ind_ltv = map_values(industry, offset_map(cfg.industries, "ltv_offset"))
    reg_prop = map_values(region, offset_map(cfg.regions, "prop_offset"))
    reg_ltv = map_values(region, offset_map(cfg.regions, "ltv_offset"))
    src_prop = map_values(source, offset_map(cfg.sources, "prop_offset"))
    src_ltv = map_values(source, offset_map(cfg.sources, "ltv_offset"))

    # --- latent truth: conversion propensity ---------------------------------
    pc = cfg.propensity
    lp_prop = (
        pc.base_logit
        + pc.size_coef * size_index
        + pc.seniority_coef * seniority_index
        + pc.engagement_coef * engagement
        + ind_prop
        + reg_prop
        + src_prop
        + rng.normal(0.0, pc.noise_sigma, n)
    )
    true_propensity = sigmoid(lp_prop)

    # --- latent truth: lifetime value ----------------------------------------
    lc = cfg.ltv
    log_ltv = (
        lc.base_log
        + lc.size_coef * size_index
        + lc.seniority_coef * seniority_index
        + ind_ltv
        + reg_ltv
        + src_ltv
        + rng.normal(0.0, lc.noise_sigma, n)
    )
    true_ltv = np.exp(log_ltv)

    # --- apparent promise (what the rep sees; not a feature) -----------------
    mc = cfg.promise
    promise = sigmoid(
        mc.base
        + mc.seniority_coef * seniority_index
        + mc.engagement_coef * engagement
        + mc.size_coef * size_index
        + rng.normal(0.0, mc.noise_sigma, n)
    )

    job_title = np.array(
        [rng.choice(_JOB_TITLES[s]) for s in seniority],
        dtype=object,
    )

    start = np.datetime64(cfg.start_date)
    created = start + rng.integers(0, 365, n).astype("timedelta64[D]")
    created_date = pd.to_datetime(created).date

    frame = pd.DataFrame(
        {
            "lead_id": np.arange(1, n + 1, dtype=np.int64),
            "created_date": created_date,
            "industry": industry,
            "company_size_band": size_band,
            "annual_revenue_band": revenue_band,
            "region": region,
            "job_title": job_title,
            "seniority": seniority,
            "department": department,
            "source": source,
            "channel": channel,
            "consent_email": rng.random(n) < 0.92,
            "consent_call": rng.random(n) < 0.78,
            "engagement_score": np.round(engagement, 4),
            "true_propensity": np.round(true_propensity, 6),
            "true_ltv": np.round(true_ltv, 2),
            "promise": np.round(promise, 6),
        }
    )
    return frame[PROSPECT_COLUMNS]


__all__ = ["generate_prospects"]
