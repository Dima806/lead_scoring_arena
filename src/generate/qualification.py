"""Lead qualification (BANT) and rejection — the source of SELECTION BIAS.

Budget / Authority / Need / Timeline are scored from what a rep can observe, and
leads below the threshold are rejected and receive no further contact and no
conversion outcome. Because authority (seniority) and need (engagement) drive
both the BANT score and the true propensity, the *pursued* sample is biased
toward higher true propensity: training only on pursued leads overstates things.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from ..schema import QUALIFICATION_COLUMNS
from . import map_values, sigmoid


def generate_qualification(
    rng: np.random.Generator, cfg: Config, prospects: pd.DataFrame
) -> pd.DataFrame:
    n = len(prospects)
    size_index = map_values(
        prospects["company_size_band"].to_numpy(),
        {k: v.size_index for k, v in cfg.company_size_bands.items()},
    )
    seniority_index = map_values(
        prospects["seniority"].to_numpy(),
        {k: v.seniority_index for k, v in cfg.seniorities.items()},
    )
    engagement = prospects["engagement_score"].to_numpy()

    budget = sigmoid(-0.6 + 0.9 * size_index + rng.normal(0, 0.6, n))
    authority = sigmoid(-1.0 + 0.85 * seniority_index + rng.normal(0, 0.5, n))
    need = sigmoid(-0.8 + 2.2 * engagement + rng.normal(0, 0.5, n))
    timeline = sigmoid(-0.4 + 1.3 * engagement + rng.normal(0, 0.7, n))

    q = cfg.qualification
    score = (
        q.w_budget * budget + q.w_authority * authority + q.w_need * need + q.w_timeline * timeline
    )
    qualified = score >= q.reject_below
    recycle = (~qualified) & (score >= q.reject_below - q.recycle_band)

    components = np.vstack([budget, authority, need, timeline])
    names = np.array(["budget", "authority", "need", "timeline"])
    weakest = names[components.argmin(axis=0)]
    disqual_reason = np.where(qualified, None, np.char.add("weak_", weakest.astype(str)))

    frame = pd.DataFrame(
        {
            "lead_id": prospects["lead_id"].to_numpy(),
            "bant_budget": np.round(budget, 4),
            "bant_authority": np.round(authority, 4),
            "bant_need": np.round(need, 4),
            "bant_timeline": np.round(timeline, 4),
            "qualification_score": np.round(score, 4),
            "qualified": qualified,
            "disqual_reason": disqual_reason,
            "recycle": recycle,
        }
    )
    return frame[QUALIFICATION_COLUMNS]


__all__ = ["generate_qualification"]
