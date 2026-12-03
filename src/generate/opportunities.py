"""CRM opportunities for qualified leads — the familiar pipeline view.

Qualified leads enter the pipeline and move through stages (MQL -> SQL ->
Opportunity -> Proposal -> Closed Won/Lost). Converted leads close won; the rest
drop somewhere along the way. Enterprise deals dwell longer, giving realistic
time-to-close dynamics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from ..schema import OPPORTUNITY_COLUMNS

_STAGE_PROB = {
    "MQL": 0.05,
    "SQL": 0.15,
    "Opportunity": 0.35,
    "Proposal": 0.60,
    "Closed Won": 1.0,
    "Closed Lost": 0.0,
}
_LOST_STAGES = np.array(["MQL", "SQL", "Opportunity", "Proposal", "Closed Lost"])
_LOST_WEIGHTS = np.array([0.30, 0.28, 0.22, 0.12, 0.08])
_N_REPS = 25


def generate_opportunities(
    rng: np.random.Generator,
    cfg: Config,
    prospects: pd.DataFrame,
    qualification: pd.DataFrame,
    conversion: pd.DataFrame,
) -> pd.DataFrame:
    qualified = qualification["qualified"].to_numpy()
    merged = prospects[["lead_id", "company_size_band", "true_ltv", "created_date"]].copy()
    merged = merged[qualified].reset_index(drop=True)
    conv = conversion.set_index("lead_id")
    won = conv.loc[merged["lead_id"], "converted"].to_numpy()
    m = len(merged)
    if m == 0:
        return pd.DataFrame({c: [] for c in OPPORTUNITY_COLUMNS})

    stage = np.where(
        won,
        "Closed Won",
        rng.choice(_LOST_STAGES, size=m, p=_LOST_WEIGHTS / _LOST_WEIGHTS.sum()),
    )
    stage_probability = np.array([_STAGE_PROB[s] for s in stage])

    amount = np.round(
        merged["true_ltv"].to_numpy()
        * cfg.opportunities.first_contract_fraction
        * rng.lognormal(0, 0.25, m),
        2,
    )

    is_enterprise = (merged["company_size_band"] == "enterprise").to_numpy()
    base_cycle = np.where(
        is_enterprise, cfg.opportunities.enterprise_cycle_days, cfg.opportunities.smb_cycle_days
    )
    cycle = (base_cycle + rng.integers(-15, 45, m)).clip(5)

    created = pd.to_datetime(merged["created_date"]).to_numpy()
    closed = np.isin(stage, ["Closed Won", "Closed Lost"])
    close_dt = pd.to_datetime(created + cycle.astype("timedelta64[D]"))
    close_date = np.where(closed, close_dt.date, None)

    frame = pd.DataFrame(
        {
            "opportunity_id": np.arange(1, m + 1, dtype=np.int64),
            "lead_id": merged["lead_id"].to_numpy(),
            "owner_rep_id": rng.integers(1, _N_REPS + 1, m),
            "stage": stage,
            "amount": amount,
            "stage_probability": stage_probability,
            "created_date": pd.to_datetime(merged["created_date"]).dt.date.to_numpy(),
            "close_date": close_date,
            "is_won": won,
        }
    )
    return frame[OPPORTUNITY_COLUMNS]


__all__ = ["generate_opportunities"]
