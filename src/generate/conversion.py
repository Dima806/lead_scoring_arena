"""Prospect-to-customer conversion.

A pursued lead converts with a probability equal to its planted true propensity,
adjusted by the diminishing-returns uplift of the contact it actually received
(relative to the standard level baked into the truth). Rejected leads are never
pursued and have no observed outcome — the censoring that biases naive training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from ..schema import CONVERSION_COLUMNS
from . import sigmoid


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def generate_conversion(
    rng: np.random.Generator,
    cfg: Config,
    prospects: pd.DataFrame,
    n_contacts: np.ndarray,
) -> pd.DataFrame:
    true_p = prospects["true_propensity"].to_numpy()
    true_ltv = prospects["true_ltv"].to_numpy()
    created = pd.to_datetime(prospects["created_date"]).to_numpy()
    pursued = n_contacts >= 1

    cc = cfg.contact
    uplift = cc.uplift_coef * (np.log1p(n_contacts) - np.log1p(cc.standard_contacts))
    p_obs = sigmoid(_logit(true_p) + uplift)
    draws = rng.random(len(prospects))
    converted = pursued & (draws < p_obs)

    cycle = rng.integers(20, 200, len(prospects)).astype("timedelta64[D]")
    conv_dt = pd.to_datetime(created + cycle)
    conversion_date = np.where(converted, conv_dt.date, None)

    first_contract = np.where(
        converted,
        np.round(
            true_ltv
            * cfg.opportunities.first_contract_fraction
            * rng.lognormal(0, 0.3, len(prospects)),
            2,
        ),
        0.0,
    )

    frame = pd.DataFrame(
        {
            "lead_id": prospects["lead_id"].to_numpy(),
            "pursued": pursued,
            "n_contacts": n_contacts,
            "converted": converted,
            "conversion_date": conversion_date,
            "first_contract_value": first_contract,
        }
    )
    return frame[CONVERSION_COLUMNS]


__all__ = ["generate_conversion"]
