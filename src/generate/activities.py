"""Sales activities — calls, emails, visits, demos. Contact is a TREATMENT.

Only pursued (qualified) leads get worked, and the *amount* of contact is
allocated by apparent ``promise`` — more touches go to leads that look good.
Contact carries a real, diminishing-returns uplift on conversion (applied in
``conversion.py``), so "more calls predict conversion" conflates the effect of
effort with the kind of lead that earned the effort: a confounded treatment,
not a clean feature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from ..schema import ACTIVITY_COLUMNS
from . import weighted_levels

_N_REPS = 25
_DURATION = {"call": (5, 25), "email": (1, 4), "visit": (30, 90), "demo": (20, 60)}


def draw_contact_counts(
    rng: np.random.Generator, cfg: Config, prospects: pd.DataFrame, qualified: np.ndarray
) -> np.ndarray:
    """Number of contacts per lead (0 for rejected), allocated by promise."""

    promise = prospects["promise"].to_numpy()
    lam = cfg.contact.base_lambda + cfg.contact.promise_coef * promise
    counts = rng.poisson(lam)
    counts = np.clip(counts, 1, cfg.contact.max_contacts)
    counts = np.where(qualified, counts, 0)
    return counts.astype(np.int64)


def generate_activities(
    rng: np.random.Generator,
    cfg: Config,
    prospects: pd.DataFrame,
    n_contacts: np.ndarray,
) -> pd.DataFrame:
    lead_ids = prospects["lead_id"].to_numpy()
    created = pd.to_datetime(prospects["created_date"]).to_numpy()
    total = int(n_contacts.sum())

    row_lead = np.repeat(lead_ids, n_contacts)
    row_created = np.repeat(created, n_contacts)

    types, type_probs = weighted_levels(cfg.contact.activity_type_weights)
    atype = rng.choice(types, size=total, p=type_probs)

    low = np.array([_DURATION[t][0] for t in atype])
    high = np.array([_DURATION[t][1] for t in atype])
    duration = (low + rng.random(total) * (high - low)).astype(np.int64)

    connected = rng.random(total) < cfg.contact.connect_rate
    pos = connected & (rng.random(total) < 0.5)
    outcome = np.where(~connected, "no_answer", np.where(pos, "positive", "negative"))

    offset = rng.integers(1, 90, total).astype("timedelta64[D]")
    activity_date = pd.to_datetime(row_created + offset).date

    frame = pd.DataFrame(
        {
            "activity_id": np.arange(1, total + 1, dtype=np.int64),
            "lead_id": row_lead,
            "rep_id": rng.integers(1, _N_REPS + 1, total),
            "activity_type": atype,
            "activity_date": activity_date,
            "duration_min": duration,
            "outcome": outcome,
        }
    )
    return frame[ACTIVITY_COLUMNS]


__all__ = ["draw_contact_counts", "generate_activities"]
