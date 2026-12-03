"""Marketing campaign responses + social-media lead generation (the inbound side).

Each lead receives one or more campaign touches whose response (opened, clicked,
registered, attended) follows the lead's engagement. Channel mix matters: cheap
social brings low-engagement leads, which already fed the latent truths upstream.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from ..schema import MARKETING_COLUMNS

_CAMPAIGN_TYPES = {
    "inbound": ["webinar", "paid_search", "content_syndication", "ebook"],
    "outbound": ["email_program", "nurture_drip"],
    "social": ["linkedin_form", "paid_social", "content_download"],
    "referral": ["partner_referral", "customer_referral"],
}


def generate_marketing(
    rng: np.random.Generator, cfg: Config, prospects: pd.DataFrame
) -> pd.DataFrame:
    engagement = prospects["engagement_score"].to_numpy()
    channel = prospects["channel"].to_numpy()
    lead_ids = prospects["lead_id"].to_numpy()
    created = pd.to_datetime(prospects["created_date"]).to_numpy()

    n_touches = np.clip(1 + rng.poisson(engagement * 1.5), 1, 5)
    total = int(n_touches.sum())

    row_lead = np.repeat(lead_ids, n_touches)
    row_eng = np.repeat(engagement, n_touches)
    row_channel = np.repeat(channel, n_touches)
    row_created = np.repeat(created, n_touches)
    row_cost_scale = np.repeat(
        prospects["source"].map({k: v.cost_per_lead for k, v in cfg.sources.items()}).to_numpy(),
        n_touches,
    )

    campaign_type = np.empty(total, dtype=object)
    for ch, types in _CAMPAIGN_TYPES.items():
        mask = row_channel == ch
        if mask.any():
            campaign_type[mask] = rng.choice(types, size=int(mask.sum()))
    # any channel not in the map (defensive) falls back to a generic campaign
    campaign_type[campaign_type == None] = "generic"  # noqa: E711

    campaign_id = np.array(
        [f"CMP-{t[:3].upper()}-{(i % 40) + 1:03d}" for i, t in enumerate(campaign_type)],
        dtype=object,
    )

    opened = rng.random(total) < row_eng
    clicked = opened & (rng.random(total) < row_eng * 0.7)
    registered = clicked & (rng.random(total) < row_eng * 0.6)
    attended = registered & (rng.random(total) < 0.65)

    offset = rng.integers(0, 60, total).astype("timedelta64[D]")
    touch_date = pd.to_datetime(row_created + offset).date

    frame = pd.DataFrame(
        {
            "lead_id": row_lead,
            "campaign_id": campaign_id,
            "campaign_type": campaign_type,
            "channel": row_channel,
            "touch_date": touch_date,
            "opened": opened,
            "clicked": clicked,
            "registered": registered,
            "attended": attended,
            "cost": np.round(row_cost_scale / np.maximum(1, np.repeat(n_touches, n_touches)), 2),
        }
    )
    return frame[MARKETING_COLUMNS]


__all__ = ["generate_marketing"]
