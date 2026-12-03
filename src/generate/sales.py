"""Post-conversion sales — orders, renewals, and expansions that REALIZE value.

Converted customers generate a sequence of orders whose discounted margins sum to
a realized lifetime value. By construction the realized value is a noisy draw
around the planted ``true_ltv`` (heavy-tailed), closing the loop: the truth the
LTV model is scored against is exactly what the planted value forecast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from ..schema import SALE_COLUMNS

_ORDER_TYPES = np.array(["renewal", "expansion"])


def generate_sales(
    rng: np.random.Generator,
    cfg: Config,
    prospects: pd.DataFrame,
    conversion: pd.DataFrame,
) -> pd.DataFrame:
    converted = conversion["converted"].to_numpy()
    if not converted.any():
        return pd.DataFrame({c: [] for c in SALE_COLUMNS})

    lead_c = conversion.loc[converted, "lead_id"].to_numpy()
    true_ltv_c = prospects.set_index("lead_id").loc[lead_c, "true_ltv"].to_numpy()
    conv_date_c = pd.to_datetime(conversion.loc[converted, "conversion_date"]).to_numpy()
    m = len(lead_c)

    realized_total = true_ltv_c * np.exp(rng.normal(0, cfg.ltv.realize_sigma, m))
    n_orders = 1 + rng.poisson(cfg.sales.avg_orders_base, size=m)
    total_rows = int(n_orders.sum())

    seg_id = np.repeat(np.arange(m), n_orders)
    row_lead = np.repeat(lead_c, n_orders)
    row_total = np.repeat(realized_total, n_orders)
    row_conv = np.repeat(conv_date_c, n_orders)

    weights = rng.gamma(2.0, 1.0, total_rows)
    seg_sum = np.bincount(seg_id, weights=weights, minlength=m)
    amount = row_total * weights / seg_sum[seg_id]

    starts = np.cumsum(n_orders) - n_orders
    pos = np.arange(total_rows) - np.repeat(starts, n_orders)

    order_type = np.where(pos == 0, "new_business", rng.choice(_ORDER_TYPES, size=total_rows))
    day_offset = (pos * 365 + rng.integers(0, 60, total_rows)).astype("timedelta64[D]")
    order_date = pd.to_datetime(row_conv + day_offset).date

    frame = pd.DataFrame(
        {
            "order_id": np.arange(1, total_rows + 1, dtype=np.int64),
            "lead_id": row_lead,
            "order_date": order_date,
            "order_type": order_type,
            "amount": np.round(amount, 2),
            "margin_value": np.round(amount * cfg.economics.margin, 2),
        }
    )
    return frame[SALE_COLUMNS]


__all__ = ["generate_sales"]
