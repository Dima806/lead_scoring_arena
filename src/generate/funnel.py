"""Orchestrate the whole funnel: Prospect -> Contact -> Conversion -> Customer -> Sales.

``build_funnel`` returns a dict of linked DataFrames; ``build_modeling_frame`` joins
them into one per-lead table (features + labels + planted truths) that the models
and notebooks consume. Running ``python -m src.generate.funnel`` writes every table
to ``data/`` as parquet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import DATA_DIR, Config, get_config
from ..schema import TABLES, TRUTH_COLUMNS
from .activities import draw_contact_counts, generate_activities
from .conversion import generate_conversion
from .marketing import generate_marketing
from .opportunities import generate_opportunities
from .prospects import generate_prospects
from .qualification import generate_qualification
from .sales import generate_sales


def build_funnel(cfg: Config | None = None) -> dict[str, pd.DataFrame]:
    cfg = cfg or get_config()
    rng = np.random.default_rng(cfg.seed)

    prospects = generate_prospects(rng, cfg)
    marketing = generate_marketing(rng, cfg, prospects)
    qualification = generate_qualification(rng, cfg, prospects)

    qualified = qualification["qualified"].to_numpy()
    n_contacts = draw_contact_counts(rng, cfg, prospects, qualified)
    activities = generate_activities(rng, cfg, prospects, n_contacts)
    conversion = generate_conversion(rng, cfg, prospects, n_contacts)
    opportunities = generate_opportunities(rng, cfg, prospects, qualification, conversion)
    sales = generate_sales(rng, cfg, prospects, conversion)

    return {
        "prospects": prospects,
        "marketing": marketing,
        "activities": activities,
        "qualification": qualification,
        "opportunities": opportunities,
        "conversion": conversion,
        "sales": sales,
    }


def realized_ltv_by_lead(sales: pd.DataFrame) -> pd.Series:
    """Gross realized lifetime value per converted lead (sum of order amounts)."""

    if len(sales) == 0:
        return pd.Series(dtype=float, name="realized_ltv")
    return sales.groupby("lead_id")["amount"].sum().rename("realized_ltv")


def build_modeling_frame(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per lead: features + BANT + labels + realized value + planted truths."""

    frame = tables["prospects"].merge(
        tables["qualification"].drop(columns=["disqual_reason"]),
        on="lead_id",
        how="left",
    )
    frame = frame.merge(
        tables["conversion"][["lead_id", "pursued", "n_contacts", "converted"]],
        on="lead_id",
        how="left",
    )
    realized = realized_ltv_by_lead(tables["sales"])
    frame = frame.merge(realized, on="lead_id", how="left")
    frame["realized_ltv"] = frame["realized_ltv"].fillna(0.0)
    return frame


def save_funnel(tables: dict[str, pd.DataFrame], data_dir=DATA_DIR) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(data_dir / TABLES[name], index=False)


def load_funnel(data_dir=DATA_DIR) -> dict[str, pd.DataFrame]:
    return {name: pd.read_parquet(data_dir / fname) for name, fname in TABLES.items()}


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Columns usable as model features: everything observable, truths excluded."""

    drop = set(TRUTH_COLUMNS) | {
        "lead_id",
        "created_date",
        "job_title",
        "pursued",
        "converted",
        "realized_ltv",
        "qualified",
        "recycle",
    }
    return [c for c in frame.columns if c not in drop]


def _main() -> None:
    cfg = get_config()
    tables = build_funnel(cfg)
    save_funnel(tables)
    print(f"Generated funnel for {cfg.n_prospects:,} prospects -> {DATA_DIR}")
    for name, df in tables.items():
        print(f"  {name:<14} {len(df):>8,} rows  x {df.shape[1]} cols")
    conv = tables["conversion"]
    pursued = int(conv["pursued"].sum())
    converted = int(conv["converted"].sum())
    print(
        f"  pursued={pursued:,}  converted={converted:,} "
        f"({converted / max(1, pursued):.1%} of pursued)"
    )


if __name__ == "__main__":
    _main()


__all__ = [
    "build_funnel",
    "build_modeling_frame",
    "feature_columns",
    "load_funnel",
    "realized_ltv_by_lead",
    "save_funnel",
]
