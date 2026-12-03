"""Pydantic row-models for every table the funnel emits, plus the canonical
column lists and the on-disk layout.

The generator produces pandas DataFrames for speed; these models document and
(optionally) validate a single row of each table, and are the authoritative
description of the schema referenced by the notebooks and the app.
"""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict


class _Row(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Prospect(_Row):
    """One lead. Carries the two PLANTED truths the whole project is scored on.

    ``true_propensity`` is the probability this lead converts when worked at the
    standard contact level; ``true_ltv`` is its expected realized lifetime value.
    They are deliberately misaligned (small=easy+cheap, enterprise=hard+valuable)
    and must NEVER be used as model features.
    """

    lead_id: int
    created_date: date
    industry: str
    company_size_band: str
    annual_revenue_band: str
    region: str
    job_title: str
    seniority: str
    department: str
    source: str
    channel: str
    consent_email: bool
    consent_call: bool
    engagement_score: float
    # planted truths (ground truth, not features)
    true_propensity: float
    true_ltv: float
    # latent apparent promise (drives selection + contact; not a feature)
    promise: float


class MarketingTouch(_Row):
    lead_id: int
    campaign_id: str
    campaign_type: str
    channel: str
    touch_date: date
    opened: bool
    clicked: bool
    registered: bool
    attended: bool
    cost: float


class Activity(_Row):
    activity_id: int
    lead_id: int
    rep_id: int
    activity_type: str
    activity_date: date
    duration_min: int
    outcome: str


class Qualification(_Row):
    lead_id: int
    bant_budget: float
    bant_authority: float
    bant_need: float
    bant_timeline: float
    qualification_score: float
    qualified: bool
    disqual_reason: str | None
    recycle: bool


class Opportunity(_Row):
    opportunity_id: int
    lead_id: int
    owner_rep_id: int
    stage: str
    amount: float
    stage_probability: float
    created_date: date
    close_date: date | None
    is_won: bool


class Conversion(_Row):
    lead_id: int
    pursued: bool
    n_contacts: int
    converted: bool
    conversion_date: date | None
    first_contract_value: float


class Sale(_Row):
    order_id: int
    lead_id: int
    order_date: date
    order_type: str
    amount: float
    margin_value: float


# --- Canonical column order per table (used when building DataFrames) -------
PROSPECT_COLUMNS = list(Prospect.model_fields.keys())
MARKETING_COLUMNS = list(MarketingTouch.model_fields.keys())
ACTIVITY_COLUMNS = list(Activity.model_fields.keys())
QUALIFICATION_COLUMNS = list(Qualification.model_fields.keys())
OPPORTUNITY_COLUMNS = list(Opportunity.model_fields.keys())
CONVERSION_COLUMNS = list(Conversion.model_fields.keys())
SALE_COLUMNS = list(Sale.model_fields.keys())

# --- Table registry: logical name -> parquet filename -----------------------
TABLES: dict[str, str] = {
    "prospects": "prospects.parquet",
    "marketing": "marketing.parquet",
    "activities": "activities.parquet",
    "qualification": "qualification.parquet",
    "opportunities": "opportunities.parquet",
    "conversion": "conversion.parquet",
    "sales": "sales.parquet",
}

# Columns that leak the answer and must be excluded from any model.
TRUTH_COLUMNS = ("true_propensity", "true_ltv", "promise")


def utcnow() -> datetime:
    return datetime.now()


__all__ = [
    "ACTIVITY_COLUMNS",
    "CONVERSION_COLUMNS",
    "MARKETING_COLUMNS",
    "OPPORTUNITY_COLUMNS",
    "PROSPECT_COLUMNS",
    "QUALIFICATION_COLUMNS",
    "SALE_COLUMNS",
    "TABLES",
    "TRUTH_COLUMNS",
    "Activity",
    "Conversion",
    "MarketingTouch",
    "Opportunity",
    "Prospect",
    "Qualification",
    "Sale",
]
