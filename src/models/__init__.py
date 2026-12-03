"""Models and the decision layer.

A calibrated conversion-probability model, a two-part lifetime-value model, the
expected-value score that combines them, and simple baselines. Shared here: the
feature lists (truths excluded) and the preprocessing pipeline every model uses.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

CATEGORICAL_FEATURES = [
    "industry",
    "company_size_band",
    "annual_revenue_band",
    "region",
    "seniority",
    "department",
    "source",
    "channel",
]

# Observable, pre-decision numerics. n_contacts is deliberately NOT here: contact
# is a confounded treatment, not a clean feature.
NUMERIC_FEATURES = [
    "engagement_score",
    "bant_budget",
    "bant_authority",
    "bant_need",
    "bant_timeline",
    "qualification_score",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


__all__ = [
    "CATEGORICAL_FEATURES",
    "FEATURES",
    "NUMERIC_FEATURES",
    "build_preprocessor",
]
