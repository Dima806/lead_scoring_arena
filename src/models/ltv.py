"""Conditional lifetime-value model: E[LTV | convert].

The value half of the two-part (hurdle) score. The probability half lives in
``PropensityModel``; multiply them for the unconditional expected value. Trained
on converted customers' realized LTV in log space (the value is heavy-tailed),
then exponentiated back. Recovers the ranking of the planted true LTV.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline

from . import FEATURES, build_preprocessor


class LtvModel:
    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state
        self.model: Pipeline | None = None

    def fit(self, frame: pd.DataFrame) -> LtvModel:
        """Fit on converted leads only, predicting log1p(realized_ltv)."""

        train = frame[frame["converted"]]
        x = train[FEATURES]
        y = np.log1p(train["realized_ltv"].to_numpy())
        self.model = Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "reg",
                    HistGradientBoostingRegressor(
                        max_depth=3,
                        max_iter=250,
                        learning_rate=0.08,
                        l2_regularization=1.0,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        self.model.fit(x, y)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """E[LTV | convert] for every row of ``frame`` (gross, un-logged)."""

        if self.model is None:
            raise RuntimeError("LtvModel is not fitted")
        return np.expm1(self.model.predict(frame[FEATURES]))


__all__ = ["LtvModel"]
