"""Calibrated conversion-probability model: P(convert | features).

Trained only on PURSUED leads (the only ones with an observed conversion label —
the selection bias the project confronts). Calibration matters because this
probability is multiplied by value in the expected-value score, so it must mean
what it says, not merely rank correctly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from . import FEATURES, build_preprocessor


class PropensityModel:
    def __init__(self, calibrate: bool = True, random_state: int = 0) -> None:
        self.calibrate = calibrate
        self.random_state = random_state
        self.model: Pipeline | CalibratedClassifierCV | None = None

    def _base(self) -> Pipeline:
        return Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_depth=3,
                        max_iter=200,
                        learning_rate=0.08,
                        l2_regularization=1.0,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )

    def fit(self, frame: pd.DataFrame) -> PropensityModel:
        """Fit on pursued leads only (observed conversion labels)."""

        train = frame[frame["pursued"]]
        x = train[FEATURES]
        y = train["converted"].astype(int).to_numpy()
        if self.calibrate:
            self.model = CalibratedClassifierCV(self._base(), method="isotonic", cv=3)
        else:
            self.model = self._base()
        self.model.fit(x, y)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """P(convert) for every row of ``frame`` (any leads, not just pursued)."""

        if self.model is None:
            raise RuntimeError("PropensityModel is not fitted")
        return self.model.predict_proba(frame[FEATURES])[:, 1]


__all__ = ["PropensityModel"]
