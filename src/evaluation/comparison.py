"""The arena harness: fit the models, score a held-out set of leads with every
policy, and measure the value each captures against the oracle across capacities.

This is the engine behind notebook 05 and the Streamlit policy arena. Models are
fit on a training split (pursued leads for propensity, converted for LTV) and all
leads in the test split are ranked — mirroring production, where a model trained
on the leads you worked must prioritise the whole incoming queue.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import Config
from ..generate.funnel import build_modeling_frame
from ..models.baselines import bant_score, ltv_score, probability_score, random_score
from ..models.expected_value import expected_value_from_cfg
from ..models.ltv import LtvModel
from ..models.propensity import PropensityModel
from ..policy.oracle import true_value
from .captured_value import captured_value_curve, fraction_of_oracle

# display order: ceiling first, then value-aware, then the flawed standards
POLICIES: list[str] = [
    "oracle",
    "expected_value",
    "ltv_only",
    "probability",
    "bant",
    "random",
]

POLICY_LABELS: dict[str, str] = {
    "oracle": "Oracle (planted truth)",
    "expected_value": "Expected value",
    "ltv_only": "LTV only",
    "probability": "Probability only",
    "bant": "BANT rule",
    "random": "Random",
}


@dataclass
class ArenaResult:
    test: pd.DataFrame
    true_v: np.ndarray
    scores: dict[str, np.ndarray]
    ks: list[int]
    capacity_fractions: list[float]
    captured: dict[str, np.ndarray]
    frac_oracle: dict[str, np.ndarray]
    summary: pd.DataFrame
    headline_k: int
    p_hat: np.ndarray
    ltv_hat: np.ndarray
    ev_hat: np.ndarray
    propensity_model: PropensityModel
    ltv_model: LtvModel
    labels: dict[str, str] = field(default_factory=lambda: dict(POLICY_LABELS))

    def summary_at(self, k: int | None = None) -> pd.DataFrame:
        k = k or self.headline_k
        return self.summary[self.summary["k"] == k].reset_index(drop=True)

    def reshuffle_share(self, decile: float = 0.10) -> float:
        """Share of the probability top-decile that is NOT in the EV top-decile."""

        n = len(self.test)
        d = max(1, int(round(n * decile)))
        top_p = set(np.argsort(-self.scores["probability"])[:d])
        top_ev = set(np.argsort(-self.scores["expected_value"])[:d])
        return 1.0 - len(top_p & top_ev) / d


def run_arena(
    tables: dict[str, pd.DataFrame],
    cfg: Config,
    test_size: float = 0.4,
    seed: int | None = None,
    calibrate: bool = True,
) -> ArenaResult:
    seed = cfg.seed if seed is None else seed
    frame = build_modeling_frame(tables)

    train_idx, test_idx = train_test_split(
        np.arange(len(frame)), test_size=test_size, random_state=seed
    )
    train = frame.iloc[train_idx].reset_index(drop=True)
    test = frame.iloc[test_idx].reset_index(drop=True)

    propensity = PropensityModel(calibrate=calibrate, random_state=seed).fit(train)
    ltv = LtvModel(random_state=seed).fit(train)

    p_hat = propensity.predict(test)
    ltv_hat = ltv.predict(test)
    ev_hat = expected_value_from_cfg(p_hat, ltv_hat, cfg.economics)
    true_v = true_value(test, cfg.economics)

    rng = np.random.default_rng(seed)
    scores: dict[str, np.ndarray] = {
        "oracle": true_v,
        "expected_value": ev_hat,
        "ltv_only": ltv_score(ltv_hat),
        "probability": probability_score(p_hat),
        "bant": bant_score(test),
        "random": random_score(rng, len(test)),
    }

    n_test = len(test)
    ks = sorted({max(1, int(round(f * n_test))) for f in cfg.capacity.fractions})
    headline_k = max(1, int(round(cfg.capacity.headline_fraction * n_test)))
    if headline_k not in ks:
        ks = sorted({*ks, headline_k})

    captured = {name: captured_value_curve(true_v, s, ks) for name, s in scores.items()}
    frac_oracle = {name: fraction_of_oracle(true_v, s, ks) for name, s in scores.items()}

    rows = []
    for name in POLICIES:
        for i, k in enumerate(ks):
            rows.append(
                {
                    "policy": name,
                    "label": POLICY_LABELS[name],
                    "k": k,
                    "capacity_frac": k / n_test,
                    "captured_value": captured[name][i],
                    "frac_of_oracle": frac_oracle[name][i],
                }
            )
    summary = pd.DataFrame(rows)

    return ArenaResult(
        test=test,
        true_v=true_v,
        scores=scores,
        ks=ks,
        capacity_fractions=[k / n_test for k in ks],
        captured=captured,
        frac_oracle=frac_oracle,
        summary=summary,
        headline_k=headline_k,
        p_hat=p_hat,
        ltv_hat=ltv_hat,
        ev_hat=ev_hat,
        propensity_model=propensity,
        ltv_model=ltv,
    )


__all__ = ["POLICIES", "POLICY_LABELS", "ArenaResult", "run_arena"]
