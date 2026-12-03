"""Typed configuration loaded from ``config/settings.yaml``.

Every tunable of the synthetic funnel lives in the YAML and is validated here
into pydantic models, so the rest of the code never reads raw dicts and never
hardcodes a distribution, rate, cost, or seed.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

# Project root = two levels up from this file (src/config.py -> repo root).
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config" / "settings.yaml"
DATA_DIR = ROOT / "data"
FIGURES_DIR = ROOT / "outputs" / "figures"


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LevelOffset(_Base):
    """A categorical level with a sampling weight and latent offsets."""

    weight: float
    prop_offset: float = 0.0
    ltv_offset: float = 0.0


class SizeBand(_Base):
    weight: float
    size_index: int
    revenue_band: str


class Seniority(_Base):
    weight: float
    seniority_index: int


class Department(_Base):
    weight: float


class Source(_Base):
    weight: float
    channel: str
    cost_per_lead: float
    prop_offset: float
    ltv_offset: float
    engagement_mean: float


class PropensityCfg(_Base):
    base_logit: float
    size_coef: float
    seniority_coef: float
    engagement_coef: float
    noise_sigma: float


class LtvCfg(_Base):
    base_log: float
    size_coef: float
    seniority_coef: float
    noise_sigma: float
    realize_sigma: float


class PromiseCfg(_Base):
    base: float
    seniority_coef: float
    engagement_coef: float
    size_coef: float
    noise_sigma: float


class QualificationCfg(_Base):
    w_budget: float
    w_authority: float
    w_need: float
    w_timeline: float
    reject_below: float
    recycle_band: float


class ContactCfg(_Base):
    base_lambda: float
    promise_coef: float
    max_contacts: int
    standard_contacts: int
    uplift_coef: float
    activity_type_weights: dict[str, float]
    connect_rate: float


class OpportunitiesCfg(_Base):
    stages: list[str]
    first_contract_fraction: float
    enterprise_cycle_days: int
    smb_cycle_days: int


class SalesCfg(_Base):
    avg_orders_base: float
    order_size_sigma: float
    discount_annual: float


class EconomicsCfg(_Base):
    margin: float
    contact_cost: float


class CapacityCfg(_Base):
    fractions: list[float]
    headline_fraction: float


class Config(_Base):
    seed: int
    n_prospects: int
    start_date: str
    horizon_days: int

    industries: dict[str, LevelOffset]
    company_size_bands: dict[str, SizeBand]
    regions: dict[str, LevelOffset]
    seniorities: dict[str, Seniority]
    departments: dict[str, Department]
    sources: dict[str, Source]

    propensity: PropensityCfg
    ltv: LtvCfg
    promise: PromiseCfg
    qualification: QualificationCfg
    contact: ContactCfg
    opportunities: OpportunitiesCfg
    sales: SalesCfg
    economics: EconomicsCfg
    capacity: CapacityCfg

    # Convenience: headline capacity as an absolute count of leads.
    @property
    def headline_k(self) -> int:
        return max(1, int(round(self.n_prospects * self.capacity.headline_fraction)))

    def k_grid(self) -> list[int]:
        ks = sorted({max(1, int(round(self.n_prospects * f))) for f in self.capacity.fractions})
        return ks


def load_config(path: str | Path | None = None, **overrides: object) -> Config:
    """Load and validate the YAML config, applying optional top-level overrides.

    ``overrides`` lets tests shrink the cohort, e.g. ``load_config(n_prospects=4000)``.
    """

    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(path.read_text())
    raw.update(overrides)
    return Config.model_validate(raw)


@lru_cache(maxsize=1)
def get_config() -> Config:
    """The default project config, cached for reuse across a session."""

    return load_config()


__all__ = [
    "Config",
    "DATA_DIR",
    "DEFAULT_CONFIG_PATH",
    "FIGURES_DIR",
    "ROOT",
    "get_config",
    "load_config",
]
