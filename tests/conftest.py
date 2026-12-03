"""Shared fixtures: one small, seeded funnel and one fitted arena, reused across
tests so the whole suite builds the world once and runs in a few seconds."""

from __future__ import annotations

import pytest

from src.config import Config, load_config
from src.evaluation.comparison import ArenaResult, run_arena
from src.generate.funnel import build_funnel, build_modeling_frame

N_TEST = 5000
SEED = 7


@pytest.fixture(scope="session")
def cfg() -> Config:
    return load_config(n_prospects=N_TEST, seed=SEED)


@pytest.fixture(scope="session")
def tables(cfg: Config) -> dict:
    return build_funnel(cfg)


@pytest.fixture(scope="session")
def frame(tables: dict):
    return build_modeling_frame(tables)


@pytest.fixture(scope="session")
def arena(tables: dict, cfg: Config) -> ArenaResult:
    return run_arena(tables, cfg, test_size=0.4, seed=SEED)
