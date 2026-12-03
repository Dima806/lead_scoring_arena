"""Shared plotting style and the figure/data export helpers.

Every notebook figure goes through ``save_fig`` (a PNG in ``outputs/figures/``)
and the numbers behind it through ``save_json`` (a JSON in ``outputs/data/``), so
the Medium article can cite exact values and the repo stays reproducible.

Styling follows a validated, colorblind-safe palette: thin marks, a recessive
grid, muted secondary ink on the axes, and a fixed per-policy colour map so a
policy keeps its colour across every chart.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from .config import ROOT

FIGURES_DIR = ROOT / "outputs" / "figures"
DATA_DIR = ROOT / "outputs" / "data"

# --- validated categorical palette (light surface) --------------------------
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"

BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
YELLOW = "#f2a600"
MAGENTA = "#ee7fac"
GREEN = "#008a17"
VIOLET = "#6a4ce2"
RED = "#ec4647"

# A policy keeps its colour everywhere. Oracle is the ceiling -> neutral grey.
POLICY_COLORS: dict[str, str] = {
    "oracle": INK_2,
    "expected_value": BLUE,
    "ltv_only": AQUA,
    "probability": RED,
    "bant": YELLOW,
    "random": VIOLET,
}


def setup() -> None:
    """Apply the shared matplotlib style. Call once at the top of a notebook."""

    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "font.size": 12.0,
            "font.family": "sans-serif",
            "axes.titlesize": 14.0,
            "axes.titleweight": "bold",
            "axes.titlepad": 10.0,
            "axes.labelsize": 12.0,
            "axes.labelcolor": INK,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 1.0,
            "text.color": INK,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "legend.fontsize": 10.5,
            "legend.frameon": False,
            "lines.linewidth": 2.0,
            "lines.markersize": 6.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def style_axes(ax: plt.Axes, title: str = "", xlabel: str = "", ylabel: str = "") -> plt.Axes:
    if title:
        ax.set_title(title, color=INK, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.tick_params(length=0)
    return ax


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return round(float(obj), 6)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def save_json(stem: str, data: dict[str, Any]) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{stem}.json"
    path.write_text(json.dumps(_jsonable(data), indent=2))
    return path


def save_fig(fig: plt.Figure, stem: str, data: dict[str, Any] | None = None) -> Path:
    """Save ``fig`` as ``outputs/figures/{stem}.png``; if ``data`` is given, also
    write ``outputs/data/{stem}.json`` with the numbers behind it."""

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{stem}.png"
    fig.savefig(path, facecolor=SURFACE)
    if data is not None:
        save_json(stem, data)
    return path


def currency(x: float) -> str:
    if abs(x) >= 1e6:
        return f"${x / 1e6:.2f}M"
    if abs(x) >= 1e3:
        return f"${x / 1e3:.0f}k"
    return f"${x:.0f}"


__all__ = [
    "AQUA",
    "AXIS",
    "BLUE",
    "DATA_DIR",
    "FIGURES_DIR",
    "GREEN",
    "GRID",
    "INK",
    "INK_2",
    "MAGENTA",
    "ORANGE",
    "POLICY_COLORS",
    "RED",
    "VIOLET",
    "YELLOW",
    "currency",
    "save_fig",
    "save_json",
    "setup",
    "style_axes",
]
