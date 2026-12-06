"""Unified scientific figure design system for TideTail (Wave 3.3 P1).

Single import point for all manuscript figures. Provides:

- rcParams tuned for reviewer readability at final print size
  (12 pt article text width ~= 6.5 in; base font 8 pt).
- A restrained, colourblind-safe palette (Okabe–Ito derived) with the
  mandated semantic mapping:
      real-only baseline      -> dark neutral
      beneficial augmentation -> teal / blue
      harmful augmentation    -> vermilion / orange
      inconclusive            -> grey
      selected policy         -> dark outline highlight
- Region / strategy label constants shared across figures.
- `save_fig` exporting vector PDF + SVG plus a PNG preview.

Figures remain reproducible from committed scripts and immutable result
artifacts only; no values are hand-typed.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "paper" / "figures"

# --------------------------------------------------------------- palette
# Okabe-Ito derived; all pairs distinguishable under deuteranopia/protanopia.
NEUTRAL = "#262626"      # real-only baseline (dark neutral)
NEUTRAL_SOFT = "#8C8C8C"
BENEFIT = "#0072B2"      # blue  - beneficial augmentation
BENEFIT_LT = "#9ECAE1"   # light blue variant (e.g. second seed)
TEAL = "#009E8E"         # teal  - secondary beneficial / accepted
HARM = "#D55E00"         # vermilion - harmful augmentation
HARM_LT = "#E69F00"      # orange variant
INCONCLUSIVE = "#ABABAB"  # grey - statistically inconclusive
SELECTED_EDGE = "#1A1A1A"  # dark outline for the selected policy
NA = "#FFFFFF"           # not evaluated (white + hatch)

STATUS_COLORS = {
    "ACCEPTED": TEAL,
    "INCONCLUSIVE": INCONCLUSIVE,
    "REJECTED": HARM,
    "NOT_EVALUATED": NA,
    "COMPATIBLE": NEUTRAL,
    "INCOMPATIBLE_NAN_OUTPUT": HARM,
}

# ------------------------------------------------------- region metadata
REGION_ORDER = ["ny_bight", "us_gulf_coast", "south_atlantic_charleston",
                "southeast_australia", "thames_north_sea"]
REGION_LABELS = {
    "ny_bight": "NY Bight",
    "us_gulf_coast": "US Gulf Coast",
    "south_atlantic_charleston": "Charleston",
    "southeast_australia": "SE Australia",
    "thames_north_sea": "Thames/N. Sea",
}
# Verified station anchors and lat/lon extents (committed source:
# scripts/verify_era5_readiness.py REGION_GEO and
# src/tidetail/data_sources/noaa_coops.py KNOWN_STATIONS).
REGION_GEO = {
    "ny_bight": {"anchor": (40.71, -74.01), "lat": (38, 42), "lon": (-76, -72)},
    "us_gulf_coast": {"anchor": (29.33, -94.77), "lat": (26, 31), "lon": (-97, -84)},
    "south_atlantic_charleston": {"anchor": (32.78, -79.87), "lat": (31, 34.5), "lon": (-81, -78)},
    "southeast_australia": {"anchor": (-34.50, 150.87), "lat": (-38, -30), "lon": (148, 154)},
    "thames_north_sea": {"anchor": (51.45, 0.80), "lat": (50, 53.5), "lon": (-2, 2)},
}

# ------------------------------------------------------ strategy labels
STRATEGY_LABELS = {
    "S0": "Real-only",
    "S1u25": "Uniform\nduplication",
    "S1e25": "Extreme-only\noversampling",
    "S2n25": "History-noise\nperturbation",
    "S3fm25": "Flow Matching",
}
STRATEGIES = ["S0", "S1u25", "S1e25", "S2n25", "S3fm25"]

# ------------------------------------------------------------ rcParams
def apply() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.3,
        "lines.markersize": 5,
        "errorbar.capsize": 2.5,
        "legend.frameon": False,
        "axes.grid": False,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.35,
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,   # embed TrueType -> text stays selectable
        "ps.fonttype": 42,
    })


# ------------------------------------------------------------- helpers
def panel_label(ax, letter: str, dx: float = -0.14, dy: float = 1.06) -> None:
    """Bold (a)/(b)/(c) panel letter in axes coordinates."""
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="bottom", ha="left")


def save_fig(fig, stem: str, out_dir: Path | None = None) -> None:
    """Export vector PDF + SVG and a PNG preview to paper/figures."""
    out = Path(out_dir) if out_dir else FIG_DIR
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"{stem}.{ext}")
    plt.close(fig)
    print("wrote", stem)


def legend_axis_off(ax) -> None:
    ax.set_axis_off()
