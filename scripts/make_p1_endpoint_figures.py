#!/usr/bin/env python3
"""P1.2 reproducible figures from data/results/p1_forecast_endpoints.json.

F13: EP-0 event-span unit MAE by region and method (primary forecast-origin
     mapping; A0 anchor + augmentation arms + persistence/seasonal baselines).
F14: Paired per-unit delta (augmentation arm minus A0 anchor) with unit-level
     bootstrap 95% CIs, per region and endpoint (EP-0 primary mapping).
Output: paper/figures/F13_p1_ep0_unit_mae.png, F14_p1_paired_delta_ci.png
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "data", "results", "p1_forecast_endpoints.json")
FIG_DIR = os.path.join(ROOT, "paper", "figures")

REGIONS = ["south_atlantic_charleston", "ny_bight", "us_gulf_coast",
           "southeast_australia", "thames_north_sea"]
REGION_SHORT = {"south_atlantic_charleston": "Charleston", "ny_bight": "NY Bight",
                "us_gulf_coast": "Gulf", "southeast_australia": "SE Australia",
                "thames_north_sea": "Thames"}


def _arm_cell(region, arm, arch="gru", seed=42):
    return payload["regions"][region]["arms"][f"{arm}_{arch}_seed{seed}"]


def fig13_ep0() -> None:
    methods = ([("A0_real_only", "tab:gray")] +
               [(a, "tab:red") for a in
                ("A1_oversampling", "A2_history_noise")] +
               [(f"A3_fm_s{s}_ratio_{r}", "tab:orange")
                for s in (42, 99) for r in ("0.1", "0.25", "0.5")] +
               [("baseline_persistence", "tab:blue"),
                ("baseline_seasonal", "tab:cyan")])
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2), sharey=False)
    for ax, reg in zip(axes, REGIONS):
        rd = payload["regions"][reg]
        vals, labels, colors = [], [], []
        for arm, color in methods:
            if arm.startswith("baseline_"):
                blk = rd["baselines"][arm.split("_", 1)[1]]
            else:
                blk = rd["arms"][f"{arm}_gru_seed42"]
            cell = blk["EP-0_event_span_unit_mae"]
            v = cell.get("unit_mae_m")
            if v is None:
                v = float("nan")
            vals.append(v)
            labels.append(arm.replace("A3_fm_s", "FM s")
                          .replace("_ratio_", " r")
                          .replace("baseline_", "BASE\n"))
            colors.append(color)
        ax.bar(range(len(vals)), vals, color=colors)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, rotation=90, fontsize=6)
        ax.set_title(REGION_SHORT[reg])
    axes[0].set_ylabel("EP-0 event-span unit MAE (m)")
    fig.suptitle("F13: EP-0 event-span unit MAE, primary forecast-origin "
                 "mapping, 2024-only protocol (gru seed42 cell; "
                 "baselines gru seed42 anchor)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "F13_p1_ep0_unit_mae.png"), dpi=150)
    plt.close(fig)


def fig14_delta() -> None:
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.6), sharey=False)
    for ax, reg in zip(axes, REGIONS):
        comps = [c for c in payload["regions"][reg]["comparisons"]
                 if c["endpoint"] == "EP-0" and c["arch"] == "gru"
                 and not c["arm"].startswith("vs_baseline")]
        # one entry per arm (gru seed42 cell)
        by_arm = {}
        for c in comps:
            by_arm.setdefault(c["arm"], c)
        arms = sorted(by_arm)
        ys = range(len(arms))
        for y, arm in zip(ys, arms):
            c = by_arm[arm]
            color = "tab:red" if c["delta_m"] > 0 else "tab:green"
            alpha = 1.0 if (c["ci95_low_m"] > 0 or c["ci95_high_m"] < 0) \
                else 0.45
            ax.barh(y, c["delta_m"], color=color, alpha=alpha)
            ax.plot([c["ci95_low_m"], c["ci95_high_m"]], [y, y],
                    color="k", lw=1)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(list(ys))
        ax.set_yticklabels([a.replace("A3_fm_s", "FM s").replace("_ratio_",
                            " r") for a in arms], fontsize=6)
        ax.set_title(REGION_SHORT[reg])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("delta unit MAE (m), arm - A0")
    fig.suptitle("F14: paired per-unit delta vs A0 anchor (gru seed42), "
                 "EP-0 primary mapping; solid = CI excludes 0, faint = "
                 "CI includes 0 (unit-level bootstrap, B=2000)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "F14_p1_paired_delta_ci.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    with open(RESULTS) as fh:
        payload = json.load(fh)
    os.makedirs(FIG_DIR, exist_ok=True)
    which = sys.argv[1:] or ["F13", "F14"]
    if "F13" in which:
        fig13_ep0()
        print("F13 written")
    if "F14" in which:
        fig14_delta()
        print("F14 written")
