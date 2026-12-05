#!/usr/bin/env python3
"""P5 manuscript-rebuild figures (Study D + Study E).

Every value is read from verified experiment artifacts; no hand-edited
numbers. See paper/FIGURE_REGISTRY.md for the source mapping.

Figures
-------
P5_utility_selection   Study D: 2021-validation-only augmentation selection
                       across 5 regions x 2 downstream seeds (50 cells),
                       oracle regret per cell, US Gulf seed-42 failure
                       annotated.  Source:
                       data/results/p2_utility_selection.json
P5_seed_robustness     Study E: corrected 25%-budget FM augmentation deltas
                       vs Real-only by generator seed {2,3,5} x downstream
                       seed {42,99}, with unit-bootstrap and storm-group
                       CIs, plus the P2 generator-seed-42 reference.
                       Sources:
                       data/results/p3_seed_robustness_25pct_corrected.json
                       data/results/p2_utility_selection.json (GS42 ref)

Usage:
    python3 scripts/make_p5_figures.py
"""
import json
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "paper", "figures")

REGION_LABELS = {
    "ny_bight": "New York Bight",
    "us_gulf_coast": "US Gulf Coast",
    "south_atlantic_charleston": "Charleston",
    "southeast_australia": "SE Australia",
    "thames_north_sea": "Thames / N. Sea",
}
REGION_ORDER = [
    "southeast_australia",
    "thames_north_sea",
    "us_gulf_coast",
    "south_atlantic_charleston",
    "ny_bight",
]
STRATEGY_LABELS = {
    "S0": "Real-only",
    "S1u25": "Oversample",
    "S1e25": "Extreme-only",
    "S2n25": "Noise",
    "S3fm25": "FM 25%",
}
BENEFIT = "#1b6ca8"
HARM = "#c0392b"
ZERO_GREY = "#9aa0a6"

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    stem = os.path.join(FIG_DIR, name)
    fig.savefig(stem + ".pdf", bbox_inches="tight")
    fig.savefig(stem + ".png", bbox_inches="tight")
    plt.close(fig)
    print("wrote", stem + ".pdf/.png")


def fig_utility_selection():
    path = os.path.join(ROOT, "data", "results", "p2_utility_selection.json")
    with open(path) as fh:
        res = json.load(fh)
    regions = res["regions_out"]

    n_r = len(REGION_ORDER)
    fig, axes = plt.subplots(1, n_r, figsize=(1.55 * n_r, 3.4),
                             sharey=False)
    for ax, region in zip(axes, REGION_ORDER):
        rv = regions[region]
        seeds = ["42", "99"]
        strat = list(STRATEGY_LABELS.keys())
        width = 0.35
        xs = np.arange(len(strat))
        for i, ds in enumerate(seeds):
            # validation MAE (selection criterion) in metres
            val = [rv["selection"][ds]["val_mae_by_strategy"][s]
                   for s in strat]
            ax.bar(xs + (i - 0.5) * width / 2 + width / 4, val, width=width,
                   label=f"val (ds{ds})", color=["#7fb3d5", "#1b6ca8"][i],
                   edgecolor="none")
            sel = rv["selection"][ds]["selected_strategy"]
            j = strat.index(sel)
            ax.bar(xs[j] + (i - 0.5) * width / 2 + width / 4,
                   rv["selection"][ds]["val_all_window_mae_m"],
                   width=width, fill=False, edgecolor="black", lw=1.4)
        regret = max(rv["oracle_regret"][s]["regret_m"] for s in seeds)
        ax.set_title(REGION_LABELS[region], fontsize=8.5)
        ax.set_xticks(xs)
        ax.set_xticklabels([STRATEGY_LABELS[s] for s in strat],
                           rotation=45, ha="right", fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        if regret > 1e-4:
            ax.text(0.03, 0.97, f"max regret {regret*1000:.1f} mm",
                    transform=ax.transAxes, va="top", fontsize=7,
                    color=HARM if regret > 0.005 else "#555555")
        else:
            ax.text(0.03, 0.97, "regret 0.0 mm", transform=ax.transAxes,
                    va="top", fontsize=7, color="#1b6ca8")
    axes[0].set_ylabel("2021 validation all-window MAE (m)")
    axes[0].legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    _save(fig, "P5_utility_selection")


def fig_seed_robustness():
    p3_path = os.path.join(ROOT, "data", "results",
                           "p3_seed_robustness_25pct_corrected.json")
    with open(p3_path) as fh:
        res = json.load(fh)
    regions = res["regions_out"]

    p2_path = os.path.join(ROOT, "data", "results",
                           "p2_utility_selection.json")
    with open(p2_path) as fh:
        p2 = json.load(fh)

    # delta = S3fm25(GS g, ds d) - S0(ds d) in metres; the P3 artifact stores
    # deltas for GS{2,3,5}; the P2 reference supplies GS42 (exact 25% budget,
    # same strategy_train_set constructor).
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=False)
    panel_titles = {
        "south_atlantic_charleston": "Charleston (benefit, direction-robust)",
        "thames_north_sea": "Thames / North Sea (harm, direction-robust)",
    }
    for ax, region in zip(axes, ["south_atlantic_charleston",
                                 "thames_north_sea"]):
        rv = regions[region]
        seeds = ["42", "99"]
        # GS42 reference from P2 (matched 25% budget)
        ref = rv["p2_reference_GS42"]
        s0 = p2["regions_out"][region]["strategies"]
        for i, ds in enumerate(seeds):
            s0_sel = s0[ds]["S0"]
            s0_mae = s0_sel["test"]["EP-0_event_span_unit_mae"]["unit_mae_m"]
            ref_mae = ref[ds]["ep0_unit_mae_m"]
            delta_ref = ref_mae - s0_mae
            ax.errorbar([i], [delta_ref * 1000], fmt="s", color="#444444",
                        ms=5, capsize=0, label="GS42 (P2 ref)" if i == 0 else None)
        for gi, gs in enumerate(["2", "3", "5"]):
            for di, ds in enumerate(seeds):
                cell = rv["cells"][f"GS{gs}_ds{ds}"]
                d = cell["ep0_delta_vs_S0_m"] * 1000
                ci_u = cell["ep0_ci95_unit_boot"]
                ci_s = cell["ep0_ci95_storm_group_boot"]
                x = gi + (di - 0.5) * 0.22
                ax.errorbar([x], [d], yerr=[[d - ci_u[0] * 1000],
                                            [ci_u[1] * 1000 - d]],
                            fmt="o", ms=4.5, color=BENEFIT if d < 0 else HARM,
                            capsize=2, lw=1.2,
                            label=("unit CI" if (gi == 0 and di == 0)
                                   else None))
                ax.errorbar([x + 0.0], [d],
                            yerr=[[d - ci_s[0] * 1000],
                                  [ci_s[1] * 1000 - d]],
                            fmt="none", ecolor="#333333", capsize=3.5,
                            lw=0.9, alpha=0.55,
                            label=("storm-group CI" if (gi == 0 and di == 0)
                                   else None))
        ax.axhline(0, color=ZERO_GREY, lw=0.8)
        dc = rv["direction_consistency"]
        ax.set_title(panel_titles[region], fontsize=9)
        ax.set_xticks([0 - 0.11, 1 - 0.11, 2 - 0.11])
        ax.set_xticklabels(["GS2", "GS3", "GS5"])
        ax.set_xlabel("generator seed")
        gv = dc["gen_seed_var"]
        dv = dc["down_seed_var"]
        ax.text(0.03, 0.04,
                f"gen-seed var {gv:.1e} / ds-init var {dv:.1e} m$^2$",
                transform=ax.transAxes, fontsize=7, color="#444444")
    axes[0].set_ylabel("$\\Delta$ EP-0 event-span unit MAE vs Real-only (mm)")
    axes[0].legend(loc="upper left", fontsize=7)
    axes[1].legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    _save(fig, "P5_seed_robustness")


def main():
    fig_utility_selection()
    fig_seed_robustness()


if __name__ == "__main__":
    main()
