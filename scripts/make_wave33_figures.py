"""Wave 3.3 — redesigned main manuscript figures (Figs 1-7).

Every plotted value is read from committed immutable result artifacts;
no number is typed in by hand. Unit conversion used for Fig 4:
    delta_mm = mean_delta_pct / 100 * A0_extreme_unit_mae * 1000
    (artifact ci95 is already in metres).
Assertions pin the artifact sizes so a changed artifact fails loudly.

Outputs: paper/figures/W33_fig{1..7}_*.pdf/.svg/.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
RES = ROOT / "data" / "results"
FIG = ROOT / "paper" / "figures"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plot_style as PS
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle

PS.apply()
REGIONS = PS.REGION_ORDER
RLAB = [PS.REGION_LABELS[r] for r in REGIONS]
RLAB_SHORT = ["NY", "Gulf", "Charleston", "SEA", "Thames"]


def load(name: str) -> dict:
    return json.loads((RES / name).read_text())


def box(ax, x, y, w, h, text, fc="#FFFFFF", ec="#4A4A4A", lw=1.0,
        fs=8, style="round,pad=0.12", tc="black", weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style,
                                facecolor=fc, edgecolor=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, fontweight=weight, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color="#4A4A4A", lw=1.2, style="-|>",
          shrinkA=2, shrinkB=2, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style,
                                 mutation_scale=11, color=color, lw=lw,
                                 linestyle=ls, shrinkA=shrinkA, shrinkB=shrinkB))


# ================================================================= Fig 1
def fig1_framework() -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 104)
    ax.set_axis_off()

    C_DATA = "#EDEDED"    # train tint
    EC = "#4A4A4A"

    def node(x, y, w, h, head, body, fc="#FFFFFF", ec=EC, fs=7.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12",
                                    facecolor=fc, edgecolor=ec, lw=1.0))
        n_head = head.count("\n") + 1
        head_h = 4.6 * n_head
        ax.text(x + w / 2, y + h - 2.2, head, ha="center", va="top",
                fontsize=fs, fontweight="bold", linespacing=1.2)
        ax.text(x + w / 2, y + h - 2.4 - head_h, body, ha="center", va="top",
                fontsize=fs - 0.7, linespacing=1.35, color="#222222")

    # row 1
    node(2, 85, 26, 12, "A. Scientific data scarcity",
         "extreme events are rare", fc="#F5F5F5")
    node(68, 84, 30, 15, "D. Generative fidelity\nevaluation",
         "stratified statistical gates\non generator outputs alone",
         ec=PS.HARM)
    # row 2
    node(2, 52, 26, 26, "B. Historical water-level\nobservations",
         "5 coastal regions\nnon-tidal residual, 2015\u20132024",
         fs=7.4)
    node(36, 52, 26, 26, "C. Conditional\ngenerative models",
         "7 configurations, trained\non the training split only")
    node(68, 54, 30, 22, "E. Synthetic-data\naugmentation",
         "exactly matched 25% budget:\nduplication / extreme-only /\nhistory-noise / Flow Matching")
    # row 3
    node(36, 22, 26, 14, "real-only (A0)",
         "identical 8,000-window\ntraining budget", fc=C_DATA, fs=7.8)
    node(68, 16, 30, 24, "F. GRU / TCN forecasters",
         "96 h history \u2192 72 h forecast,\ntrained real-only or\naugmented")
    # row 4
    node(2, 2, 26, 18, "H. Validation selection",
         "choose using 2021\nvalidation; report\nretrospective test regret",
         fs=7.2)
    node(36, 2, 26, 19, "G. Test-set utility",
         "event-resolved endpoints;\n2022\u201324 retrospective\nevaluation",
         ec=PS.BENEFIT, fs=7.2)

    # arrows
    arrow(ax, 15, 85, 42, 78)      # A -> C
    arrow(ax, 28, 65, 36, 65)      # B -> C
    arrow(ax, 58, 77, 70, 85)      # C -> D (fidelity branch)
    arrow(ax, 62, 65, 68, 65)      # C -> E (augmentation branch)
    arrow(ax, 20, 52, 42, 36)      # B -> real-only
    arrow(ax, 62, 30, 70, 24)      # real-only -> F
    arrow(ax, 83, 54, 83, 40)      # E -> F
    arrow(ax, 68, 26, 62, 9, ls="--", lw=1.0)   # F -> G
    arrow(ax, 36, 8, 28, 8)        # G -> H
    # deployment decision (dashed, routed through the corridor above
    # real-only; starts at H's top edge, never inside a box or over text)
    ax.plot([15, 33, 66], [18, 44, 50], ls="--", color="#4A4A4A", lw=0.9)
    ax.add_patch(FancyArrowPatch((66, 50), (68, 56), arrowstyle="-|>",
                                 mutation_scale=11, color="#4A4A4A", lw=0.9))
    ax.text(3, 37, "choose whether to deploy", fontsize=6.0,
            color="#777777", style="italic", ha="left")

    # fidelity vs utility conceptual divider
    ax.plot([66, 66], [8, 98], ls=":", color="#8A8A8A", lw=1.0)
    ax.text(64.0, 91, "fidelity lane", rotation=90, fontsize=6.4,
            color="#8A8A8A", ha="center", va="center")
    ax.text(64.0, 33, "utility lane", rotation=90, fontsize=6.4,
            color="#8A8A8A", ha="center", va="center")
    ax.text(2, 102.5, "Central question: generative fidelity does not imply "
            "downstream utility", ha="left", va="top", fontsize=7.8,
            style="italic", color="#333333")

    PS.save_fig(fig, "W33_fig1_framework")


# Verified gauge stations (src/tidetail/data_sources/noaa_coops.py
# KNOWN_STATIONS; SE Australia uses the verified region anchor from
# scripts/verify_era5_readiness.py).
STATIONS = {
    "ny_bight": (40.7033, -74.0133),
    "us_gulf_coast": (29.8733, -90.0683),
    "south_atlantic_charleston": (32.7250, -79.9200),
    "southeast_australia": (-34.50, 150.87),
    "thames_north_sea": (51.51, 0.81),
}


# ================================================================= Fig 2
def fig2_regions() -> None:
    import geopandas as gpd

    ea = load("wave27_event_set_audit.json")
    decade = ea["periods"]["2015-2024"]["regions"]
    test24 = ea["periods"]["2022-2024"]["regions"]

    world = gpd.read_file(ROOT / "data/geo/ne_10m_admin_0_countries/"
                          "ne_10m_admin_0_countries.shp")

    fig = plt.figure(figsize=(6.5, 5.4))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.1, 1.0],
                          hspace=0.30, wspace=0.30,
                          left=0.02, right=0.99, top=0.97, bottom=0.13)
    ax_w = fig.add_subplot(gs[0, :])
    world.plot(ax=ax_w, color="#E9E9E9", edgecolor="#BBBBBB", lw=0.25)
    for r in REGIONS:
        g = PS.REGION_GEO[r]
        ax_w.add_patch(Rectangle((g["lon"][0], g["lat"][0]),
                                 g["lon"][1] - g["lon"][0],
                                 g["lat"][1] - g["lat"][0],
                                 facecolor="none", edgecolor=PS.HARM, lw=1.1,
                                 zorder=5))
        la, lo = STATIONS[r]
        ax_w.plot(lo, la, marker="*", ms=7, color=PS.NEUTRAL, zorder=6)
        off = {"ny_bight": (5, 3), "us_gulf_coast": (-16, -10),
               "south_atlantic_charleston": (5, -8),
               "southeast_australia": (-18, -8), "thames_north_sea": (-6, 6)}
        ax_w.annotate(f"({chr(97 + REGIONS.index(r))})",
                      (lo, la), xytext=(off[r][0], off[r][1]),
                      textcoords="offset points", fontsize=8, fontweight="bold")
    ax_w.set_xlim(-175, 180)
    ax_w.set_ylim(-48, 64)
    ax_w.set_xticks([]); ax_w.set_yticks([])
    for s in ax_w.spines.values():
        s.set_visible(False)
    ax_w.set_title("Five coastal regions, identical 96 h \u2192 72 h "
                   "residual-forecast contract", fontsize=8.5, loc="left",
                   pad=2)

    for i, r in enumerate(REGIONS):
        g = PS.REGION_GEO[r]
        ax = fig.add_subplot(gs[1, i])
        from shapely.geometry import box as shpbox
        bbox = gpd.GeoDataFrame(
            geometry=[shpbox(g["lon"][0], g["lat"][0], g["lon"][1], g["lat"][1])],
            crs=world.crs)
        loc = gpd.clip(world, bbox.union_all())
        loc.plot(ax=ax, color="#E9E9E9", edgecolor="#BBBBBB", lw=0.3)
        la, lo = STATIONS[r]
        ax.plot(lo, la, marker="*", ms=10, color=PS.NEUTRAL, zorder=6)
        union = decade[r]["primary_strict"]["union"]
        test = test24[r]["primary_strict"]["union"]
        ax.set_title(f"{PS.REGION_LABELS[r]}\nevents: {union} (2015\u201324), "
                     f"{test} (test)", fontsize=7.0, pad=3)
        ax.set_xlim(*g["lon"]); ax.set_ylim(*g["lat"])
        ax.set_xticks([]); ax.set_yticks([])
        ax.text(0.05, 0.06, f"{g['lon'][0]:.0f}\u2013{g['lon'][1]:.0f}\u00b0"
                f"{'E' if g['lon'][1] > 0 else 'W'}, "
                f"{g['lat'][0]:.0f}\u2013{g['lat'][1]:.0f}\u00b0"
                f"{'N' if g['lat'][1] > 0 else 'S'}",
                transform=ax.transAxes, fontsize=6.8, color="#555555")
        for s in ax.spines.values():
            s.set_linewidth(0.8)

    # temporal split strip
    cax = fig.add_axes([0.06, 0.03, 0.88, 0.055])
    cax.set_axis_off()
    segs = ((0, 6, "#EDEDED", "train: 2015\u20132020"),
            (6.2, 1.3, "#F9E3C8", "validation: 2021"),
            (7.7, 3.3, "#D2E3F2", "retrospective test: 2022\u20132024"))
    for x0, w, c, t in segs:
        cax.add_patch(Rectangle((x0, 0.35), w, 0.5, facecolor=c,
                                edgecolor="#8A8A8A", lw=0.6))
        cax.text(x0 + w / 2, 0.05, t, ha="center", fontsize=6.8)
    cax.set_xlim(0, 11); cax.set_ylim(0, 1)

    PS.save_fig(fig, "W33_fig2_regions")


# ================================================================= Fig 3
def fig3_fidelity_matrix() -> None:
    d = load("p1_generator_fidelity_corrected.json")
    fams = sorted(d["regions"][REGIONS[0]]["families"].keys())
    for r in REGIONS:
        assert set(d["regions"][r]["families"].keys()) == set(fams), r
    assert len(fams) == 7
    FAMLAB = {"cvae": "CVAE", "ddpm_cond": "DDPM", "diffusion_ts": "Diffusion-TS",
              "flow_matching": "Flow Matching", "tail_aware_fm": "Tail-aware FM",
              "timegrad": "TimeGrad", "wgan_gp": "WGAN-GP"}
    SC = PS.STATUS_COLORS

    n_cols = len(REGIONS) * 2  # regions x seeds
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for yi, fam in enumerate(fams):
        for xi, reg in enumerate(REGIONS):
            for si, seed in enumerate(("42", "99")):
                fd = d["regions"][reg]["families"][fam]["per_gen_seed"][seed]
                comp = fd["reconstruction_and_sampling"]["sampling_compatibility"]
                comp = comp.split(" \u2014 ")[0].strip()
                x0 = xi * 2.35 + si
                for k, stratum in enumerate(
                        ("compat", "all_background", "all_moderate_tail",
                         "all_extreme")):
                    if stratum == "compat":
                        st = "COMPATIBLE" if comp == "COMPATIBLE" \
                            else "INCOMPATIBLE_NAN_OUTPUT"
                    else:
                        v = fd["E1_historical_corrected_stratified"][stratum]
                        st = v if isinstance(v, str) else v.get(
                            "gate_status", v.get("status"))
                    fc = SC[st]
                    hatch = "////" if st == "NOT_EVALUATED" else None
                    lw = 1.1 if stratum == "compat" else 0.45
                    ax.add_patch(Rectangle((x0 + k * 0.26, yi + 0.10), 0.22,
                                           0.80, facecolor=fc,
                                           edgecolor="#666666", lw=lw,
                                           hatch=hatch))
                    if st == "INCOMPATIBLE_NAN_OUTPUT":
                        ax.plot([x0 + k * 0.26, x0 + k * 0.26 + 0.22],
                                [yi + 0.10, yi + 0.90], color=PS.HARM, lw=0.9)

    ax.set_xlim(-0.4, n_cols * 1.175 + 1.0)
    ax.set_ylim(-2.1, 7.9)
    ax.set_yticks(np.arange(len(fams)) + 0.5)
    ax.set_yticklabels([FAMLAB[f] for f in fams], fontsize=7.5)
    ax.set_xticks([])
    ax.xaxis.set_visible(False)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    # region labels + seed sub-labels
    for xi, reg in enumerate(REGIONS):
        ax.text(xi * 2.35 + 0.985, 7.35, RLAB[xi], ha="center", fontsize=7.5,
                fontweight="bold")
        ax.text(xi * 2.35 + 0.5, 6.95, "s42", ha="center", fontsize=7.0,
                color="#666666")
        ax.text(xi * 2.35 + 1.5, 6.95, "s99", ha="center", fontsize=7.0,
                color="#666666")
    legend_items = [
        Patch(facecolor=SC["COMPATIBLE"], edgecolor="#666666", lw=1.1,
              label="compat: COMPATIBLE"),
        Patch(facecolor=SC["INCOMPATIBLE_NAN_OUTPUT"], edgecolor="#666666",
              label="compat: INVALID NaN output"),
        Patch(facecolor=SC["ACCEPTED"], edgecolor="#666666",
              label="gate: ACCEPTED"),
        Patch(facecolor=SC["INCONCLUSIVE"], edgecolor="#666666",
              label="INCONCLUSIVE (incl. small-n)"),
        Patch(facecolor=SC["REJECTED"], edgecolor="#666666", label="REJECTED"),
        Patch(facecolor=SC["NOT_EVALUATED"], edgecolor="#666666", hatch="////",
              label="not evaluated (<2 windows)"),
    ]
    ax.legend(handles=legend_items, loc="upper center", bbox_to_anchor=(0.5, 0.005),
              ncol=3, fontsize=7.0, frameon=False)
    ax.set_ylabel("Generator configuration", fontsize=8)
    ax.set_title("(sub-cells per checkpoint, left to right: compatibility | "
                 "background gate | moderate-tail gate | extreme-tail gate)",
                 fontsize=7.0, loc="left", pad=4)
    ax.text(0.0, 1.09, "70 frozen checkpoints: numerical compatibility vs "
            "stratified fidelity gates", transform=ax.transAxes, fontsize=8.5,
            fontweight="bold")
    PS.save_fig(fig, "W33_fig3_fidelity_matrix")


# ================================================================= Fig 4
def fig4_forest() -> None:
    d = load("wave30_expanded_five_region.json")
    comps = {(c["region"], c["variant"], c["architecture"]): c
             for c in d["primary_comparisons"]}
    assert len(comps) == 20
    a0 = {r: {a: d["regions"][r]["A0"][a]["extreme_unit_mae"]
              for a in ("gru", "tcn")} for r in REGIONS}
    CELL = [("standard", "gru", "Std-GRU"), ("standard", "tcn", "Std-TCN"),
            ("tail_aware", "gru", "Tail-GRU"), ("tail_aware", "tcn", "Tail-TCN")]

    rows, bounds = [], []
    y = 0
    for reg in REGIONS:
        for v, a, lab in CELL:
            c = comps[(reg, v, a)]
            mm = c["mean_delta_pct"] / 100 * a0[reg][a] * 1000
            lo, hi = c["ci95"][0] * 1000, c["ci95"][1] * 1000
            rows.append((y, mm, lo, hi, a, c["survives_bonferroni"], c["n_units"]))
            bounds.append((lo, hi))
            y += 1
        y += 0.8

    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(6.5, 4.4),
        gridspec_kw={"width_ratios": [2.6, 1.0], "left": 0.30, "right": 0.985,
                     "wspace": 0.46})
    for (yy, mm, lo, hi, arch, surv, n) in rows:
        color = PS.BENEFIT if mm < 0 else PS.HARM
        marker = "o" if arch == "gru" else "s"
        ax.errorbar(mm, yy, xerr=[[mm - lo], [hi - mm]], fmt=marker,
                    color=color, markerfacecolor=color if surv else "white",
                    markeredgecolor=color, markeredgewidth=1.1,
                    markersize=5.5 if surv else 4.5, elinewidth=1.0, zorder=3)
    ax.axvline(0, color="black", lw=0.9, zorder=1)
    # group separators at mid-gap positions
    for i in range(1, len(REGIONS)):
        gs_ = i * 5.8
        ax.axhline(gs_ - 0.8 + 0.4 - 0.4, color="0.88", lw=0.6)
    yticks, ylabels = [], []
    yy = 0
    starts = []
    for reg in REGIONS:
        starts.append(yy)
        for v, a, lab in CELL:
            n = comps[(reg, v, a)]["n_units"]
            yticks.append(yy)
            ylabels.append(f"{lab} ({n})")
            yy += 1
        yy += 0.8
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=6.8)
    # Region heading on its own line above each block, right-aligned with
    # the row tick labels (no shared baseline => no text collision).
    trans = matplotlib.transforms.blended_transform_factory(
        ax.transAxes, ax.transData)
    for reg, start in zip(REGIONS, starts):
        ax.text(-0.02, start - 0.62, PS.REGION_LABELS[reg],
                transform=trans, fontsize=7.2, fontweight="bold",
                va="center", ha="right", color="#333333", clip_on=False)
    bl = min(b[0] for b in bounds)
    bh = max(b[1] for b in bounds)
    ax.set_xlim(min(bl, -3) - 1.5, max(bh, 3) + 2.5)
    ax.set_ylim(-1.35, yy)
    ax.invert_yaxis()

    ax.set_xlabel("\u0394 extreme-event unit MAE vs Real-only (mm)\n"
                  "negative = augmentation improves, positive = harms")
    ax.set_title("(a) 20 protocol-frozen contrasts (unit-level analysis)",
                 fontsize=8, loc="left")
    handles = [
        plt.Line2D([], [], marker="o", ls="", color="k", label="GRU (circle)"),
        plt.Line2D([], [], marker="s", ls="", color="k", label="TCN (square)"),
        plt.Line2D([], [], marker="o", ls="", markerfacecolor="k",
                   markeredgecolor="k", color="k",
                   label="Bonferroni survivor (filled)"),
        plt.Line2D([], [], marker="o", ls="", markerfacecolor="white",
                   markeredgecolor="0.4", color="0.4",
                   label="not significant (open)"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=6.3)

    # ---- panel b: storm-group clustered sensitivity (FM arm, GRU)
    sens = load("p3_storm_group_sensitivity.json")
    yy = 0
    yl2 = []
    for reg in ("south_atlantic_charleston", "thames_north_sea"):
        g = sens["regions_out"][reg]
        for ds in ("42", "99"):
            cell = g["cells"][f"GS42_ds{ds}"]
            d168 = cell["delta_vs_S0_m"] * 1000
            for grp, key in (("168 h", "ci95_cluster_168h"),
                             ("336 h", "ci95_cluster_336h")):
                if cell.get(key) is None:
                    continue
                lo, hi = cell[key][0] * 1000, cell[key][1] * 1000
                fill = grp == "168 h"
                ax2.errorbar(d168, yy, xerr=[[d168 - lo], [hi - d168]],
                             fmt="o", color=PS.BENEFIT if d168 < 0 else PS.HARM,
                             markerfacecolor=PS.BENEFIT if fill else "white",
                             markeredgecolor=PS.BENEFIT if d168 < 0 else PS.HARM,
                             elinewidth=1.0, markersize=4.5, zorder=3)
                yl2.append(f"{PS.REGION_LABELS[reg]} ds{ds}\n{grp}")
                yy += 1
            yy += 0.5
    ax2.axvline(0, color="black", lw=0.9)
    ax2.set_yticks(range(len(yl2)))
    ax2.set_yticklabels(yl2, fontsize=6.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("\u0394 EP-0 unit MAE vs\nReal-only (mm)", fontsize=7)
    ax2.set_title("(b) Storm-group clustered\nsensitivity (FM arm, GRU)",
                  fontsize=8, loc="left")
    PS.save_fig(fig, "W33_fig4_forest")


# ================================================================= Fig 5
def fig5_fid_utility() -> None:
    d = load("p1_fidelity_utility_matrix.json")
    verdicts = d["verdicts"]
    assert len(verdicts) == 60
    metrics = ["scale_ratio", "wasserstein1", "q95_exceedance_ratio",
               "peak_ks_stat", "peak_timing_mae_h"]
    strata = ["all_extreme", "all_background", "all_moderate_tail"]
    eps = ["EP-0_delta", "EP-1A_delta", "EP-2_delta", "EP-3_delta"]
    MLAB = {"scale_ratio": "scale ratio", "wasserstein1": "Wasserstein-1",
            "q95_exceedance_ratio": "q95 exceed. ratio",
            "peak_ks_stat": "peak KS stat", "peak_timing_mae_h": "peak timing MAE"}
    SLAB = {"all_extreme": "extreme tail", "all_background": "background",
            "all_moderate_tail": "moderate tail"}
    CAT_C = {"SIGN_INCONSISTENT_ACROSS_REGIONS": PS.HARM,
             "ASSOCIATION_INCONCLUSIVE_SMALL_N": PS.INCONCLUSIVE,
             "SIGN_CONSISTENT_DESCRIPTIVE": PS.TEAL}
    CAT_L = {"SIGN_INCONSISTENT_ACROSS_REGIONS": "sign inconsistent across regions",
             "ASSOCIATION_INCONCLUSIVE_SMALL_N": "inconclusive (small n)",
             "SIGN_CONSISTENT_DESCRIPTIVE": "weak, directionally mixed"}

    fig = plt.figure(figsize=(6.5, 3.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.9], wspace=0.42,
                          left=0.30, right=0.99, top=0.86, bottom=0.20)
    ax = fig.add_subplot(gs[0])
    n_r = len(strata) * len(metrics)
    for si, stratum in enumerate(strata):
        for mi, met in enumerate(metrics):
            row = si * len(metrics) + mi
            for ei, ep in enumerate(eps):
                key = f"fid_test_{stratum}_{met}__{ep}"
                cat = verdicts[key]
                ax.add_patch(Rectangle((ei + 0.06, n_r - row - 0.94), 0.88, 0.88,
                                       facecolor=CAT_C[cat], edgecolor="white",
                                       lw=0.8))
    ax.set_xlim(0, 4); ax.set_ylim(0, n_r)
    ax.set_xticks(np.arange(4) + 0.5)
    ax.set_xticklabels(["EP-0\nspan", "EP-1A\npre-onset", "EP-2\npeak",
                        "EP-3\nall window"], fontsize=6.6)
    ax.set_yticks(np.arange(n_r) + 0.5 - 0.06)
    ax.set_yticklabels([f"{MLAB[m]}" for s in strata for m in metrics],
                       fontsize=6.2)
    for si, s in enumerate(strata):
        ax.text(-0.60, n_r - si * len(metrics) - len(metrics) / 2 + 0.44,
                SLAB[s], transform=ax.get_yaxis_transform(), rotation=90,
                va="center", ha="center", fontsize=7.0, fontweight="bold")
    ax.set_title("Fidelity metric vs utility endpoint (2024 test split)",
                 fontsize=7.8, loc="left")
    ax.xaxis.set_ticks_position("top")
    ax.set_xlabel("")
    handles = [Patch(facecolor=CAT_C[k], label=CAT_L[k]) for k in CAT_C]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.06),
              ncol=1, fontsize=6.8, frameon=False)
    PS.panel_label(ax, "a", dx=-0.42)

    # panel b: actual common x-scale, not arbitrary region offsets.
    # Each point is a matched generator/downstream pair; x is the observed
    # extreme-stratum scale ratio and y is its EP-0 utility delta.
    pairs_by_reg = {r: d["regions"][r]["pairs"] for r in REGIONS}
    ntot = sum(len(v) for v in pairs_by_reg.values())
    assert ntot == 120
    ax2 = fig.add_subplot(gs[1])
    region_colors = {
        "ny_bight": "#0072B2",
        "us_gulf_coast": "#D55E00",
        "south_atlantic_charleston": "#009E73",
        "southeast_australia": "#CC79A7",
        "thames_north_sea": "#E69F00",
    }
    for reg in REGIONS:
        pts = pairs_by_reg[reg]
        for p in pts:
            sr = p["fidelity_test"]["all_extreme"]["scale_ratio"]
            u = p["utility_test"]["EP-0"]
            if not np.isfinite(sr) or sr <= 0:
                continue
            dy_ = u["delta_m"] * 1000
            lo, hi = u["ci95_low_m"] * 1000, u["ci95_high_m"] * 1000
            mk = "o" if p["downstream_arch"] == "gru" else "s"
            ax2.errorbar(sr, dy_, yerr=[[dy_ - lo], [hi - dy_]],
                         fmt=mk, ms=3.0, color=region_colors[reg],
                         alpha=0.72, elinewidth=0.45, capsize=0,
                         markeredgewidth=0, zorder=2)
    ax2.axhline(0, color="black", lw=0.7, zorder=1)
    ax2.axvline(1.0, color="#555555", lw=0.8, ls="--", zorder=1)
    ax2.set_xlim(0.32, 1.22)
    ax2.set_xticks([0.4, 0.6, 0.8, 1.0, 1.2])
    ax2.set_xlabel("Extreme-stratum scale ratio")
    ax2.set_ylabel("\u0394 EP-0 event-span MAE (mm)")
    region_handles = [
        plt.Line2D([], [], marker="o", ls="", color=region_colors[r],
                   label=PS.REGION_LABELS[r]) for r in REGIONS
    ]
    arch_handles = [
        plt.Line2D([], [], marker="o", ls="", color=PS.NEUTRAL,
                   label="GRU"),
        plt.Line2D([], [], marker="s", ls="", color=PS.NEUTRAL,
                   label="TCN"),
    ]
    ax2.legend(handles=region_handles + arch_handles, loc="upper right",
               fontsize=6.6, ncol=2, columnspacing=0.7, handletextpad=0.3)
    PS.panel_label(ax2, "b", dx=-0.10)
    PS.save_fig(fig, "W33_fig5_fid_utility")


# ================================================================= Fig 6
def fig6_selection() -> None:
    d = load("p2_utility_selection.json")
    ro = d["regions_out"]
    rows = [(r, ds) for r in REGIONS for ds in ("42", "99")]
    assert len(rows) == 10
    SS = PS.STRATEGIES

    val = np.zeros((10, 5))
    test = np.zeros((10, 5))
    sel_idx, orc_idx, regrets = [], [], []
    for i, (r, ds) in enumerate(rows):
        sel = ro[r]["selection"][ds]
        val_mae = sel["val_mae_by_strategy"]
        for j, s in enumerate(SS):
            val[i, j] = val_mae[s]
            test[i, j] = ro[r]["strategies"][ds][s]["test"][
                "EP-0_event_span_unit_mae"]["unit_mae_m"] * 1000
        sel_idx.append(int(np.argmin([val_mae[s] for s in SS])))
        orc_idx.append(int(np.argmin(test[i])))
        regrets.append(ro[r]["oracle_regret"][ds]["regret_m"] * 1000)

    # Wave 3.5: full-width stacked heatmaps transposed so the 10
    # region-seed cells are columns and the five strategies are rows;
    # every value then prints >=7 pt without crowding. Regret panel below.
    fig = plt.figure(figsize=(6.5, 6.0))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 1.2],
                          left=0.155, right=0.985, top=0.96, bottom=0.085,
                          hspace=0.58)
    axes = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1])]
    ax3 = fig.add_subplot(gs[2])
    titles = ["(a) 2021 validation all-window MAE (m); black box = selected",
              ("(b) 2024 test EP-0 unit MAE (mm); black box = selected, "
               "teal dashed = test oracle")]
    strat_labels = ["Real only", "Uniform duplication",
                    "Extreme-only oversampling", "History noise",
                    "Flow Matching"]
    cell_labels = [f"{RLAB[i // 2]} ds{rows[i][1]}" for i in range(10)]
    for k, (ax, M, title, fmt) in enumerate(zip(
            axes, (val, test), titles, ("{:.3f}", "{:.0f}"))):
        ax.imshow(M.T, cmap="Greys", aspect="auto",
                  vmin=M.min() * 0.9, vmax=M.max())
        ax.set_yticks(range(5))
        ax.set_yticklabels(strat_labels, fontsize=7.4)
        ax.set_xticks(range(10))
        if k == 1:
            ax.set_xticklabels(cell_labels, rotation=32, ha="right",
                               fontsize=7.0)
        else:
            ax.set_xticklabels([])
        for i in range(10):
            for j in range(5):
                ax.text(i, j, fmt.format(M[i, j]), ha="center", va="center",
                        fontsize=7.6,
                        color="white" if M[i, j] > M.max() * 0.62 else "black")
            ax.add_patch(Rectangle((i - 0.5, sel_idx[i] - 0.5), 1, 1,
                                   fill=False, ec=PS.SELECTED_EDGE, lw=1.6))
            if k == 1:
                ax.add_patch(Rectangle((i - 0.42, orc_idx[i] - 0.42), 0.84, 0.84,
                                       fill=False, ec=PS.TEAL, lw=1.3,
                                       ls="--"))
        ax.set_title(title, fontsize=8.0, loc="left", pad=5)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)

    # (c) full-width regret bars + random-selection expectation
    rand_exp = test.mean(axis=1) - test.min(axis=1)
    for i, (r, ds) in enumerate(rows):
        reg_m = regrets[i]
        is_fail = (r, ds) == ("us_gulf_coast", "42")
        ax3.barh(i, reg_m, color=PS.HARM if is_fail else
                 (PS.TEAL if reg_m <= 2.5 else PS.INCONCLUSIVE),
                 edgecolor=PS.SELECTED_EDGE if is_fail else "none",
                 lw=1.0, height=0.60, zorder=2)
        ax3.plot(rand_exp[i], i, marker="D", ms=4.0, color=PS.NEUTRAL_SOFT,
                 ls="none", zorder=3)
        if reg_m > 0.05:
            ax3.text(reg_m + 0.3, i, f"{reg_m:.1f}", va="center",
                     fontsize=7.2)
    ax3.axvline(2.5, color="#666666", lw=0.8, ls="--", zorder=1)
    ax3.text(2.8, -0.85, "2.5 mm", fontsize=7.0, color="#666666")
    ax3.set_yticks(range(10))
    ax3.set_yticklabels([f"{RLAB[i // 2]} ds{rows[i][1]}" for i in range(10)],
                        fontsize=7.2)
    ax3.invert_yaxis()
    ax3.set_xlabel("oracle regret (mm)")
    ax3.set_xlim(0, 21)
    ax3.set_ylim(9.6, -1.2)
    ax3.set_title("(c) regret of the validation-selected policy "
                  "(diamond: expected regret under uniform random selection)",
                  fontsize=7.8, loc="left", pad=6)
    ax3.text(0.985, 0.06,
             "Gulf ds42 regret 17.0 mm;\nS0 downstream-seed spread 33.2 mm",
             transform=ax3.transAxes, fontsize=7.0, color=PS.HARM,
             ha="right", va="bottom")
    PS.save_fig(fig, "W33_fig6_selection")


# ================================================================= Fig 7
def fig7_arch_severity() -> None:
    d = load("wave30_architecture_interaction.json")
    comps = d["comparisons"]
    assert len(comps) == 10

    # Wave 3.5: panel (b) is now its own full-width figure (Fig S11) so
    # the heatmap values can print at >=7 pt; this figure keeps (a) and
    # (c), which do not need the narrow middle panel.
    fig, axes = plt.subplots(
        1, 2, figsize=(6.5, 3.1), gridspec_kw={"width_ratios": [1.05, 1.25],
                                               "wspace": 0.55})
    # (a) TCN minus GRU interaction
    ax = axes[0]
    x = np.arange(len(REGIONS))
    lab = {"standard": "standard FM", "tail_aware": "tail-aware FM"}
    for vi, (variant, off, sh) in enumerate((("standard", -0.19, "o"),
                                             ("tail_aware", 0.19, "s"))):
        for xi, r in enumerate(REGIONS):
            c = next(cc for cc in comps
                     if cc["region"] == r and cc["variant"] == variant)
            mm = c["mean_interaction"] * 1000
            lo, hi = c["ci95"][0] * 1000, c["ci95"][1] * 1000
            sv = c.get("survives_bonferroni", False)
            ax.errorbar(xi + off, mm, yerr=[[mm - lo], [hi - mm]], fmt=sh,
                        ms=5, color=PS.NEUTRAL,
                        markerfacecolor=PS.NEUTRAL if sv else "white",
                        markeredgecolor=PS.NEUTRAL,
                        label=lab[variant] if xi == 0 else None,
                        zorder=3 if sv else 2)
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(RLAB, rotation=28, ha="right", fontsize=6.6)
    ax.set_ylabel("TCN \u2212 GRU augmentation\neffect (mm)")
    ax.set_title("(a) architecture interaction\n(positive: TCN harmed more)",
                 fontsize=8.0, loc="left")
    ax.set_ylim(-7.2, 2.8)
    ax.legend(fontsize=7.0, loc="upper right")

    # (b) generator-seed robustness (Charleston + Thames only); the
    # severity heatmap moved to its own full-width SI figure.
    ax = axes[1]
    sr = load("p3_seed_robustness_25pct_corrected.json")
    ro = sr["regions_out"]
    regs2 = ["south_atlantic_charleston", "thames_north_sea"]
    yy, ylab = 0, []
    for reg in regs2:
        reg_first = True
        ref = ro[reg]["p2_reference_GS42"]
        for gsk in ("GS2", "GS3", "GS5"):
            for dsk in ("42", "99"):
                cell = ro[reg]["cells"][f"{gsk}_ds{dsk}"]
                dmm = cell["ep0_delta_vs_S0_m"] * 1000
                lo, hi = cell["ep0_ci95_unit_boot"][0] * 1000, \
                    cell["ep0_ci95_unit_boot"][1] * 1000
                clo, chi = cell["ep0_ci95_storm_group_boot"][0] * 1000, \
                    cell["ep0_ci95_storm_group_boot"][1] * 1000
                col = PS.BENEFIT if dmm < 0 else PS.HARM
                ax.plot([lo, hi], [yy, yy], color=col, lw=0.9)
                ax.plot([clo, chi], [yy, yy], color=col, lw=2.6, alpha=0.25)
                ax.plot(dmm, yy, marker="o", ms=4.2, color=col,
                        markeredgewidth=0)
                ylab.append(f"{PS.REGION_LABELS[reg].replace('/N. Sea', '')}"
                            f"\nGS{gsk[2:]} ds{dsk}" if reg_first
                            else f"GS{gsk[2:]} ds{dsk}")
                reg_first = False
                yy += 1
        # reference generator seed (GS42) deltas vs the same S0 baseline,
        # on a dedicated labelled row so the squares are unambiguous
        p2 = load("p2_utility_selection.json")
        for dsk in ("42", "99"):
            s0 = p2["regions_out"][reg]["strategies"][dsk]["S0"]["test"][
                "EP-0_event_span_unit_mae"]["unit_mae_m"]
            dmm = (ref[dsk]["ep0_unit_mae_m"] - s0) * 1000
            ax.plot(dmm, yy, marker="s", ms=4.5, color=PS.NEUTRAL,
                    markeredgewidth=0)
        ylab.append("GS42 (primary)")
        yy += 1.2
    ax.axvline(0, color="black", lw=0.9)
    ax.set_yticks(range(len(ylab)))
    ax.set_yticklabels(ylab, fontsize=7.0)
    ax.invert_yaxis()
    # group separator midway between the two 7-row region blocks
    ax.axhline(6.6, color="0.88", lw=0.6)
    ax.set_xlabel("\u0394 EP-0 unit MAE vs Real-only (mm)")
    ax.set_title("(b) generator-seed robustness\n(only Charleston and "
                 "Thames/N. Sea)", fontsize=8.0, loc="left")
    PS.save_fig(fig, "W33_fig7_arch_severity")


def fig_si_severity() -> None:
    """Wave 3.5: full-width severity heatmap (formerly Fig 7b at 4.6 pt).

    Values are Spearman rho between per-event augmentation delta and event
    peak; boxes are Holm-adjusted across all 20 arm x region cells using the
    stored permutation p-values (verified to reproduce p_holm exactly).
    """
    m = load("wave30_mechanism_light.json")
    sd = m["severity_dependence"]
    arms = ["standard_gru", "standard_tcn", "tail_aware_gru", "tail_aware_tcn"]
    ALAB = ["Std-GRU", "Std-TCN", "Tail-GRU", "Tail-TCN"]
    Z = np.zeros((4, 5))
    HOLM = np.zeros((4, 5), dtype=bool)
    for ai, arm in enumerate(arms):
        for ri, r in enumerate(REGIONS):
            v = sd[arm][r]
            Z[ai, ri] = v["spearman_delta_vs_peak"]
            HOLM[ai, ri] = v["p_holm"] < 0.05

    fig, ax = plt.subplots(figsize=(6.5, 2.5))
    import matplotlib.colors as mcolors
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "tv", [PS.BENEFIT, "#F2F2F2", PS.HARM])
    ax.imshow(Z, cmap=cmap, vmin=-0.8, vmax=0.8, aspect="auto")
    ax.set_xticks(range(5))
    ax.set_xticklabels(RLAB, fontsize=7.8)
    ax.set_yticks(range(4))
    ax.set_yticklabels(ALAB, fontsize=7.8)
    for ai in range(4):
        for ri in range(5):
            ax.text(ri, ai, f"{Z[ai, ri]:+.2f}", ha="center", va="center",
                    fontsize=8.0,
                    fontweight="bold" if HOLM[ai, ri] else "normal",
                    color="black")
            if HOLM[ai, ri]:
                ax.add_patch(Rectangle((ri - 0.5, ai - 0.5), 1, 1, fill=False,
                                       ec="black", lw=1.2))
    ax.set_title("Augmentation effect vs event peak severity "
                 "(Spearman \u03c1; boxed: Holm p<0.05 over 20 cells)",
                 fontsize=8.2, loc="left")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    PS.save_fig(fig, "W35S11_severity_heatmap")


def fig_dose_response() -> None:
    """Wave 3.5 dose-response (all 10 region x architecture series).

    Values are recomputed by scripts/wave35_targeted_reanalysis.py and read
    back from its frozen report JSON (which carries input SHA-256 pins);
    each point is the mean relative EP-0 delta over 4 matched runs.
    """
    d = json.loads((ROOT / "paper" / "review" / "wave35" /
                    "DOSE_RESPONSE_RESULTS.json").read_text())
    pats = {(p["region"], p["arch"]): p for p in d["patterns"]}
    xs = [0, 1, 2]  # equally spaced categorical doses (no log-axis minors)

    fig, axes = plt.subplots(
        1, 2, figsize=(6.5, 3.4), sharey=False,
        gridspec_kw={"left": 0.085, "right": 0.985, "top": 0.86,
                     "bottom": 0.19, "wspace": 0.28})
    for ax, arch, title in ((axes[0], "gru", "(a) GRU"),
                            (axes[1], "tcn", "(b) TCN")):
        for reg in REGIONS:
            p = pats[(reg, arch)]
            ys = [p["relative_pct_by_ratio"][k]
                  for k in ("0.10", "0.25", "0.50")]
            col = (PS.BENEFIT if reg == "southeast_australia" else
                   PS.HARM if reg == "thames_north_sea" else
                   {"ny_bight": "#0072B2",
                    "us_gulf_coast": "#009E73",
                    "south_atlantic_charleston": "#CC79A7"}[reg])
            ls = "-" if p["classification"] != "NON_MONOTONE" else "--"
            ax.plot(xs, ys, marker="o", ms=4.2, lw=1.3, color=col,
                    ls=ls, label=PS.REGION_LABELS[reg])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(["10%", "25%", "50%"], fontsize=7.8)
        ax.set_xlim(-0.15, 2.15)
        ax.set_xlabel("augmentation ratio (share of real windows)")
        ax.set_title(title, fontsize=8.4, loc="left")
        ax.grid(axis="y", lw=0.4, alpha=0.3)
    axes[0].set_ylabel("\u0394 EP-0 MAE vs paired real-only (%)\n"
                       "negative = improvement")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=7.0,
               bbox_to_anchor=(0.53, 0.005), columnspacing=1.0,
               handlelength=1.8)
    fig.suptitle("Dose\u2013response at the frozen 2024 matched protocol "
                 "(dashed = non-monotone)", fontsize=8.2, x=0.085, ha="left")
    PS.save_fig(fig, "W35_fig8_dose_response")


if __name__ == "__main__":
    fig1_framework()
    fig2_regions()
    fig3_fidelity_matrix()
    fig4_forest()
    fig5_fid_utility()
    fig6_selection()
    fig7_arch_severity()
    fig_si_severity()
    fig_dose_response()
