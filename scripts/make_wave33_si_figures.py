"""Wave 3.3 — redesigned supplementary figures S1-S10.

Every plotted value is read from committed immutable result artifacts
(data/results/*.json) or committed prediction arrays (data/predictions/
via np.load); no number is typed in by hand. Assertions pin artifact
sizes so a changed artifact fails loudly.

Outputs: paper/figures/W33S*_*.pdf/.svg/.png

Figure list
-----------
W33S1_event_census            complete dataset/event census
                              (source: wave27_event_set_audit.json)
W33S2_decomposition           SKIPPED — the residual/tide/total-water
                              decomposition (paper/figures/F4_decomposition.pdf,
                              scripts/make_wave18_figures.py) reads
                              target_timeline_v1.csv / tide_timeline_v1.csv
                              from the external licensed data root
                              /data/yingda/tidetail-data/..., which is NOT
                              committed under data/results/ or
                              data/predictions/. Not reproducible from
                              committed artifacts; not fabricated here.
W33S3_architecture_region     GRU vs TCN augmentation effect per region
                              (source: paired_significance_wave27.json)
W33S4_fidelity_matrix_full    per-season fidelity status matrix, 70 checkpoints
                              (source: wave30_generator_fidelity.json)
W33S5_representative_extremes two extreme-event trajectory panels
                              (source: data/predictions/v2/*.npz)
W33S6_numerical_failures      generator scale ratio by configuration
                              (source: wave27_model_recovery.json)
W33S7_physics_ablation        six-arm tail-calibration comparison
                              (source: wave32_tail_calibration.json)
W33S8_seed_robustness_detail  generator-seed robustness, Charleston + Thames
                              (sources: p3_seed_robustness_25pct_corrected.json,
                              p2_utility_selection.json)
W33S9_storm_group_sensitivity storm-group clustered sensitivity
                              (source: p3_storm_group_sensitivity.json)
W33S10_baseline_seed_variance real-only baseline MAE by forecaster seed
                              (source: paired_significance_wave27.json)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
RES = ROOT / "data" / "results"
PRED = ROOT / "data" / "predictions"

import plot_style as PS

PS.apply()
REGIONS = PS.REGION_ORDER
RLAB = [PS.REGION_LABELS[r] for r in REGIONS]
SC = PS.STATUS_COLORS


def load(name: str) -> dict:
    return json.loads((RES / name).read_text())


# ================================================================= S1
def s1_event_census() -> None:
    d = load("wave27_event_set_audit.json")
    dec = d["periods"]["2015-2024"]["regions"]
    boot = d["bootstrap_2024"]
    assert d["corrections"]["wave27_2024_bootstrap_extremes"] == 59
    pot = [dec[r]["primary_strict"]["pot_total"] for r in REGIONS]
    tc = [dec[r]["primary_strict"]["tc_total"] for r in REGIONS]
    uni = [dec[r]["primary_strict"]["union"] for r in REGIONS]
    units24 = [boot[r]["extreme_units"] for r in REGIONS]
    assert sum(units24) == 59

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0),
                             gridspec_kw={"wspace": 0.30, "bottom": 0.24})
    x = np.arange(len(REGIONS))

    ax = axes[0]
    ax.bar(x, pot, 0.58, color=PS.BENEFIT_LT, edgecolor="#777777", lw=0.4,
           label="POT clusters")
    ax.bar(x, tc, 0.58, bottom=pot, color=PS.HARM_LT, edgecolor="#777777",
           lw=0.4, label="tropical-cyclone events")
    ax.plot(x, uni, "o", color=PS.NEUTRAL, ms=4.5, ls="none",
            label="union (deduplicated)")
    for xi, u in zip(x, uni):
        ax.annotate(f"{u}", (xi, u), xytext=(4, 3), textcoords="offset points",
                    ha="left", fontsize=6.4, color=PS.NEUTRAL)
    ax.set_xticks(x)
    ax.set_xticklabels(RLAB, rotation=24, ha="right", fontsize=6.8)
    ax.set_ylabel("independent event units, 2015\u20132024")
    ax.set_ylim(0, max(np.array(pot) + np.array(tc)) * 1.18)
    ax.legend(frameon=False, fontsize=6.4, loc="upper right")
    ax.set_title("(a) 2015\u20132024 event census",
                 loc="left", fontweight="bold", fontsize=8.2)

    ax = axes[1]
    ax.bar(x, units24, 0.58, color=PS.NEUTRAL)
    for xi, v in zip(x, units24):
        ax.text(xi, v + 0.45, str(v), ha="center", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels(RLAB, rotation=24, ha="right", fontsize=6.8)
    ax.set_ylabel("extreme units, 2024 test")
    ax.set_ylim(0, max(units24) * 1.22)
    ax.set_title(f"(b) 2024 test extreme units (total {sum(units24)})",
                 loc="left", fontweight="bold", fontsize=8.2)
    PS.save_fig(fig, "W33S1_event_census")


# ================================================================= S3
def s3_architecture_region() -> None:
    d = load("paired_significance_wave27.json")
    assert d["family_size"] == 320
    gru, tcn = [], []
    for r in REGIONS:
        cmps = d["regions"][r]["comparisons"]
        assert len(cmps) == 64
        for arch, out in (("gru", gru), ("tcn", tcn)):
            vals = [c["extreme_units"]["delta_pct"] for c in cmps
                    if c["model"] == arch]
            assert len(vals) == 32
            out.append(float(np.mean(vals)))

    x = np.arange(len(REGIONS))
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.5, 3.0), gridspec_kw={"bottom": 0.22})
    ax.bar(x - w / 2, gru, w, color=PS.NEUTRAL, label="GRU forecaster")
    ax.bar(x + w / 2, tcn, w, color=PS.NEUTRAL_SOFT, label="TCN forecaster")
    ax.axhline(0, color="black", lw=0.8)
    span = max(abs(min(gru + tcn)), abs(max(gru + tcn)))
    ax.set_ylim(-span * 1.30, span * 1.30)
    for xi, (g, t) in enumerate(zip(gru, tcn)):
        ax.text(xi - w / 2, g + (0.5 if g >= 0 else -0.5), f"{g:+.1f}",
                ha="center", va="bottom" if g >= 0 else "top",
                fontsize=6.4, color=PS.NEUTRAL)
        ax.text(xi + w / 2, t + (0.5 if t >= 0 else -0.5), f"{t:+.1f}",
                ha="center", va="bottom" if t >= 0 else "top",
                fontsize=6.4, color="#666666")
    ax.set_xticks(x)
    ax.set_xticklabels(RLAB, rotation=18, ha="right", fontsize=7.0)
    ax.set_ylabel("mean extreme-window MAE\nchange vs real-only (%)")
    ax.legend(frameon=False, fontsize=6.8, loc="lower left", ncol=2)
    ax.set_title("Augmentation effect by region and forecaster "
                 "(negative = augmentation helps)",
                 loc="left", fontweight="bold", fontsize=8.2)
    PS.save_fig(fig, "W33S3_architecture_region")


# ================================================================= S4
FAMILIES = ["flow_matching", "tail_aware_fm", "cvae", "timegrad",
            "ddpm_cond", "wgan_gp", "diffusion_ts"]
FAMLAB = {"flow_matching": "Flow Matching", "tail_aware_fm": "Tail-aware FM",
          "cvae": "CVAE", "timegrad": "TimeGrad", "ddpm_cond": "DDPM",
          "wgan_gp": "WGAN-GP", "diffusion_ts": "Diffusion-TS"}
SEASONS = ["winter", "spring", "summer", "autumn"]


def s4_fidelity_matrix_full() -> None:
    d = load("wave30_generator_fidelity.json")
    regs = d["regions"]
    n_ckpt = sum(len(regs[r]["families"][f]["per_gen_seed"])
                 for r in REGIONS for f in FAMILIES)
    assert n_ckpt == 70, n_ckpt

    # row order: region block -> family block -> generator seed (42 above 99)
    rows, family_centres, region_centres, separators = [], [], [], []
    y = 0
    for reg in REGIONS:
        block_start = y
        for f in FAMILIES:
            for seed in ("42", "99"):
                rows.append((reg, f, seed, y))
                y += 1
            family_centres.append((FAMLAB[f], y - 1))
        region_centres.append((reg, (block_start + y - 1) / 2))
        separators.append(y - 0.5)
        y += 0.8
    n_rows = y

    cells = []  # (x, y, status, hatch, nan)
    for reg, f, seed, yy in rows:
        st = regs[reg]["families"][f]["per_gen_seed"][seed]["strata"]
        seasonal = [st[f"{s}_{kind}"] for s in SEASONS
                    for kind in ("background", "extreme")]
        # derived sampling-compatibility column (artifact: seasonal strata)
        if all(v["status"] == "NOT_EVALUATED" for v in seasonal):
            compat = "NOT_EVALUATED"
        elif any(v["status"] != "NOT_EVALUATED" and
                 ("scale_ratio" not in v or not np.isfinite(v["scale_ratio"]))
                 for v in seasonal):
            compat = "INCOMPATIBLE_NAN_OUTPUT"
        else:
            compat = "COMPATIBLE"
        cells.append((0, yy, compat, compat == "NOT_EVALUATED"))
        for k, s in enumerate(SEASONS):
            for kk, kind in enumerate(("background", "extreme")):
                v = st[f"{s}_{kind}"]
                cells.append((1 + k * 2 + kk, yy, v["status"],
                              v["status"] == "NOT_EVALUATED"))

    n_cols = 9
    fig, ax = plt.subplots(figsize=(6.5, 7.3),
                           gridspec_kw={"left": 0.315, "right": 0.985,
                                        "top": 0.885, "bottom": 0.125})
    for cx, cy, status, hatch in cells:
        ax.add_patch(Rectangle((cx + 0.06, cy + 0.08), 0.88, 0.84,
                               facecolor=SC[status], edgecolor="#666666",
                               lw=0.4, hatch="////" if hatch else None))
    for sep in separators[:-1]:
        ax.axhline(sep + 0.05, color="#CCCCCC", lw=0.5)

    ax.set_xlim(-0.1, n_cols)
    ax.set_ylim(n_rows, -0.6)
    ax.set_xticks(np.arange(n_cols) + 0.5)
    ax.set_xticklabels(["sampling\ncompat."] +
                       [f"{s[:3]} {'bg' if kind == 'background' else 'ext'}"
                        for s in SEASONS for kind in ("background", "extreme")],
                       fontsize=6.4)
    ax.xaxis.set_ticks_position("top")
    ax.tick_params(axis="x", length=0)
    family_labels = [lab for lab, _ in family_centres]
    ax.set_yticks([c for _, c in family_centres])
    ax.set_yticklabels(family_labels, fontsize=6.2)
    ax.tick_params(axis="y", length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    for reg, c in region_centres:
        ax.text(-0.335, c, PS.REGION_LABELS[reg], transform=trans, rotation=90,
                ha="center", va="center", fontsize=7.2, fontweight="bold",
                clip_on=False)

    handles = [
        Patch(facecolor=SC["COMPATIBLE"], edgecolor="#666666",
              label="sampling usable"),
        Patch(facecolor=SC["INCOMPATIBLE_NAN_OUTPUT"], edgecolor="#666666",
              label="invalid (NaN output)"),
        Patch(facecolor=SC["ACCEPTED"], edgecolor="#666666", label="ACCEPTED"),
        Patch(facecolor=SC["INCONCLUSIVE"], edgecolor="#666666",
              label="INCONCLUSIVE"),
        Patch(facecolor=SC["REJECTED"], edgecolor="#666666", label="REJECTED"),
        Patch(facecolor=SC["NOT_EVALUATED"], edgecolor="#666666", hatch="////",
              label="not evaluated (<2 windows)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.028),
              ncol=3, fontsize=6.2, frameon=False, handleheight=1.1,
              columnspacing=1.1)
    fig.text(0.01, 0.99, "70 frozen checkpoints: per-season stratified "
             "fidelity gates", fontsize=8.5, fontweight="bold",
             ha="left", va="top")
    PS.save_fig(fig, "W33S4_fidelity_matrix_full")


# ================================================================= S5
def s5_representative_extremes() -> None:
    cases = ["southeast_australia", "thames_north_sea"]
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.8),
                             gridspec_kw={"hspace": 0.44, "top": 0.90,
                                          "bottom": 0.09})
    for ax, region in zip(axes, cases):
        z0 = np.load(PRED / "v2" / f"{region}_A0_real_only_gru_seed42.npz")
        z3 = np.load(PRED / "v2" /
                     f"{region}_A3_fm_s42_ratio_0.1_gru_seed42.npz")
        obs = z0["obs_residual"]
        eids = z0["event_ids"]
        assert obs.shape[1] == 72 and z3["pred_residual"].shape == obs.shape
        # representative window: highest observed residual peak among genuine
        # independent event units (background windows carry sentinel -999)
        vmask = np.where(eids != -999)[0]
        peaks = obs.max(axis=1)
        k = int(vmask[np.argmax(peaks[vmask])])
        eid = int(eids[k])
        assert int(z3["event_ids"][k]) == eid, "window alignment mismatch"
        h = np.arange(72)
        ax.plot(h, obs[k], color="black", lw=1.6, label="observed")
        ax.plot(h, z0["pred_residual"][k], color=PS.BENEFIT, lw=1.2,
                label="real-only GRU")
        ax.plot(h, z3["pred_residual"][k], color=PS.HARM, lw=1.2,
                label="FM-augmented GRU")
        r0 = float(np.sqrt(np.mean((z0["pred_residual"][k] - obs[k]) ** 2)))
        r3 = float(np.sqrt(np.mean((z3["pred_residual"][k] - obs[k]) ** 2)))
        allv = np.concatenate([obs[k], z0["pred_residual"][k],
                               z3["pred_residual"][k]])
        pad = 0.10 * (allv.max() - allv.min())
        ax.set_ylim(allv.min() - pad, allv.max() + pad)
        ax.set_xlim(-1.5, 72.5)
        ax.set_title(PS.REGION_LABELS[region], loc="left", fontweight="bold",
                     fontsize=8.2)
        ax.text(0.012, 0.97,
                f"72 h RMSE  real-only {r0:.3f} m \u00b7 "
                f"FM-augmented {r3:.3f} m",
                transform=ax.transAxes, ha="left", va="top", fontsize=6.5)
        ax.set_ylabel("residual (m)")
    axes[-1].set_xlabel("forecast horizon (h)")
    handles = [Line2D([], [], color="black", lw=1.6, label="observed"),
               Line2D([], [], color=PS.BENEFIT, lw=1.2, label="real-only GRU"),
               Line2D([], [], color=PS.HARM, lw=1.2,
                      label="FM-augmented GRU")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 0.99),
               ncol=3, frameon=False, fontsize=6.8, handlelength=1.5,
               columnspacing=1.2)
    PS.save_fig(fig, "W33S5_representative_extremes")


# ================================================================= S6
def s6_numerical_failures() -> None:
    d = load("wave27_model_recovery.json")
    cfg = [
        ("VAE", "vae", "legacy_scalar", "scalar"),
        ("VAE", "vae", "repaired_linear_warmup", "linear\nwarm-up"),
        ("TimeGrad", "timegrad", "legacy_ignored_memory_w24", "AR memory\nw24"),
        ("TimeGrad", "timegrad", "repaired_ar_memory_sum_w64",
         "AR memory\nsum w64"),
        ("TimeGrad", "timegrad", "repaired_ar_memory_mean_w64",
         "AR memory\nmean w64"),
        ("Diffusion-TS", "diffusion_ts", "legacy_fourier_noise", "Fourier\nnoise"),
        ("Diffusion-TS", "diffusion_ts", "repaired_fourier_x0", "Fourier\nx0"),
    ]
    assert len(cfg) == 7
    vals = np.array([d[model][key]["fidelity"]["scale_ratio"]
                     for _, model, key, _ in cfg], dtype=float)
    labels = [f"{fam}\n{lab}" for fam, _, _, lab in cfg]

    fig, ax = plt.subplots(figsize=(6.5, 3.0), gridspec_kw={"bottom": 0.20})
    ax.axhspan(0.5, 2.0, color=PS.TEAL, alpha=0.13, zorder=0)
    x = np.arange(len(vals))
    finite = vals[np.isfinite(vals)]
    top = float(finite.max()) * 5
    shown = np.where(np.isfinite(vals), vals, top * 0.75)
    colors = [PS.HARM if (not np.isfinite(v)) or (v > 2.0 or v < 0.5)
              else PS.INCONCLUSIVE for v in vals]
    bars = ax.bar(x, shown, 0.6, color=colors, zorder=2)
    for b, v in zip(bars, vals):
        if not np.isfinite(v):
            b.set_hatch("////")
            b.set_edgecolor(PS.HARM)
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks([1, 10, 100, 1000, 10000, 100000])
    ax.set_yticklabels(["1", "10", "100", "1,000", "10,000", "100,000"],
                       fontsize=7.6)
    ax.set_ylim(min(0.25, float(finite.min()) / 2.5), top)
    for xi, v in zip(x, vals):
        txt = "NaN" if not np.isfinite(v) else f"{v:.3g}"
        ax.text(xi, shown[xi] * 1.18, txt, ha="center", fontsize=7.4)
    ax.text(0.02, 0.97, "fidelity gate 0.5\u20132.0", transform=ax.transAxes,
            fontsize=7.4, color="#0B5A50", va="top", ha="left")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.4)
    ax.set_ylabel("generated / real\nscale ratio (log)")
    ax.set_title("Generator numerical state: scale ratio by configuration "
                 "(Charleston, 20k windows)", loc="left", fontweight="bold",
                 fontsize=8.2)
    PS.save_fig(fig, "W33S6_numerical_failures")


# ================================================================= S7
def s7_physics_ablation() -> None:
    d = load("wave32_tail_calibration.json")
    regions = ["southeast_australia", "thames_north_sea"]
    arms = ["standard_fm", "tail_aware_fm", "quantile_calibrated_fm",
            "fidelity_selected_fm", "oversampling", "history_noise"]
    arm_labels = ["standard FM", "tail-aware FM", "quantile-calibrated FM",
                  "fidelity-selected FM", "real oversampling",
                  "history-noise perturbation"]
    gen_arms = set(arms[:4])
    assert set(arms) == set(d["regions"][regions[0]]["stage_b"]["arms"])
    n_pairs = d["regions"][regions[0]]["stage_b"]["arms"]["standard_fm"][
        "per_seed"]["42"]["paired_event_stats"]["n_pairs"]

    fig, ax = plt.subplots(figsize=(6.5, 3.4),
                           gridspec_kw={"left": 0.265, "right": 0.975,
                                        "top": 0.965, "bottom": 0.155})
    block_base = {"southeast_australia": 7.0, "thames_north_sea": 0.0}
    ylims, xvals = [], []
    for ri, region in enumerate(regions):
        base = block_base[region]
        for ai, arm in enumerate(arms):
            ao = d["regions"][region]["stage_b"]["arms"][arm]
            mean = ao["mean_delta_pct"]
            seeds = [ao["per_seed"][s]["delta_pct_vs_A0"] for s in ao["per_seed"]]
            assert len(seeds) == 2
            lo, hi = min(seeds), max(seeds)
            y = base + (5 - ai)          # arm 0 at the top of each block
            color = PS.BENEFIT if mean < 0 else PS.HARM
            ax.barh(y, mean, height=0.62, color=color,
                    alpha=1.0 if arm in gen_arms else 0.5, zorder=3)
            ax.errorbar(mean, y, xerr=[[mean - lo], [hi - mean]], fmt="none",
                        ecolor="#333333", elinewidth=0.9, capsize=2, zorder=4)
            xr = hi if mean >= 0 else lo
            ax.text(xr + (0.18 if mean >= 0 else -0.18), y, f"{mean:+.1f}",
                    va="center", ha="left" if mean >= 0 else "right",
                    fontsize=6.4, color="#333333")
            ylims += [y - 0.62, y + 0.62]
            xvals += [lo, hi, mean]
    ax.axvline(0, color="black", lw=0.9, zorder=2)

    ax.set_yticks([block_base[r] + (5 - ai) for r in regions
                   for ai in range(len(arms))])
    ax.set_yticklabels([lab for r in regions for lab in arm_labels],
                       fontsize=6.8)
    ax.tick_params(axis="y", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlim(min(xvals) * 1.25 - 0.5, max(xvals) * 1.25 + 1.0)
    ax.set_ylim(min(ylims) - 1.15, max(ylims) + 1.75)
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    region_note = {"southeast_australia": "SE Australia \u2014 augmentation helps",
                   "thames_north_sea": "Thames / N. Sea \u2014 augmentation harms"}
    for region in regions:
        ax.text(0.99, block_base[region] + 6.0, region_note[region],
                transform=trans, ha="right", va="bottom", fontsize=7.2,
                fontweight="bold")
    ax.text(0.015, 0.995,
            f"n = {n_pairs} paired event units per arm \u00d7 seed; "
            f"bar: mean over 2 generator seeds,\n"
            f"whisker: per-seed range; faded: non-generative control",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.4)
    ax.set_xlabel("extreme-event MAE change vs real-only (%), GRU")
    handles = [
        Patch(facecolor=PS.BENEFIT, label="improves"),
        Patch(facecolor=PS.HARM, label="harms"),
        Patch(facecolor="#999999", alpha=0.5, label="non-generative control"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=6.5,
              handlelength=1.3)
    PS.save_fig(fig, "W33S7_physics_ablation")


# ================================================================= S8
def s8_seed_robustness_detail() -> None:
    sr = load("p3_seed_robustness_25pct_corrected.json")
    p2 = load("p2_utility_selection.json")
    ro = sr["regions_out"]
    regs2 = ["south_atlantic_charleston", "thames_north_sea"]
    for r in regs2:
        assert len(ro[r]["cells"]) == 6

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.1), sharey=False,
                             gridspec_kw={"wspace": 0.24, "bottom": 0.30,
                                          "top": 0.86})
    for ax, region in zip(axes, regs2):
        rv = ro[region]
        s0 = p2["regions_out"][region]["strategies"]
        allv = []
        for gi, gs in enumerate(("2", "3", "5")):
            for di, ds in enumerate(("42", "99")):
                cell = rv["cells"][f"GS{gs}_ds{ds}"]
                dmm = cell["ep0_delta_vs_S0_m"] * 1000
                lo, hi = (cell["ep0_ci95_unit_boot"][0] * 1000,
                          cell["ep0_ci95_unit_boot"][1] * 1000)
                clo, chi = (cell["ep0_ci95_storm_group_boot"][0] * 1000,
                            cell["ep0_ci95_storm_group_boot"][1] * 1000)
                col = PS.BENEFIT if dmm < 0 else PS.HARM
                x = gi + (di - 0.5) * 0.22
                ax.plot([x, x], [lo, hi], color=col, lw=0.9, zorder=2)
                ax.plot([x, x], [clo, chi], color=col, lw=3.4, alpha=0.28,
                        zorder=1, solid_capstyle="butt")
                ax.plot(x, dmm, marker="o", ms=4.4, color=col,
                        markeredgewidth=0, zorder=3)
                allv += [lo, hi]
        # primary generator seed reference (squares, same S0 baseline)
        for di, ds in enumerate(("42", "99")):
            s0_mae = s0[ds]["S0"]["test"]["EP-0_event_span_unit_mae"]["unit_mae_m"]
            dmm = (rv["p2_reference_GS42"][ds]["ep0_unit_mae_m"] - s0_mae) * 1000
            x = 3 + (di - 0.5) * 0.22
            ax.plot(x, dmm, marker="s", ms=5, color=PS.NEUTRAL,
                    markeredgewidth=0, zorder=3)
            allv += [dmm]
        lo_all, hi_all = min(allv), max(allv)
        pad = 0.10 * (hi_all - lo_all)
        ax.set_ylim(lo_all - pad, hi_all + pad)
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["GS2", "GS3", "GS5", "GS42\n(primary)"],
                           fontsize=7.6)
        ax.set_title(PS.REGION_LABELS[region], loc="left", fontweight="bold",
                     fontsize=8.2)
        # variance components are reported in the manuscript; printing
        # them inside the panel crossed the zero line and clipped CIs
    axes[0].set_ylabel("\u0394 EP-0 event-span unit MAE\nvs real-only (mm)")
    handles = [
        Line2D([], [], color="#555555", lw=0.9, label="unit-bootstrap CI"),
        Line2D([], [], color="#555555", lw=3.4, alpha=0.35,
               label="storm-group CI"),
        Line2D([], [], marker="s", ls="none", color=PS.NEUTRAL, ms=5,
               label="primary seed (reference)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.06),
               ncol=3, frameon=False, fontsize=7.2, handlelength=1.6,
               columnspacing=1.2)
    fig.text(0.01, 0.985, "Generator-seed robustness \u2014 Charleston and "
             "Thames only", fontsize=8.5, fontweight="bold",
             ha="left", va="top")
    PS.save_fig(fig, "W33S8_seed_robustness_detail")


# ================================================================= S9
def s9_storm_group_sensitivity() -> None:
    d = load("p3_storm_group_sensitivity.json")
    ro = d["regions_out"]
    counts = {r: {k: ro[r]["group_counts"][k]["n_groups"]
                  for k in ("48h", "168h", "336h")} for r in ro}
    assert counts["south_atlantic_charleston"] == {"48h": 13, "168h": 13,
                                                   "336h": 9}
    assert counts["thames_north_sea"] == {"48h": 8, "168h": 8, "336h": 5}
    for r in ro:
        assert len(ro[r]["cells"]) == 8

    gseq = ["GS2", "GS3", "GS42", "GS5"]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2), sharey=False,
                             gridspec_kw={"wspace": 0.24, "bottom": 0.30,
                                          "top": 0.82})
    for ax, region in zip(axes, ro):
        allv = []
        for gi, gsk in enumerate(gseq):
            for di, ds in enumerate(("42", "99")):
                cell = ro[region]["cells"][f"{gsk}_ds{ds}"]
                dmm = cell["delta_vs_S0_m"] * 1000
                col = PS.BENEFIT if dmm < 0 else PS.HARM
                x = gi + (di - 0.5) * 0.22
                is_open = ds == "99"
                if cell.get("ci95_cluster_168h") is not None:
                    lo, hi = cell["ci95_cluster_168h"][0] * 1000, \
                        cell["ci95_cluster_168h"][1] * 1000
                    ax.plot([x - 0.03, x - 0.03], [lo, hi], color=col,
                            lw=1.0, zorder=2)
                    allv += [lo, hi]
                if cell.get("ci95_cluster_336h") is not None:
                    lo, hi = cell["ci95_cluster_336h"][0] * 1000, \
                        cell["ci95_cluster_336h"][1] * 1000
                    ax.plot([x + 0.03, x + 0.03], [lo, hi], color=col,
                            lw=1.0, ls=(0, (2, 1.6)), zorder=2)
                    allv += [lo, hi]
                ax.plot(x, dmm, marker="o" if gsk != "GS42" else "s",
                        ms=4.4,
                        markerfacecolor="white" if is_open else col,
                        markeredgecolor=col, markeredgewidth=0.9, zorder=3)
                allv += [dmm]
        lo_all, hi_all = min(allv), max(allv)
        pad = 0.10 * (hi_all - lo_all)
        ax.set_ylim(lo_all - pad, hi_all + pad)
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_xticks(range(len(gseq)))
        ax.set_xticklabels(gseq, fontsize=6.8)
        ax.set_xlabel("generator seed", fontsize=7.5)
        cg = counts[region]
        ax.set_title(PS.REGION_LABELS[region], loc="left", fontweight="bold",
                     fontsize=8.2, pad=16)
        ax.text(0.0, 1.045,
                f"storm groups: 48h n={cg['48h']} \u00b7 "
                f"168h n={cg['168h']} \u00b7 336h n={cg['336h']}",
                transform=ax.transAxes, fontsize=6.2, color="#444444",
                ha="left", va="bottom")
    axes[0].set_ylabel("\u0394 EP-0 unit MAE vs\nreal-only (mm)")
    handles = [
        Line2D([], [], color="#555555", lw=1.0, label="168 h clustered CI"),
        Line2D([], [], color="#555555", lw=1.0, ls=(0, (2, 1.6)),
               label="336 h clustered CI"),
        Line2D([], [], marker="o", ls="none", markerfacecolor="#555555",
               markeredgecolor="#555555", ms=4.4, label="downstream seed 42"),
        Line2D([], [], marker="o", ls="none", markerfacecolor="white",
               markeredgecolor="#555555", ms=4.4, label="downstream seed 99"),
        Line2D([], [], marker="s", ls="none", markerfacecolor="white",
               markeredgecolor="#555555", ms=4.4,
               label="primary generator seed"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02),
               ncol=5, frameon=False, fontsize=6.0, handlelength=1.5,
               columnspacing=0.8, handletextpad=0.4)
    fig.text(0.01, 0.985, "Storm-group clustered sensitivity "
             "(FM-augmented GRU)", fontsize=8.5, fontweight="bold",
             ha="left", va="top")
    PS.save_fig(fig, "W33S9_storm_group_sensitivity")


# ================================================================= S10
def s10_baseline_seed_variance() -> None:
    d = load("paired_significance_wave27.json")
    fig, ax = plt.subplots(figsize=(6.5, 3.0), gridspec_kw={"bottom": 0.22})
    allv = []
    for i, r in enumerate(REGIONS):
        cmps = d["regions"][r]["comparisons"]
        assert len(cmps) == 64
        for j, (arch, col, off) in enumerate((("gru", PS.NEUTRAL, -0.18),
                                              ("tcn", PS.NEUTRAL_SOFT, 0.18))):
            by_seed = {}
            for c in cmps:
                if c["model"] == arch:
                    by_seed.setdefault(c["baseline_seed"], []).append(
                        c["extreme_units"]["a0_mean_mae"])
            assert sorted(by_seed) == [42, 99]
            for s, v in by_seed.items():
                assert len(v) == 16 and len(set(np.round(v, 6))) == 1, (r, s)
            vals = [float(np.mean(by_seed[s])) for s in (42, 99)]
            xs = [i + off - 0.055, i + off + 0.055]
            ax.vlines(i + off, min(vals), max(vals), color=col, lw=1.0,
                      alpha=0.7, zorder=2)
            ax.scatter(xs, vals, s=24, color=col, zorder=3, linewidths=0)
            allv += vals
    ax.set_ylim(0, max(allv) * 1.18)
    ax.set_xticks(range(len(REGIONS)))
    ax.set_xticklabels(RLAB, rotation=18, ha="right", fontsize=7.0)
    ax.set_ylabel("real-only extreme-window MAE (m)")
    handles = [
        Line2D([], [], marker="o", ls="none", color=PS.NEUTRAL, ms=5,
               label="GRU forecaster"),
        Line2D([], [], marker="o", ls="none", color=PS.NEUTRAL_SOFT, ms=5,
               label="TCN forecaster"),
        Line2D([], [], ls="-", color="#888888", lw=1.0,
               label="pair of forecaster training seeds (42, 99)"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=6.6, loc="upper left",
              ncol=1)
    ax.set_title("Real-only baseline variance across forecaster training "
                 "seeds", loc="left", fontweight="bold", fontsize=8.2)
    PS.save_fig(fig, "W33S10_baseline_seed_variance")


if __name__ == "__main__":
    s1_event_census()
    # W33S2_decomposition: SKIPPED — source timelines are external
    # licensed CSVs, not committed artifacts (see module docstring).
    s3_architecture_region()
    s4_fidelity_matrix_full()
    s5_representative_extremes()
    s6_numerical_failures()
    s7_physics_ablation()
    s8_seed_robustness_detail()
    s9_storm_group_sensitivity()
    s10_baseline_seed_variance()
