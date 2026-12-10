#!/usr/bin/env python3
"""Wave 3.5 targeted retrospective re-analyses (no training, no new data).

Implements the rules frozen in
``paper/review/wave35/ANALYSIS_PROTOCOL_FROZEN.md``:

* E2 event-level fidelity status/inference census;
* dose-response over all 120 matched pairs at ratios 0.10/0.25/0.50;
* validation-selection regret references and random-selection null;
* severity Holm recomputation, power/MDE approximations, cluster counts;
* cross-region overlap census and target-variance rival hypothesis.

Every input is a committed immutable artifact. Outputs are JSON files under
``paper/review/wave35/``. The analysis is retrospective/exploratory: the
test predictions existed before this wave and no selection rule is tuned.

Run: python3 scripts/wave35_targeted_reanalysis.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "data" / "results"
OUT = ROOT / "paper" / "review" / "wave35"
REGIONS = ["south_atlantic_charleston", "ny_bight", "us_gulf_coast",
           "southeast_australia", "thames_north_sea"]
SHORT = {"south_atlantic_charleston": "charleston", "ny_bight": "ny_bight",
         "us_gulf_coast": "us_gulf", "southeast_australia": "se_australia",
         "thames_north_sea": "thames"}
STRATEGIES = ["S0", "S1u25", "S1e25", "S2n25", "S3fm25"]
Z = stats.norm.ppf


def load(name: str) -> dict:
    return json.loads((RES / name).read_text())


def sha256(name: str) -> str:
    return hashlib.sha256((RES / name).read_bytes()).hexdigest()


def write(name: str, payload: dict) -> None:
    payload["analysis"] = "retrospective / exploratory; no prospective claim"
    payload["input_sha256"] = {n: sha256(n) for n in payload.pop("_inputs")}
    (OUT / name).write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")


def holm(pvals: list[float]) -> list[float]:
    """Standard Holm step-down adjusted p-values (family = all cells given)."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return [float(x) for x in adj]


# ---------------------------------------------------------------- E2 census
def e2_census(fid: dict) -> dict:
    out: dict = {"rule": "E2_event_level.all_extreme; status = frozen "
                         "historical gate, inference = declared small-n rule",
                 "families": {}}
    for fam in ("flow_matching", "tail_aware_fm"):
        cells = []
        for reg in REGIONS:
            for seed in ("42", "99"):
                e = fid["regions"][reg]["families"][fam]["per_gen_seed"][
                    seed]["E2_event_level"]["all_extreme"]
                cells.append({"region": reg, "generator_seed": int(seed),
                              "status": e["status"],
                              "inference": e.get("inference"),
                              "n_events": e["n_events"],
                              "n_windows": e["n_windows"],
                              "n_failures": len(e.get("failures", []))})
        statuses = [c["status"] for c in cells]
        infs = [c["inference"] for c in cells]
        out["families"][fam] = {
            "n_cells": len(cells),
            "status_counts": {s: statuses.count(s)
                              for s in sorted(set(statuses))},
            "inference_counts": {s: infs.count(s) for s in sorted(set(infs))},
            "n_events_range": [min(c["n_events"] for c in cells),
                               max(c["n_events"] for c in cells)],
            "rejected_cells": [f"{c['region']}/gs{c['generator_seed']}"
                               for c in cells if c["status"] == "REJECTED"],
            "cells": cells,
        }
    return out


# ------------------------------------------------------------ dose-response
def dose_analysis(matrix: dict) -> dict:
    rows = []
    for reg in REGIONS:
        pairs = matrix["regions"][reg]["pairs"]
        assert len(pairs) == 24
        for p in pairs:
            u = p["utility_test"]["EP-0"]
            rows.append({
                "region": reg, "arch": p["downstream_arch"],
                "ratio": float(p["augmentation_ratio"]),
                "gen_seed": p["generator_seed"],
                "ds_seed": p["downstream_seed"],
                "delta_m": u["delta_m"], "relative_pct": u["relative_pct"],
                "ci95_low_m": u["ci95_low_m"], "ci95_high_m": u["ci95_high_m"],
                "n_units": u["n_units"],
            })
    assert len(rows) == 120
    assert {r["ratio"] for r in rows} == {0.1, 0.25, 0.5}

    cells = []
    for reg in REGIONS:
        for arch in ("gru", "tcn"):
            for ratio in (0.1, 0.25, 0.5):
                sub = [r for r in rows if r["region"] == reg
                       and r["arch"] == arch and r["ratio"] == ratio]
                assert len(sub) == 4
                dm = np.array([r["delta_m"] for r in sub])
                pc = np.array([r["relative_pct"] for r in sub])
                cells.append({
                    "region": reg, "arch": arch, "ratio": ratio, "n_runs": 4,
                    "mean_delta_mm": float(dm.mean() * 1000),
                    "median_delta_mm": float(np.median(dm) * 1000),
                    "min_delta_mm": float(dm.min() * 1000),
                    "max_delta_mm": float(dm.max() * 1000),
                    "mean_relative_pct": float(pc.mean()),
                    "n_runs_improved": int((dm < 0).sum()),
                    "mean_n_units": float(np.mean([r["n_units"] for r in sub])),
                })

    patterns = []
    for reg in REGIONS:
        for arch in ("gru", "tcn"):
            ser = [c for c in cells if c["region"] == reg
                   and c["arch"] == arch]
            ser.sort(key=lambda c: c["ratio"])
            m = [c["mean_relative_pct"] for c in ser]
            mm = [c["mean_delta_mm"] for c in ser]
            d1, d2 = m[1] - m[0], m[2] - m[1]
            if d1 > 0 and d2 > 0:
                cls = "INCREASING_HARM"
            elif d1 < 0 and d2 < 0:
                cls = "DECREASING_DELTA"
            else:
                cls = "NON_MONOTONE"
            rho = stats.spearmanr([0.1, 0.25, 0.5], m).statistic
            patterns.append({
                "region": reg, "arch": arch,
                "relative_pct_by_ratio": dict(zip(["0.10", "0.25", "0.50"], m)),
                "delta_mm_by_ratio": dict(zip(["0.10", "0.25", "0.50"], mm)),
                "successive_pp": [d1, d2],
                "contrast_0.5_minus_0.1_pp": m[2] - m[0],
                "contrast_0.5_minus_0.1_mm": mm[2] - mm[0],
                "classification": cls,
                "spearman_dose_vs_mean_rho": float(rho),
            })

    region_summary = []
    for reg in REGIONS:
        both = [p for p in patterns if p["region"] == reg]
        pooled = []
        for ratio in (0.1, 0.25, 0.5):
            vals = [r["relative_pct"] for r in rows
                    if r["region"] == reg and r["ratio"] == ratio]
            mms = [r["delta_m"] for r in rows
                   if r["region"] == reg and r["ratio"] == ratio]
            pooled.append({"ratio": ratio, "n_runs": len(vals),
                            "mean_relative_pct": float(np.mean(vals)),
                            "mean_delta_mm": float(np.mean(mms) * 1000)})
        region_summary.append({
            "region": reg,
            "by_arch": {p["arch"]: p["classification"] for p in both},
            "same_class_both_arch": both[0]["classification"]
            == both[1]["classification"],
            "pooled_over_arch": pooled,
            "contrast_0.5_minus_0.1_pp": pooled[2]["mean_relative_pct"]
            - pooled[0]["mean_relative_pct"],
        })

    # fidelity inputs: one vector per region x generator seed, repeated over
    # ratio/architecture/downstream seed
    fid_rep = {}
    for reg in REGIONS:
        per_gs = {}
        for gs in (42, 99):
            vectors = set()
            for p in matrix["regions"][reg]["pairs"]:
                if p["generator_seed"] != gs:
                    continue
                fx = p["fidelity_test"]["all_extreme"]
                vectors.add(tuple(sorted(
                    (k, round(float(v), 10)) for k, v in fx.items()
                    if isinstance(v, (int, float)))))
            per_gs[str(gs)] = len(vectors)
        fid_rep[reg] = {"distinct_fidelity_vectors": sum(per_gs.values()),
                        "per_generator_seed": per_gs,
                        "n_pairs": 24}

    # p2 GRU-only control reproduction at 0.25
    p2 = load("p2_utility_selection.json")
    controls = []
    for reg in REGIONS:
        for ds in ("42", "99"):
            sd = p2["regions_out"][reg]["strategies"][ds]
            ep = {s: sd[s]["test"]["EP-0_event_span_unit_mae"][
                "unit_mae_m"] for s in STRATEGIES}
            fm_gain = ep["S0"] - ep["S3fm25"]
            best_ctrl_s = max(("S1u25", "S1e25", "S2n25"),
                              key=lambda s: ep["S0"] - ep[s])
            ctrl_gain = ep["S0"] - ep[best_ctrl_s]
            controls.append({
                "region": reg, "downstream_seed": int(ds),
                "ep0_mm": {s: ep[s] * 1000 for s in STRATEGIES},
                "fm_gain_mm": fm_gain * 1000,
                "best_non_generative_control": best_ctrl_s,
                "best_control_gain_mm": ctrl_gain * 1000,
                "control_reproduces_fm_fraction":
                    (ctrl_gain / fm_gain) if fm_gain > 0 else None,
                "fm_minus_best_control_mm": (ep["S3fm25"] - ep[best_ctrl_s])
                * 1000,
            })

    return {
        "scope": "all 120 pairs; EP-0; equal run weighting; 2024 only; "
                 "retrospective and exploratory",
        "n_pairs": len(rows),
        "run_level_rows": rows,
        "region_arch_ratio_means": cells,
        "patterns": patterns,
        "region_summary": region_summary,
        "fidelity_repetition_audit": fid_rep,
        "non_generative_control_reproduction_p2_gru": controls,
        "limitations": [
            ("Three dose levels; four correlated runs per cell; no independent "
             "dose randomisation and no significance claim for monotonicity."),
            ("Fidelity values are constant within region x generator seed: "
             "24 pairs carry only two distinct fidelity vectors, so pair-level "
             "rank associations are pseudo-replicated."),
            ("Non-generative controls exist only at ratio 0.25 (p2, GRU); "
             "dose-resolved FM-versus-control gaps are not identifiable."),
            ("The 2024 test units overlap across seeds and architectures; no "
             "unit-level pooling or causal interpretation is made."),
        ],
        "_inputs": ["p1_fidelity_utility_matrix.json",
                     "p2_utility_selection.json"],
    }


# ------------------------------------------------------------- selection
def selection_audit() -> dict:
    d = load("p2_utility_selection.json")
    rng = np.random.default_rng(20261210)
    cells = []
    for reg in REGIONS:
        for ds in ("42", "99"):
            rv = d["regions_out"][reg]
            sd = rv["strategies"][ds]
            ep = {s: sd[s]["test"]["EP-0_event_span_unit_mae"][
                "unit_mae_m"] for s in STRATEGIES}
            sel = rv["selection"][ds]["selected_strategy"]
            best = min(ep, key=ep.get)
            regrets = {s: (ep[s] - ep[best]) * 1000 for s in STRATEGIES}
            val = rv["selection"][ds]["val_mae_by_strategy"]
            cells.append({
                "region": reg, "downstream_seed": int(ds),
                "selected": sel, "best_on_test": best,
                "ep0_test_mm": {s: ep[s] * 1000 for s in STRATEGIES},
                "val_all_window_mae_m": val,
                "regret_mm": regrets,
                "selected_regret_mm": regrets[sel],
                "random_expected_regret_mm": float(
                    np.mean([regrets[s] for s in STRATEGIES])),
                "always_s0_regret_mm": regrets["S0"],
                "always_fm_regret_mm": regrets["S3fm25"],
                "val_test_spearman": float(stats.spearmanr(
                    [val[s] for s in STRATEGIES],
                    [ep[s] for s in STRATEGIES]).statistic),
                "val_best_margin_m_to_second": float(
                    sorted(val.values())[1] - min(val.values())),
            })
    regrets = np.array([c["selected_regret_mm"] for c in cells])
    rand_exp = np.array([c["random_expected_regret_mm"] for c in cells])
    s0 = np.array([c["always_s0_regret_mm"] for c in cells])
    fm = np.array([c["always_fm_regret_mm"] for c in cells])

    # full random-selection distribution, fixed seed, 200k draws
    R = 200_000
    choice = rng.integers(0, 5, size=(R, len(cells)))
    regret_matrix = np.array([[c["regret_mm"][s] for s in STRATEGIES]
                              for c in cells])
    sampled = regret_matrix.T[choice]  # (R, n_cells)
    mean_regret = sampled.mean(axis=1)
    n_within_25 = (sampled <= 2.5).sum(axis=1)

    # Clopper-Pearson for 1 failure / 10 (failure = regret > 2.5 mm)
    # Clopper-Pearson for x=1 failure out of n=10
    lo = stats.beta.ppf(0.025, 1, 10)
    hi = stats.beta.ppf(0.975, 2, 9)

    gulf = [c for c in cells if c["region"] == "us_gulf_coast"]
    gulf_s0 = [c["ep0_test_mm"]["S0"] for c in gulf]

    pooled_val, pooled_test = [], []
    for c in cells:
        for s in STRATEGIES:
            pooled_val.append(c["val_all_window_mae_m"][s])
            pooled_test.append(c["ep0_test_mm"][s])

    return {
        "definition": "regret = test EP-0 of validation-selected strategy "
                      "minus test minimum over the same five strategies; "
                      "oracle is non-deployable and winner's-curse optimistic",
        "n_cells": len(cells),
        "cell_rows": cells,
        "mean_regret_mm": {
            "validation_rule": float(regrets.mean()),
            "random_expected": float(rand_exp.mean()),
            "always_s0": float(s0.mean()),
            "always_fm": float(fm.mean()),
        },
        "n_cells_regret_le_2_4_mm": int((regrets <= 2.4).sum()),
        "n_cells_regret_le_2_5_mm": int((regrets <= 2.5).sum()),
        "max_non_failure_regret_mm": float(
            np.sort(regrets)[-2]),
        "gulf_s42_regret_mm": float(next(
            c["selected_regret_mm"] for c in cells
            if c["region"] == "us_gulf_coast" and c["downstream_seed"] == 42)),
        "random_selection_mc": {
            "draws": R, "seed": 20261210,
            "mean_regret_mm_mean": float(mean_regret.mean()),
            "mean_regret_mm_sd": float(mean_regret.std()),
            "mean_regret_mm_q05_q50_q95": [float(x) for x in np.percentile(
                mean_regret, [5, 50, 95])],
            "P_mean_regret_le_validation_rule": float(
                (mean_regret <= regrets.mean()).mean()),
            "P_n_cells_ge_9_within_2_5mm": float((n_within_25 >= 9).mean()),
            "n_within_2_5mm_q05_q50_q95": [float(x) for x in np.percentile(
                n_within_25, [5, 50, 95])],
        },
        "failure_rate": {"n_failures_gt_2_5mm": int((regrets > 2.5).sum()),
                         "n_cells": 10,
                         "clopper_pearson_95": [float(lo), float(hi)]},
        "gulf_context": {
            "s0_ep0_mm_by_seed": gulf_s0,
            "s0_seed_spread_mm": float(abs(gulf_s0[0] - gulf_s0[1])),
        },
        "val_test_association": {
            "pooled_pearson": float(stats.pearsonr(pooled_val,
                                                   pooled_test).statistic),
            "pooled_spearman": float(stats.spearmanr(pooled_val,
                                                     pooled_test).statistic),
            "mean_within_cell_spearman": float(np.mean(
                [c["val_test_spearman"] for c in cells])),
        },
        "criterion_note": "Only the 2021 validation all-window MAE is stored. "
                           "No validation EP-0 predictions/values exist in the "
                           "frozen artifact; no alternative criterion was "
                           "computed or tuned in this wave.",
        "_inputs": ["p2_utility_selection.json"],
    }


# ----------------------------------------------------- statistical corrections
def statistical_corrections() -> dict:
    ml = load("wave30_mechanism_light.json")
    sev_rows = []
    for arm, regions in ml["severity_dependence"].items():
        for reg, v in regions.items():
            sev_rows.append({"arm": arm, "region": reg,
                             "rho": v["spearman_delta_vs_peak"],
                             "analytic_p": v["spearman_p_peak"],
                             "perm_p": v["perm_p_peak"],
                             "stored_holm": v["p_holm"],
                             "n_events": v["n_events"]})
    adj_perm = holm([r["perm_p"] for r in sev_rows])
    adj_analytic = holm([r["analytic_p"] for r in sev_rows])
    for r, ap, aa in zip(sev_rows, adj_perm, adj_analytic):
        r["recomputed_holm_from_perm"] = ap
        r["recomputed_holm_from_analytic"] = aa
    max_diff = max(abs(r["stored_holm"] - r["recomputed_holm_from_perm"])
                   for r in sev_rows)
    sig_perm = [r for r in sev_rows if r["recomputed_holm_from_perm"] < 0.05]

    w30 = load("wave30_expanded_five_region.json")
    p05 = load("p05_statistical_robustness.json")
    power_rows = []
    for reg in REGIONS:
        comp = next(c for c in w30["primary_comparisons"]
                    if c["region"] == reg and c["variant"] == "standard"
                    and c["architecture"] == "gru")
        lo, hi = comp["ci95"]
        se = (hi - lo) / (2 * 1.959964)
        mde80 = (Z(1 - 0.0025 / 2) + Z(0.8)) * se
        power_rows.append({
            "region": reg, "n_units": comp["n_units"],
            "ci95_m": [lo, hi], "approx_unit_se_mm": se * 1000,
            "approx_mde80_bonf0.0025_mm": mde80 * 1000,
            "note": "normal approximation from percentile CI; not an exact "
                    "sign-flip power calculation",
        })

    rank_rows = []
    for n_pairs in (24,):
        se_rho = 1 / np.sqrt(n_pairs - 3)
        for alpha, label in ((0.05, "nominal_0.05"),
                             (0.05 / 60, "bonferroni_60")):
            mde = (Z(1 - alpha / 2) + Z(0.8)) * se_rho
            rank_rows.append({"n_pairs": n_pairs, "alpha": alpha,
                              "label": label, "se_rho_approx": se_rho,
                              "mde_abs_rho_80pct": float(mde)})

    A = p05["families"]["A_five_region"]
    cluster_rows = []
    for c in A["comparisons"]:
        c168 = c["cluster_flip_gap168h"]
        c336 = c["cluster_flip_gap336h"]
        cluster_rows.append({
            "region": c["region"], "variant": c["variant"],
            "architecture": c["architecture"], "n_units": c["n_units"],
            "n_groups_168h": c168["n_groups"],
            "n_groups_336h": c336["n_groups"],
            "p_336h": c336["p"], "survives_336h": c336["survives"],
        })
    thames = [c for c in cluster_rows if c["region"] == "thames_north_sea"]
    n_thames_groups = thames[0]["n_groups_336h"]

    overlap = p05["mechanism_light_sensitivity"][
        "cross_region_storm_overlap"]

    datum = load("p5_4_target_datum_audit.json")
    variance_rows = []
    for reg in REGIONS:
        sd = datum["regions"][reg]["demeaned_train_std_m"]
        for arm in ("standard_gru", "standard_tcn", "tail_aware_gru",
                    "tail_aware_tcn"):
            variant, arch = arm.rsplit("_", 1)
            variant = "tail_aware" if variant == "tail_aware" else "standard"
            comp = next(c for c in w30["primary_comparisons"]
                        if c["region"] == reg and c["variant"] == variant
                        and c["architecture"] == arch)
            variance_rows.append({"region": reg, "arm": arm,
                                  "demeaned_train_std_m": sd,
                                  "mean_delta_pct": comp["mean_delta_pct"]})
    var_corr = []
    for arm in ("standard_gru", "standard_tcn", "tail_aware_gru",
                "tail_aware_tcn"):
        sub = [r for r in variance_rows if r["arm"] == arm]
        rho = stats.spearmanr([r["demeaned_train_std_m"] for r in sub],
                              [r["mean_delta_pct"] for r in sub])
        var_corr.append({"arm": arm, "spearman_n5": float(rho.statistic),
                         "p_descriptive": float(rho.pvalue)})

    return {
        "severity_holm": {
            "family": "all 20 arm x region severity cells (4 x 5)",
            "max_abs_diff_stored_vs_recomputed_perm": max_diff,
            "n_significant_perm_family": len(sig_perm),
            "significant_cells": [f"{r['arm']}/{r['region']}"
                                   for r in sig_perm],
            "n_significant_sea": sum(
                r["region"] == "southeast_australia" for r in sig_perm),
            "n_significant_chs_tha": sum(
                r["region"] in ("thames_north_sea",
                                "south_atlantic_charleston")
                for r in sig_perm),
            "cells": sev_rows,
        },
        "power_mde": {"primary_contrasts": power_rows,
                      "rank_associations": rank_rows},
        "clustering": {
            "n_survive_168h": A["summary"]["cluster_flip_168h"][
                "n_survive"],
            "n_survive_336h": A["summary"]["cluster_flip_336h"][
                "n_survive"],
            "thames_n_groups_336h": n_thames_groups,
            "thames_exact_resolution_1_over_2n": 1 / 2 ** n_thames_groups,
            "bonferroni_alpha": 0.0025,
            "thames_below_threshold_possible":
                1 / 2 ** n_thames_groups < 0.0025,
            "rows": cluster_rows,
        },
        "cross_region_overlap": {
            "metric": "48 h calendar-adjacency of POT cluster spans; NOT "
                      "storm identity",
            "counts": overlap["overlapping_cluster_pairs"],
            "largest_pair": max(overlap["overlapping_cluster_pairs"].items(),
                                key=lambda kv: kv[1]),
        },
        "variance_ordering_rival": {
            "basis_warning": "demeaned_train_std_m comes from the retired "
                             "80% train_rows=70,137 datum audit, not the "
                             "frozen 2015-2020 split; n=5, descriptive only",
            "rows": variance_rows, "per_arm_spearman": var_corr,
        },
        "_inputs": ["wave30_mechanism_light.json",
                     "wave30_expanded_five_region.json",
                     "p05_statistical_robustness.json",
                     "p5_4_target_datum_audit.json"],
    }


def target_provenance() -> dict:
    """Node-to-reference-anchor distances and retired-split target basis.

    Gauge/anchor coordinates are the in-repository constants used by
    scripts/make_wave33_figures.py (NOAA KNOWN_STATIONS; SEA is explicitly
    only a regional/FES node anchor, not an independently verified gauge).
    """
    import math

    anchors = {"ny_bight": (40.7033, -74.0133),
               "us_gulf_coast": (29.8733, -90.0683),
               "south_atlantic_charleston": (32.725, -79.92),
               "southeast_australia": (-34.50, 150.87),
               "thames_north_sea": (51.51, 0.81)}

    def hav(a, b):
        r = 6371.0
        p1, p2 = math.radians(a[0]), math.radians(b[0])
        dp = math.radians(b[0] - a[0])
        dl = math.radians(b[1] - a[1])
        h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * \
            math.sin(dl / 2) ** 2
        return 2 * r * math.asin(math.sqrt(h))

    d = load("p5_4_target_datum_audit.json")
    rows = []
    for reg in REGIONS:
        v = d["regions"][reg]
        node = (v["fes2022_station_lat"], v["fes2022_station_lon"])
        rows.append({
            "region": reg, "fes_node": node,
            "reference_anchor": anchors[reg],
            "node_to_anchor_km": round(hav(node, anchors[reg]), 1),
            "anchor_status": ("regional/FES node anchor; gauge identity not "
                              "independently verified in repo"
                              if reg == "southeast_australia" else
                              "in-repository gauge/station coordinate"),
            "train_rows": v["train_rows"],
            "train_valid_rows": v["train_valid_rows"],
            "train_missing_fraction": v["train_missing_fraction"],
            "residual_train_min_m": v["residual_train_min_m"],
            "residual_train_max_m": v["residual_train_max_m"],
            "fes2022_tide_train_std_m": v["fes2022_tide_train_std_m"],
            "demeaned_train_std_m": v["demeaned_train_std_m"],
        })
    return {"basis": "p5_4 datum audit; train_rows=70,137 equals 80% of "
                      "87,672 (retired 8:1:1 split), NOT the frozen "
                      "2015-2020 calendar split; distances are haversine "
                      "between the FES node and the in-repo anchor",
            "rows": rows,
            "_inputs": ["p5_4_target_datum_audit.json"]}


def emit_si_tables() -> None:
    """Generate the SI LaTeX tables directly from the computed JSON."""
    dose = json.loads((OUT / "DOSE_RESPONSE_RESULTS.json").read_text())
    sel = json.loads((OUT / "SELECTION_AUDIT_RESULTS.json").read_text())
    st = json.loads((OUT / "STATISTICAL_CORRECTIONS_RESULTS.json").read_text())
    labels = {"south_atlantic_charleston": "Charleston",
              "ny_bight": "New York Bight", "us_gulf_coast": "US Gulf",
              "southeast_australia": "SE Australia",
              "thames_north_sea": "Thames/North Sea"}
    lines = [
        "% AUTO-GENERATED by scripts/wave35_targeted_reanalysis.py; do not edit.",
        "\\begin{table}[htbp]\\centering\\scriptsize",
        ("\\caption{Complete dose series from the frozen 2024 matched "
         "artifact. Each entry is the mean relative EP-0 delta (\\%) over "
         "four runs at that ratio; negative = improvement. GRU/TCN columns "
         "are architecture-specific; all five regions are reported.}"),
        "\\begin{tabular}{lrrrrrr}", "\\toprule",
        " & \\multicolumn{3}{c}{GRU} & \\multicolumn{3}{c}{TCN} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        "Region & 10\\% & 25\\% & 50\\% & 10\\% & 25\\% & 50\\% \\\\",
        "\\midrule"]
    for reg in REGIONS:
        vals = {}
        for arch in ("gru", "tcn"):
            p = next(p for p in dose["patterns"]
                     if p["region"] == reg and p["arch"] == arch)
            vals[arch] = [p["relative_pct_by_ratio"][k]
                          for k in ("0.10", "0.25", "0.50")]
        row = [labels[reg]]
        for arch in ("gru", "tcn"):
            row += [f"{v:+.2f}" for v in vals[arch]]
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}",
              "\\label{tab:si-dose}", "\\end{table}", ""]

    lines += [
        "\\begin{table}[htbp]\\centering\\scriptsize",
        ("\\caption{Selection audit by region--downstream seed. Regret and "
         "reference values are mm against the test-set minimum of the same "
         "five strategies. Random = expected regret of uniform choice over "
         "the five; S0 and FM = fixed-policy regrets.}"),
        "\\begin{tabular}{llllrrrr}", "\\toprule",
        "Region & ds & Selected & Test best & Regret & Random & S0 & FM \\\\",
        "\\midrule"]
    for c in sel["cell_rows"]:
        lines.append(
            f"{labels[c['region']]} & {c['downstream_seed']} & "
            f"{c['selected']} & {c['best_on_test']} & "
            f"{c['selected_regret_mm']:.2f} & "
            f"{c['random_expected_regret_mm']:.2f} & "
            f"{c['always_s0_regret_mm']:.2f} & "
            f"{c['always_fm_regret_mm']:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}",
              "\\label{tab:si-selection}", "\\end{table}", ""]

    lines += [
        "\\begin{table}[htbp]\\centering\\small",
        ("\\caption{Approximate minimum detectable effect at 80\\% power, "
         "two-sided Bonferroni $\\alpha=0.0025$, from each standard-GRU "
         "unit-bootstrap CI width (normal approximation, not an exact "
         "sign-flip power calculation).}"),
        "\\begin{tabular}{lrrr}", "\\toprule",
        "Region & Units & Approx. unit SE (mm) & MDE80 (mm) \\\\",
        "\\midrule"]
    for r in st["power_mde"]["primary_contrasts"]:
        lines.append(f"{labels[r['region']]} & {r['n_units']} & "
                     f"{r['approx_unit_se_mm']:.2f} & "
                     f"{r['approx_mde80_bonf0.0025_mm']:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}",
              "\\label{tab:si-mde}", "\\end{table}", ""]

    (OUT / "SI_TABLES.tex").write_text("\n".join(lines) + "\n")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    fid = load("p1_generator_fidelity_corrected.json")
    write("E2_RECLASSIFICATION.json",
          {"e2": e2_census(fid),
           "_inputs": ["p1_generator_fidelity_corrected.json"]})
    write("DOSE_RESPONSE_RESULTS.json", dose_analysis(
        load("p1_fidelity_utility_matrix.json")))
    write("SELECTION_AUDIT_RESULTS.json", selection_audit())
    write("STATISTICAL_CORRECTIONS_RESULTS.json",
          statistical_corrections())
    write("TARGET_PROVENANCE.json", target_provenance())
    emit_si_tables()
    print("Wrote E2_RECLASSIFICATION.json, DOSE_RESPONSE_RESULTS.json, "
          "SELECTION_AUDIT_RESULTS.json, STATISTICAL_CORRECTIONS_RESULTS.json, "
          "TARGET_PROVENANCE.json, SI_TABLES.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
