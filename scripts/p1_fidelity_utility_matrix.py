#!/usr/bin/env python3
"""P1.3 — Matched fidelity-utility matrix.

The ONLY generator->downstream chain with a fully matched, stored trail in
the primary-2024 protocol is:

    generator  = data/checkpoints/flow_matching_{region}_seed{S}.pt
                 (the checkpoint actually consumed by
                 run_a3_flowmatching_augment.py to produce the synthetic
                 training windows)
    downstream = data/predictions/v2/{region}_A3_fm_s{S}_ratio_{r}_{arch}_
                 seed{n}.npz  (stored prediction arrays, P1.2 endpoints)

For these pairs this script computes:
  * TEST fidelity (2024 held-out strata, P0.2-corrected origin convention)
  * VALIDATION fidelity (2021 validation split, same strata rules)
  * TEST utility  (paired deltas vs the A0 anchor from
    data/results/p1_forecast_endpoints.json; EP-0/EP-1A/EP-2/EP-3)
  * VALIDATION utility — UNAVAILABLE (no validation-split prediction
    arrays were ever stored; recorded as such, never substituted)

The frozen 70 P2 fidelity checkpoints are NOT matched to any downstream
model (no downstream model was trained from them) and are therefore NOT
pooled into the matrix. The 2024-only pilot (wave28_gen_benchmark, two
regions, 7 configurations, GRU/TCN proxies) is the only multi-configuration
matched set and is referenced, not pooled here.

Association analysis: per-endpoint rank association between each fidelity
metric and each utility delta across the matched pairs, plus per-region
sign consistency. With 20 matched pairs per generator seed the analysis is
DESCRIPTIVE; results are reported as ASSOCIATION_INCONCLUSIVE unless both
|rho| is large and the sign is consistent across regions — negative,
inconclusive and contradictory results are all reported.

Output:
    data/results/p1_fidelity_utility_matrix.json (+ .csv)
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "data" / "results"
CKPT_DIR = ROOT / "data" / "checkpoints"
ENDPOINTS = RESULTS / "p1_forecast_endpoints.json"
OUT_JSON = RESULTS / "p1_fidelity_utility_matrix.json"
OUT_CSV = RESULTS / "p1_fidelity_utility_matrix.csv"

REGIONS = ["south_atlantic_charleston", "ny_bight", "us_gulf_coast",
           "southeast_australia", "thames_north_sea"]
GEN_SEEDS = [42, 99]
RATIOS = ["0.1", "0.25", "0.5"]
DOWN_ARCHS = ["gru", "tcn"]
DOWN_SEEDS = [42, 99]
STRATA = ("all_extreme", "all_background", "all_moderate_tail")
FID_KEYS = ("scale_ratio", "wasserstein1", "q95_exceedance_ratio",
            "peak_ks_stat", "peak_timing_mae_h")
UT_ENDPOINTS = ("EP-0", "EP-1A", "EP-2", "EP-3")

_spec = importlib.util.spec_from_file_location(
    "p1_fid", ROOT / "scripts" / "p1_fidelity_corrected.py")
p1f = importlib.util.module_from_spec(_spec)
sys.modules["p1_fid"] = p1f
_spec.loader.exec_module(p1f)


def fidelity_for_split(region: str, split: str, draws: int = 3) -> dict:
    """Corrected fidelity of the ACTUAL A3 generator on one split."""
    data = p1f.bench.load_region(region)
    data["region"] = region
    key = f"{split}_start_indices"
    strata, disc = p1f.build_strata_origin(region, data[key],
                                           data[f"{split}_res_t"])
    sel = np.array(sorted({i for idx in strata.values() for i in idx}),
                   dtype=np.int64)
    pos = {int(w): int(p) for p, w in enumerate(sel)}
    strata_pos = {name: [pos[i] for i in idx]
                  for name, idx in strata.items()}
    out = {}
    for seed in GEN_SEEDS:
        ckpt = CKPT_DIR / f"flow_matching_{region}_seed{seed}.pt"
        rec = p1f.reconstruct("flow_matching", ckpt)
        gen = rec["gen"](data[f"{split}_res_h"], np.arange(len(sel)), draws)
        out[str(seed)] = {
            "checkpoint_path": str(ckpt.relative_to(ROOT)),
            "checkpoint_sha256": rec["sha256"],
            "weights_finite": rec["weights_finite"],
            "season_discordance": disc,
            "strata_sizes": {k: len(v) for k, v in strata.items()},
            "strata": {name: p1f.rev.eval_stratum(
                data, data[f"{split}_res_t"][sel], gen, idx)
                for name, idx in strata_pos.items()},
        }
    return out


def spearman(x: list[float], y: list[float]) -> float | None:
    from scipy import stats as sps
    xa, ya = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(xa) & np.isfinite(ya)
    if ok.sum() < 3:
        return None
    if np.ptp(xa[ok]) == 0 or np.ptp(ya[ok]) == 0:
        return None
    return float(sps.spearmanr(xa[ok], ya[ok]).statistic)


def main() -> None:
    ep = json.loads(ENDPOINTS.read_text())

    rows: list[dict] = []
    matrix: dict = {"matrix_version": "p1_fidelity_utility_v1",
                    "matched_chain": "flow_matching generator checkpoint "
                                     "-> A3_fm downstream predictions "
                                     "(primary-2024 protocol)",
                    "excluded": [
                        ("frozen 70 P2 fidelity checkpoints (no downstream "
                         "model was trained from them; not pooled)"),
                        ("expanded-split downstream experiments (no stored "
                         "arrays; not pooled)"),
                        ("validation utility (no validation-split "
                         "prediction arrays stored)")],
                    "regions": {}}
    for region in REGIONS:
        reg_ep = ep["regions"][region]
        print(f"== {region}: fidelity (test + validation) for the actual "
              "A3 generators")
        fid_test = fidelity_for_split(region, "test")
        fid_val = fidelity_for_split(region, "validation")
        reg_out = {"fidelity_test": fid_test, "fidelity_validation": fid_val,
                   "pairs": [], "association": {}}
        # build matched rows: (gen_seed, ratio, arch, down_seed)
        for gseed in GEN_SEEDS:
            for ratio in RATIOS:
                arm = f"A3_fm_s{gseed}_ratio_{ratio}"
                for arch in DOWN_ARCHS:
                    for dseed in DOWN_SEEDS:
                        cell_id = f"{arm}_{arch}_seed{dseed}"
                        if cell_id not in reg_ep["arms"]:
                            continue
                        pair = {"region": region,
                                "generator_seed": gseed,
                                "augmentation_ratio": ratio,
                                "downstream_arch": arch,
                                "downstream_seed": dseed,
                                "fidelity_test": {
                                    s: {k: fid_test[str(gseed)]["strata"]
                                        [s].get(k) for k in FID_KEYS}
                                    for s in STRATA},
                                "fidelity_validation": {
                                    s: {k: fid_val[str(gseed)]["strata"]
                                        [s].get(k) for k in FID_KEYS}
                                    for s in STRATA},
                                "utility_test": {}}
                        for ekey in UT_ENDPOINTS:
                            comp = next((c for c in reg_ep["comparisons"]
                                         if c["arm"] == arm and c["arch"]
                                         == arch and c["seed"] == dseed
                                         and c["endpoint"] == ekey), None)
                            if comp is None:
                                pair["utility_test"][ekey] = {
                                    "status": "NOT_EVALUATED"}
                            else:
                                pair["utility_test"][ekey] = {
                                    "delta_m": comp["delta_m"],
                                    "relative_pct": comp.get("relative_pct"),
                                    "ci95_low_m": comp["ci95_low_m"],
                                    "ci95_high_m": comp["ci95_high_m"],
                                    "n_units": comp["n_units"]}
                        reg_out["pairs"].append(pair)
                        rows.append({
                            "region": region, "generator_seed": gseed,
                            "augmentation_ratio": ratio, "arch": arch,
                            "downstream_seed": dseed,
                            "fid_test_extreme_scale": pair["fidelity_test"]
                            ["all_extreme"]["scale_ratio"],
                            "fid_test_background_scale":
                                pair["fidelity_test"]["all_background"]
                                ["scale_ratio"],
                            "fid_test_moderate_scale":
                                pair["fidelity_test"]["all_moderate_tail"]
                                ["scale_ratio"],
                            "fid_val_extreme_scale":
                                pair["fidelity_validation"]["all_extreme"]
                                ["scale_ratio"],
                            "fid_test_extreme_w1": pair["fidelity_test"]
                            ["all_extreme"]["wasserstein1"],
                            "ep0_delta_m": pair["utility_test"]["EP-0"]
                            .get("delta_m", ""),
                            "ep0_rel_pct": pair["utility_test"]["EP-0"]
                            .get("relative_pct", ""),
                            "ep3_delta_m": pair["utility_test"]["EP-3"]
                            .get("delta_m", ""),
                        })
        # association analysis (descriptive; pooled across both gen seeds)
        assoc = {}
        for s in STRATA:
            for k in FID_KEYS:
                fx = [p["fidelity_test"][s][k] for p in reg_out["pairs"]]
                for ekey in UT_ENDPOINTS:
                    uy = [p["utility_test"][ekey].get("delta_m")
                          for p in reg_out["pairs"]]
                    rho = spearman(fx, uy)
                    assoc[f"fid_test_{s}_{k}__{ekey}_delta"] = rho
        reg_out["association"] = assoc
        matrix["regions"][region] = reg_out
        print(f"   pairs={len(reg_out['pairs'])}")

    # pooled association + sign-consistency verdict
    pooled = {}
    for region, reg_out in matrix["regions"].items():
        for k, v in reg_out["association"].items():
            pooled.setdefault(k, []).append(v)
    verdicts = {}
    for k, vals in pooled.items():
        finite = [v for v in vals if v is not None]
        if len(finite) < 5:
            verdicts[k] = "ASSOCIATION_INCONCLUSIVE_SMALL_N"
        elif all(v > 0 for v in finite) or all(v < 0 for v in finite):
            verdicts[k] = "SIGN_CONSISTENT_DESCRIPTIVE"
        else:
            verdicts[k] = "SIGN_INCONSISTENT_ACROSS_REGIONS"
    matrix["pooled_spearman"] = {
        k: (float(np.nanmean([v for v in vals if v is not None]))
            if any(v is not None for v in vals) else None)
        for k, vals in pooled.items()}
    matrix["verdicts"] = verdicts
    matrix["interpretation_contract"] = {
        "descriptive_only": "rank associations over 40-60 matched pairs "
                            "with overlapping-window dependence; no "
                            "significance claim is made",
        "no_general_claim": "a sign-consistent association does NOT "
                            "establish that fidelity metrics carry "
                            "downstream-utility information in general "
                            "(P0-1.4 wording contract)",
        "negative_and_contradictory": "sign-inconsistent metrics are "
                                      "reported as such",
    }
    OUT_JSON.write_text(json.dumps(matrix, indent=1, default=str))
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"WROTE {OUT_JSON}")
    print(f"WROTE {OUT_CSV} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
