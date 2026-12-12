#!/usr/bin/env python3
"""P2.1 — Stronger forecasting baselines (Owner-authorized bounded P2).

Two contrasting regions (DECLARED: Charleston = best-powered US west-
Atlantic regime; Thames = European shelf regime with the historical
reversal anomaly), three baselines on the primary-2024 protocol:

  1. persistence        (last observed history value, flat 72 h; semantics
                         verified against data/predictions/baselines_v2)
  2. linear ridge       (96 h history -> 72 h residual, multi-output;
                         alpha grid calibrated on 2021 VALIDATION ONLY)
  3. LightGBM           (modern lightweight: stacked rows [96 h history +
                         lead index]; small frozen grid calibrated on 2021
                         VALIDATION ONLY)

Validation-only budget calibration: hyper-parameters are chosen by 2021
validation all-window MAE on a small declared grid; the test split is
scored exactly once per selected configuration. No GPU; no dataset
expansion; heavy jobs serial.

Endpoints: EP-0 (event-span unit MAE, primary forecast-origin mapping,
identical eligible windows across methods) and EP-3 (all-window MAE/RMSE),
plus validation MAE for the calibration trace. Comparisons vs the A0
GRU seed42 anchor and persistence use the same paired machinery as P1.2.

Output:
    data/results/p2_stronger_baselines.json (+ .csv)
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "data" / "results"
OUT_JSON = RESULTS / "p2_stronger_baselines.json"
OUT_CSV = RESULTS / "p2_stronger_baselines.csv"

REGIONS = ["south_atlantic_charleston", "thames_north_sea"]
RIDGE_ALPHAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
LGB_GRID = [{"num_leaves": 31, "n_estimators": 300},
            {"num_leaves": 31, "n_estimators": 800}]
LGB_PARAMS = {"learning_rate": 0.05, "objective": "l1",
              "min_child_samples": 200, "subsample": 0.8,
              "subsample_freq": 1, "colsample_bytree": 0.8,
              "n_jobs": 8, "verbose": -1, "random_state": 42}
TRAIN_WINDOW_CAP = 15000   # stacked-row subsample cap (declared)
CONTEXT = 96
HORIZON = 72

_spec = importlib.util.spec_from_file_location(
    "p1_endpoints", ROOT / "scripts" / "p1_forecast_endpoints.py")
p1fe = importlib.util.module_from_spec(_spec)
sys.modules["p1_endpoints"] = p1fe
_spec.loader.exec_module(p1fe)

_spec2 = importlib.util.spec_from_file_location(
    "wave28_gen_benchmark", ROOT / "scripts" / "wave28_gen_benchmark.py")
bench = importlib.util.module_from_spec(_spec2)
sys.modules["wave28_gen_benchmark"] = bench
_spec2.loader.exec_module(bench)


def fit_ridge(data, alphas):
    """Ridge with validation-only alpha selection; returns (pred_test,
    calibration trace)."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    tr_h, tr_t = data["train_res_h"], data["train_res_t"]
    va_h, va_t = data["validation_res_h"], data["validation_res_t"]
    te_h = data["test_res_h"]
    scaler = StandardScaler().fit(tr_h)
    Xtr, Xva, Xte = (scaler.transform(a) for a in (tr_h, va_h, te_h))
    trace, best = [], (None, np.inf, None)
    for alpha in alphas:
        m = Ridge(alpha=alpha)
        m.fit(Xtr, tr_t)
        val_mae = float(np.abs(m.predict(Xva) - va_t).mean())
        trace.append({"alpha": alpha, "val_all_window_mae_m": val_mae})
        if val_mae < best[1]:
            best = (alpha, val_mae, m)
    pred_te = best[2].predict(Xte)
    return pred_te, {"selected_alpha": best[0],
                     "selected_val_mae_m": best[1], "grid": trace}


def _stack(h, t=None, cap=None):
    n = len(h) if cap is None else min(len(h), cap)
    idx = np.arange(n)
    if cap is not None and len(h) > cap:
        idx = np.linspace(0, len(h) - 1, cap).astype(int)
    leads = np.tile(np.arange(1, HORIZON + 1) / HORIZON, (len(idx), 1))
    X = np.concatenate(
        [np.repeat(h[idx][:, None, :], HORIZON, axis=1).reshape(-1, CONTEXT),
         leads.reshape(-1, 1)], axis=1)
    if t is None:
        return X, idx
    return X, t[idx].reshape(-1)


def fit_lgb(data, grid):
    """LightGBM on stacked rows (history + lead); validation-only grid
    selection; returns (pred_test (n,72), calibration trace)."""
    import lightgbm as lgb

    Xtr, ytr = _stack(data["train_res_h"], data["train_res_t"],
                      cap=TRAIN_WINDOW_CAP)
    Xva, yva = _stack(data["validation_res_h"], data["validation_res_t"])
    trace, best = [], (None, np.inf, None)
    for cfg in grid:
        m = lgb.LGBMRegressor(**LGB_PARAMS, **cfg)
        m.fit(Xtr, ytr)
        val_mae = float(np.abs(m.predict(Xva) - yva).mean())
        trace.append({**cfg, "val_all_window_mae_m": val_mae})
        if val_mae < best[1]:
            best = (cfg, val_mae, m)
    Xte, te_idx = _stack(data["test_res_h"])
    pred_te = best[2].predict(Xte).reshape(len(te_idx), HORIZON)
    return pred_te, {"selected": best[0],
                     "selected_val_mae_m": best[1], "grid": trace}


def persistence_val(data):
    last = data["validation_res_h"][:, -1:]
    return np.repeat(last, HORIZON, axis=1)


def main() -> None:
    payload = {
        "evaluation": "P2.1 stronger baselines (persistence / linear "
                      "ridge / LightGBM) on the primary-2024 protocol, "
                      "two contrasting regions, validation-only budget "
                      "calibration",
        "regions": REGIONS,
        "region_rationale": "Charleston = best-powered US west-Atlantic "
                            "event set; Thames = European shelf regime "
                            "with the historical reversal anomaly",
        "budget_rules": "validation-only hyper-parameter selection on a "
                        "small declared grid; test scored once per "
                        "selected configuration; CPU-only; no dataset "
                        "expansion",
        "regions_out": {},
    }
    csv_rows = []
    for region in REGIONS:
        t0 = time.time()
        data = bench.load_region(region)
        st = p1fe.load_region_structure(region)
        obs = st["obs_residual"]
        reg_out = {"baselines": {}, "comparisons_vs_A0": []}

        # persistence (test array reused; val computed for the trace)
        per = np.load(p1fe.baseline_path(region, "persistence"),
                      allow_pickle=True)["pred_res"]
        reg_out["baselines"]["persistence"] = {
            "val_all_window_mae_m":
                float(np.abs(persistence_val(data)
                             - data["validation_res_t"]).mean()),
            "test": p1fe.endpoint_block(st, per, obs,
                                        st["recomputed_mapping"],
                                        st["elig_origin"],
                                        st["cluster_of"]),
        }

        preds = {"persistence": per}
        for name, fit, grid in (("linear_ridge", fit_ridge, RIDGE_ALPHAS),
                                ("lightgbm", fit_lgb, LGB_GRID)):
            t1 = time.time()
            pred_te, calib = fit(data, grid)
            preds[name] = pred_te
            reg_out["baselines"][name] = {
                "calibration": calib,
                "fit_seconds": round(time.time() - t1, 1),
                "test": p1fe.endpoint_block(st, pred_te, obs,
                                            st["recomputed_mapping"],
                                            st["elig_origin"],
                                            st["cluster_of"]),
            }
            print(f"  {region}/{name}: "
                  f"val_mae={calib['selected_val_mae_m']:.4f} "
                  f"({time.time() - t1:.0f}s)")

        # paired comparisons vs A0 anchor (A=baseline, B=A0)
        a0 = np.load(p1fe.arm_path(region, "A0_real_only", "gru", 42),
                     allow_pickle=True)["pred_residual"]
        seed_base = int(hashlib.sha256(region.encode()).hexdigest()[:8], 16)
        for i, (name, pred) in enumerate(preds.items()):
            comp = p1fe.paired_comparison(
                st, pred, a0, obs, st["recomputed_mapping"],
                st["elig_origin"], "EP-0",
                rng_seed=(seed_base + i) % (2 ** 31))
            comp.update({"baseline": name, "region": region,
                         "endpoint": "EP-0",
                         "note": "A=baseline, B=A0 (gru seed42 anchor); "
                                 "delta_m = A0 - baseline, positive = "
                                 "A0 worse than baseline"})
            reg_out["comparisons_vs_A0"].append(comp)

        payload["regions_out"][region] = reg_out
        for method, blk in reg_out["baselines"].items():
            for ep_name, cell in blk["test"].items():
                if not isinstance(cell, dict):
                    continue
                csv_rows.append({
                    "region": region, "method": method,
                    "endpoint": ep_name, "status": cell.get("status", ""),
                    "n_windows": cell.get("n_windows", ""),
                    "n_units": cell.get("n_units", ""),
                    "value_m": cell.get("unit_mae_m",
                                        cell.get("mae_m", "")),
                })
        print(f"== {region} done in {time.time() - t0:.0f}s")

    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=1, default=str))
    tmp.replace(OUT_JSON)
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"WROTE {OUT_JSON}")
    print(f"WROTE {OUT_CSV} ({len(csv_rows)} rows)")


if __name__ == "__main__":
    main()
