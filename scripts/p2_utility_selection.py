#!/usr/bin/env python3
"""P2.2 + P2.3 — Matched augmentation controls and utility-aware
augmentation selection (Owner-authorized bounded P2).

Regions: Charleston + Thames (the SAME declared contrasting pair as P2.1).
Downstream: GRU forecaster only, Protocol F1 (exactly 8000 optimizer
steps, batch 256, lr 1e-3), downstream seeds {42, 99}, run_a3 semantics
verbatim (GRUForecaster, train_forecaster, generate_synthetic_residuals,
residual_noise_augment).

P2.2 — matched augmentation controls at a preserved 25% budget: every
augmented strategy adds exactly 25% extra training windows, so the
SELECTION CRITERION is isolated from the budget:
    S0     real only (anchor)
    S1u25  uniform random duplication (25% extra random windows)
    S1e25  extreme oversampling sized to 25% (positive-residual >=
           train q95_pos windows, sampled with replacement)
    S2n25  history noise on a 25% random subset (residual_noise_augment,
           noise_std_scale=0.3)
    S3fm25 FM synthetic targets for a 25% subset (conditioning-aligned,
           W1-BUG-01 semantics; actual data/checkpoints/flow_matching
           generator)

P2.3 — utility-aware augmentation selection: per (region, downstream
seed) the strategy is SELECTED by 2021 validation all-window MAE only
(frozen selection rule declared before the test split is touched); test
split is evaluated for every strategy (needed for the oracle-regret
diagnostic, not for selection). Oracle regret = selected strategy's test
EP-0 minus the best-on-test strategy's EP-0.

Endpoints on the stored primary-2024 event structure (P1.2 machinery,
identical eligible windows; primary forecast-origin mapping). Prediction
arrays are persisted under data/predictions/p2_selection/ with the v2
schema. Heavy job: GPU (GPU0 PROHIBITED), serial.

Output:
    data/results/p2_utility_selection.json (+ .csv)
    data/predictions/p2_selection/{region}_{strategy}_gru_seed{n}.npz
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "data" / "results"
PRED_OUT = ROOT / "data" / "predictions" / "p2_selection"
OUT_JSON = RESULTS / "p2_utility_selection.json"
OUT_CSV = RESULTS / "p2_utility_selection.csv"

REGIONS = ["south_atlantic_charleston", "thames_north_sea"]
SEEDS = [42, 99]
RATIO = 0.25
TARGET_STEPS = 8000
BATCH_SIZE = 256
LR = 1e-3
GEN_CHUNK = 8192

_spec = importlib.util.spec_from_file_location(
    "run_a3", ROOT / "scripts" / "run_a3_flowmatching_augment.py")
ra3 = importlib.util.module_from_spec(_spec)
sys.modules["run_a3"] = ra3
_spec.loader.exec_module(ra3)

_spec2 = importlib.util.spec_from_file_location(
    "p1_endpoints", ROOT / "scripts" / "p1_forecast_endpoints.py")
p1fe = importlib.util.module_from_spec(_spec2)
sys.modules["p1_endpoints"] = p1fe
_spec2.loader.exec_module(p1fe)

from tidetail.augment import residual_noise_augment

STRATEGIES = ["S0", "S1u25", "S1e25", "S2n25", "S3fm25"]


def strategy_train_set(name: str, tr_h: np.ndarray, tr_t: np.ndarray,
                       q95_pos: float, synth: np.ndarray | None,
                       seed: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build the augmented training set for one strategy (25% budget)."""
    n = len(tr_h)
    k = round(n * RATIO)
    rng = np.random.default_rng(seed)
    if name == "S0":
        return tr_h.copy(), tr_t.copy(), {"extra": 0}
    if name == "S1u25":
        idx = rng.integers(0, n, k)          # uniform, with replacement
        return (np.concatenate([tr_h, tr_h[idx]]),
                np.concatenate([tr_t, tr_t[idx]]),
                {"extra": k, "criterion": "uniform random duplication"})
    if name == "S1e25":
        extreme = np.where(np.any(tr_t >= q95_pos, axis=1))[0]
        idx = rng.choice(extreme, size=k, replace=True)
        return (np.concatenate([tr_h, tr_h[idx]]),
                np.concatenate([tr_t, tr_t[idx]]),
                {"extra": k, "criterion": "positive-extreme oversampling "
                                          "(>= train q95_pos), sized 25%"})
    if name == "S2n25":
        sub = rng.choice(n, size=k, replace=False)
        h_noisy, _ = residual_noise_augment(tr_h[sub], tr_t[sub],
                                            noise_std_scale=0.3,
                                            seed=seed)
        return (np.concatenate([tr_h, h_noisy]),
                np.concatenate([tr_t, tr_t[sub]]),
                {"extra": k, "criterion": "gaussian history noise "
                                          "(std_scale=0.3), 25% subset"})
    if name == "S3fm25":
        if synth is None:
            raise RuntimeError("FM synthetic targets unavailable")
        idx = rng.choice(n, size=k, replace=False)
        return (np.concatenate([tr_h, tr_h[idx]]),
                np.concatenate([tr_t, synth[idx]]),
                {"extra": k, "criterion": "FM synthetic targets "
                                          "(conditioning-aligned)"})
    raise ValueError(name)


def generate_synth_chunked(region: str, tr_h: np.ndarray,
                           device: str, gen_seed: int) -> np.ndarray:
    """FM synthetic targets for the full train history, chunked."""
    ckpt = ra3.CKPT_DIR / f"flow_matching_{region}_seed{gen_seed}.pt"
    out = []
    for s in range(0, len(tr_h), GEN_CHUNK):
        chunk = torch.from_numpy(
            np.ascontiguousarray(tr_h[s:s + GEN_CHUNK]))
        out.append(ra3.generate_synthetic_residuals(ckpt, chunk, device,
                                                    n_gen_per_real=1))
        print(f"    synth chunk {s + len(out[-1])}/{len(tr_h)}",
              flush=True)
    return np.concatenate(out, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", nargs="+", default=REGIONS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    ap.add_argument("--gen-seeds", type=int, nargs="+", default=[42])
    args = ap.parse_args()
    regions = args.regions
    device = args.device
    print(f"device={device}")

    payload = {
        "evaluation": "P2.2 matched augmentation controls (25% budget) + "
                      "P2.3 utility-aware selection (2021-only frozen "
                      "selection, oracle regret diagnostic)",
        "regions": regions, "strategies": STRATEGIES,
        "downstream": {"model": "GRUForecaster", "protocol": "F1",
                       "target_steps": TARGET_STEPS,
                       "batch_size": BATCH_SIZE, "lr": LR,
                       "seeds": SEEDS},
        "budget_rule": "every augmented strategy adds exactly 25% extra "
                       "training windows (selection criterion isolated "
                       "from budget)",
        "selection_rule": "per (region, seed): argmin 2021 validation "
                          "all-window MAE across strategies; decided "
                          "BEFORE test evaluation is inspected; oracle "
                          "regret vs best-on-test strategy",
        "no_unapproved_training": "single GRU family, fixed F1 budget, "
                                  "no hyper-parameter search",
        "regions_out": {},
    }
    # merge with any previously completed regions (JSON is written at end)
    if OUT_JSON.exists():
        prev = json.loads(OUT_JSON.read_text())
        merged = {k: v for k, v in prev.items() if k != "regions_out"}
        merged["regions_out"] = dict(prev.get("regions_out", {}))
        payload = merged
        payload["regions"] = sorted(set(prev.get("regions", []) + regions))
    csv_rows = []
    for region in regions:
        t0 = time.time()
        data = ra3.load_region(region)
        tr_h, tr_t = data["train_hist_res"], data["train_tgt_res"]
        va_h, va_t = data["val_hist_res"], data["val_tgt_res"]
        te_h, te_t = data["test_hist_res"], data["test_tgt_res"]
        st = p1fe.load_region_structure(region)
        if not np.array_equal(te_t, st["obs_residual"]):
            raise RuntimeError(
                f"{region}: run_a3 test windows do not match the v2 "
                "prediction arrays — endpoint structure would be invalid")
        obs = st["obs_residual"]

        reg_out = {"strategies": {}, "selection": {}, "oracle_regret": {}}
        synth = None
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        for gseed in args.gen_seeds:
            synth = generate_synth_chunked(region, tr_h, device, gseed)

        for seed in SEEDS:
            strats = {}
            for sname in STRATEGIES:
                g_h, g_t, meta = strategy_train_set(
                    sname, tr_h, tr_t, data["train_q95_pos"],
                    synth if sname == "S3fm25" else None,
                    seed=1000 + seed)
                torch.manual_seed(seed)
                model = ra3.GRUForecaster(context=96, horizon=72)
                history = ra3.train_forecaster(
                    model, g_h, g_t, va_h, va_t,
                    target_steps=TARGET_STEPS, batch_size=BATCH_SIZE,
                    lr=LR, device=device, seed=seed)
                model.eval()
                with torch.no_grad():
                    pred_te = model(
                        torch.from_numpy(
                            np.ascontiguousarray(te_h)).to(device)
                    ).cpu().numpy()
                    pred_va = model(
                        torch.from_numpy(
                            np.ascontiguousarray(va_h)).to(device)
                    ).cpu().numpy()
                val_mae = float(np.abs(pred_va - va_t).mean())
                # persist prediction array with the v2 schema
                out_npz = PRED_OUT / f"{region}_{sname}_gru_seed{seed}.npz"
                np.savez_compressed(
                    out_npz, pred_residual=pred_te.astype(np.float32),
                    obs_residual=obs.astype(np.float32))
                blk = p1fe.endpoint_block(st, pred_te, obs,
                                          st["recomputed_mapping"],
                                          st["elig_origin"],
                                          st["cluster_of"])
                strats[sname] = {
                    "train_meta": meta,
                    "actual_steps": history["optimizer_steps"],
                    "val_all_window_mae_m": val_mae,
                    "prediction_array": str(out_npz.relative_to(ROOT)),
                    "test": blk}
                print(f"  {region} {sname} seed{seed}: "
                      f"val={val_mae:.4f} "
                      f"ep0={blk['EP-0_event_span_unit_mae']['unit_mae_m']}",
                      flush=True)
                csv_rows.append({
                    "region": region, "strategy": sname, "seed": seed,
                    "val_all_window_mae_m": val_mae,
                    "ep0_unit_mae_m":
                        blk["EP-0_event_span_unit_mae"]["unit_mae_m"],
                    "ep3_all_window_mae_m":
                        blk["EP-3_all_window"]["mae_m"],
                })
            # frozen selection (validation-only)
            selected = min(strats,
                           key=lambda s: strats[s]["val_all_window_mae_m"])
            reg_out["selection"][str(seed)] = {
                "selected_strategy": selected,
                "val_all_window_mae_m":
                    strats[selected]["val_all_window_mae_m"],
                "val_mae_by_strategy": {
                    s: strats[s]["val_all_window_mae_m"]
                    for s in STRATEGIES},
            }
            # oracle regret on EP-0

            def ep0(s, strats_=strats):
                return strats_[s]["test"]["EP-0_event_span_unit_mae"][
                    "unit_mae_m"]
            best_test = min(STRATEGIES, key=ep0)
            reg_out["oracle_regret"][str(seed)] = {
                "selected": selected, "best_on_test": best_test,
                "ep0_selected_m": ep0(selected),
                "ep0_best_m": ep0(best_test),
                "regret_m": ep0(selected) - ep0(best_test),
            }
            reg_out["strategies"][str(seed)] = strats
        payload["regions_out"][region] = reg_out
        tmp = OUT_JSON.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=1, default=str))
        tmp.replace(OUT_JSON)
        print(f"== {region} done in {time.time() - t0:.0f}s", flush=True)

    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"WROTE {OUT_JSON}")
    print(f"WROTE {OUT_CSV} ({len(csv_rows)} rows)")


if __name__ == "__main__":
    main()
