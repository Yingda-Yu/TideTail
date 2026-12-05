#!/usr/bin/env python3
"""P3 — Targeted seed and mechanism robustness (Owner-authorized, SU-P3-01).

Scope is deliberately narrow: Standard FM in the two contrasting regions
(Charleston + Thames), generator-seed coverage increased from two to five
using THREE ADDITIONAL PREDETERMINED seeds {2, 3, 5} — never selected on
performance. Maximum six new generator trainings (2 regions x 3 seeds =
6, the exact cap). The generator recipe reproduces the existing A3
checkpoints faithfully (train_gen_bench.train_flow_matching, 2 epochs,
batch 256, lr 1e-3, per-dataset residual normalisation — verified against
the `history` field of the existing checkpoints).

Downstream reuses the generated samples across downstream seeds: GRU
Protocol F1 (8000 steps) x 2 downstream seeds per (region x generator
seed), S3fm25 augmentation (25% budget) against the S0 anchors from
data/results/p2_utility_selection.json (no S0 retraining).

Reports: per-generator-seed effects, downstream-seed variability,
event-level paired effects, direction consistency, and the variance
decomposition between generator-seed (synthetic event sampling) and
downstream-seed (initialization) sources. Mechanism analysis uses ONLY
existing evidence (event severity, history volatility, forecast
difficulty, generator dispersion, missing-data patterns, conditional
sample diversity) with grouped (per-region) analysis; n = 2 regions
x 5 generator seeds — all associations are DESCRIPTIVE / INCONCLUSIVE,
no causal mechanism claims.

Heavy job: GPU (GPU0 PROHIBITED), serial.
Output:
    data/results/p3_seed_robustness.json (+ .csv)
    data/checkpoints/p3_new/flow_matching_{region}_seed{s}.pt
    data/predictions/p3_robustness/{region}_GS{g}_gru_seed{n}.npz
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
NEW_CKPT = ROOT / "data" / "checkpoints" / "p3_new"
PRED_OUT = ROOT / "data" / "predictions" / "p3_robustness"
OUT_JSON = RESULTS / "p3_seed_robustness.json"
OUT_CSV = RESULTS / "p3_seed_robustness.csv"

REGIONS = ["south_atlantic_charleston", "thames_north_sea"]
NEW_GEN_SEEDS = [2, 3, 5]          # predetermined, not performance-selected
EXISTING_GEN_SEEDS = [42, 99]      # from P2 (data/checkpoints)
DOWN_SEEDS = [42, 99]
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

_spec3 = importlib.util.spec_from_file_location(
    "train_gen_bench", ROOT / "scripts" / "train_gen_bench.py")
tgb = importlib.util.module_from_spec(_spec3)
sys.modules["train_gen_bench"] = tgb
_spec3.loader.exec_module(tgb)


def train_new_generator(region: str, seed: int, device: str,
                        epochs: int = 2) -> dict:
    """New std-FM generator with the faithful A3 recipe (2 epochs, batch
    256, lr 1e-3; identical to the history recorded in the existing A3
    checkpoints)."""
    data = ra3.load_region(region)
    net, history, _ = tgb.train_flow_matching(
        data, region, epochs=epochs, batch_size=256, lr=1e-3, seed=seed,
        device=device)
    out = NEW_CKPT / f"flow_matching_{region}_seed{seed}.pt"
    torch.save({
        "state_dict": net.state_dict(),
        "history": history,
        "model_config": {"context": 96, "horizon": 72, "width": 32,
                         "euler_steps": 64, "epochs": epochs,
                         "batch_size": 256, "lr": 1e-3,
                         "recipe": "train_gen_bench.train_flow_matching "
                                   "(A3-faithful, 2 epochs)"},
        "region": region, "seed": seed,
    }, out)
    return {"checkpoint": str(out.relative_to(ROOT)),
            "epochs": epochs,
            "final_train_loss": history["train_loss"][-1]}


def generate_chunked(ckpt: Path, tr_h: np.ndarray, device: str) -> np.ndarray:
    out = []
    for s in range(0, len(tr_h), GEN_CHUNK):
        chunk = torch.from_numpy(
            np.ascontiguousarray(tr_h[s:s + GEN_CHUNK]))
        out.append(ra3.generate_synthetic_residuals(ckpt, chunk, device,
                                                    n_gen_per_real=1))
    return np.concatenate(out, axis=0)


def mechanism_features(region: str, data: dict, synth: np.ndarray) -> dict:
    """Existing-evidence mechanism features (no new claims, descriptive)."""
    tr_t = data["train_tgt_res"]
    va_t = data["val_tgt_res"]
    real_test = data["test_tgt_res"]
    return {
        "train_q95_pos": float(data["train_q95_pos"]),
        "train_peak_mean_m": float(tr_t.max(axis=1).mean()),
        "history_volatility_m": float(
            data["train_hist_res"].std(axis=1).mean()),
        "val_difficulty_mae_m": float(np.abs(va_t).mean()),
        "test_obs_difficulty_mae_m": float(np.abs(real_test).mean()),
        "missing_data_fraction_train": float(
            np.isnan(data["train_hist_res"]).mean()),
        "generator_dispersion_ratio": float(
            synth.max(axis=1).mean() / tr_t.max(axis=1).mean()),
        "conditional_sample_diversity_m": float(np.mean([
            np.abs(synth[i] - synth[j]).mean()
            for i, j in zip(range(0, 40, 4), range(1, 40, 4))])),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    args = ap.parse_args()
    device = args.device
    NEW_CKPT.mkdir(parents=True, exist_ok=True)
    PRED_OUT.mkdir(parents=True, exist_ok=True)

    p2 = json.loads((RESULTS / "p2_utility_selection.json").read_text())
    payload = {
        "evaluation": "P3 targeted seed/mechanism robustness: std FM in "
                      "the declared contrasting pair; generator seeds "
                      "2 -> 5 with three additional PREDETERMINED seeds "
                      "{2, 3, 5}; max 6 new generator trainings (exact)",
        "generator_recipe": "train_gen_bench.train_flow_matching, 2 "
                            "epochs / batch 256 / lr 1e-3 (faithful to "
                            "the existing A3 checkpoint history)",
        "downstream": {"model": "GRUForecaster", "protocol": "F1",
                       "target_steps": TARGET_STEPS, "seeds": DOWN_SEEDS},
        "augmentation": "S3fm25 (25% budget, conditioning-aligned)",
        "interpretation_contract": {
            "descriptive_only": "n = 2 regions x 5 generator seeds; "
                                "grouped per-region analysis; no "
                                "significance tests, no causal mechanism "
                                "claims from correlations",
            "variance_decomposition": "generator-seed component = "
                                      "synthetic event sampling; "
                                      "downstream-seed component = "
                                      "model initialization",
        },
        "regions_out": {},
    }
    csv_rows = []
    for region in REGIONS:
        t0 = time.time()
        data = ra3.load_region(region)
        tr_h, tr_t = data["train_hist_res"], data["train_tgt_res"]
        va_h, va_t = data["val_hist_res"], data["val_tgt_res"]
        te_h, te_t = data["test_hist_res"], data["test_tgt_res"]
        st = p1fe.load_region_structure(region)
        if not np.array_equal(te_t, st["obs_residual"]):
            raise RuntimeError(f"{region}: window mismatch vs v2 arrays")
        obs = st["obs_residual"]

        reg_out = {"generators": {}, "cells": {}, "mechanism_features":
                   {}}
        for gseed in NEW_GEN_SEEDS:
            t1 = time.time()
            info = train_new_generator(region, gseed, device)
            synth = generate_chunked(NEW_CKPT /
                                     f"flow_matching_{region}_seed{gseed}.pt",
                                     tr_h, device)
            reg_out["generators"][str(gseed)] = info
            reg_out["mechanism_features"][str(gseed)] = mechanism_features(
                region, data, synth)
            print(f"  {region} GS{gseed}: trained+generated "
                  f"({time.time() - t1:.0f}s)", flush=True)

            for dseed in DOWN_SEEDS:
                # S0 anchor reused from P2 (no retraining)
                s0 = p2["regions_out"][region]["strategies"][str(dseed)][
                    "S0"]
                torch.manual_seed(dseed)
                model = ra3.GRUForecaster(context=96, horizon=72)
                ra3.train_forecaster(
                    model,
                    np.concatenate([tr_h, tr_h]),
                    np.concatenate([tr_t, synth]),
                    va_h, va_t,
                    target_steps=TARGET_STEPS, batch_size=256, lr=LR,
                    device=device, seed=dseed)
                model.eval()
                with torch.no_grad():
                    pred_te = model(torch.from_numpy(
                        np.ascontiguousarray(te_h)).to(device)).cpu()\
                        .numpy()
                out_npz = PRED_OUT / f"{region}_GS{gseed}_gru_seed{dseed}.npz"
                np.savez_compressed(
                    out_npz, pred_residual=pred_te.astype(np.float32),
                    obs_residual=obs.astype(np.float32))
                blk = p1fe.endpoint_block(st, pred_te, obs,
                                          st["recomputed_mapping"],
                                          st["elig_origin"],
                                          st["cluster_of"])
                ep0 = blk["EP-0_event_span_unit_mae"]["unit_mae_m"]
                # event-level paired delta vs S0 anchor
                s0_pred = np.load(ROOT / s0["prediction_array"])[
                    "pred_residual"]
                comp = p1fe.paired_comparison(
                    st, s0_pred, pred_te, obs, st["recomputed_mapping"],
                    st["elig_origin"], "EP-0",
                    rng_seed=abs(hash((region, gseed, dseed))) % 2 ** 31)
                with torch.no_grad():
                    pred_va = model(torch.from_numpy(
                        np.ascontiguousarray(va_h)).to(device)).cpu()\
                        .numpy()
                cell = {
                    "gen_seed": gseed, "down_seed": dseed,
                    "val_all_window_mae_m": float(
                        np.abs(pred_va - va_t).mean()),
                    "ep0_unit_mae_m": ep0,
                    "ep0_delta_vs_S0_m": comp.get("delta_m"),
                    "ep0_delta_ci": [comp.get("ci95_low_m"),
                                     comp.get("ci95_high_m")],
                    "prediction_array": str(out_npz.relative_to(ROOT)),
                }
                reg_out["cells"][f"GS{gseed}_ds{dseed}"] = cell
                csv_rows.append({
                    "region": region, "gen_seed": gseed,
                    "down_seed": dseed, "ep0_unit_mae_m": ep0,
                    "ep0_delta_vs_S0_m": comp.get("delta_m", ""),
                    "val_all_window_mae_m": cell["val_all_window_mae_m"],
                })
                print(f"    DS{dseed}: ep0={ep0:.4f} "
                      f"delta={comp.get('delta_m', float('nan')):+.4f}",
                      flush=True)

        # direction consistency + variance decomposition
        deltas = [c["ep0_delta_vs_S0_m"]
                  for c in reg_out["cells"].values()]
        gs_means = {}
        for g in NEW_GEN_SEEDS:
            gs_means[str(g)] = float(np.mean(
                [c["ep0_delta_vs_S0_m"] for c in reg_out["cells"].values()
                 if c["gen_seed"] == g]))
        ds_means = {}
        for d in DOWN_SEEDS:
            ds_means[str(d)] = float(np.mean(
                [c["ep0_delta_vs_S0_m"] for c in reg_out["cells"].values()
                 if c["down_seed"] == d]))
        reg_out["direction_consistency"] = {
            "all_negative_delta_vs_S0": all(d < 0 for d in deltas),
            "all_same_sign": len({np.sign(d) for d in deltas}) == 1,
            "gen_seed_mean_deltas": gs_means,
            "down_seed_mean_deltas": ds_means,
            "gen_seed_var": float(np.var(list(gs_means.values()))),
            "down_seed_var": float(np.var(list(ds_means.values()))),
        }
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
