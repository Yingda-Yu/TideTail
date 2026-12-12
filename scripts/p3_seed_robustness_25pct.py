#!/usr/bin/env python3
"""P3.1 — Corrected seed robustness under the EXACT 25% matched budget.

Repairs the P3 protocol defects identified in the owner audit
(docs/audits/P3_1_PROTOCOL_REPAIR.md):

P0.1  augmentation now reuses p2_utility_selection.strategy_train_set(
      "S3fm25", ...) — exactly round(0.25*N) extra synthetic windows,
      conditioning-aligned (synthetic target paired with the SAME real
      history), asserted before every fit. The historical P3 run used a
      100% augmentation (np.concatenate of full arrays) and is preserved,
      unmodified, as *_100pct_historical artifacts.
P0.2  generator-seed provenance is recorded explicitly: P2 consumed ONLY
      generator seed 42 (both P2 runs used the --gen-seeds default [42];
      the loop retained the last generated set, so seed 99 was never
      consumed downstream). The corrected comparison covers generator
      seeds {42 (from P2), 2, 3, 5} — FOUR distinct generator seeds, not
      five. No missing provenance is fabricated.
P0.3  feature definitions corrected: the old "conditional diversity"
      compared different conditioning histories and is renamed
      cross_history_generated_difference; valid conditional diversity is
      measured from 8 independent trajectories per SAME history
      (existing checkpoints, generation only). Scale metrics are reported
      separately (std ratio, peak ratios, mean bias, tail exceedance
      ratio); the old near-1.0 dispersion ratio no longer licenses any
      "no scale bug" claim. Raw gauge missingness is taken from the
      target timelines (unfiltered), not from the already-complete
      training windows.
P0.4  all bootstrap seeds derive from SHA256 (deterministic across
      processes); event-level CIs are reassessed under the documented
      storm-group sensitivity rule (single-linkage grouping of event
      units whose eligible-window origins lie within 48 h; cluster-block
      bootstrap via audit_p05.cluster_boot_stats).

Training: NO generator retraining (the six P3-new checkpoints are reused,
SHA256-verified; sampling regenerated from the frozen checkpoints).
Exactly 12 corrective downstream GRU fits: 2 regions x 3 generator seeds
{2,3,5} x 2 downstream seeds, Protocol F1 (8000 steps), S0 anchors reused
from P2. Generator seed 42 cells are referenced from P2 results.

Heavy job: GPU (GPU0 PROHIBITED), serial.
Output:
    data/results/p3_seed_robustness_25pct_corrected.json (+ .csv)
    data/predictions/p3_robustness_25pct/*.npz
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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
PRED_OUT = ROOT / "data" / "predictions" / "p3_robustness_25pct"
OUT_JSON = RESULTS / "p3_seed_robustness_25pct_corrected.json"
OUT_CSV = RESULTS / "p3_seed_robustness_25pct_corrected.csv"

REGIONS = ["south_atlantic_charleston", "thames_north_sea"]
NEW_GEN_SEEDS = [2, 3, 5]          # P3-new checkpoints (reused, verified)
P2_GEN_SEED = 42                   # the ONLY generator seed consumed by P2
DOWN_SEEDS = [42, 99]
TARGET_STEPS = 8000
BOOT_B = 2000
STORM_GAP_H = 48.0
DIV_SUBSET = 2048
DIV_TRAJ = 8
GEN_CHUNK = 8192


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ra3 = _load("run_a3", "scripts/run_a3_flowmatching_augment.py")
p1fe = _load("p1_endpoints", "scripts/p1_forecast_endpoints.py")
p2u = _load("p2_utility_selection", "scripts/p2_utility_selection.py")
p05 = _load("audit_p05", "scripts/audit_p05_statistical_robustness.py")


def det_seed(label: str) -> int:
    """Deterministic seed: SHA256-derived, stable across processes
    (Python's hash() is randomized per process and was removed)."""
    return int.from_bytes(
        hashlib.sha256(label.encode()).digest()[:8], "big") % 2 ** 31


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def storm_group_labels(st: dict, mask: np.ndarray, unit_arr: np.ndarray,
                       gap_h: float = STORM_GAP_H) -> dict:
    """Single-linkage grouping of event units whose eligible-window
    forecast origins lie within ``gap_h`` hours of another unit's origins
    (the documented storm-group sensitivity rule). Returns {unit: gid}."""
    idx = np.where(mask)[0]
    u_origins: dict[int, list] = {}
    for i in idx:
        u = int(unit_arr[i])
        if u == -999:
            continue
        u_origins.setdefault(u, []).append(
            st["origin"][i].value / 3.6e12)  # ms -> hours
    units = sorted(u_origins)
    # union-find with single linkage on min pairwise origin distance
    parent = {u: u for u in units}

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    for a in range(len(units)):
        for b in range(a + 1, len(units)):
            ua, ub = units[a], units[b]
            oa = np.array(u_origins[ua])
            ob = np.array(u_origins[ub])
            d = np.min(np.abs(oa[:, None] - ob[None, :]))
            if d <= gap_h:
                ra_, rb_ = find(ua), find(ub)
                if ra_ != rb_:
                    parent[max(ra_, rb_)] = min(ra_, rb_)
    return {u: find(u) for u in units}


def scale_metrics(synth: np.ndarray, real: np.ndarray,
                  q95_pos: float) -> dict:
    """Separate scale diagnostics (P0.3): no single near-1.0 ratio is
    treated as evidence that scale bugs are impossible."""
    gen_peak = synth.max(axis=1)
    real_peak = real.max(axis=1)
    return {
        "std_ratio_gen_over_real": float(synth.std() / real.std()),
        "peak_mean_ratio": float(gen_peak.mean() / real_peak.mean()),
        "peak_q95_ratio": float(np.quantile(gen_peak, 0.95)
                                / np.quantile(real_peak, 0.95)),
        "mean_bias_m": float((synth - real).mean()),
        "tail_exceed_ratio_gen_over_real": float(
            (gen_peak >= q95_pos).mean() / max((real_peak >= q95_pos).mean(),
                                               1e-12)),
        "note": "reported separately; normalization is per-window "
                "(row-wise history mean/std in generate_synthetic_"
                "residuals) and de-normalization reuses the same row "
                "stats",
    }


def conditional_diversity(gen_blocks: np.ndarray, n_real: int,
                          n_traj: int) -> float:
    """Mean within-history std across ``n_traj`` independent trajectories
    of the SAME conditioning history (valid conditional diversity).
    ``gen_blocks`` is the (n_traj*n_real, 72) row-block layout returned by
    generate_synthetic_residuals(n_gen_per_real=n_traj)."""
    trajs = gen_blocks.reshape(n_traj, n_real, gen_blocks.shape[1])
    return float(trajs.std(axis=0).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    args = ap.parse_args()
    device = args.device
    PRED_OUT.mkdir(parents=True, exist_ok=True)

    p2 = json.loads((RESULTS / "p2_utility_selection.json").read_text())

    # ---- P0.2 provenance record (audited, not fabricated) ----
    provenance = {
        "p2_generator_seed_audit": {
            "finding": "P2 consumed ONLY generator seed 42. Both P2 "
                       "executions used the --gen-seeds default [42] and "
                       "the generation loop retained only the last "
                       "generated set; no log or persisted artifact "
                       "indicates seed 99 was ever consumed.",
            "evidence": [
                ("data/logs/p2_utility_selection.log (no --gen-seeds "
                 "argument)"),
                ("data/logs/p2_utility_selection_ext.log (no --gen-seeds "
                 "argument)"),
                ("data/results/p2_utility_selection.json payload records "
                 "no generator checkpoint path or seed"),
            ],
            "consequence": "the corrected five-way claim is FOUR "
                           "generator seeds {42, 2, 3, 5}; generator "
                           "seed 99 exists as a frozen checkpoint but "
                           "was never consumed downstream",
        },
        "new_checkpoints": {},
    }
    for region in REGIONS:
        for g in NEW_GEN_SEEDS:
            ck = ROOT / "data" / "checkpoints" / "p3_new" / \
                f"flow_matching_{region}_seed{g}.pt"
            state = torch.load(ck, map_location="cpu")
            provenance["new_checkpoints"][
                f"{region}_GS{g}"] = {
                "path": str(ck.relative_to(ROOT)),
                "sha256": sha256_of(ck),
                "epochs": int(state["history"]["epoch"][-1]) + 1,
                "recipe": state["model_config"]["recipe"],
            }

    payload = {
        "evaluation": "P3.1 corrected seed robustness: exact 25% "
                      "matched augmentation via "
                      "p2_utility_selection.strategy_train_set('S3fm25')",
        "corrections": ["P0.1 25% budget (was 100%)",
                        "P0.2 generator-seed provenance recorded",
                        "P0.3 corrected feature definitions",
                        ("P0.4 deterministic SHA256 seeds + storm-group "
                         "cluster CIs")],
        "generator_seeds_used": [P2_GEN_SEED] + NEW_GEN_SEEDS,
        "provenance": provenance,
        "downstream": {"model": "GRUForecaster", "protocol": "F1",
                       "target_steps": TARGET_STEPS, "seeds": DOWN_SEEDS},
        "storm_group_rule": {
            "gap_hours": STORM_GAP_H,
            "method": "single-linkage union-find over min pairwise "
                      "eligible-window origin distance; cluster-block "
                      "bootstrap (audit_p05.cluster_boot_stats)",
        },
        "regions_out": {},
    }
    csv_rows = []
    for region in REGIONS:
        t0 = time.time()
        data = ra3.load_region(region)
        tr_h, tr_t = data["train_hist_res"], data["train_tgt_res"]
        va_h, va_t = data["val_hist_res"], data["val_tgt_res"]
        te_h = data["test_hist_res"]
        st = p1fe.load_region_structure(region)
        obs = st["obs_residual"]
        if not np.array_equal(data["test_tgt_res"], obs):
            raise RuntimeError(f"{region}: window mismatch vs v2 arrays")
        n_train = len(tr_h)
        k_expected = round(n_train * p2u.RATIO)
        e = st["elig_origin"]["EP-0_with_cluster"]
        sgroups = storm_group_labels(st, e["mask"], e["unit"])

        reg_out = {"n_train_windows": n_train,
                   "expected_extra_per_fit": k_expected,
                   "storm_groups": len(set(sgroups.values())),
                   "generators": {}, "cells": {}}
        for g in NEW_GEN_SEEDS:
            ck = ROOT / "data" / "checkpoints" / "p3_new" / \
                f"flow_matching_{region}_seed{g}.pt"
            t1 = time.time()
            synth = None
            for s in range(0, n_train, GEN_CHUNK):
                chunk = torch.from_numpy(
                    np.ascontiguousarray(tr_h[s:s + GEN_CHUNK]))
                part = ra3.generate_synthetic_residuals(
                    ck, chunk, device, n_gen_per_real=1)
                synth = part if synth is None else \
                    np.concatenate([synth, part], axis=0)
            assert synth.shape == tr_t.shape, (synth.shape, tr_t.shape)
            reg_out["generators"][str(g)] = {
                "sha256": provenance["new_checkpoints"][
                    f"{region}_GS{g}"]["sha256"],
                "synthetic_windows": len(synth),
                "scale_metrics": scale_metrics(synth, tr_t,
                                               data["train_q95_pos"]),
            }
            # valid conditional diversity: 8 trajectories per SAME history
            sub = tr_h[:DIV_SUBSET]
            gen8 = ra3.generate_synthetic_residuals(
                ck, torch.from_numpy(np.ascontiguousarray(sub)), device,
                n_gen_per_real=DIV_TRAJ)
            reg_out["generators"][str(g)]["conditional_sample_diversity_m"] \
                = conditional_diversity(gen8, DIV_SUBSET, DIV_TRAJ)
            reg_out["generators"][str(g)]["cross_history_generated_"
                                          "difference_m"] = float(np.mean([
                np.abs(synth[i] - synth[j]).mean()
                for i, j in zip(range(0, 40, 4), range(1, 40, 4))]))
            print(f"  {region} GS{g}: generated ({time.time() - t1:.0f}s)",
                  flush=True)

            for dseed in DOWN_SEEDS:
                th, tt, tmeta = p2u.strategy_train_set(
                    "S3fm25", tr_h, tr_t, data["train_q95_pos"], synth,
                    dseed)
                # P0.1 hard assertion: exact 25% budget before every fit
                assert tmeta["extra"] == k_expected == round(
                    n_train * 0.25), (tmeta, k_expected)
                assert len(th) == n_train + k_expected
                torch.manual_seed(dseed)
                model = ra3.GRUForecaster(context=96, horizon=72)
                ra3.train_forecaster(
                    model, th, tt, va_h, va_t,
                    target_steps=TARGET_STEPS, batch_size=256, lr=1e-3,
                    device=device, seed=dseed)
                model.eval()
                with torch.no_grad():
                    pred_te = model(torch.from_numpy(
                        np.ascontiguousarray(te_h)).to(device)).cpu()\
                        .numpy()
                    pred_va = model(torch.from_numpy(
                        np.ascontiguousarray(va_h)).to(device)).cpu()\
                        .numpy()
                out_npz = PRED_OUT / \
                    f"{region}_GS{g}_gru_seed{dseed}.npz"
                np.savez_compressed(
                    out_npz, pred_residual=pred_te.astype(np.float32),
                    obs_residual=obs.astype(np.float32))
                blk = p1fe.endpoint_block(st, pred_te, obs,
                                          st["recomputed_mapping"],
                                          st["elig_origin"],
                                          st["cluster_of"])
                ep0 = blk["EP-0_event_span_unit_mae"]
                # paired unit-level stats vs the P2 S0 anchor (reused)
                s0 = p2["regions_out"][region]["strategies"][str(dseed)][
                    "S0"]
                s0_pred = np.load(ROOT / s0["prediction_array"])[
                    "pred_residual"]
                comp = p1fe.paired_comparison(
                    st, s0_pred, pred_te, obs, st["recomputed_mapping"],
                    st["elig_origin"], "EP-0",
                    rng_seed=det_seed(f"{region}|GS{g}|ds{dseed}"))
                # storm-group cluster-block CI on per-unit deltas
                e0 = st["elig_origin"]["EP-0_with_cluster"]
                mask = e0["mask"]
                idx = np.where(mask)[0]
                pa, pb = {}, {}
                for i in idx:
                    u = int(e0["unit"][i])
                    pa.setdefault(u, []).append(
                        float(np.abs(s0_pred[i] - obs[i]).mean()))
                    pb.setdefault(u, []).append(
                        float(np.abs(pred_te[i] - obs[i]).mean()))
                units = sorted(set(pa) & set(pb))
                d_units = np.array(
                    [np.mean(pb[u]) - np.mean(pa[u]) for u in units])
                g_ids = np.array([sgroups[u] for u in units])
                uniq = np.unique(g_ids)
                gidx = np.searchsorted(uniq, g_ids)
                boots = p05.cluster_boot_stats(
                    d_units, gidx, BOOT_B,
                    np.random.default_rng(det_seed(
                        f"{region}|GS{g}|ds{dseed}|storm")))
                cell = {
                    "gen_seed": g, "down_seed": dseed,
                    "gen_ckpt_sha256": provenance["new_checkpoints"][
                        f"{region}_GS{g}"]["sha256"],
                    "augmentation_budget": {"extra": tmeta["extra"],
                                            "ratio": round(
                                                tmeta["extra"] / n_train,
                                                4), "rule": "S3fm25"},
                    "synthetic_windows": len(synth),
                    "val_all_window_mae_m": float(
                        np.abs(pred_va - va_t).mean()),
                    "ep0_unit_mae_m": ep0["unit_mae_m"],
                    "ep0_delta_vs_S0_m": comp["delta_m"],
                    "ep0_ci95_unit_boot": [comp["ci95_low_m"],
                                           comp["ci95_high_m"]],
                    "ep0_ci95_storm_group_boot": [
                        float(np.quantile(boots, 0.025)),
                        float(np.quantile(boots, 0.975))],
                    "storm_groups_n": len(uniq),
                    "prediction_array": str(out_npz.relative_to(ROOT)),
                }
                reg_out["cells"][f"GS{g}_ds{dseed}"] = cell
                csv_rows.append({
                    "region": region, "gen_seed": g, "down_seed": dseed,
                    "ep0_unit_mae_m": ep0["unit_mae_m"],
                    "ep0_delta_vs_S0_m": comp["delta_m"],
                    "ci_unit_low": comp["ci95_low_m"],
                    "ci_unit_high": comp["ci95_high_m"],
                    "ci_storm_low": cell["ep0_ci95_storm_group_boot"][0],
                    "ci_storm_high": cell["ep0_ci95_storm_group_boot"][1],
                    "val_all_window_mae_m":
                        cell["val_all_window_mae_m"]})
                print(f"    DS{dseed}: ep0={ep0['unit_mae_m']:.4f} "
                      f"delta={comp['delta_m']:+.4f} "
                      f"stormCI=[{cell['ep0_ci95_storm_group_boot'][0]:+.4f},"
                      f"{cell['ep0_ci95_storm_group_boot'][1]:+.4f}]",
                      flush=True)

        # reference the P2 GS42 cells (the only P2 generator seed)
        reg_out["p2_reference_GS42"] = {
            str(ds): {
                "ep0_unit_mae_m": p2["regions_out"][region]["strategies"][
                    str(ds)]["S3fm25"]["test"][
                    "EP-0_event_span_unit_mae"]["unit_mae_m"],
                "prediction_array": p2["regions_out"][region][
                    "strategies"][str(ds)]["S3fm25"]["prediction_array"],
            } for ds in DOWN_SEEDS}
        deltas = [c["ep0_delta_vs_S0_m"] for c in reg_out["cells"].values()]
        gs_means = {str(g): float(np.mean(
            [c["ep0_delta_vs_S0_m"] for c in reg_out["cells"].values()
             if c["gen_seed"] == g])) for g in NEW_GEN_SEEDS}
        ds_means = {str(d): float(np.mean(
            [c["ep0_delta_vs_S0_m"] for c in reg_out["cells"].values()
             if c["down_seed"] == d])) for d in DOWN_SEEDS}
        reg_out["direction_consistency"] = {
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
