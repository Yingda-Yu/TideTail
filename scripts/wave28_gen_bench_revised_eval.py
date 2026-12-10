"""Wave 2.8 P3 — REVISED fidelity evaluation for the seven-family pilot.

Corrects the pilot's fidelity-sample bias: the pilot evaluated the FIRST 200
consecutive test windows (a single early-winter slice). This script evaluates
season-stratified windows instead:

  * four seasons (DJF/MAM/JJA/SON) of the test split;
  * independent extreme windows (target q95 peak, >=168 h separation);
  * background windows (below-median target peak, >=72 h separation);
  * Tail95 / Tail99 exceedance ratios per stratum;
  * TWO generator seeds (42, 99) with per-seed and pooled statistics.

Fairness contract is UNCHANGED from the pilot: fixed defaults, 10 epochs,
batch 256, zero hyperparameter search, NO model selection of any kind (so no
test-set tuning). The pilot artifact is never modified; this writes a
separately-labelled artifact.

Usage:
    python3 scripts/wave28_gen_bench_revised_eval.py \
        --regions south_atlantic_charleston ny_bight \
        [--epochs 10] [--families flow_matching tail_aware_fm wgan_gp ...]

Output:
    data/results/wave28_gen_benchmark_revised.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(8)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "data" / "results"

_spec = importlib.util.spec_from_file_location(
    "wave28_gen_benchmark", ROOT / "scripts" / "wave28_gen_benchmark.py")
bench = importlib.util.module_from_spec(_spec)
sys.modules["wave28_gen_benchmark"] = bench
_spec.loader.exec_module(bench)

SEASONS = {"DJF": [12, 1, 2], "MAM": [3, 4, 5], "JJA": [6, 7, 8],
           "SON": [9, 10, 11]}
EXTREME_SEP_H, BACKGROUND_SEP_H = 168, 72
N_PER_SEASON = 40          # background windows per season
MAX_EXTREME_PER_SEASON = 30

# Regions south of the equator: calendar DJF is the austral SUMMER, so
# strata are labelled with the LOCAL meteorological season to keep
# cross-region comparisons meaningful (Wave 3.0 P2-01 requirement:
# "南北半球季节定义必须正确").
SOUTHERN_HEMISPHERE = {"southeast_australia"}
CAL_TO_LOCAL_SH = {"DJF": "summer", "MAM": "autumn",
                   "JJA": "winter", "SON": "spring"}


def local_season_label(region: str, cal_label: str) -> str:
    if region in SOUTHERN_HEMISPHERE:
        return CAL_TO_LOCAL_SH[cal_label]
    return {"DJF": "winter", "MAM": "spring",
            "JJA": "summer", "SON": "autumn"}[cal_label]


def load_test_timestamps(region: str, test_starts: np.ndarray) -> pd.DatetimeIndex:
    """Timestamps of the given window-start ROW indices in the merged
    target×tide timeline. ``test_starts`` must be actual timeline row
    indices (wi["test_start_indices"]), not test-array ordinals."""
    base = bench.DATA_ROOT / region
    target = pd.read_csv(base / "target_timeline_v1.csv")
    tide = pd.read_csv(base / "tide_timeline_v1.csv")
    merged = target[["timestamp_utc", "water_level_m"]].merge(
        tide[["timestamp_utc", "tide_level_m"]], on="timestamp_utc", how="inner")
    ts = pd.to_datetime(merged["timestamp_utc"])
    idx = np.asarray(test_starts, dtype=np.int64)
    if idx.min() < 0 or idx.max() >= len(ts):
        raise IndexError(f"test start indices out of range for {region}: "
                         f"{idx.min()}..{idx.max()} vs {len(ts)} rows")
    return pd.DatetimeIndex(ts.iloc[idx])


def _enforce_separation(order: np.ndarray, starts_h: np.ndarray,
                        sep_h: int) -> list[int]:
    """Greedy by descending peak; two-sided >=sep_h separation from ALL
    chosen windows (directional separation would silently discard events
    earlier in the year)."""
    chosen: list[int] = []
    chosen_h: list[float] = []
    for i in order:
        ok = True
        for ch in chosen_h:
            if abs(starts_h[i] - ch) < sep_h:
                ok = False
                break
        if ok:
            chosen.append(int(i))
            chosen_h.append(float(starts_h[i]))
    return chosen


def _select_background(pool: np.ndarray, start_h: np.ndarray,
                       n_target: int, sep_h: int) -> list[int]:
    """Pick up to ``n_target`` background windows from ``pool``.

    Spread is computed over ACTUAL elapsed hours (start_h), not array
    positions: divide the pool's real time span into n_target equal bins,
    then pick, per bin left-to-right, the below-median window nearest the
    bin centre that keeps a two-sided >=sep_h separation from every
    already-kept window (next-nearest fallback within the bin, skip the
    bin when all its candidates conflict). Deterministic. A season of
    finite duration bounds the achievable count at ~span/sep_h + 1
    windows; the corrected inventory reports the achievable maximum.
    """
    if len(pool) == 0:
        return []
    t = start_h[pool]
    edges = np.linspace(t.min(), t.max() + 1e-6, n_target + 1)
    kept: list[int] = []
    kept_t: list[float] = []
    for b in range(n_target):
        m = (t >= edges[b]) & (t < edges[b + 1])
        cand = pool[m]
        if len(cand) == 0:
            continue
        centre = 0.5 * (edges[b] + edges[b + 1])
        for ci in np.argsort(np.abs(start_h[cand] - centre)):
            c = int(cand[ci])
            if all(abs(start_h[c] - kt) >= sep_h for kt in kept_t):
                kept.append(c)
                kept_t.append(float(start_h[c]))
                break
    return sorted(kept)


def build_strata(region: str, test_starts: np.ndarray,
                 test_t: np.ndarray) -> dict:
    """Return {stratum_name: [window positions within test arrays]}.

    ``test_starts`` MUST be the actual window-start ROW indices in the
    merged region timeline (``wi["test_start_indices"]``), not the ordinal
    positions 0..n_test-1 of the test arrays. The Wave 3.0 P2 benchmark
    originally passed ``np.arange(n_test)`` here, which silently mapped
    every 2024 test window onto a 2015 timestamp (a constant 78,904-hour
    offset for contiguous splits; a drifting offset for gapped splits such
    as Thames), corrupting season assignment. Science-Upgrade P0.2 fix.
    """
    ts = load_test_timestamps(region, test_starts)
    months = np.asarray(ts.month)
    start_h = np.asarray((ts - ts[0]).total_seconds() / 3600.0)
    peaks = test_t.max(axis=1)
    q95 = float(np.percentile(peaks, 95))
    med = float(np.percentile(peaks, 50))

    strata: dict[str, list[int]] = {}
    # background: below-median peak, spread across season using ACTUAL
    # elapsed time, with >=BACKGROUND_SEP_H two-sided separation enforced
    # (the previous implementation spread windows by array position via
    # linspace and never enforced the documented 72 h rule)
    for sname, months_ in SEASONS.items():
        in_s = np.where(np.isin(months, months_))[0]
        if len(in_s) == 0:
            continue
        lname = local_season_label(region, sname)
        bg_pool = in_s[peaks[in_s] < med]
        strata[f"{lname}_background"] = _select_background(
            bg_pool, start_h, N_PER_SEASON, BACKGROUND_SEP_H)
    # extreme: q95 peak, >=168h independent (POT declustering scale).
    # Separation is enforced ACROSS ALL SEASONS jointly so two windows of
    # the same storm straddling a season boundary can never both enter
    # all_extreme (Science-Upgrade P0.2 fix; the previous implementation
    # declustered within each season separately).
    ex_mask = peaks >= q95
    order = np.where(ex_mask)[0][np.argsort(-peaks[ex_mask])]
    ex_chosen = _enforce_separation(order, start_h, EXTREME_SEP_H)[
        :MAX_EXTREME_PER_SEASON * len(SEASONS)]
    for sname, months_ in SEASONS.items():
        in_s = np.where(np.isin(months, months_))[0]
        if len(in_s) == 0:
            continue
        lname = local_season_label(region, sname)
        in_set = set(in_s.tolist())
        strata[f"{lname}_extreme"] = [int(i) for i in ex_chosen
                                      if i in in_set]
    # pooled extreme + pooled background for aggregate gates
    season_names = sorted({local_season_label(region, s) for s in SEASONS})
    strata["all_extreme"] = sorted(ex_chosen)
    strata["all_background"] = sorted(
        [i for s in season_names for i in strata.get(f"{s}_background", [])])
    # moderate tail: q90 peak, >=120h separation — statistical power
    # supplement for regions where independent q95 events are very few
    q90 = float(np.percentile(peaks, 90))
    ex_pool = np.where(peaks >= q90)[0]
    order = ex_pool[np.argsort(-peaks[ex_pool])]
    strata["all_moderate_tail"] = _enforce_separation(
        order, start_h, 120)[:40]
    return strata


def eval_stratum(report, real: np.ndarray, gen: np.ndarray,
                 idx: list[int]) -> dict:
    """Full metric set on a window subset; gen is (draws, N, H).

    Wave 3.0 P2 acceptance requires per-stratum: scale ratio, Wasserstein-1,
    mean bias, q95/q99 exceedance, autocorr RMSE, PSD discrepancy, peak KS,
    peak timing, peak duration, sample diversity, duplicate/mode-collapse
    diagnostics. All come from the shared quality.evaluate report plus two
    local additions (mean_bias, peak duration ratio).

    P0.3 semantics notes (recorded in every stratum dict):
    * ``draws_pooled``: metrics from ``bench.evaluate`` pool all
      generator draws (draws x windows) as if independent samples.
      Draws conditioned on the same history are NOT independent events;
      KS p-values and Wasserstein treat the marginal distribution only.
      Non-significant KS must never be read as evidence of equivalence.
    * peak-duration excursions are computed independently WITHIN each
      window (pre-P0.3 code flattened windows first, merging excursions
      across window boundaries); the gen-side ratio averages over
      individual draw trajectories, and the ensemble-mean trace duration
      is reported separately.
    * exceedance thresholds are TEST-peak quantiles (retrospective
      stratification), not train-derived operational thresholds.
    """
    if len(idx) < 2:
        # wasserstein needs >=2 samples; record honest empty/thin stratum
        return {"status": "NOT_EVALUATED", "n_windows": len(idx),
                "reason": "fewer than 2 independent windows"}
    sub_real = real[idx]
    sub_gen = gen[:, idx, :].reshape(-1, real.shape[1])
    rep = bench.evaluate(sub_real, sub_gen,
                         train_ref=report["train_res_t"])
    # mean bias: mean(gen) - mean(real) on matched horizon positions
    # (ensemble mean over draws)
    mean_bias = float(sub_gen.mean(axis=0).mean() - sub_real.mean())
    # peak-duration ratio: mean contiguous excursion length above the
    # test-quantile threshold, computed independently within each window
    # (real: per window; gen: per draw trajectory). The pre-P0.3 version
    # flattened (windows x horizon) first, silently merging excursions
    # across window boundaries.
    thr_r = np.quantile(sub_real, 0.95)

    def _dur_rows(mat: np.ndarray) -> float:
        lens = []
        for row in mat.reshape(-1, mat.shape[-1]):
            m = row > thr_r
            run = 0
            for v in m:
                if v:
                    run += 1
                elif run:
                    lens.append(run); run = 0
            if run:
                lens.append(run)
        return float(np.mean(lens)) if lens else 0.0

    dur_r = _dur_rows(sub_real)
    dur_g = _dur_rows(gen[:, idx, :])
    dur_ratio = (dur_g / dur_r) if dur_r > 0 else float("nan")
    # ensemble-mean trace duration (separate semantics: smooths across
    # draws and windows; kept for continuity with the pre-P0.3 artifact)
    def _dur_flat_trace(arr: np.ndarray) -> float:
        lens, run = [], 0
        for v in (arr > thr_r).ravel():
            if v:
                run += 1
            elif run:
                lens.append(run); run = 0
        if run:
            lens.append(run)
        return float(np.mean(lens)) if lens else 0.0

    dur_g_mean_trace = _dur_flat_trace(gen[:, idx, :].mean(axis=0))
    dur_ratio_mean_trace = (dur_g_mean_trace / dur_r) if dur_r > 0 \
        else float("nan")
    return {"status": rep.status,
            "scale_ratio": float(rep.scale_ratio),
            "range_ratio": float(rep.range_ratio),
            "wasserstein1": float(rep.wasserstein1),
            "mean_bias": mean_bias,
            "q95_exceedance_ratio": float(rep.q95_exceedance_ratio),
            "q99_exceedance_ratio": float(rep.q99_exceedance_ratio),
            "autocorr_rmse": float(rep.autocorr_rmse),
            "psd_deviation": float(rep.psd_deviation),
            "peak_ks_stat": float(rep.peak_ks_stat),
            "peak_ks_pvalue": float(rep.peak_ks_pvalue),
            "peak_timing_mae_h": float(rep.peak_timing_mae),
            "peak_duration_ratio": dur_ratio,
            "peak_duration_gen_h": dur_g,
            "peak_duration_real_h": dur_r,
            "peak_duration_ensemble_mean_ratio": dur_ratio_mean_trace,
            "sample_diversity_1mnn": float(1.0 - rep.near_dup_ratio_0995),
            "exact_dup_ratio": float(rep.exact_dup_ratio),
            "near_dup_ratio_0995": float(rep.near_dup_ratio_0995),
            "nn_distance_to_train": float(rep.nn_distance_to_train),
            "draws_pooled": True,
            "failures": list(rep.failures), "warnings": list(rep.warnings),
            "n_windows": len(idx)}


FULL_METRIC_KEYS = ("mean_bias", "autocorr_rmse", "psd_deviation",
                    "peak_ks_stat", "peak_timing_mae_h",
                    "peak_duration_ratio", "exact_dup_ratio")


def _has_full_metrics(cell: dict) -> bool:
    """True when every evaluated stratum carries the full metric set.

    P0.3 fix: the pre-P0.3 implementation checked only
    ``FULL_METRIC_KEYS[0]`` (mean_bias), so strata missing any of the
    other required fields were silently treated as complete."""
    strata = cell.get("strata", {})
    return all(all(k in st for k in FULL_METRIC_KEYS)
               for st in strata.values()
               if st.get("status") != "NOT_EVALUATED")


def train_family(fam: str, data: dict, epochs: int, batch_size: int,
                 seed: int) -> dict:
    """Mirror of the pilot's family dispatch (fixed defaults, no search)."""
    if fam in ("flow_matching", "tail_aware_fm"):
        return bench.train_fm(data["train_res_h"], data["train_res_t"],
                              tail=(fam == "tail_aware_fm"), epochs=epochs,
                              batch_size=batch_size, seed=seed)
    if fam == "cvae":
        return bench.train_cvae(data["train_res_h"], data["train_res_t"],
                                epochs, batch_size, seed)
    if fam == "timegrad":
        return bench.train_timegrad(data["train_res_h"], data["train_res_t"],
                                    epochs, batch_size, seed)
    if fam == "ddpm_cond":
        return bench.train_ddpm(data["train_res_h"], data["train_res_t"],
                                epochs, batch_size, seed)
    if fam == "wgan_gp":
        return bench.train_wgan(data["train_res_h"], data["train_res_t"],
                               epochs, batch_size, seed)
    if fam == "diffusion_ts":
        return bench.train_diffusion_ts(data["train_tot_h"],
                                        data["train_tot_t"], epochs,
                                        batch_size, seed)
    raise ValueError(fam)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", nargs="+",
                    default=["south_atlantic_charleston", "ny_bight"])
    ap.add_argument("--families", nargs="+", default=bench.FAMILIES)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--gen-seeds", nargs="+", type=int, default=[42, 99])
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--out", default=str(
        RESULTS / "wave28_gen_benchmark_revised.json"))
    ap.add_argument("--resume", action="store_true",
                    help="load the existing output JSON and skip completed "
                         "region/family/gen-seed cells (safe recovery for "
                         "interrupted runs; completed cells are preserved "
                         "verbatim, never recomputed)")
    ap.add_argument("--refresh", action="store_true",
                    help="with --resume: recompute cells whose strata lack "
                         "the full Wave 3.0 metric set (mean bias, "
                         "autocorr, PSD, peak KS/timing/duration, "
                         "diversity/duplicate diagnostics)")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and out_path.exists():
        payload = json.loads(out_path.read_text())
        print(f"[RESUME] loaded {out_path}")
    else:
        payload = {
        "evaluation": "REVISED season-stratified fidelity (pilot sample-bias "
                      "correction; pilot artifact preserved unchanged)",
        "differs_from_pilot": "pilot scored test_res_t[:200] (first 200 "
                              "consecutive windows, single early-winter "
                              "season); this scores season-stratified "
                              "windows with independent extremes",
        "fairness_contract": "fixed defaults, 10 epochs, batch 256, ZERO "
                             "hyperparameter search, NO model selection "
                             "(validation or otherwise)",
        "epochs": args.epochs, "batch_size": 256, "draws": args.draws,
        "gen_seeds": args.gen_seeds,
        "extreme_separation_h": EXTREME_SEP_H,
        "background_separation_h": BACKGROUND_SEP_H,
        "strata_definition": {
            "seasonal": "local meteorological seasons labelled per "
                        "hemisphere (northern: winter/spring/summer/autumn "
                        "= DJF/MAM/JJA/SON; southern regions e.g. "
                        "southeast_australia: DJF=summer etc.); background "
                        "= below-median target peak (up to 40/season, "
                        "time-binned spread with >=72h actual-elapsed "
                        "separation); extreme = q95 target peak with "
                        ">=168h declustering (POT scale) enforced across "
                        "ALL seasons jointly",
            "all_moderate_tail": "q90 target peak with >=120h "
                                 "declustering (power supplement; "
                                 "independent-q95 events are few per year)",
            "p02_note": "window starts use actual timeline row indices "
                        "(wi['test_start_indices']); temporal separation "
                        "uses actual elapsed hours; the pre-P0.2 run "
                        "passed np.arange(n_test) and silently mapped "
                        "2024 windows onto 2015 timestamps",
        },
        "southern_hemisphere_regions": sorted(SOUTHERN_HEMISPHERE),
        "regions": {},
    }
    _atomic_write(out_path, payload)

    for region in args.regions:
        t_reg = time.time()
        data = bench.load_region(region)
        n_test = len(data["test_res_t"])
        # P0.2 fix: strata must be built from the ACTUAL window-start row
        # indices in the merged timeline, not from np.arange(n_test) (which
        # silently mapped 2024 test windows onto 2015 timestamps)
        strata = build_strata(region, data["test_start_indices"],
                              data["test_res_t"])
        # generate ONLY the stratified windows (~200), not all 8,601
        sel = np.array(sorted({i for idx in strata.values() for i in idx}),
                       dtype=np.int64)
        pos = {int(w): int(p) for p, w in enumerate(sel)}
        strata_pos = {name: [pos[i] for i in idx]
                      for name, idx in strata.items()}
        real_sel = data["test_res_t"][sel]
        print(f"== {region}: {n_test} test windows, {len(sel)} stratified "
              f"selected; strata sizes:",
              {k: len(v) for k, v in strata.items()})
        reg_out: dict = {"strata_sizes": {k: len(v) for k, v in strata.items()},
                         "families": {}}
        if args.resume:
            existing_reg = payload["regions"].get(region, {})
            if existing_reg.get("strata_sizes"):
                reg_out["strata_sizes"] = existing_reg["strata_sizes"]
            reg_out["families"] = existing_reg.get("families", {})
        payload["regions"][region] = reg_out
        _atomic_write(out_path, payload)

        for fam in args.families:
            per_seed = {}
            if args.resume:
                per_seed = dict(
                    reg_out["families"].get(fam, {}).get("per_gen_seed", {}))
            for seed in args.gen_seeds:
                if args.resume and str(seed) in per_seed \
                        and per_seed[str(seed)].get("strata"):
                    if args.refresh and not _has_full_metrics(per_seed[str(seed)]):
                        print(f"  [REFRESH] {region}/{fam} seed {seed} "
                              "lacks full metrics — recomputing")
                    else:
                        print(f"  [RESUME] {region}/{fam} seed {seed} "
                              "complete — skipping")
                        continue
                t0 = time.time()
                model = train_family(fam, data, args.epochs, 256, seed)
                train_s = round(time.time() - t0, 1)
                # persist checkpoint for auditability (fairness disclosure).
                # Trainers return {"gen": closure, ...}; recover the torch
                # modules captured in the generating closure when present.
                def _extract_modules(obj):
                    mods = {}
                    if hasattr(obj, "state_dict"):
                        mods[type(obj).__name__] = obj
                    elif getattr(obj, "__closure__", None):
                        for c in obj.__closure__:
                            v = c.cell_contents
                            if hasattr(v, "state_dict"):
                                mods.setdefault(type(v).__name__, v)
                    return mods

                ckpt_dir = RESULTS / "fidelity_checkpoints"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                ckpt_path = ckpt_dir / f"{region}_{fam}_seed{seed}.pt"
                mods = _extract_modules(model["gen"])
                torch.save({k: m.state_dict() for k, m in mods.items()},
                           ckpt_path)
                ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
                t_sample = time.time()
                if fam == "diffusion_ts":
                    gen = model["gen"](data["test_tot_h"], sel,
                                       args.draws, data["test_tide_t"])
                else:
                    gen = model["gen"](data["test_res_h"], sel,
                                       args.draws)
                sample_s = round(time.time() - t_sample, 1)
                per_seed[str(seed)] = {
                    "train_s": train_s,
                    "sample_s": sample_s,
                    "param_count": int(model.get("params", -1)),
                    "optimizer_steps": int(model.get("opt_steps", -1)),
                    "epochs": args.epochs,
                    "device": "cpu",
                    "cpu_threads": int(os.environ.get("OMP_NUM_THREADS", "0")),
                    "gen_seed": int(seed),
                    "checkpoint_path": str(ckpt_path.relative_to(ROOT)),
                    "checkpoint_sha256": ckpt_sha,
                    "draws": args.draws,
                    "strata": {name: eval_stratum(data, real_sel,
                                                  gen, idx)
                               for name, idx in strata_pos.items()}}
                ext = per_seed[str(seed)]["strata"]["all_extreme"]
                print(f"  {fam} seed {seed}: "
                      f"{time.time() - t0:.0f}s "
                      f"pooled_extreme_scale="
                      f"{ext.get('scale_ratio', float('nan')):.3f}")
                _atomic_write(out_path, payload)
            reg_out["families"][fam] = {
                "per_gen_seed": per_seed,
                "pooled_extreme_scale_mean": float(np.mean(
                    [per_seed[s]["strata"]["all_extreme"].get(
                        "scale_ratio", np.nan) for s in per_seed])),
                "pooled_background_scale_mean": float(np.mean(
                    [per_seed[s]["strata"]["all_background"].get(
                        "scale_ratio", np.nan) for s in per_seed])),
                "pooled_moderate_tail_scale_mean": float(np.mean(
                    [per_seed[s]["strata"]["all_moderate_tail"].get(
                        "scale_ratio", np.nan) for s in per_seed])),
            }
            _atomic_write(out_path, payload)
        print(f"== {region} done in {time.time() - t_reg:.0f}s")

    print("WROTE", out_path)


def _atomic_write(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(path)


if __name__ == "__main__":
    main()
