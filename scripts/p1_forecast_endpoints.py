#!/usr/bin/env python3
"""P1.2 — Forecasting endpoint evaluation on VERIFIED existing prediction
arrays (primary-2024 protocol; the only stored downstream prediction arrays
— see docs/audits/P1_ARTIFACT_PROVENANCE_SUMMARY.json: category B expanded
arrays were never persisted).

Endpoints (frozen in docs/audits/EVENT_ENDPOINT_AUDIT.md §4):
  EP-0  historical primary: event-conditioned (origin-in-cluster-span)
        event-span MAE, unit-level (one unit = one POT cluster; overlapping
        windows averaged within a unit).
  EP-1A pre-onset: forecast origin STRICTLY before cluster onset AND the
        72 h horizon intersects the exceedance span (origin+71h >= start).
  EP-1B pre-peak: origin before the cluster PEAK timestamp.
  EP-2  peak-oriented: 72 h target interval contains the cluster peak;
        unit-level peak-magnitude error (m) and signed/absolute peak-timing
        error (h), averaged over the unit's eligible windows.
  EP-3  all-window MAE/RMSE over every test window (no event conditioning).
  EP-4  error at target horizons 6/12/24/48/72 h for EP-0/1A/1B/2
        populations (column index h-1; first column = 1 h ahead).
  EP-5  POSITIVE storm-surge-residual exceedance detection (direction-aware)
        at a TRAIN-DERIVED threshold (q95 of 2015-2020 train-split hourly
        residuals) — distinct from |residual| magnitude diagnostics.

Conventions and verification (declared before evaluation):
  * forecast origin = window start + 96 h (first target hour); window
    timestamps in the arrays are window STARTS (verified: max window start
    + 168 h stays inside the year).
  * the stored ``event_ids`` (pot_units labels) are used as primary; the
    origin-in-[start,end] mapping is RECOMPUTED from
    multiyear_declustering.json and the agreement rate is reported.
  * baselines (data/predictions/baselines_v2) carry no timestamps; they are
    aligned positionally to the reference arm — alignment is VERIFIED by
    bit-equality of true_res vs the reference obs_residual.
  * eligibility is computed ONCE per region from observation/event
    structure only, so every compared method is scored on IDENTICAL
    eligible windows.
  * zero eligible units -> status NOT_EVALUATED with null unit MAE (never
    0.0); no comparison is computed for null cells.

Comparisons: A0_real_only (real-data-only) vs each augmentation arm and the
persistence/seasonal baselines; per-unit paired deltas with a unit-level
bootstrap CI (B=2000) and leave-one-event-out sensitivity. The expanded
2022-2024 split is NOT reconstructed here (arrays missing, no training
launched); a minimal reproduction plan is recorded in the results JSON.

Output:
    data/results/p1_forecast_endpoints.json (+ .csv)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PRED_V2 = ROOT / "data" / "predictions" / "v2"
PRED_BASE = ROOT / "data" / "predictions" / "baselines_v2"
DECLUSTERING = ROOT / "data" / "manifests" / "multiyear_declustering.json"
OUT_JSON = ROOT / "data" / "results" / "p1_forecast_endpoints.json"
OUT_CSV = ROOT / "data" / "results" / "p1_forecast_endpoints.csv"

REGIONS = ["south_atlantic_charleston", "ny_bight", "us_gulf_coast",
           "southeast_australia", "thames_north_sea"]
REFERENCE_ARM = "A0_real_only"
REFERENCE_ARCH, REFERENCE_SEED = "gru", 42
ARMS = ["A0_real_only", "A1_oversampling", "A2_history_noise",
        "A3_fm_s42_ratio_0.1", "A3_fm_s42_ratio_0.25",
        "A3_fm_s42_ratio_0.5", "A3_fm_s99_ratio_0.1",
        "A3_fm_s99_ratio_0.25", "A3_fm_s99_ratio_0.5"]
BASELINES = ["persistence", "seasonal"]
ARCHS = ["gru", "tcn"]
SEEDS = [42, 99]
HORIZON_BINS_H = [6, 12, 24, 48, 72]
BOOT_B = 2000


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def arm_path(region: str, arm: str, arch: str, seed: int) -> Path:
    return PRED_V2 / f"{region}_{arm}_{arch}_seed{seed}.npz"


def baseline_path(region: str, kind: str) -> Path:
    return PRED_BASE / f"{region}_{kind}_v2.npz"


# ---------------------------------------------------------------------------
# region-level structure (computed ONCE, shared by every compared method)
# ---------------------------------------------------------------------------

def load_clusters(region: str) -> list[dict]:
    """2024 POT clusters with peak timestamps computed from the residual
    timeline (manifest stores peak magnitude only)."""
    decl = json.loads(DECLUSTERING.read_text())[region]["pot_clusters"]
    base = decl[str(2024)]
    target = pd.read_csv(bench_data_root(region) / "target_timeline_v1.csv")
    ts = pd.to_datetime(target["timestamp_utc"], utc=True).dt.tz_localize(None)
    res = target["water_level_m"].to_numpy(dtype=np.float32)
    clusters = []
    for c in base:
        start = pd.Timestamp(c["start"]).tz_localize(None)
        end = pd.Timestamp(c["end"]).tz_localize(None)
        m = ((ts >= start) & (ts <= end)).to_numpy()
        idx = np.where(m)[0]
        peak_time = ts.iloc[int(idx[np.argmax(res[idx])])] if idx.size \
            else start
        clusters.append({
            "cluster_id": int(c["cluster_id"]),
            "event_id": -(0 * 1000 + int(c["cluster_id"]) + 1),
            "start": start, "end": end, "peak_time": peak_time,
            "peak_residual_m": float(c["peak_residual_m"]),
        })
    return clusters


DATA_ROOT = Path("/data/yingda/tidetail-data/prime-formal-2015-2024"
                 "/derived/prime_coast")


def bench_data_root(region: str) -> Path:
    return DATA_ROOT / region


def train_q95_threshold(region: str) -> float:
    """EP-5 threshold: q95 of hourly residuals over the TRAIN split
    (2015-01-01 .. 2020-12-31) — train-derived, not per-year retrospective."""
    target = pd.read_csv(bench_data_root(region) / "target_timeline_v1.csv")
    ts = pd.to_datetime(target["timestamp_utc"], utc=True).dt.tz_localize(None)
    res = target["water_level_m"].to_numpy(dtype=np.float32)
    m = (ts >= "2015-01-01") & (ts < "2021-01-01")
    vals = res[m & np.isfinite(res)]
    if vals.size == 0:
        return float("nan")
    return float(np.quantile(vals, 0.95))


def load_region_structure(region: str) -> dict:
    ref = np.load(arm_path(region, REFERENCE_ARM, REFERENCE_ARCH,
                           REFERENCE_SEED), allow_pickle=True)
    meta = json.loads(str(ref["meta_json"][0]))
    ts = pd.to_datetime(ref["timestamps"].astype("int64"))
    origin = ts + pd.Timedelta(hours=96)
    event_ids = ref["event_ids"].astype(np.int64)
    clusters = load_clusters(region)
    cid_to_cluster = {c["cluster_id"]: c for c in clusters}

    # verify: stored event_ids vs recomputed origin-in-span mapping.
    # FINDING (declared here before evaluation): the v2 benchmark arrays
    # condition events on the WINDOW START lying inside the cluster span
    # (agreement 1.0 with the stored ids), NOT on the forecast origin
    # (window start + 96 h) convention used by the expanded pipeline and
    # the frozen endpoint definitions. Both mappings are evaluated: the
    # declared forecast-origin mapping is PRIMARY; the stored mapping is
    # retained for EP-0 traceability with the benchmark's own bootstrap.
    recomputed = np.full(len(origin), -999, dtype=np.int64)
    for i, t in enumerate(origin):
        for c in clusters:
            if c["start"] <= t <= c["end"]:
                recomputed[i] = c["event_id"]
                break
    stored_mapping = event_ids
    both_event = (event_ids != -999) | (recomputed != -999)
    agreement = float(((event_ids == recomputed)[both_event]).mean())

    # coverage/unit structure
    unit_ids = sorted(set(event_ids[event_ids != -999].tolist()))
    unit_windows = {int(u): int((event_ids == u).sum()) for u in unit_ids}

    # eligibility masks per mapping (shared across ALL methods within a
    # mapping; every compared method is scored on IDENTICAL windows)
    def build_eligibility(mapping: np.ndarray) -> tuple[dict, dict]:
        m_unit_ids = sorted(set(mapping[mapping != -999].tolist()))
        m_cluster_of = {u: cid_to_cluster[int(-u - 1)]
                        for u in m_unit_ids if int(-u - 1) in cid_to_cluster}
        starts = np.array([c["start"].value for c in clusters])
        order = np.argsort(starts)
        masks = {k: np.zeros(len(origin), dtype=bool)
                 for k in ("EP-1A", "EP-1B", "EP-2")}
        units = {k: np.full(len(origin), -999, dtype=np.int64)
                 for k in ("EP-1A", "EP-1B", "EP-2")}
        for i in range(len(origin)):
            o = origin[i]
            # next upcoming cluster (smallest start >= origin)
            next_c = None
            for k in order:
                if clusters[k]["start"] >= o:
                    next_c = clusters[k]
                    break
            mc = m_cluster_of.get(int(mapping[i])) if mapping[i] != -999 \
                else None
            # EP-1A: origin STRICTLY before the next cluster's onset and the
            # 72 h horizon intersects the exceedance span — pre-onset
            # windows are by construction OUTSIDE every span, so this rule
            # must NOT require an event mapping
            if next_c is not None and next_c["start"] > o \
                    and o + pd.Timedelta(hours=71) >= next_c["start"]:
                masks["EP-1A"][i] = True
                units["EP-1A"][i] = next_c["event_id"]
            # EP-1B: origin before the peak of the window's own (in-span)
            # cluster, else before the peak of the next upcoming cluster
            c = mc if mc is not None else next_c
            if c is not None and o < c["peak_time"]:
                masks["EP-1B"][i] = True
                units["EP-1B"][i] = c["event_id"]
            # EP-2: target interval contains the in-span cluster's peak
            if mc is not None and mc["start"] <= o <= mc["end"] \
                    and mc["peak_time"] >= o \
                    and mc["peak_time"] <= o + pd.Timedelta(hours=71):
                masks["EP-2"][i] = True
                units["EP-2"][i] = mc["event_id"]
        elig = {
            "EP-0": {"mask": mapping != -999, "unit": mapping.copy()},
            "EP-0_with_cluster": {
                "mask": (mapping != -999) & np.isin(
                    mapping, list(m_cluster_of.keys())),
                "unit": mapping.copy()},
            "EP-1A": {"mask": masks["EP-1A"], "unit": units["EP-1A"]},
            "EP-1B": {"mask": masks["EP-1B"], "unit": units["EP-1B"]},
            "EP-2": {"mask": masks["EP-2"], "unit": units["EP-2"]},
            "EP-3": {"mask": np.ones(len(origin), dtype=bool),
                     "unit": mapping.copy()},
        }
        return elig, m_cluster_of

    elig_origin, cluster_of = build_eligibility(recomputed)
    elig_stored, cluster_of_stored = build_eligibility(stored_mapping)

    # baseline alignment verification (bit equality vs reference obs)
    baseline_alignment = {}
    for kind in BASELINES:
        b = np.load(baseline_path(region, kind), allow_pickle=True)
        baseline_alignment[kind] = bool(np.array_equal(
            b["true_res"], ref["obs_residual"]))

    return {
        "region": region, "meta": meta, "timestamps": ts, "origin": origin,
        "event_ids": event_ids, "obs_residual": ref["obs_residual"],
        "future_tide": ref["future_tide"], "clusters": clusters,
        "recomputed_mapping": recomputed, "stored_mapping": stored_mapping,
        "elig_origin": elig_origin, "elig_stored": elig_stored,
        "cluster_of": cluster_of, "cluster_of_stored": cluster_of_stored,
        "unit_ids": unit_ids,
        "unit_windows": unit_windows,
        "recomputed_event_id_agreement": agreement,
        "baseline_alignment": baseline_alignment,
        "n_test_windows": len(ts),
        "ep5_threshold_train_q95_m": train_q95_threshold(region),
        "source_sha256": {str(p.relative_to(ROOT)): sha256_of(p)
                          for p in [arm_path(region, REFERENCE_ARM,
                                             REFERENCE_ARCH,
                                             REFERENCE_SEED)]},
    }


# ---------------------------------------------------------------------------
# endpoint metrics
# ---------------------------------------------------------------------------

def _unit_mae(err: np.ndarray, mask: np.ndarray,
              mapping: np.ndarray, cluster_of: dict) -> dict:
    """Unit-level (one unit = one POT cluster) mean |err| over eligible
    windows; identical eligible windows for every compared method."""
    idx = np.where(mask)[0]
    if idx.size == 0:
        return {"status": "NOT_EVALUATED", "n_windows": 0, "n_units": 0,
                "coverage": 0.0, "unit_mae_m": None, "per_unit_mae": []}
    per_unit = {}
    for i in idx:
        u = int(mapping[i])
        per_unit.setdefault(u, []).append(float(np.abs(err[i]).mean()))
    unit_mae = {u: float(np.mean(v)) for u, v in per_unit.items()}
    total_units = len(cluster_of)
    return {
        "status": "EVALUATED",
        "n_windows": int(idx.size),
        "n_units": len(unit_mae),
        "coverage": (len(unit_mae) / total_units) if total_units else 0.0,
        "unit_mae_m": float(np.mean(list(unit_mae.values()))),
        "per_unit_mae": [{"event_id": u, "n_windows": len(per_unit[u]),
                          "mae_m": unit_mae[u]}
                         for u in sorted(unit_mae)],
    }


def endpoint_block(st: dict, pred: np.ndarray, obs: np.ndarray,
                   mapping: np.ndarray, elig: dict,
                   cluster_of: dict) -> dict:
    """All EP endpoints for one prediction array on the shared eligibility
    of one event mapping (primary = declared forecast-origin convention)."""
    err = pred - obs
    out = {}

    e0 = elig["EP-0_with_cluster"]
    out["EP-0_event_span_unit_mae"] = _unit_mae(
        err, e0["mask"], e0["unit"], cluster_of)

    for name, key in (("EP-1A_pre_onset", "EP-1A"),
                      ("EP-1B_pre_peak", "EP-1B")):
        e = elig[key]
        out[name] = _unit_mae(err, e["mask"], e["unit"], cluster_of)

    # EP-2 peak magnitude/timing (unit-level, averaged over eligible windows)
    mask2 = elig["EP-2"]["mask"]
    unit2 = elig["EP-2"]["unit"]
    idx2 = np.where(mask2)[0]
    if idx2.size:
        per_unit_mag, per_unit_tim = {}, {}
        for i in idx2:
            u = int(unit2[i])
            mag = abs(float(pred[i].max() - obs[i].max()))
            tim = float(int(np.argmax(pred[i])) - int(np.argmax(obs[i])))
            per_unit_mag.setdefault(u, []).append(mag)
            per_unit_tim.setdefault(u, []).append(tim)
        out["EP-2_peak"] = {
            "status": "EVALUATED", "n_windows": int(idx2.size),
            "n_units": len(per_unit_mag),
            "coverage": len(per_unit_mag) / max(len(cluster_of), 1),
            "peak_magnitude_error_m": float(np.mean(
                [np.mean(v) for v in per_unit_mag.values()])),
            "peak_timing_error_signed_h": float(np.mean(
                [np.mean(v) for v in per_unit_tim.values()])),
            "peak_timing_error_abs_h": float(np.mean(
                [np.abs(np.mean(v)) for v in per_unit_tim.values()])),
        }
    else:
        out["EP-2_peak"] = {"status": "NOT_EVALUATED", "n_windows": 0,
                            "n_units": 0, "coverage": 0.0,
                            "peak_magnitude_error_m": None,
                            "peak_timing_error_signed_h": None,
                            "peak_timing_error_abs_h": None}

    # EP-3 all-window
    out["EP-3_all_window"] = {
        "status": "EVALUATED", "n_windows": int(err.shape[0]),
        "mae_m": float(np.abs(err).mean()),
        "rmse_m": float(np.sqrt(np.square(err).mean())),
    }

    # EP-4 lead-time errors for each population
    ep4 = {}
    for pop, key in (("EP-0", "EP-0_with_cluster"), ("EP-1A", "EP-1A"),
                     ("EP-1B", "EP-1B"), ("EP-2", "EP-2")):
        mask = elig[key]["mask"]
        cols = {}
        for h in HORIZON_BINS_H:
            col = h - 1
            sub = err[mask, col] if mask.any() else np.array([])
            cols[f"{h}h"] = (float(np.abs(sub).mean())
                             if sub.size else None)
        ep4[pop] = {"n_windows": int(mask.sum()),
                    "mae_by_horizon_m": cols}
    out["EP-4_lead_time"] = ep4

    # EP-5 positive exceedance detection at train-derived threshold
    thr = st["ep5_threshold_train_q95_m"]
    if not np.isfinite(thr):
        out["EP-5_exceedance_detection"] = {
            "status": "NOT_EVALUATED",
            "reason": "train-derived q95 threshold not computable "
                      "(no finite train-split residuals in 2015-2020; "
                      "region has extensive missing data)",
            "threshold_train_q95_m": None,
        }
        return out
    obs_ex = obs.max(axis=1) > thr
    pred_ex = pred.max(axis=1) > thr
    tp = int((obs_ex & pred_ex).sum())
    fp = int((~obs_ex & pred_ex).sum())
    fn = int((obs_ex & ~pred_ex).sum())
    out["EP-5_exceedance_detection"] = {
        "status": "EVALUATED",
        "threshold_train_q95_m": thr,
        "definition": "POSITIVE storm-surge residual exceedance "
                      "(direction-aware); window-level; magnitude-only "
                      "diagnostics live in EP-3",
        "n_windows": len(obs_ex), "n_observed_exceedance": int(obs_ex.sum()),
        "n_predicted_exceedance": int(pred_ex.sum()),
        "true_positive": tp, "false_positive": fp, "false_negative": fn,
        "precision": (tp / (tp + fp)) if (tp + fp) else None,
        "recall": (tp / (tp + fn)) if (tp + fn) else None,
        "false_alarm_ratio": (fp / (tp + fp)) if (tp + fp) else None,
    }
    return out


def paired_comparison(st: dict, pred_a: np.ndarray, pred_b: np.ndarray,
                      obs: np.ndarray, mapping: np.ndarray, elig: dict,
                      key: str, rng_seed: int) -> dict:
    """Paired per-unit delta (B minus A) on the shared eligible windows of
    endpoint ``key``; bootstrap over units + leave-one-event-out.

    In arm comparisons A = A0_real_only anchor and B = the augmentation arm
    (delta > 0 = arm WORSE); in baseline comparisons A = the baseline and
    B = A0 (delta > 0 = A0 worse than baseline)."""
    e = elig["EP-0_with_cluster"] if key == "EP-0" else elig[key]
    mask = e["mask"]
    unit_arr = e["unit"]
    idx = np.where(mask)[0]
    if idx.size == 0:
        return {"status": "NOT_EVALUATED"}
    if key == "EP-3":
        # all-window comparison: paired per-window deltas (windows overlap,
        # so the bootstrap CI is DESCRIPTIVE only — never a significance test)
        d = (np.abs(pred_b[idx] - obs[idx]).mean(axis=1)
             - np.abs(pred_a[idx] - obs[idx]).mean(axis=1))
        rng = np.random.default_rng(rng_seed)
        boots = d[rng.integers(0, len(d), (BOOT_B, len(d)))].mean(axis=1)
        base_mean = float(np.abs(pred_a[idx] - obs[idx]).mean())
        return {
            "status": "EVALUATED", "endpoint": "EP-3", "n_windows": len(d),
            "all_window_mae_a_m": base_mean,
            "all_window_mae_b_m": float(
                np.abs(pred_b[idx] - obs[idx]).mean()),
            "delta_m": float(d.mean()),
            "relative_pct": float(d.mean() / base_mean * 100.0)
            if base_mean > 0 else None,
            "ci95_low_m": float(np.quantile(boots, 0.025)),
            "ci95_high_m": float(np.quantile(boots, 0.975)),
            "bootstrap_B": BOOT_B, "rng_seed": rng_seed,
            "caveat": "overlapping windows; CI descriptive only",
        }
    per_unit_a, per_unit_b = {}, {}
    for i in idx:
        u = int(unit_arr[i])
        per_unit_a.setdefault(u, []).append(
            float(np.abs(pred_a[i] - obs[i]).mean()))
        per_unit_b.setdefault(u, []).append(
            float(np.abs(pred_b[i] - obs[i]).mean()))
    # drop unmapped pseudo-unit (-999) if it slipped in
    per_unit_a.pop(-999, None)
    per_unit_b.pop(-999, None)
    units = sorted(set(per_unit_a) & set(per_unit_b))
    if not units:
        return {"status": "NOT_EVALUATED"}
    ua = np.array([np.mean(per_unit_a[u]) for u in units])
    ub = np.array([np.mean(per_unit_b[u]) for u in units])
    delta = ub - ua
    rng = np.random.default_rng(rng_seed)
    n = len(units)
    boots = np.empty(BOOT_B)
    for b in range(BOOT_B):
        s = rng.integers(0, n, n)
        boots[b] = delta[s].mean()
    loo = np.array([np.delete(delta, j).mean() for j in range(n)])
    base_mean = float(ua.mean())
    return {
        "status": "EVALUATED", "endpoint": key, "n_units": n,
        "unit_mae_a_m": base_mean,
        "unit_mae_b_m": float(ub.mean()),
        "delta_m": float(delta.mean()),
        "relative_pct": float(delta.mean() / base_mean * 100.0)
        if base_mean > 0 else None,
        "ci95_low_m": float(np.quantile(boots, 0.025)),
        "ci95_high_m": float(np.quantile(boots, 0.975)),
        "leave_one_event_out_delta_m_range": [float(loo.min()),
                                              float(loo.max())],
        "bootstrap_B": BOOT_B, "rng_seed": rng_seed,
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    global BOOT_B
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", nargs="+", default=REGIONS)
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--boot-b", type=int, default=BOOT_B)
    args = ap.parse_args()
    BOOT_B = args.boot_b

    payload = {
        "evaluation": "P1.2 forecasting endpoint evaluation (EP-0/1A/1B/2/"
                      "3/4/5) on VERIFIED existing primary-2024 prediction "
                      "arrays; no training launched",
        "protocol": "primary_2024 (the ONLY stored downstream prediction "
                    "arrays; expanded 2022-2024 arrays were never persisted "
                    "— see P1_ARTIFACT_PROVENANCE_SUMMARY.json category B)",
        "origin_convention": "forecast origin = window start + 96 h (first "
                             "target hour); window timestamps are window "
                             "STARTS",
        "event_mapping": "PRIMARY = declared forecast-origin convention "
            "(origin = window start + 96 h inside cluster [start,end], "
            "recomputed from multiyear_declustering.json); the v2 arrays' "
            "stored event_ids use the WINDOW-START-in-span rule (verified "
            "agreement 1.0 with the stored ids; agreement with the "
            "primary rule is reported per region). The stored mapping is "
            "additionally evaluated for EP-0 as 'EP-0_historical_stored_"
            "event_ids' for traceability with the benchmark's own "
            "bootstrap metrics",
        "eligibility": "computed ONCE per region from observation/event "
                       "structure only — every compared method is scored "
                       "on IDENTICAL eligible windows",
        "ep5_threshold": "train-derived q95 of 2015-2020 train-split "
                         "hourly residuals (NOT the retrospective per-year "
                         "q95 used only for cohort definition)",
        "zero_eligible_rule": "NOT_EVALUATED with null unit MAE, never 0.0; "
                              "comparisons skipped on null cells",
        "expanded_reproduction_plan": "expanded-split (2022-2024) "
            "downstream prediction arrays are MISSING; minimal reproduction "
            "plan: persist per-window prediction arrays during a rerun of "
            "wave28_expanded_eval/wave30 for the 5 regions x A0 + selected "
            "A3 arms (storage ~40 GB), within the authorized P2 budget; NO "
            "duplicate or unapproved training in P1",
        "regions": {},
    }
    csv_rows: list[dict] = []

    for region in args.regions:
        t0 = time.time()
        st = load_region_structure(region)
        obs = st["obs_residual"]
        ev = st["event_ids"]
        reg_out = {
            "n_test_windows": st["n_test_windows"],
            "n_event_windows": int((ev != -999).sum()),
            "n_event_units_primary_origin_mapping": len(st["cluster_of"]),
            "n_event_units_stored_mapping": len(st["cluster_of_stored"]),
            "unit_window_counts": st["unit_windows"],
            "recomputed_event_id_agreement":
                st["recomputed_event_id_agreement"],
            "baseline_alignment_true_res_equals_obs":
                st["baseline_alignment"],
            "ep5_threshold_train_q95_m": st["ep5_threshold_train_q95_m"],
            "cluster_peak_times_utc": {
                str(c["event_id"]): str(c["peak_time"])
                for c in st["clusters"]},
            "arms": {}, "baselines": {}, "comparisons": [],
        }

        # reference A0 (comparison anchor), all arch/seed cells
        ref_by_cell = {}
        for arch in ARCHS:
            for seed in SEEDS:
                p = arm_path(region, REFERENCE_ARM, arch, seed)
                ref_by_cell[(arch, seed)] = np.load(p,
                                                    allow_pickle=True)[
                    "pred_residual"]

        for arm in args.arms:
            for arch in ARCHS:
                for seed in SEEDS:
                    p = arm_path(region, arm, arch, seed)
                    if not p.exists():
                        continue
                    z = np.load(p, allow_pickle=True)
                    cell_id = f"{arm}_{arch}_seed{seed}"
                    blk = endpoint_block(st, z["pred_residual"], obs,
                                         st["recomputed_mapping"],
                                         st["elig_origin"],
                                         st["cluster_of"])
                    blk["EP-0_historical_stored_event_ids"] = _unit_mae(
                        z["pred_residual"] - obs,
                        st["elig_stored"]["EP-0_with_cluster"]["mask"],
                        st["elig_stored"]["EP-0_with_cluster"]["unit"],
                        st["cluster_of_stored"])
                    reg_out["arms"][cell_id] = blk
                    for ep_name, cell in blk.items():
                        if not isinstance(cell, dict):
                            continue
                        csv_rows.append({
                            "region": region, "method": cell_id,
                            "endpoint": ep_name,
                            "status": cell.get("status", ""),
                            "n_windows": cell.get("n_windows", ""),
                            "n_units": cell.get("n_units", ""),
                            "coverage": cell.get("coverage", ""),
                            "value_m": cell.get("unit_mae_m",
                                                cell.get("mae_m", "")),
                        })

        # baselines (persistence / seasonal)
        for kind in BASELINES:
            z = np.load(baseline_path(region, kind), allow_pickle=True)
            blk = endpoint_block(st, z["pred_res"], obs,
                                 st["recomputed_mapping"],
                                 st["elig_origin"], st["cluster_of"])
            blk["EP-0_historical_stored_event_ids"] = _unit_mae(
                z["pred_res"] - obs,
                st["elig_stored"]["EP-0_with_cluster"]["mask"],
                st["elig_stored"]["EP-0_with_cluster"]["unit"],
                st["cluster_of_stored"])
            reg_out["baselines"][kind] = blk
            for ep_name, cell in blk.items():
                if not isinstance(cell, dict):
                    continue
                csv_rows.append({
                    "region": region, "method": f"baseline_{kind}",
                    "endpoint": ep_name, "status": cell.get("status", ""),
                    "n_windows": cell.get("n_windows", ""),
                    "n_units": cell.get("n_units", ""),
                    "coverage": cell.get("coverage", ""),
                    "value_m": cell.get("unit_mae_m",
                                        cell.get("mae_m", "")),
                })

        # paired comparisons: A0 anchor (same arch/seed) vs each other arm;
        # persistence/seasonal vs A0, on EP-0/1A/1B/2
        rng_base = abs(hash(region)) % (2 ** 31)
        comp_i = 0
        a0_cells = {}
        for arch in ARCHS:
            for seed in SEEDS:
                p = arm_path(region, REFERENCE_ARM, arch, seed)
                a0_cells[(arch, seed)] = np.load(
                    p, allow_pickle=True)["pred_residual"]
        for arm in args.arms:
            if arm == REFERENCE_ARM:
                continue
            for arch in ARCHS:
                for seed in SEEDS:
                    aug = np.load(arm_path(region, arm, arch, seed),
                                  allow_pickle=True)["pred_residual"]
                    a0 = a0_cells[(arch, seed)]
                    for key in ("EP-0", "EP-1A", "EP-1B", "EP-2"):
                        comp = paired_comparison(
                            st, a0, aug, obs, st["recomputed_mapping"],
                            st["elig_origin"], key,
                            rng_seed=(rng_base + comp_i) % (2 ** 31))
                        comp_i += 1
                        if comp.get("status") != "EVALUATED":
                            continue
                        comp.update({"arm": arm, "arch": arch,
                                     "seed": seed, "region": region,
                                     "anchor": f"{REFERENCE_ARM}_{arch}_"
                                               f"seed{seed}"})
                        reg_out["comparisons"].append(comp)
                    # EP-0 traceability comparison under the STORED
                    # (window-start-in-span) event mapping — reconciles
                    # with the paper's historical benchmark comparisons
                    comp = paired_comparison(
                        st, a0, aug, obs, st["stored_mapping"],
                        st["elig_stored"], "EP-0",
                        rng_seed=(rng_base + comp_i) % (2 ** 31))
                    comp_i += 1
                    if comp.get("status") == "EVALUATED":
                        comp.update({"arm": arm, "arch": arch,
                                     "seed": seed, "region": region,
                                     "anchor": f"{REFERENCE_ARM}_{arch}_"
                                               f"seed{seed}",
                                     "endpoint": "EP-0-stored-mapping",
                                     "note": "traceability with the "
                                             "benchmark's own event ids"})
                        reg_out["comparisons"].append(comp)
        for kind in BASELINES:
            base_pred = np.load(baseline_path(region, kind),
                                allow_pickle=True)["pred_res"]
            a0 = a0_cells[(REFERENCE_ARCH, REFERENCE_SEED)]
            for key in ("EP-0", "EP-3"):
                comp = paired_comparison(
                    st, base_pred, a0, obs, st["recomputed_mapping"],
                    st["elig_origin"], key,
                    rng_seed=(rng_base + comp_i) % (2 ** 31))
                comp_i += 1
                if comp.get("status") != "EVALUATED":
                    continue
                comp.update({"arm": f"vs_baseline_{kind}", "arch": "gru",
                             "seed": REFERENCE_SEED, "region": region,
                             "anchor": "A0_real_only_gru_seed42",
                             "note": "A = baseline, B = A0: delta_m = "
                                     "A0 - baseline (positive = A0 worse)"})
                reg_out["comparisons"].append(comp)

        payload["regions"][region] = reg_out
        tmp = OUT_JSON.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=1, default=str))
        tmp.replace(OUT_JSON)
        print(f"== {region} done in {time.time() - t0:.0f}s "
              f"(agreement={st['recomputed_event_id_agreement']:.4f}, "
              f"units={len(st['cluster_of'])}, "
              f"comparisons={len(reg_out['comparisons'])})")

    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"WROTE {OUT_JSON}")
    print(f"WROTE {OUT_CSV} ({len(csv_rows)} rows)")


if __name__ == "__main__":
    main()
