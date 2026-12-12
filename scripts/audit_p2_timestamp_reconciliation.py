"""Science-Upgrade P0.2 — P2 timestamp-index reconciliation audit.

Wave 3.0's revised fidelity benchmark (wave28_gen_bench_revised_eval.py)
built its season strata with `build_strata(region, np.arange(n_test), ...)`,
i.e. it looked up timestamps at the ORDINAL position of each test window in
the merged region timeline instead of at the window's ACTUAL start row
(`wi["test_start_indices"]`). Every 2024 test window was therefore assigned
a 2015 timestamp (constant +78,904 h offset; drifting for gapped splits).

This script quantifies the impact per region:

* replicates the ORIGINAL (pre-P0.2, ordinal) strata selection verbatim;
* recomputes the CORRECTED selection (actual timeline rows, actual elapsed
  hours, cross-season extreme declustering, enforced background
  separation);
* writes one CSV row per selected window with real UTC metadata, the
  original vs corrected season label, storm event IDs (168 h declustering
  of actual origins) and actual vs ordinal elapsed-hour separations;
* verifies which data split the P2 benchmark actually evaluated (the
  original 2024 test protocol of window_index_v1, NOT the expanded
  2022-2024 protocol).

Outputs:
    docs/audits/P2_TIMESTAMP_RECONCILIATION.csv
    docs/audits/P2_TIMESTAMP_RECONCILIATION_SUMMARY.json
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs" / "audits"

_spec = importlib.util.spec_from_file_location(
    "wave28_gen_bench_revised_eval",
    ROOT / "scripts" / "wave28_gen_bench_revised_eval.py")
rev = importlib.util.module_from_spec(_spec)
sys.modules["wave28_gen_bench_revised_eval"] = rev
_spec.loader.exec_module(rev)
bench = rev.bench

REGIONS = ["south_atlantic_charleston", "ny_bight", "us_gulf_coast",
           "southeast_australia", "thames_north_sea"]

# seasons as CALENDAR quarters (the labels the ORIGINAL code assigned)
SEASONS_CAL = {"DJF": [12, 1, 2], "MAM": [3, 4, 5], "JJA": [6, 7, 8],
               "SON": [9, 10, 11]}


def original_build_strata(region: str, test_starts: np.ndarray,
                          test_t: np.ndarray) -> dict:
    """Verbatim replica of the PRE-P0.2 build_strata (ordinal timestamps,
    per-season extreme declustering, positional linspace background spread).
    Kept here so the audit does not depend on git archaeology."""
    ts = rev.load_test_timestamps(region, test_starts)
    months = np.asarray(ts.month)
    start_h = np.asarray((ts - ts[0]).total_seconds() / 3600.0)
    peaks = test_t.max(axis=1)
    q95 = float(np.percentile(peaks, 95))
    med = float(np.percentile(peaks, 50))

    strata: dict[str, list[int]] = {}
    for sname, months_ in SEASONS_CAL.items():
        in_s = np.where(np.isin(months, months_))[0]
        if len(in_s) == 0:
            continue
        lname = rev.local_season_label(region, sname)
        bg_pool = in_s[peaks[in_s] < med]
        if len(bg_pool) > rev.N_PER_SEASON:
            sel = np.linspace(0, len(bg_pool) - 1, rev.N_PER_SEASON).astype(int)
            bg_pool = bg_pool[sel]
        strata[f"{lname}_background"] = [int(i) for i in bg_pool]
        ex_pool = in_s[peaks[in_s] >= q95]
        order = ex_pool[np.argsort(-peaks[ex_pool])]
        chosen = rev._enforce_separation(order, start_h, rev.EXTREME_SEP_H)
        strata[f"{lname}_extreme"] = chosen[:rev.MAX_EXTREME_PER_SEASON]
    season_names = sorted({rev.local_season_label(region, s)
                           for s in SEASONS_CAL})
    strata["all_extreme"] = sorted(
        [i for s in season_names for i in strata.get(f"{s}_extreme", [])])
    strata["all_background"] = sorted(
        [i for s in season_names for i in strata.get(f"{s}_background", [])])
    q90 = float(np.percentile(peaks, 90))
    ex_pool = np.where(peaks >= q90)[0]
    order = ex_pool[np.argsort(-peaks[ex_pool])]
    strata["all_moderate_tail"] = rev._enforce_separation(
        order, start_h, 120)[:40]
    return strata


def decluster_events(origins_h: np.ndarray, sep_h: float) -> np.ndarray:
    """Cluster origins into storm events by single-linkage <sep_h."""
    order = np.argsort(origins_h)
    ids = np.full(len(origins_h), -1, dtype=np.int64)
    cur, ev = -1e18, -1
    for i in order:
        if origins_h[i] - cur >= sep_h:
            ev += 1
        ids[i] = ev
        cur = origins_h[i]
    return ids


def season_of(region: str, month: int) -> str:
    for sname, months_ in SEASONS_CAL.items():
        if month in months_:
            return rev.local_season_label(region, sname)
    raise ValueError(month)


def audit_region(region: str) -> tuple[pd.DataFrame, dict]:
    data = bench.load_region(region)
    ts_all = pd.DatetimeIndex(pd.to_datetime(data["timestamps_utc"]))
    te_rows = data["test_start_indices"]
    test_t = data["test_res_t"]
    n_test = len(test_t)

    ts_actual = ts_all[te_rows]
    ts_ordinal = ts_all[np.arange(n_test)]

    orig = original_build_strata(region, np.arange(n_test), test_t)
    corr = rev.build_strata(region, te_rows, test_t)

    orig_label = {}
    for name, idx in orig.items():
        if name in ("all_extreme", "all_background"):
            continue
        for i in idx:
            orig_label.setdefault(i, name)
    corr_label = {}
    for name, idx in corr.items():
        if name in ("all_extreme", "all_background"):
            continue
        for i in idx:
            corr_label.setdefault(i, name)

    sel = sorted(set(orig_label) | set(corr_label))
    sel_arr = np.array(sel, dtype=np.int64)
    origins = ts_actual[sel_arr]
    origin_h = (origins - origins[0]).total_seconds() / 3600.0
    # what the ORIGINAL code used as "elapsed hours": ordinal-position
    # timestamps of the selected windows
    ord_h = (ts_ordinal[sel_arr] - ts_ordinal[sel_arr[0]]) \
        .total_seconds() / 3600.0
    ev_ids = decluster_events(origin_h, rev.EXTREME_SEP_H)

    rows = []
    for k, i in enumerate(sel):
        row = int(te_rows[i])
        origin = ts_actual[i]
        hist_start = ts_all[row - bench.CONTEXT]
        t_start = ts_all[row + bench.CONTEXT]
        t_end = ts_all[min(row + bench.CONTEXT + bench.HORIZON - 1,
                           len(ts_all) - 1)]
        assigned_month = ts_ordinal[i].month
        others_a = np.delete(origin_h, k)
        others_o = np.delete(ord_h, k)
        rows.append({
            "region": region,
            "test_ordinal": i,
            "timeline_row": row,
            "history_start_utc": hist_start.isoformat(),
            "forecast_origin_utc": origin.isoformat(),
            "target_start_utc": t_start.isoformat(),
            "target_end_utc": t_end.isoformat(),
            "actual_local_season": season_of(region, origin.month),
            "original_assigned_season": season_of(region, assigned_month),
            "season_misassigned": season_of(region, origin.month)
            != season_of(region, assigned_month),
            "original_stratum": orig_label.get(i, ""),
            "corrected_stratum": corr_label.get(i, ""),
            "event_id": (f"{region}-E{ev_ids[k]:03d}"
                         if ev_ids[k] >= 0 else ""),
            "separation_actual_h": float(np.min(np.abs(others_a - origin_h[k])))
            if len(others_a) else float("nan"),
            "separation_ordinal_h": float(np.min(np.abs(others_o - ord_h[k])))
            if len(others_o) else float("nan"),
            "in_original_only": i in orig_label and i not in corr_label,
            "in_corrected_only": i in corr_label and i not in orig_label,
        })
    df = pd.DataFrame(rows)

    # split verification: which period do the actual test windows cover?
    tgt_starts = ts_all[np.clip(te_rows + bench.CONTEXT, 0, len(ts_all) - 1)]
    split_info = {
        "test_start_indices_min": int(te_rows.min()),
        "test_start_indices_max": int(te_rows.max()),
        "n_test_windows": int(n_test),
        "test_indices_contiguous": bool(np.all(np.diff(te_rows) == 1)),
        "n_gaps_in_test_indices": int(np.sum(np.diff(te_rows) > 1)),
        "actual_target_window_utc_min": tgt_starts.min().isoformat(),
        "actual_target_window_utc_max": tgt_starts.max().isoformat(),
        "protocol": ("original 2024 test protocol (window_index_v1); "
                     "NOT the expanded 2022-2024 protocol"),
        "ordinal_vs_actual_offset_h_min": float(
            (ts_actual - ts_ordinal).total_seconds().min() / 3600.0),
        "ordinal_vs_actual_offset_h_max": float(
            (ts_actual - ts_ordinal).total_seconds().max() / 3600.0),
    }

    # cross-season duplicate check in the ORIGINAL extreme selection:
    # pairs <168h apart in ACTUAL time
    ex_pos = sorted(orig.get("all_extreme", []))
    ex_h = (ts_actual[ex_pos] - ts_actual[ex_pos[0]]) \
        .total_seconds() / 3600.0 if ex_pos else np.array([])
    viol = [(int(ex_pos[a]), int(ex_pos[b])) for a in range(len(ex_pos))
            for b in range(a + 1, len(ex_pos))
            if abs(ex_h[b] - ex_h[a]) < rev.EXTREME_SEP_H]

    # how many ORIGINAL background windows sit within 168 h of an ORIGINAL
    # extreme window in actual time (storm contamination of the
    # "background" stratum)
    bg_pos = sorted(orig.get("all_background", []))
    if ex_pos and bg_pos:
        bg_h = np.asarray((ts_actual[bg_pos] - ts_actual[ex_pos[0]])
                          .total_seconds() / 3600.0)
        d = np.abs(bg_h[:, None] - np.asarray(ex_h)[None, :])
        n_bg_near_extreme = int((d.min(axis=1) < rev.EXTREME_SEP_H).sum())
    else:
        n_bg_near_extreme = 0

    summary = {
        "region": region,
        "split_verification": split_info,
        "strata_sizes_original": {k: len(v) for k, v in orig.items()},
        "strata_sizes_corrected": {k: len(v) for k, v in corr.items()},
        "n_selected_original": len(orig_label),
        "n_selected_corrected": len(corr_label),
        "n_windows_season_misassigned": int(df["season_misassigned"].sum()),
        "n_selected_original_not_corrected": int(df["in_original_only"].sum()),
        "n_selected_corrected_not_original": int(df["in_corrected_only"].sum()),
        "original_extreme_pairs_violating_168h_actual": [
            {"ordinal_a": a, "ordinal_b": b} for a, b in viol],
        "background_windows_within_168h_of_extreme": n_bg_near_extreme,
        "n_background_original": len(bg_pos),
    }
    return df, summary


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    # committed artifact produced by the pre-P0.2 code — used to verify the
    # "original" replica below is faithful
    art_path = ROOT / "data" / "results" / "wave30_generator_fidelity.json"
    artifact_sizes = {}
    if art_path.exists():
        art = json.loads(art_path.read_text())
        artifact_sizes = {r: d.get("strata_sizes", {})
                          for r, d in art.get("regions", {}).items()}
    frames, summaries = [], []
    for region in REGIONS:
        df, summ = audit_region(region)
        ref = artifact_sizes.get(region)
        summ["replica_matches_committed_artifact"] = (
            ref == summ["strata_sizes_original"] if ref else None)
        if ref is not None and ref != summ["strata_sizes_original"]:
            print(f"  [WARN] replica mismatch vs artifact for {region}: "
                  f"artifact={ref} replica={summ['strata_sizes_original']}")
        frames.append(df)
        summaries.append(summ)
        s = summ
        print(f"== {region}: ordinal->actual offset "
              f"{s['split_verification']['ordinal_vs_actual_offset_h_min']:.0f}"
              f"..{s['split_verification']['ordinal_vs_actual_offset_h_max']:.0f} h "
              f"| season-misassigned {s['n_windows_season_misassigned']}"
              f"/{s['n_selected_original']} | extreme 168h violations "
              f"{len(s['original_extreme_pairs_violating_168h_actual'])} | "
              f"orig {s['n_selected_original']} -> corr "
              f"{s['n_selected_corrected']} selected")
    out = pd.concat(frames, ignore_index=True)
    csv_path = DOCS / "P2_TIMESTAMP_RECONCILIATION.csv"
    out.to_csv(csv_path, index=False)
    json_path = DOCS / "P2_TIMESTAMP_RECONCILIATION_SUMMARY.json"
    json_path.write_text(json.dumps(
        {"audit": "science_upgrade_p02_timestamp_reconciliation",
         "baseline_commit": "1df343af5ee2a27cb5092210c3a8afcfe0d0afb5",
         "regions": summaries}, indent=2))
    print(f"WROTE {csv_path} ({len(out)} rows)")
    print(f"WROTE {json_path}")


if __name__ == "__main__":
    main()
