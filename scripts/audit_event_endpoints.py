"""Science-Upgrade P0.4 — event-definition / endpoint audit.

Audits the main prediction task's event machinery:

* ``build_expanded_splits`` (wave27_expanded_eval.py): strict-containment
  windows for 2015-2020 / 2021 / 2022-2024, NaN-window exclusion,
  boundary embargo.
* ``pot_units`` (wave27_expanded_eval.py): event-conditioned = forecast
  origin inside a POT cluster [start, end] (cluster year == origin year).
* ``event_level_mae`` (wave28_physics_fm.py): per-unit averaging.

The audit computes, per region and per protocol (expanded 2022-2024
test and primary 2024 window_index_v1 test), for every event window:
whether the forecast origin precedes the cluster peak, whether the
72-hour target interval contains the cluster peak, how many windows
overlap the same event, and cross-year cluster-boundary drops.

Outputs:
    data/results/event_endpoint_audit.json   (machine-readable facts)
    (docs/audits/EVENT_ENDPOINT_AUDIT.md is written by hand on top of this)
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "results"
DECLUSTERING = ROOT / "data" / "manifests" / "multiyear_declustering.json"
PRIME = Path("/data/yingda/tidetail-data/prime-formal-2015-2024"
             "/derived/prime_coast")
REGIONS = ["south_atlantic_charleston", "ny_bight", "us_gulf_coast",
           "southeast_australia", "thames_north_sea"]
CONTEXT, HORIZON = 96, 72


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


w27e = _load("w27e_audit", ROOT / "scripts" / "wave27_expanded_eval.py")


def pot_units_local(origins: np.ndarray, decl: dict) -> np.ndarray:
    """Same logic as w27e.pot_units (kept local so the audit records the
    exact semantics audited)."""
    years = pd.DatetimeIndex(origins).year
    units = np.full(len(origins), -999, dtype=np.int64)
    o = pd.DatetimeIndex(origins)
    if o.tz is not None:
        o = o.tz_convert("UTC").tz_localize(None)
    ons = o.asi8
    for year in np.unique(years):
        for c in decl.get(str(int(year)), []):
            start = int(pd.Timestamp(c["start"]).value)
            end = int(pd.Timestamp(c["end"]).value)
            m = (years == int(year)) & (ons >= start) & (ons <= end)
            units[m] = -(int(year) * 1000 + int(c["cluster_id"]) + 1)
    return units


def audit_region(region: str) -> dict:
    base = PRIME / region
    target = pd.read_csv(base / "target_timeline_v1.csv")
    tide = pd.read_csv(base / "tide_timeline_v1.csv")
    merged = target[["timestamp_utc", "water_level_m"]].merge(
        tide[["timestamp_utc", "tide_level_m"]], on="timestamp_utc",
        how="inner")
    ts = pd.DatetimeIndex(pd.to_datetime(merged["timestamp_utc"]))
    series = merged["water_level_m"].to_numpy(dtype=np.float64)
    decl = json.loads(DECLUSTERING.read_text())[region]["pot_clusters"]

    def peak_time(c: dict) -> pd.Timestamp:
        lo = pd.Timestamp(c["start"])
        hi = pd.Timestamp(c["end"])
        m = ((ts >= lo) & (ts <= hi)).to_numpy() \
            if hasattr((ts >= lo), "to_numpy") else ((ts >= lo) & (ts <= hi))
        seg = series[m]
        if len(seg) == 0:
            return lo.tz_localize(None) if lo.tz is not None else lo
        pt = ts[m][int(np.argmax(seg))]
        return pt.tz_localize(None) if pt.tz is not None else pt

    def protocol_facts(name: str, origins: np.ndarray) -> dict:
        years = sorted({int(y) for y in pd.DatetimeIndex(origins).year})
        units = pot_units_local(origins, decl)
        ev = units != -999
        # cross-year boundary: origin inside a cluster's [start,end] but
        # unassigned because the cluster is filed under another year
        o_naive = pd.DatetimeIndex(origins).tz_localize(None) \
            if pd.DatetimeIndex(origins).tz is not None \
            else pd.DatetimeIndex(origins)
        ons = o_naive.asi8
        in_any_cluster = np.zeros(len(origins), dtype=bool)
        for y in years:
            for c in decl.get(str(y), []):
                s = int(pd.Timestamp(c["start"]).value)
                e = int(pd.Timestamp(c["end"]).value)
                in_any_cluster |= (ons >= s) & (ons <= e)
        dropped = in_any_cluster & ~ev

        per_unit_n: dict[int, int] = {}
        per_unit_sep: list[float] = []
        o_ns = o_naive.asi8
        for u in np.unique(units[ev]):
            w = np.where(units == u)[0]
            per_unit_n[int(u)] = len(w)
            if len(w) > 1:
                seps = (o_ns[w][1:] - o_ns[w][:-1]) / 3.6e12
                per_unit_sep.extend(np.abs(seps).tolist())
            # supports [origin-96h, origin+72h) disjoint iff >=168 h apart
        pre = peak_frac = post = 0
        for k in np.where(ev)[0]:
            cid = None
            for y in years:
                for c in decl.get(str(y), []):
                    lab = -(int(y) * 1000 + int(c["cluster_id"]) + 1)
                    if units[k] == lab:
                        cid = c
                        break
                if cid:
                    break
            pt = peak_time(cid)
            ot = o_naive[k]
            if ot < pt:
                pre += 1
            elif ot > pt + pd.Timedelta(hours=71):
                post += 1
            tgt_lo, tgt_hi = ot, ot + pd.Timedelta(hours=HORIZON - 1)
            if tgt_lo <= pt <= tgt_hi:
                peak_frac += 1
        n_ev = int(ev.sum())
        return {
            "protocol": name,
            "n_test_windows": len(origins),
            "n_event_windows": n_ev,
            "n_event_units": len(np.unique(units[ev])),
            "windows_per_unit_min": int(min(per_unit_n.values())) if
            per_unit_n else 0,
            "windows_per_unit_median": float(np.median(
                list(per_unit_n.values()))) if per_unit_n else 0.0,
            "windows_per_unit_max": int(max(per_unit_n.values())) if
            per_unit_n else 0,
            "frac_origin_before_peak": pre / n_ev if n_ev else None,
            "frac_target_contains_peak": peak_frac / n_ev if n_ev else None,
            "frac_origin_post_peak_window": post / n_ev if n_ev else None,
            "n_units_all_windows_post_peak": int(sum(
                1 for k in np.where(ev)[0] if o_naive[k] > peak_time(
                    next(c for y in years for c in decl.get(str(y), [])
                         if units[k] == -(int(y) * 1000
                                          + int(c["cluster_id"]) + 1)))
                    + pd.Timedelta(hours=71))) if n_ev else 0,
            "n_origins_inside_cluster_but_unassigned": int(dropped.sum()),
            "origin_sep_within_unit_min_h": float(min(per_unit_sep))
            if per_unit_sep else None,
            "origin_sep_within_unit_median_h": float(np.median(
                per_unit_sep)) if per_unit_sep else None,
            "support_overlap_pairs_lt168h_within_unit": int(sum(
                1 for s in per_unit_sep if s < 168)),
        }

    # expanded protocol: 2022-2024 test
    spl = w27e.build_expanded_splits(ts, series)
    origins_exp = pd.DatetimeIndex(ts[spl["test_starts"] + CONTEXT]
                                   .to_pydatetime())
    facts_exp = protocol_facts("expanded_2022_2024", origins_exp)
    facts_exp["split_boundary_ok"] = bool(
        spl["boundary"]["train_val_gap_ok"]
        and spl["boundary"]["val_test_gap_ok"])
    facts_exp["nan_windows_excluded_test"] = int(
        spl["test_nan_windows_excluded"])

    # primary protocol: window_index_v1 2024 test
    wi = np.load(base / "window_index_v1.npz")
    origins_prim = pd.DatetimeIndex(
        ts[wi["test_start_indices"] + CONTEXT].to_pydatetime())
    facts_prim = protocol_facts("primary_2024", origins_prim)

    return {"region": region,
            "threshold_provenance": (
                "per-calendar-year q95 of that year's own residual data "
                "(including test years) — retrospective, NOT train-derived"),
            "declustering_rule": "168 h raw-time gap between successive "
                                 "threshold exceedances (exceedance-gap "
                                 "declustering; clusters may span >168 h)",
            "protocols": {"expanded_2022_2024": facts_exp,
                          "primary_2024": facts_prim}}


def main() -> None:
    out = {}
    for region in REGIONS:
        out[region] = audit_region(region)
        f = out[region]["protocols"]["expanded_2022_2024"]
        print(f"== {region}: event windows {f['n_event_windows']} "
              f"units {f['n_event_units']} win/unit med "
              f"{f['windows_per_unit_median']:.0f} | pre-peak "
              f"{f['frac_origin_before_peak']:.2f} target-peak "
              f"{f['frac_target_contains_peak']:.2f} | cross-year-dropped "
              f"{f['n_origins_inside_cluster_but_unassigned']}")
    path = DATA / "event_endpoint_audit.json"
    path.write_text(json.dumps({"audit": "science_upgrade_p04", "regions": out},
                               indent=2))
    print(f"WROTE {path}")


if __name__ == "__main__":
    main()
