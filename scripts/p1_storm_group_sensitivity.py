#!/usr/bin/env python3
"""P1 (pre-submission patch) — Storm-grouping sensitivity for Study E.

Motivation: at the 48 h rule the single-linkage grouping merged NOTHING
(Charleston 13 eligible units -> 13 "storm groups"; Thames 8 -> 8), so the
"storm-group CI" in p3_seed_robustness_25pct_corrected.json is effectively
a re-run of the per-unit bootstrap and cannot be cited as independent
cluster-robustness evidence. This script quantifies what the grouping
actually does and whether cluster-aware intervals are estimable:

  1. merged group counts at 48 h / 168 h / 336 h (single-linkage union-find
     over min pairwise eligible-window forecast-origin distance — same
     rule, three granularities);
  2. cluster-block bootstrap CIs recomputed at 168 h and 336 h from the
     EXISTING per-unit differences (frozen prediction arrays from P2 and
     P3.1; no model is trained or re-run);
  3. estimability: if a granularity yields fewer than MIN_GROUPS clusters
     the cluster bootstrap is flagged INCONCLUSIVE_TOO_FEW_GROUPS.

No training, no data acquisition, no artifact overwrite: outputs a NEW
versioned artifact.

Output: data/results/p3_storm_group_sensitivity.json
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "data" / "results"
OUT_JSON = RESULTS / "p3_storm_group_sensitivity.json"

REGIONS = ["south_atlantic_charleston", "thames_north_sea"]
GAPS_H = [48.0, 168.0, 336.0]
BOOT_B = 2000
MIN_GROUPS = 5  # below this a cluster-block bootstrap cannot support inference

P3 = json.loads((RESULTS / "p3_seed_robustness_25pct_corrected.json").read_text())
P2 = json.loads((RESULTS / "p2_utility_selection.json").read_text())


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


p1fe = _load("p1_endpoints", "scripts/p1_forecast_endpoints.py")
p05 = _load("audit_p05", "scripts/audit_p05_statistical_robustness.py")


def det_seed(label: str) -> int:
    return int.from_bytes(
        hashlib.sha256(label.encode()).digest()[:8], "big") % 2 ** 31


def storm_group_labels(st: dict, mask: np.ndarray, unit_arr: np.ndarray,
                       gap_h: float) -> dict:
    """Single-linkage grouping of event units whose eligible-window
    forecast origins lie within ``gap_h`` hours of another unit's origins
    (identical rule to p3_seed_robustness_25pct.storm_group_labels)."""
    idx = np.where(mask)[0]
    u_origins: dict[int, list] = {}
    for i in idx:
        u = int(unit_arr[i])
        if u == -999:
            continue
        u_origins.setdefault(u, []).append(
            st["origin"][i].value / 3.6e12)  # ms -> hours
    units = sorted(u_origins)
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


def per_unit_deltas(region: str, ds: int, pred_path: str,
                    st: dict, obs: np.ndarray) -> tuple[np.ndarray, list]:
    """Per-unit mean-|err| deltas vs the P2 S0 anchor (same definition as
    the P3.1 storm-group block)."""
    s0 = P2["regions_out"][region]["strategies"][str(ds)]["S0"]
    s0_pred = np.load(ROOT / s0["prediction_array"])["pred_residual"]
    pred = np.load(ROOT / pred_path)["pred_residual"]
    e0 = st["elig_origin"]["EP-0_with_cluster"]
    idx = np.where(e0["mask"])[0]
    pa, pb = {}, {}
    for i in idx:
        u = int(e0["unit"][i])
        pa.setdefault(u, []).append(float(np.abs(s0_pred[i] - obs[i]).mean()))
        pb.setdefault(u, []).append(float(np.abs(pred[i] - obs[i]).mean()))
    units = sorted(set(pa) & set(pb))
    d = np.array([np.mean(pb[u]) - np.mean(pa[u]) for u in units])
    return d, units


def main() -> None:
    out = {
        "purpose": "P1 storm-grouping sensitivity: verify what the 48 h "
                   "rule actually merges and whether cluster-aware CIs are "
                   "estimable at coarser granularities (existing per-event "
                   "differences only; no training)",
        "rule": "single-linkage union-find over min pairwise eligible-"
                "window forecast-origin distance (same rule as P3.1), "
                "gaps 48/168/336 h",
        "min_groups_floor": MIN_GROUPS,
        "regions_out": {},
    }
    for region in REGIONS:
        st = p1fe.load_region_structure(region)
        obs = st["obs_residual"]
        e = st["elig_origin"]["EP-0_with_cluster"]
        n_units = len({int(u) for u in e["unit"][e["mask"]] if u != -999})

        reg_out = {"eligible_ep0_units": n_units, "group_counts": {},
                   "cells": {}}
        labels_by_gap = {}
        for gap in GAPS_H:
            lab = storm_group_labels(st, e["mask"], e["unit"], gap)
            labels_by_gap[gap] = lab
            n_groups = len(set(lab.values()))
            sizes = {}
            for g in lab.values():
                sizes[g] = sizes.get(g, 0) + 1
            reg_out["group_counts"][f"{int(gap)}h"] = {
                "n_groups": n_groups,
                "groups_of_size_ge2": sum(1 for v in sizes.values() if v >= 2),
                "max_group_size": max(sizes.values()),
                "merged_units": n_units - n_groups,
            }

        # cells: 6 P3.1-new + 2 P2 GS42 references, per region
        pred_paths = {}
        for name, cd in P3["regions_out"][region]["cells"].items():
            pred_paths[f"{name}"] = (cd["gen_seed"], cd["down_seed"],
                                     cd["prediction_array"])
        for ds, ref in P3["regions_out"][region]["p2_reference_GS42"].items():
            pred_paths[f"GS42_ds{ds}"] = (42, int(ds), ref["prediction_array"])

        for name, (gs, ds, pth) in sorted(pred_paths.items()):
            d_units, units = per_unit_deltas(region, ds, pth, st, obs)
            cell = {"gen_seed": gs, "down_seed": ds,
                    "prediction_array": pth,
                    "n_units": len(units),
                    "delta_vs_S0_m": float(d_units.mean())}
            for gap in GAPS_H[1:]:  # 48 h already in the P3.1 artifact
                g_ids = np.array([labels_by_gap[gap][u] for u in units])
                uniq = np.unique(g_ids)
                gidx = np.searchsorted(uniq, g_ids)
                key = f"ci95_cluster_{int(gap)}h"
                if len(uniq) < MIN_GROUPS:
                    cell[key] = None
                    cell[key.replace("ci95", "status")] = \
                        "INCONCLUSIVE_TOO_FEW_GROUPS"
                else:
                    boots = p05.cluster_boot_stats(
                        d_units, gidx, BOOT_B,
                        np.random.default_rng(det_seed(
                            f"{region}|{name}|storm{int(gap)}h")))
                    cell[key] = [float(np.quantile(boots, 0.025)),
                                 float(np.quantile(boots, 0.975))]
                    cell[key.replace("ci95", "status")] = "ESTIMATED"
            reg_out["cells"][name] = cell

        # region-level verdict
        for gap in GAPS_H[1:]:
            gc = reg_out["group_counts"][f"{int(gap)}h"]
            est = [c for c in reg_out["cells"].values()
                   if c.get(f"status_cluster_{int(gap)}h") == "ESTIMATED"]
            reg_out[f"verdict_{int(gap)}h"] = {
                "n_groups": gc["n_groups"],
                "estimable": gc["n_groups"] >= MIN_GROUPS,
                "cells_estimated": len(est),
            }
        out["regions_out"][region] = reg_out

    # top-level reconciliation note
    out["reconciliation"] = {
        "48h": "merges NO units in either region (group count == eligible "
               "unit count): the 48 h 'storm-group' CI is a re-run of the "
               "per-unit bootstrap and is NOT independent clustering "
               "evidence; manuscript wording corrected accordingly",
        "168h_336h": "coarser granularities merge units; estimability is "
                     "reported per region and per cell; conclusions at a "
                     "granularity with < 5 groups are marked inconclusive",
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({r: {"eligible": v["eligible_ep0_units"],
                          "groups": {k: c["n_groups"] for k, c in
                                     v["group_counts"].items()}}
                      for r, v in out["regions_out"].items()}, indent=2))
    print(f"wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
