"""Science-Upgrade P0.5 — statistical robustness audit.

Recomputes every active multiple-testing family under cluster-robust
inference and quantifies the validity of the per-unit sign-flip tests
used across Waves 2.7-3.2.

Core defect audited (documented in wave28_physics_fm.paired_event_stats):
the per-unit sign-flip randomisation null assumes the delta VECTOR is
invariant in distribution under flipping the signs of ANY subset of
units (joint symmetry). Marginal symmetry of each unit's delta is NOT
sufficient when deltas are correlated across units -- e.g. units
belonging to the same synoptic storm. The fix is a cluster-level test:
signs are flipped for whole a-priori storm groups (POT clusters merged
when their temporal windows are within GAP_HOURS of each other), which
is valid under cluster-level joint symmetry.

Families recomputed here (all from persisted per-unit artifacts, no
retraining):

  A  five-region primary          5 regions x 2 variants x 2 archs = 20
     (raw p < 0.05/20 = 0.0025)
  B  architecture interaction     5 regions x 2 variants        = 10
     (raw p < 0.05/10 = 0.005, Wave 3.2.1 v3 rule)
  C  physics primary contrasts    5 contrasts x 2 archs x 2 reg  = 20
     physics secondary vs A0      6 arms     x 2 archs x 2 reg  = 24
     (raw p < 0.05/20 resp. 0.05/24)
  D  tail-calibration stage B     2 regions x 6 arms             = 12
     (exploratory; Bonferroni alpha 0.05/12 reported, not gating)
  E  mechanism-light sensitivity  regional heterogeneity Q (cluster
     block bootstrap SEs + bootstrap p + equal-weight sensitivity);
     severity Spearman (cluster-block bootstrap CI).

Outputs:
  data/results/p05_statistical_robustness.json
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime
from itertools import product  # noqa: F401  (kept for parity with w28)
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

_spec = importlib.util.spec_from_file_location(
    "wave28_physics_fm", ROOT / "scripts" / "wave28_physics_fm.py")
w28 = importlib.util.module_from_spec(_spec)
sys.modules["wave28_physics_fm"] = w28
_spec.loader.exec_module(w28)

DECL = ROOT / "data" / "manifests" / "multiyear_declustering.json"
RESULTS = ROOT / "data" / "results"
PREDS = ROOT / "data" / "predictions" / "v2"
OUT_JSON = RESULTS / "p05_statistical_robustness.json"

REGIONS = ["south_atlantic_charleston", "ny_bight", "us_gulf_coast",
           "southeast_australia", "thames_north_sea"]
VARIANTS = ["standard", "tail_aware"]
ARCHS = ["gru", "tcn"]

MC_B = 1_000_000          # cluster/unit flip Monte-Carlo draws
MC_CHUNK = 200_000
BOOT_B = 10_000           # cluster-block bootstrap CIs
GAPS = (168.0, 336.0)     # same-storm gap thresholds (hours), primary first
RNG_SEED = 20261130


# ---------------------------------------------------------------------------
# Storm grouping from the POT declustering manifest
# ---------------------------------------------------------------------------

def region_cluster_windows(region: str) -> list[tuple[datetime, datetime, int]]:
    """Sorted [(start, end, unit_id)] POT clusters of one region."""
    dec = json.loads(DECL.read_text())
    out = []
    for year, clusters in dec[region]["pot_clusters"].items():
        for c in clusters:
            out.append((datetime.fromisoformat(c["start"]),
                        datetime.fromisoformat(c["end"]),
                        -(int(year) * 1000 + int(c["cluster_id"]) + 1)))
    out.sort(key=lambda t: t[0])
    return out


def storm_group_map(region: str, gap_hours: float) -> dict[int, int]:
    """unit_id -> storm-group index.

    Consecutive POT clusters (sorted by start) are merged into one group
    when the gap between the previous cluster's end and the next start is
    <= gap_hours. Larger gaps start a new group.
    """
    cl = region_cluster_windows(region)
    groups: dict[int, int] = {}
    g = 0
    prev_end = None
    for start, end, uid in cl:
        if prev_end is not None:
            gap = (start - prev_end).total_seconds() / 3600.0
            if gap > gap_hours:
                g += 1
        groups[uid] = g
        prev_end = end if prev_end is None else max(prev_end, end)
    return groups


def unit_to_groups(delta: np.ndarray, eids: list[int],
                   u2g: dict[int, int]) -> np.ndarray:
    """Per-unit group index (raises on an unjoined unit)."""
    try:
        return np.array([u2g[int(e)] for e in eids])
    except KeyError as exc:  # pragma: no cover - audited join is total
        raise AssertionError(f"unit {exc} not in storm-group map")


def npz_storm_group_map(region: str, gap_hours: float) -> dict[int, int]:
    """unit_id -> storm-group index from the v2 A0 npz itself (the
    Wave-2.7-era cohort uses a legacy event-id scheme not present in the
    multiyear manifest). Unit spans are the min/max window timestamps of
    each POT unit; consecutive units are merged when the gap between the
    previous merged span end and the next start is <= gap_hours."""
    with np.load(PREDS / f"{region}_A0_real_only_gru_seed42.npz",
                 allow_pickle=True) as z:
        ids = z["event_ids"].astype(np.int64)
        ts = z["timestamps"].astype(np.int64)  # ns since epoch
    spans = []
    for u in np.unique(ids[ids != -999]):
        t = ts[ids == u]
        spans.append((t.min(), t.max(), int(u)))
    spans.sort(key=lambda t: t[0])
    groups: dict[int, int] = {}
    g = 0
    prev_end = None
    for start, end, uid in spans:
        if prev_end is not None and (start - prev_end) / 3.6e12 > gap_hours:
            g += 1
        groups[uid] = g
        prev_end = end if prev_end is None else max(prev_end, end)
    return groups


# ---------------------------------------------------------------------------
# Sign-flip tests
# ---------------------------------------------------------------------------

def _chunked_mc_stat(weights: np.ndarray, obs: float,
                     b: int, seed: int) -> tuple[int, int]:
    """Draw b sign patterns in chunks; return (hits, total) for
    |stat| >= |obs| where stat = |s . weights|."""
    rng = np.random.default_rng(seed)
    hits = 0
    done = 0
    tol = 1e-12
    while done < b:
        m = min(MC_CHUNK, b - done)
        s = rng.choice(np.array([-1.0, 1.0]), size=(m, len(weights)))
        stat = np.abs(s @ weights)
        hits += int(np.count_nonzero(stat >= abs(obs) - tol))
        done += m
    return hits, done


def unit_flip_p(delta: np.ndarray, b: int = MC_B, seed: int = RNG_SEED) -> dict:
    """Per-unit sign-flip p at high Monte-Carlo resolution (chunked)."""
    n = len(delta)
    if n <= 16:
        st = w28.paired_event_stats(delta, seed=seed)
        return {"p": st["signflip_p"], "method": "exact",
                "mc_se": None, "hits": None, "b": None}
    obs = abs(float(delta.mean()))
    # unit flips: stat = |s . delta| / n  (weights scaled by 1/n so the
    # threshold |obs| is directly comparable)
    hits, total = _chunked_mc_stat(delta / len(delta), obs, b, seed)
    p = (hits + 1) / (total + 1)
    return {"p": float(p), "method": "monte_carlo",
            "mc_se": float(np.sqrt(p * (1 - p) / (total + 1))),
            "hits": hits, "b": total}


def cluster_flip_p(delta: np.ndarray, groups: np.ndarray,
                   b: int = MC_B, seed: int = RNG_SEED,
                   exact_max_groups: int = 20) -> dict:
    """Cluster-level sign-flip test.

    Null: the vector of per-group mean deltas is jointly symmetric under
    flipping ALL units of any subset of groups. Statistic = unit-weighted
    mean = sum(n_j c_j s_j)/sum(n_j), i.e. the overall unit mean.
    """
    gids = np.unique(groups)
    j = len(gids)
    sizes = np.array([float(np.sum(groups == g)) for g in gids])
    cstats = np.array([delta[groups == g].mean() for g in gids])
    weights = sizes * cstats
    n_total = float(sizes.sum())
    obs = float(weights.sum() / n_total)
    res = {"n_groups": int(j), "max_group_size": int(sizes.max()),
           "group_size_hist": {str(int(s)): int(np.sum(sizes == s))
                               for s in np.unique(sizes)},
           "mean_delta": obs}
    if j == 0 or not np.isfinite(obs):
        res.update({"p": None, "method": "invalid"})
        return res
    if j <= exact_max_groups:
        k = 0
        hits = 0
        for chunk in _bool_chunks(j):
            s = np.where(chunk, 1.0, -1.0)          # (m, j)
            stat = np.abs(s @ weights) / n_total
            hits += int(np.count_nonzero(stat >= abs(obs) - 1e-12))
            k += len(chunk)
        p = hits / k
        res.update({"p": float(p), "method": "exact",
                    "mc_se": None, "hits": hits, "b": k})
    else:
        rng = np.random.default_rng(seed)
        hits, total = 0, 0
        while total < b:
            m = min(MC_CHUNK, b - total)
            s = rng.choice(np.array([-1.0, 1.0]), size=(m, j))
            stat = np.abs(s @ weights) / n_total
            hits += int(np.count_nonzero(stat >= abs(obs) - 1e-12))
            total += m
        p = (hits + 1) / (total + 1)
        res.update({"p": float(p), "method": "monte_carlo",
                    "mc_se": float(np.sqrt(p * (1 - p) / (total + 1))),
                    "hits": hits, "b": total})
    return res


def _bool_chunks(j: int, cap: int = 200_000):
    """Iterate exact sign patterns as boolean chunks (2^j total)."""
    step = min(cap, 1 << j)
    for start in range(0, 1 << j, step):
        n = min(step, (1 << j) - start)
        bits = ((np.arange(start, start + n)[:, None]
                 >> np.arange(j)) & 1).astype(bool)
        yield bits


def cluster_bootstrap_ci(delta: np.ndarray, groups: np.ndarray,
                         b: int = BOOT_B, seed: int = RNG_SEED) -> list[float]:
    """Cluster-block bootstrap CI for the unit-weighted mean."""
    gids = np.unique(groups)
    cstats = np.array([delta[groups == g].mean() for g in gids])
    sizes = np.array([float(np.sum(groups == g)) for g in gids])
    n = sizes.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(gids), size=(b, len(gids)))
    stats = (sizes[idx] * cstats[idx]).sum(axis=1) / n
    return [float(np.percentile(stats, 2.5)),
            float(np.percentile(stats, 97.5))]


# ---------------------------------------------------------------------------
# Family extraction (per-unit paired deltas + event ids)
# ---------------------------------------------------------------------------

def family_five_region_and_interaction() -> tuple[list[dict], list[dict]]:
    we = json.loads((RESULTS / "wave28_expanded_eval.json").read_text())
    fam_a, fam_b = [], []
    for region in REGIONS:
        rd = we["regions"][region]
        a0 = rd["A0"]
        # reference event ids (sorted) from any variant cell of the region
        ref_eids = None
        for vn in VARIANTS:
            for s, sd in rd["variants"][vn]["per_fm_seed"].items():
                for arch in ARCHS:
                    eids = sd["downstream"].get(arch, {}).get("event_ids")
                    if eids:
                        eids = [int(e) for e in eids]
                        if ref_eids is None:
                            ref_eids = eids
                        assert eids == ref_eids, \
                            f"{region}: inconsistent event_ids across cells"
        assert ref_eids is not None
        for arch in ARCHS:
            pu_a0 = np.asarray(a0[arch]["per_unit_mae"], float)
            assert len(pu_a0) == len(ref_eids)
            for vn in VARIANTS:
                cells = []
                for s in sorted(rd["variants"][vn]["per_fm_seed"]):
                    cells.append(
                        rd["variants"][vn]["per_fm_seed"][s]["downstream"][arch])
                d = np.mean([np.asarray(c["per_unit_mae"], float) - pu_a0
                             for c in cells], axis=0)
                fam_a.append({"family": "A_five_region", "region": region,
                              "variant": vn, "architecture": arch,
                              "delta": d, "eids": ref_eids,
                              "alpha": 0.05 / 20,
                              "rule": "raw p < 0.05/20 = 0.0025",
                              "meta": {"mean_delta_pct": float(np.mean(
                                  [c["delta_pct_vs_A0"] for c in cells]))}})
        # arch interaction per variant (as in wave30_arch_interaction)
        for vn in VARIANTS:
            dg = _seed_avg_delta(rd, vn, "gru", a0)
            dt = _seed_avg_delta(rd, vn, "tcn", a0)
            fam_b.append({"family": "B_arch_interaction", "region": region,
                          "variant": vn, "delta": dt - dg,
                          "eids": ref_eids, "alpha": 0.05 / 10,
                          "rule": "raw p < 0.05/10 = 0.005",
                          "meta": {}})
    return fam_a, fam_b


def _seed_avg_delta(rd: dict, variant: str, arch: str, a0: dict) -> np.ndarray:
    pu_a0 = np.asarray(a0[arch]["per_unit_mae"], float)
    cells = [rd["variants"][variant]["per_fm_seed"][s]["downstream"][arch]
             for s in sorted(rd["variants"][variant]["per_fm_seed"])]
    return np.mean([np.asarray(c["per_unit_mae"], float) - pu_a0
                    for c in cells], axis=0)


def family_physics() -> list[dict]:
    pf = json.loads((RESULTS / "wave28_physics_fm.json").read_text())
    contrasts = [
        ("C1_conditioning", "era5_cond", "standard"),
        ("C2_pressure_reg", "pressure_prior", "era5_cond"),
        ("C3_wind_reg", "wind_prior", "era5_cond"),
        ("C4_combined_reg", "combined_prior", "era5_cond"),
        ("C5_tail_on_combined", "combined_tail", "combined_prior"),
    ]
    arms = ["standard", "era5_cond", "pressure_prior", "wind_prior",
            "combined_prior", "combined_tail"]
    out = []
    for region in ["south_atlantic_charleston", "ny_bight"]:
        with np.load(PREDS / f"{region}_A0_real_only_gru_seed42.npz",
                     allow_pickle=True) as z:
            ids = np.unique(z["event_ids"].astype(np.int64))
            ids = ids[ids != -999]
        eids = [int(i) for i in ids]
        rd_ = pf["regions"][region]
        a0 = rd_["baseline_A0"]

        def seed_avg(arm_name: str, arch: str,
                     base: dict | None, rd_local: dict = rd_) -> np.ndarray:
            cells = [rd_local["arms"][arm_name]["per_fm_seed"][s]
                     ["downstream"][arch]
                     for s in sorted(
                         rd_local["arms"][arm_name]["per_fm_seed"])]
            if base is None:
                return np.mean([np.asarray(c["per_unit_mae"], float)
                                for c in cells], axis=0)
            pu_a0 = np.asarray(base[arch]["per_unit_mae"], float)
            return np.mean([np.asarray(c["per_unit_mae"], float) - pu_a0
                            for c in cells], axis=0)

        for arch in ARCHS:
            for cname, a, b_ in contrasts:
                d = seed_avg(a, arch, None) - seed_avg(b_, arch, None)
                assert len(d) == len(eids)
                out.append({"family": "C_physics_primary", "region": region,
                            "contrast": cname, "architecture": arch,
                            "delta": d, "eids": eids,
                            "map_fn": npz_storm_group_map,
                            "alpha": 0.05 / 20,
                            "rule": "raw p < 0.05/20 = 0.0025",
                            "meta": {"contrast": f"{a} - {b_}"}})
            for arm_name in arms:
                d = seed_avg(arm_name, arch, a0)
                out.append({"family": "C_physics_secondary", "region": region,
                            "contrast": arm_name, "architecture": arch,
                            "delta": d, "eids": eids,
                            "map_fn": npz_storm_group_map,
                            "alpha": 0.05 / 24,
                            "rule": "raw p < 0.05/24 = 0.002083",
                            "meta": {"contrast": f"{arm_name} - A0"}})
    return out


def family_tail_calibration() -> list[dict]:
    tc = json.loads((RESULTS / "wave32_tail_calibration.json").read_text())
    we = json.loads((RESULTS / "wave28_expanded_eval.json").read_text())
    out = []
    for region in tc["regions"]:
        sb = tc["regions"][region]["stage_b"]
        a0 = np.asarray(sb["A0_gru"]["per_unit_mae"], float)
        ref = None
        for vn in VARIANTS:
            eids = we["regions"][region]["variants"][vn]["per_fm_seed"]
            eids = next(iter(eids.values()))["downstream"]["gru"]["event_ids"]
            eids = [int(e) for e in eids]
            ref = eids if ref is None else ref
            assert eids == ref
        assert len(ref) == len(a0)
        for arm, spec in sb["arms"].items():
            d = np.mean([np.asarray(v["per_unit_mae"], float)
                         for v in spec["per_seed"].values()], axis=0) - a0
            out.append({"family": "D_tail_calibration", "region": region,
                        "contrast": arm, "architecture": "gru",
                        "delta": d, "eids": ref, "alpha": 0.05 / 12,
                        "rule": "exploratory; Bonferroni alpha 0.05/12 "
                                "reported, not gating",
                        "meta": {"mean_delta_pct": spec["mean_delta_pct"],
                                 "seed_std_pct": spec["seed_std"]}})
    return out


# ---------------------------------------------------------------------------
# Evaluation of one comparison under original + cluster-robust inference
# ---------------------------------------------------------------------------

def evaluate_full(delta: np.ndarray, eids: list[int], region: str,
                  map_fn=None) -> dict:
    """map_fn(region, gap_hours) -> unit->group map; defaults to the
    multiyear-manifest mapping."""
    if map_fn is None:
        map_fn = storm_group_map
    rec = {"n_units": len(delta),
           "mean_delta_m": float(delta.mean())}
    # committed-convention reproduction (B=10000, seed=0) for traceability
    st = w28.paired_event_stats(delta, n_boot=10000, seed=0)
    rec["unit_flip_committed"] = {
        "p": st["signflip_p"], "method": st["p_method"],
        "ci95": st["ci95"]}
    rec["unit_flip_B1e6"] = unit_flip_p(delta)
    for gap in GAPS:
        u2g = map_fn(region, gap)
        groups = unit_to_groups(delta, eids, u2g)
        res = cluster_flip_p(delta, groups)
        res["ci95_cluster_boot"] = cluster_bootstrap_ci(delta, groups)
        rec[f"cluster_flip_gap{int(gap)}h"] = res
    return rec


def run_family(entries: list[dict]) -> dict:
    out = {"n_comparisons": len(entries), "rule": None, "comparisons": []}
    alphas = set()
    for e in entries:
        rec = evaluate_full(e["delta"], e["eids"], e["region"],
                            e.get("map_fn"))
        alphas.add((e["alpha"], e["rule"]))
        for key in ("unit_flip_B1e6", "cluster_flip_gap168h",
                    "cluster_flip_gap336h"):
            p = rec[key]["p"]
            rec[key]["survives"] = bool(p is not None and p < e["alpha"])
        out["comparisons"].append({
            "region": e["region"], "variant": e.get("variant"),
            "contrast": e.get("contrast"),
            "architecture": e.get("architecture"),
            "meta": e.get("meta"), **rec})
    assert len(alphas) == 1, f"mixed alphas in family: {alphas}"
    alpha, rule = alphas.pop()
    out["rule"] = {"alpha": alpha, "description": rule}
    out["summary"] = {}
    for key, label in (("unit_flip_B1e6", "unit_flip"),
                       ("cluster_flip_gap168h", "cluster_flip_168h"),
                       ("cluster_flip_gap336h", "cluster_flip_336h")):
        surv = [f"{c['region']}/{c.get('variant') or c.get('contrast')}"
                f"/{c['architecture']}"
                for c in out["comparisons"] if c[key]["survives"]]
        out["summary"][label] = {"n_survive": len(surv), "survivors": surv}
    return out


# ---------------------------------------------------------------------------
# Mechanism-light sensitivity (regional heterogeneity + severity)
# ---------------------------------------------------------------------------

def mechanism_sensitivity() -> dict:
    import csv as _csv
    from collections import defaultdict

    ARMS = ["standard_gru", "standard_tcn", "tail_aware_gru",
            "tail_aware_tcn"]
    # region -> unit -> storm group at the primary 168h threshold
    u2g_by_region = {r: storm_group_map(r, 168.0) for r in REGIONS}

    rows = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with (RESULTS / "wave30_expanded_event_metrics.csv").open() as fh:
        for r in _csv.DictReader(fh):
            arm = r["cell"]
            if arm not in ARMS:
                continue
            eid = int(r["event_id"])
            mv, a0v = float(r["mae_variant"]), float(r["mae_a0"])
            rows[arm][r["region"]][eid].append(
                (mv - a0v) / a0v * 100.0)

    def region_events(arm: str, region: str) -> tuple[np.ndarray, np.ndarray]:
        """(per-event mean delta_pct, per-event group id) sorted by event."""
        eids = sorted(rows[arm][region])
        ev = np.array([np.mean(rows[arm][region][e]) for e in eids])
        u2g = u2g_by_region[region]
        grp = np.array([u2g[e] for e in eids])
        return ev, grp

    def cluster_block_boot(ev: np.ndarray, grp: np.ndarray,
                           b: int, rng) -> np.ndarray:
        gids = np.unique(grp)
        cstats = np.array([ev[grp == g].mean() for g in gids])
        sizes = np.array([float(np.sum(grp == g)) for g in gids])
        idx = rng.integers(0, len(gids), size=(b, len(gids)))
        return (sizes[idx] * cstats[idx]).sum(axis=1) / sizes.sum()

    rng = np.random.default_rng(RNG_SEED)
    B = 2000
    hetero = {}
    for arm in ARMS:
        regs = sorted(rows[arm])
        pts, ses, boot_means = {}, {}, {}
        for r in regs:
            ev, grp = region_events(arm, r)
            boot = cluster_block_boot(ev, grp, B, rng)
            pts[r] = float(ev.mean())
            ses[r] = float(boot.std(ddof=1))
            boot_means[r] = boot
        # Q with cluster-block SEs (inverse-variance weights)
        arr_p = np.array([pts[r] for r in regs])
        arr_s = np.array([ses[r] for r in regs])
        w = 1.0 / np.maximum(arr_s, 1e-12) ** 2
        dbar = (w * arr_p).sum() / w.sum()
        q_iv = float((w * (arr_p - dbar) ** 2).sum())
        # bootstrap p: independent region draws from the cluster-block
        # bootstrap distributions, RECENTERED to the common weighted
        # effect (the null is homogeneity; without recentering the
        # observed heterogeneity would be baked into the null)
        dbar_w = float((w * arr_p).sum() / w.sum())
        q_star = np.empty(B)
        for i in range(B):
            means = np.array([boot_means[r][rng.integers(0, B)]
                              - pts[r] + dbar_w for r in regs])
            db = (w * means).sum() / w.sum()
            q_star[i] = (w * (means - db) ** 2).sum()
        p_boot = float((np.sum(q_star >= q_iv - 1e-12) + 1) / (B + 1))
        hetero[arm] = {
            "regions": {r: {"mean_delta_pct": pts[r], "cluster_boot_se": ses[r]}
                        for r in regs},
            "q_inverse_var": q_iv,
            "p_bootstrap_cluster": p_boot,
            "n_regions": len(regs),
        }

    # severity dependence: cluster-block bootstrap CI for Spearman rho
    from scipy.stats import spearmanr
    peak_by_region = {}
    for r in REGIONS:
        dec_r = json.loads(DECL.read_text())[r]["pot_clusters"]
        peak_by_region[r] = {
            -(int(y) * 1000 + int(c["cluster_id"]) + 1):
                float(c["peak_residual_m"])
            for y, cl in dec_r.items() for c in cl}
    severity = {}
    for arm in ARMS:
        severity[arm] = {}
        for r in sorted(rows[arm]):
            ev, grp = region_events(arm, r)
            eids_all = sorted(rows[arm][r])
            peaks = np.array([peak_by_region[r][e] for e in eids_all])
            rho, p_naive = spearmanr(ev, peaks)
            gids = np.unique(grp)
            idx_by_group = [np.where(grp == g)[0] for g in gids]
            rhos = np.empty(B)
            for i in range(B):
                sel = np.concatenate(
                    [idx_by_group[k]
                     for k in rng.integers(0, len(gids), len(gids))])
                rhos[i] = spearmanr(ev[sel], peaks[sel]).statistic
            ci = [float(np.nanpercentile(rhos, 2.5)),
                  float(np.nanpercentile(rhos, 97.5))]
            severity[arm][r] = {
                "spearman_delta_vs_peak": float(rho),
                "p_naive_iid": float(p_naive),
                "ci95_cluster_boot": ci,
                "ci_excludes_zero": bool(ci[0] > 0 or ci[1] < 0),
                "n_events": len(ev),
                "n_groups": len(gids),
            }
    return {"cluster_gap_hours": 168.0, "b_boot": B,
            "regional_heterogeneity": hetero,
            "severity_dependence": severity}


# ---------------------------------------------------------------------------

def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "mechanism"], default="all")
    args = ap.parse_args()

    if args.part == "mechanism":
        OUT_JSON.write_text(json.dumps(
            json.loads(OUT_JSON.read_text())
            | {"mechanism_light_sensitivity": mechanism_sensitivity()},
            indent=1))
        print(f"updated {OUT_JSON} (mechanism part)")
        return

    print("extracting families ...")
    fam_a, fam_b = family_five_region_and_interaction()
    fam_c = family_physics()
    fam_d = family_tail_calibration()
    fam_c1 = [e for e in fam_c if e["family"] == "C_physics_primary"]
    fam_c2 = [e for e in fam_c if e["family"] == "C_physics_secondary"]

    payload = {
        "audit_version": "p05_statistical_robustness_v1",
        "rng_seed": RNG_SEED,
        "mc_draws": MC_B,
        "gap_thresholds_hours": list(GAPS),
        "signflip_issue": (
            "Per-unit subset sign-flip null requires JOINT symmetry of the "
            "delta vector under subset flips; marginal per-unit symmetry is "
            "insufficient when deltas are correlated (same-storm units). "
            "Cluster-level flips (POT clusters merged when gap <= 168h / "
            "336h) are the robustness check. Bonferroni family-wise "
            "correction itself does not require independence and is "
            "unaffected."),
        "families": {},
    }
    for name, fam in (("A_five_region", fam_a), ("B_arch_interaction", fam_b),
                      ("C_physics_primary", fam_c1),
                      ("C_physics_secondary", fam_c2),
                      ("D_tail_calibration", fam_d)):
        print(f"evaluating {name} ({len(fam)} comparisons) ...", flush=True)
        payload["families"][name] = run_family(fam)
        # incremental dump so a late failure keeps completed families
        OUT_JSON.write_text(json.dumps(payload, indent=1))

    print("mechanism-light sensitivity ...")
    payload["mechanism_light_sensitivity"] = mechanism_sensitivity()

    OUT_JSON.write_text(json.dumps(payload, indent=1))
    print(f"written {OUT_JSON}")

    for name, f in payload["families"].items():
        s = f["summary"]
        print(f"\n{name}  (alpha={f['rule']['alpha']:.4g})")
        for label, v in s.items():
            print(f"  {label}: {v['n_survive']}  {v['survivors']}")


if __name__ == "__main__":
    main()
