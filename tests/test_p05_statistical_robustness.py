"""Science-Upgrade P0.5 — regression tests for statistical robustness.

Pins:
  1. the sign-flip exchangeability defect: per-unit subset flips are
     liberal for correlated (same-storm) deltas; cluster-level flips are
     not;
  2. the Monte-Carlo standard-error magnitude (SE ~ sqrt(p(1-p)/B);
     at p ~ 1e-4 and B = 1e4 the SE is ~1e-4, not 1e-5);
  3. storm-group mapping from POT cluster windows (gap rule);
  4. cluster-flip exact p matches brute-force enumeration;
  5. committed headline p-values are reproducible from the persisted
     per-unit artifacts (traceability).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


AUD = _load("audit_p05", "scripts/audit_p05_statistical_robustness.py")
W28 = _load("wave28_physics_fm", "scripts/wave28_physics_fm.py")


# ---------------------------------------------------------------------------
# 1. correlated (same-storm) deltas: per-unit flips liberal, cluster flips not
# ---------------------------------------------------------------------------

def _type1_rates(n_datasets: int = 60, b: int = 2000) -> tuple[float, float]:
    """Empirical rejection rates at alpha=0.05 under a TRUE null with
    perfectly correlated, marginally symmetric deltas:
        d_i = g + eps_i,  g = +-1 (p=.9) | +-8 (p=.1), eps ~ N(0, .25).
    All n=30 units belong to ONE storm group (single synoptic storm).
    """
    rng = np.random.default_rng(20261130)
    rej_unit = 0
    rej_cluster = 0
    alpha = 0.05
    for _ in range(n_datasets):
        g = rng.choice(np.array([-8.0, -1.0, 1.0, 8.0]),
                       p=[0.05, 0.45, 0.45, 0.05])
        delta = g + rng.normal(0.0, 0.25, size=30)
        pu = AUD.unit_flip_p(delta, b=b, seed=0)
        if pu["p"] < alpha:
            rej_unit += 1
        cl = AUD.cluster_flip_p(delta, np.zeros(30, dtype=int), b=b, seed=0)
        # single group -> exact, both sign patterns give |mean(d)|
        if cl["p"] is not None and cl["p"] < alpha:
            rej_cluster += 1
    return rej_unit / n_datasets, rej_cluster / n_datasets


def test_correlated_deltas_unit_flip_liberal_cluster_flip_not():
    r_unit, r_cluster = _type1_rates()
    # per-unit flips over-reject badly under this correlated null
    assert r_unit > 0.25, f"unit-flip type-I {r_unit:.2f} unexpectedly low"
    # cluster-level flips never reject here (single group: exact p = 1.0)
    assert r_cluster <= 0.05, f"cluster-flip type-I {r_cluster:.2f} too high"


def test_cluster_flip_single_group_is_exact_and_conservative():
    delta = np.array([3.0, 2.0, 1.0])
    cl = AUD.cluster_flip_p(delta, np.zeros(3, dtype=int))
    assert cl["method"] == "exact"
    assert cl["p"] == 1.0  # both sign patterns produce the same |mean|


# ---------------------------------------------------------------------------
# 2. Monte-Carlo standard-error magnitude
# ---------------------------------------------------------------------------

def test_mc_se_magnitude_at_p_1e4():
    """At p ~ 1/(B+1) = 1e-4 with B = 1e4 the MC SE is ~1e-4 (not 1e-5)."""
    delta = np.linspace(0.001, 0.010, 24)  # strictly positive -> floor p
    res = AUD.unit_flip_p(delta, b=10_000, seed=1)
    assert res["p"] <= 2.0 / 10_001  # at or near the resolution floor
    expected = np.sqrt(res["p"] * (1.0 - res["p"]) / (10_000 + 1))
    assert abs(res["mc_se"] - expected) < 1e-15
    assert 5e-5 < res["mc_se"] < 2e-4


def test_mc_p_never_zero():
    delta = np.ones(20) * 0.5
    res = AUD.unit_flip_p(delta, b=5_000, seed=2)
    assert res["p"] >= 1.0 / (5_000 + 1)


# ---------------------------------------------------------------------------
# 3. storm-group mapping from POT cluster windows
# ---------------------------------------------------------------------------

def test_storm_group_gap_rule(tmp_path):
    decl = {"test_region": {"pot_clusters": {
        "2020": [
            {"cluster_id": 1, "start": "2020-01-01 00:00:00+00:00",
             "end": "2020-01-02 00:00:00+00:00"},
            # gap 100h -> merged with cluster 1 at 168h and 336h
            {"cluster_id": 2, "start": "2020-01-06 04:00:00+00:00",
             "end": "2020-01-07 04:00:00+00:00"},
            # gap 300h -> separate group at 168h, merged at 336h
            {"cluster_id": 3, "start": "2020-01-19 04:00:00+00:00",
             "end": "2020-01-20 04:00:00+00:00"},
        ]}}}
    decl_file = tmp_path / "decl.json"
    decl_file.write_text(json.dumps(decl))
    orig = AUD.DECL
    AUD.DECL = decl_file
    try:
        u1 = -(2020 * 1000 + 1 + 1)
        u2 = -(2020 * 1000 + 2 + 1)
        u3 = -(2020 * 1000 + 3 + 1)
        g168 = AUD.storm_group_map("test_region", 168.0)
        g336 = AUD.storm_group_map("test_region", 336.0)
    finally:
        AUD.DECL = orig
    assert g168[u1] == g168[u2]          # 100h gap merges
    assert g168[u2] != g168[u3]          # 300h gap separates at 168h
    assert g336[u2] == g336[u3]          # 300h gap merges at 336h
    assert g336[u1] == g336[u3]          # transitive merge


# ---------------------------------------------------------------------------
# 4. cluster-flip exact p vs brute force
# ---------------------------------------------------------------------------

def test_cluster_flip_exact_matches_bruteforce():
    rng = np.random.default_rng(7)
    delta = rng.normal(0.3, 1.0, size=9)
    groups = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    cl = AUD.cluster_flip_p(delta, groups)
    assert cl["method"] == "exact"
    sizes = np.array([float(np.sum(groups == g))
                      for g in np.unique(groups)])
    cs = np.array([delta[groups == g].mean() for g in np.unique(groups)])
    w = sizes * cs
    n_tot = sizes.sum()
    obs = abs(w.sum() / n_tot)
    hits = 0
    for pattern in range(1 << 3):
        s = np.array([1.0 if (pattern >> j) & 1 == 0 else -1.0
                      for j in range(3)])
        if abs(s @ w / n_tot) >= obs - 1e-12:
            hits += 1
    assert abs(cl["p"] - hits / 8) < 1e-12


# ---------------------------------------------------------------------------
# 5. traceability: committed headline p reproduces from artifacts
# ---------------------------------------------------------------------------

def test_committed_five_region_p_reproduces():
    we = json.loads(
        (ROOT / "data/results/wave28_expanded_eval.json").read_text())
    committed = json.loads(
        (ROOT / "data/results/wave30_expanded_five_region.json").read_text())
    target = next(c for c in committed["primary_comparisons"]
                  if c["region"] == "southeast_australia"
                  and c["variant"] == "tail_aware"
                  and c["architecture"] == "gru")
    rd = we["regions"]["southeast_australia"]
    pu_a0 = np.asarray(rd["A0"]["gru"]["per_unit_mae"], float)
    cells = [rd["variants"]["tail_aware"]["per_fm_seed"][s]
             ["downstream"]["gru"]
             for s in sorted(rd["variants"]["tail_aware"]["per_fm_seed"])]
    delta = np.mean([np.asarray(c["per_unit_mae"], float) - pu_a0
                     for c in cells], axis=0)
    st = W28.paired_event_stats(delta, n_boot=10000, seed=0)
    assert abs(st["signflip_p"] - target["signflip_p"]) < 1e-12


# ---------------------------------------------------------------------------
# 6. P0-residual 1.1: cluster bootstrap uses the RESAMPLED denominator
# ---------------------------------------------------------------------------

def test_cluster_boot_constant_effect_unequal_sizes():
    """With a constant per-unit effect every bootstrap replicate must
    equal that constant, regardless of unequal cluster sizes."""
    groups = np.array([0] * 3 + [1] * 10 + [2] * 1 + [3] * 7)
    delta = np.full(len(groups), 2.5)
    reps = AUD.cluster_boot_stats(delta, groups, b=5000,
                                  rng=np.random.default_rng(0))
    assert reps.shape == (5000,)
    assert np.allclose(reps, 2.5)
    ci = AUD.cluster_bootstrap_ci(delta, groups, b=1000, seed=1)
    assert ci == [2.5, 2.5]


def test_cluster_boot_unequal_sizes_resampled_denominator():
    """Under the WRONG (original-total) denominator, a replicate drawing
    only the 50-event group would give 50*10/51 = 9.80 instead of the
    group's mean 10. The corrected denominator must keep every replicate
    in the convex hull of the group means AND reach the hull endpoints
    when all drawn groups coincide."""
    groups = np.array([0] * 1 + [1] * 50)  # extreme size asymmetry
    delta = np.concatenate([np.zeros(1), np.ones(50) * 10.0])
    reps = AUD.cluster_boot_stats(delta, groups, b=20000,
                                  rng=np.random.default_rng(2))
    # convex hull of the two group means {0, 10}
    assert reps.min() >= 0.0 - 1e-12
    assert reps.max() <= 10.0 + 1e-12
    # both pure-group replicates occur (each with prob 1/4 per draw pair)
    assert np.any(np.isclose(reps, 10.0))   # draws hitting only the big group
    assert np.any(np.isclose(reps, 0.0))    # draws hitting only the singleton
    # interior replicates (both groups drawn) recover the weighted mean
    interior = reps[(reps > 1e-6) & (reps < 10.0 - 1e-6)]
    assert np.allclose(interior, 50.0 / 51.0 * 10.0, atol=1e-9)


def test_cluster_boot_equal_sizes_matches_plain_mean():
    """Equal-sized clusters: the resampled total equals the original
    total, so replicates reduce to the plain mean of resampled group
    means (the previous behaviour is retained in this special case)."""
    groups = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    delta = np.arange(9.0)
    reps = AUD.cluster_boot_stats(delta, groups, b=4000,
                                  rng=np.random.default_rng(5))
    gmeans = np.array([delta[groups == g].mean() for g in range(3)])
    rng2 = np.random.default_rng(5)
    idx = rng2.integers(0, 3, size=(4000, 3))
    plain = gmeans[idx].mean(axis=1)
    assert np.allclose(reps, plain)


def test_cluster_boot_agrees_with_explicit_group_resampling():
    """Replicates agree with explicitly resampling complete event groups
    (concatenating all events of the drawn groups and averaging)."""
    rng0 = np.random.default_rng(21)
    groups = np.array([0] * 4 + [1] * 2 + [2] * 9 + [3] * 5)
    delta = rng0.normal(0.4, 1.0, size=len(groups))
    b = 3000
    reps = AUD.cluster_boot_stats(delta, groups, b=b,
                                  rng=np.random.default_rng(7))
    # explicit implementation: same idx draws, but operate on the actual
    # event values (no sizes/cstats algebra)
    events = [delta[groups == g] for g in range(4)]
    rng1 = np.random.default_rng(7)
    idx = rng1.integers(0, 4, size=(b, 4))
    explicit = np.empty(b)
    for i in range(b):
        explicit[i] = np.concatenate(
            [events[j] for j in idx[i]]).mean()
    assert np.allclose(reps, explicit, atol=1e-10)


def test_cluster_boot_empty_and_nonfinite_rejected():
    import pytest
    with pytest.raises(ValueError):
        AUD.cluster_boot_stats(np.array([]), np.array([], dtype=int),
                               b=10, rng=np.random.default_rng(0))
    d = np.array([1.0, np.nan, 2.0, 3.0])
    with pytest.raises(ValueError):
        AUD.cluster_boot_stats(d, np.array([0, 0, 1, 1]),
                               b=10, rng=np.random.default_rng(0))
    d = np.array([1.0, np.inf, 2.0, 3.0])
    with pytest.raises(ValueError):
        AUD.cluster_boot_stats(d, np.array([0, 0, 1, 1]),
                               b=10, rng=np.random.default_rng(0))


def test_mc_report_zero_hit_bound():
    rep = AUD.mc_report(0, 1_000_000)
    assert rep["resolution"] == 1.0 / 1_000_001
    # one-sided 95% upper bound for zero hits in 1e6 draws ~ 3e-6 scale
    assert rep["p_upper95_zero_hit"] < 3.0 / 1_000_000 + 1e-9
    rep2 = AUD.mc_report(5, 1_000_000)
    assert "p_upper95_zero_hit" not in rep2
    assert rep2["hits"] == 5 and rep2["b"] == 1_000_000
