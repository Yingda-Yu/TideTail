"""P3.1 protocol-repair regression tests.

Guards against re-introducing the three P3 defects:
1. 100% augmentation (must be exactly round(0.25*N), via the verified
   p2_utility_selection.strategy_train_set constructor);
2. process-dependent bootstrap seeds (Python hash() randomization) —
   seeds must be SHA256-derived and identical across fresh processes;
3. invalid feature definitions (cross-history difference must not be
   presented as conditional diversity; conditional diversity must be
   computed across trajectories of the SAME history).
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


p2u = _load("p2_utility_selection", "scripts/p2_utility_selection.py")
p3 = _load("p3_25", "scripts/p3_seed_robustness_25pct.py")
p05 = _load("audit_p05", "scripts/audit_p05_statistical_robustness.py")


# ---------------------------------------------------------------------------
# P0.1 — exact 25% augmentation budget
# ---------------------------------------------------------------------------

def test_s3fm25_budget_is_exactly_25pct():
    rng = np.random.default_rng(0)
    n = 1000
    tr_h = rng.normal(size=(n, 96))
    tr_t = rng.normal(size=(n, 72))
    synth = rng.normal(size=(n, 72))
    th, tt, meta = p2u.strategy_train_set(
        "S3fm25", tr_h, tr_t, q95_pos=1.0, synth=synth, seed=42)
    assert meta["extra"] == round(0.25 * n) == 250
    assert len(th) == n + 250 and len(tt) == n + 250
    # the first n rows are the untouched real training set
    assert np.array_equal(th[:n], tr_h) and np.array_equal(tt[:n], tr_t)


def test_s3fm25_budget_fails_if_changed_to_100pct():
    """The historical P3 defect: np.concatenate([tr_h, tr_h]) doubles the
    set. Any change of RATIO to 1.0 must break this test."""
    n = 400
    tr_h = np.zeros((n, 96))
    tr_t = np.zeros((n, 72))
    synth = np.ones((n, 72))
    th, _, meta = p2u.strategy_train_set(
        "S3fm25", tr_h, tr_t, q95_pos=1.0, synth=synth, seed=1)
    assert len(th) != 2 * n, "augmentation must not double the training set"
    assert meta["extra"] == round(n * p2u.RATIO)
    assert p2u.RATIO == 0.25


def test_s3fm25_conditioning_alignment():
    """Synthetic targets must be paired with the SAME real histories
    (conditioning-aligned sampling, shared with P2)."""
    rng = np.random.default_rng(7)
    n = 500
    tr_h = rng.normal(size=(n, 96))
    tr_t = rng.normal(size=(n, 72))
    synth = rng.normal(size=(n, 72))
    th, tt, _ = p2u.strategy_train_set(
        "S3fm25", tr_h, tr_t, q95_pos=1.0, synth=synth, seed=3)
    extra_h, extra_t = th[n:], tt[n:]
    # every extra history is a real row; its target is the synthetic
    # target generated FOR that history (row-matched), not the real target
    idx = np.where(np.abs(extra_h[:, None, :] - tr_h[None, :, :])
                    .sum(axis=2) < 1e-9)[1]
    assert len(idx) == len(extra_h)
    assert np.allclose(extra_t, synth[idx])
    assert not np.allclose(extra_t, tr_t[idx])


def test_corrected_script_uses_verified_constructor():
    """The corrected script must delegate to strategy_train_set and assert
    the 25% budget before every fit."""
    src = (ROOT / "scripts" / "p3_seed_robustness_25pct.py").read_text()
    assert "p2u.strategy_train_set(" in src
    assert "assert tmeta[\"extra\"] == k_expected" in src
    assert "np.concatenate([tr_h, tr_h])" not in src


# ---------------------------------------------------------------------------
# P0.4 — deterministic seeds across processes
# ---------------------------------------------------------------------------

_DET_SNIPPET = (
    "import importlib.util, sys\n"
    "spec = importlib.util.spec_from_file_location(\n"
    "    'p3', 'scripts/p3_seed_robustness_25pct.py')\n"
    "m = importlib.util.module_from_spec(spec)\n"
    "sys.modules['p3'] = m\n"
    "spec.loader.exec_module(m)\n"
    "print(m.det_seed('south_atlantic_charleston|GS2|ds42'))\n"
)


@pytest.mark.parametrize("hash_seed", ["0", "12345", "random"])
def test_det_seed_stable_across_processes(hash_seed):
    r = subprocess.run(
        [sys.executable, "-c", _DET_SNIPPET],
        cwd=ROOT, capture_output=True, text=True, check=True,
        env={"PYTHONHASHSEED": hash_seed, "PATH": "/usr/bin:/bin:/usr/local/bin"},
    )
    assert int(r.stdout.strip()) == p3.det_seed(
        "south_atlantic_charleston|GS2|ds42")


def test_bootstrap_identical_across_fresh_processes():
    """Same seed label -> identical cluster-block bootstrap quantiles in
    two separate interpreter processes."""
    code = (
        "import importlib.util, sys\n"
        "import numpy as np\n"
        "spec = importlib.util.spec_from_file_location(\n"
        "    'p3', 'scripts/p3_seed_robustness_25pct.py')\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "sys.modules['p3'] = m\n"
        "spec.loader.exec_module(m)\n"
        "spec2 = importlib.util.spec_from_file_location(\n"
        "    'p05', 'scripts/audit_p05_statistical_robustness.py')\n"
        "p05 = importlib.util.module_from_spec(spec2)\n"
        "sys.modules['p05'] = p05\n"
        "spec2.loader.exec_module(p05)\n"
        "d = np.array([0.1, -0.2, 0.3, 0.05, -0.1, 0.2, 0.0, -0.05])\n"
        "g = np.array([0, 0, 1, 1, 2, 2, 3, 3])\n"
        "b = p05.cluster_boot_stats(\n"
        "    d, g, 500, np.random.default_rng(\n"
        "        m.det_seed('t|test')))\n"
        "print(repr([float(np.quantile(b, 0.025)),\n"
        "            float(np.quantile(b, 0.975))]))\n"
    )
    outs = []
    for hs in ("0", "random"):
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                           capture_output=True, text=True, check=True,
                           env={"PYTHONHASHSEED": hs,
                                "PATH": "/usr/bin:/bin:/usr/local/bin"})
        outs.append(r.stdout.strip())
    assert outs[0] == outs[1]


# ---------------------------------------------------------------------------
# storm-group rule + cluster CI agreement
# ---------------------------------------------------------------------------

class _FakeST:
    def __init__(self, origins):
        import pandas as pd
        self.origin_attr = pd.to_datetime(origins)

    def as_dict(self):
        return {"origin": self.origin_attr}


def test_storm_groups_single_linkage_48h():
    # units A,B overlap within 48 h; unit C is 200 h later (own group);
    # unit D overlaps C within 48 h -> {A,B}, {C,D}
    origins = [
        "2024-01-01 00:00", "2024-01-01 10:00",          # A, B
        "2024-01-04 05:00",                              # C (B+199h)
        "2024-01-05 20:00",                              # D (C+39h)
    ]
    st = _FakeST(origins).as_dict()
    mask = np.ones(4, dtype=bool)
    unit = np.array([-1001, -1002, -1003, -1004])
    labels = p3.storm_group_labels(st, mask, unit, gap_h=48.0)
    assert labels[-1001] == labels[-1002]
    assert labels[-1003] == labels[-1004]
    assert labels[-1001] != labels[-1003]


def test_storm_cluster_ci_matches_explicit_group_resampling():
    """cluster-block CI must agree with explicit resampling of complete
    storm groups (same estimator as the P0.5 denominator fix)."""
    rng = np.random.default_rng(0)
    delta = rng.normal(size=40)
    gmap = np.repeat(np.arange(8), 5)
    boots = p05.cluster_boot_stats(delta, gmap, 300,
                                   np.random.default_rng(11))
    # explicit: resample whole groups, concatenate their members
    rng2 = np.random.default_rng(11)
    explicit = np.empty(300)
    gstats = [delta[gmap == g] for g in range(8)]
    for b in range(300):
        pick = rng2.integers(0, 8, 8)
        explicit[b] = np.concatenate([gstats[g] for g in pick]).mean()
    assert np.allclose(np.quantile(boots, 0.025),
                       np.quantile(explicit, 0.025), atol=1e-12)
    assert np.allclose(np.quantile(boots, 0.975),
                       np.quantile(explicit, 0.975), atol=1e-12)


# ---------------------------------------------------------------------------
# P0.3 — corrected feature definitions
# ---------------------------------------------------------------------------

def test_conditional_diversity_uses_same_history_trajectories():
    """gen_blocks layout: row-block k = trajectory k of the same n_real
    histories; diversity = mean within-history std across trajectories."""
    n_real, n_traj, hz = 100, 8, 72
    base = np.random.default_rng(5).normal(size=(n_real, hz))
    # trajectory k = base + k * shift (within-history variation)
    gen = np.concatenate([base + k * 0.5 for k in range(n_traj)], axis=0)
    got = p3.conditional_diversity(gen, n_real, n_traj)
    expected = np.stack([base + k * 0.5 for k in range(n_traj)])\
        .std(axis=0).mean()
    assert np.isclose(got, expected)
    # degenerate: identical trajectories -> zero diversity
    gen_same = np.concatenate([base] * n_traj, axis=0)
    assert p3.conditional_diversity(gen_same, n_real, n_traj) < 1e-12


def test_cross_history_difference_is_not_conditional_diversity():
    """The renamed cross-history metric must differ from the same-history
    metric on data where histories differ (the historical P3 defect)."""
    n_real, hz = 64, 72
    gen = np.random.default_rng(9).normal(size=(n_real, hz))
    cross = float(np.mean([np.abs(gen[i] - gen[j]).mean()
                           for i, j in zip(range(0, 40, 4),
                                           range(1, 40, 4))]))
    same = p3.conditional_diversity(
        np.concatenate([gen, gen], axis=0), n_real, 2)
    assert cross > 0.0 and same < 1e-12 and cross != same


def test_scale_metrics_separate_diagnostics():
    rng = np.random.default_rng(3)
    real = rng.normal(size=(2000, 72))
    synth = 2.0 * real + 0.5          # scale AND bias change
    m = p3.scale_metrics(synth, real, q95_pos=2.0)
    assert m["std_ratio_gen_over_real"] == pytest.approx(2.0, rel=1e-6)
    assert m["mean_bias_m"] == pytest.approx(0.5, rel=1e-2)
    # peak ratio absorbs the additive bias: (2*peak + 0.5)/peak
    assert m["peak_mean_ratio"] == pytest.approx(
        2.0 + 0.5 / real.max(axis=1).mean(), rel=1e-6)
    assert m["tail_exceed_ratio_gen_over_real"] > 1.0
    # a near-1.0 peak ratio with a 2x std must be distinguishable
    synth2 = rng.normal(size=(2000, 72))
    m2 = p3.scale_metrics(synth2, real, q95_pos=2.0)
    assert "note" in m2  # separate diagnostics, no single-ratio verdict


def test_corrected_json_separates_historical_results():
    """Historical 100% P3 artifacts must be preserved under explicit
    *_100pct_historical filenames; corrected files carry the new name."""
    hist_json = ROOT / "data" / "results" / \
        "p3_seed_robustness_100pct_historical.json"
    hist_csv = ROOT / "data" / "results" / \
        "p3_seed_robustness_100pct_historical.csv"
    new_json = ROOT / "data" / "results" / \
        "p3_seed_robustness_25pct_corrected.json"
    assert hist_json.exists() and hist_csv.exists()
    hist = json.loads(hist_json.read_text())
    assert hist["evaluation"].startswith("P3 targeted seed/mechanism")
    assert new_json.exists()
    corrected = json.loads(new_json.read_text())
    assert corrected["provenance"]["p2_generator_seed_audit"][
        "finding"].startswith("P2 consumed ONLY generator seed 42")
    assert corrected["generator_seeds_used"] == [42, 2, 3, 5]
