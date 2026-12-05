"""Science-Upgrade P0.3 regression tests — fidelity metric semantics.

Confirmed defects fixed here:
* ``eval_stratum`` peak-duration flattened (windows x horizon) before
  counting contiguous excursions, silently merging excursions across
  window boundaries. Excursions must now be computed independently
  within each window (real) and per draw trajectory (gen).
* ``_has_full_metrics`` validated only ``FULL_METRIC_KEYS[0]``
  (mean_bias), treating strata missing other required fields as
  complete.
* strata with <2 windows must be reported NOT_EVALUATED, never scored.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def _load_rev():
    spec = importlib.util.spec_from_file_location(
        "wave28_gen_bench_revised_eval_p03",
        ROOT / "scripts" / "wave28_gen_bench_revised_eval.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


rev = _load_rev()


def _stratum_scenario():
    """2 windows x 72 h; each window has one 4-step excursion above the
    q95 threshold, with the window-0 excursion touching the window's END
    and the window-1 excursion its START. Flattened counting would merge
    them into one 8-step excursion; per-window counting gives 4."""
    real = np.full((2, 72), 0.1)
    real[0, 68:72] = 1.0     # excursion touching window boundary
    real[1, 0:4] = 1.0       # excursion touching window boundary
    gen = np.stack([real.copy(), real.copy()])   # 2 identical draws
    return real, gen


def test_peak_duration_excursions_not_merged_across_windows():
    real, gen = _stratum_scenario()
    report = {"train_res_t": np.random.default_rng(0).normal(
        0, 0.1, (8, 72))}
    out = rev.eval_stratum(report, real, gen, [0, 1])
    assert out["peak_duration_real_h"] == 4.0, \
        "real excursions must be counted per window (4,4), not merged (8)"
    assert out["peak_duration_gen_h"] == 4.0
    assert out["peak_duration_ratio"] == 1.0
    # ensemble-mean trace semantics kept separate (flattened -> 8)
    assert out["peak_duration_ensemble_mean_ratio"] == 2.0


def test_stratum_semantics_metadata_present():
    real, gen = _stratum_scenario()
    report = {"train_res_t": np.random.default_rng(0).normal(
        0, 0.1, (8, 72))}
    out = rev.eval_stratum(report, real, gen, [0, 1])
    assert out["draws_pooled"] is True, \
        "stratum must disclose that generator draws are pooled (not " \
        "independent events)"


def test_thin_stratum_not_evaluated():
    real, gen = _stratum_scenario()
    report = {"train_res_t": np.zeros((4, 72))}
    out = rev.eval_stratum(report, real, gen, [0])
    assert out["status"] == "NOT_EVALUATED"
    assert out["n_windows"] == 1


def test_has_full_metrics_checks_every_required_field():
    complete = {"mean_bias": 0.0, "autocorr_rmse": 0.0,
                "psd_deviation": 0.0, "peak_ks_stat": 0.0,
                "peak_timing_mae_h": 0.0, "peak_duration_ratio": 1.0,
                "exact_dup_ratio": 0.0, "status": "INCONCLUSIVE"}
    assert rev._has_full_metrics({"strata": {"a": complete}}) is True
    # drop a NON-first required field (psd_deviation): must now fail
    incomplete = {k: v for k, v in complete.items() if k != "psd_deviation"}
    assert rev._has_full_metrics({"strata": {"a": incomplete}}) is False
    # drop the first field too — obviously fails
    worse = {k: v for k, v in incomplete.items() if k != "mean_bias"}
    assert rev._has_full_metrics({"strata": {"a": worse}}) is False
    # NOT_EVALUATED strata are exempt
    thin = {"status": "NOT_EVALUATED", "n_windows": 1}
    assert rev._has_full_metrics(
        {"strata": {"a": thin, "b": complete}}) is True


def test_ks_nonsignificance_is_not_equivalence_gate():
    """Documenting the mandate rule in test form: the gate may ACCEPT a
    cell whose peak KS is non-significant, but the report must not carry
    any equivalence semantics — ACCEPTED means 'no gate failure', and
    the KS p-value is stored for separate interpretation."""
    real, gen = _stratum_scenario()
    report = {"train_res_t": np.random.default_rng(0).normal(
        0, 0.1, (8, 72))}
    out = rev.eval_stratum(report, real, gen, [0, 1])
    assert out["status"] in ("ACCEPTED", "INCONCLUSIVE", "REJECTED")
    assert "peak_ks_pvalue" in out
    assert not any("equivalen" in str(k).lower() for k in out)
