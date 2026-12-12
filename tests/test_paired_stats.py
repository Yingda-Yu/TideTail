"""Regression tests for paired event-level significance helpers.

Locks the bootstrap p-value fix: the Monte-Carlo denominator must use a
count of hits, not a proportion, and a CI that includes zero must not
produce a tiny p-value.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from paired_significance_test import paired_bootstrap, paired_randomization


def test_bootstrap_p_consistent_with_ci():
    rng = np.random.default_rng(0)
    diffs = rng.normal(0.2, 1.0, 15)
    boot = paired_bootstrap(diffs, 4000, 42)
    perm = paired_randomization(diffs, 4000, 42)
    assert boot["ci95_low"] < 0 < boot["ci95_high"]
    assert boot["ci_excludes_zero"] is False
    assert boot["p_value"] > 0.05
    assert perm["p_value"] > 0.05


def test_bootstrap_detects_clear_effect():
    rng = np.random.default_rng(1)
    diffs = rng.normal(-1.0, 0.2, 20)
    boot = paired_bootstrap(diffs, 4000, 7)
    assert boot["ci95_high"] < 0
    assert boot["ci_excludes_zero"] is True
    assert boot["p_value"] < 0.01


def test_bootstrap_p_never_zero():
    diffs = np.array([-1.0] * 10)
    boot = paired_bootstrap(diffs, 2000, 3)
    assert boot["p_value"] > 0
    assert boot["p_value"] <= 1.0


def test_identical_predictions_have_no_tail_evidence():
    for fn in (paired_bootstrap, paired_randomization):
        assert fn(np.zeros(5), 20000, 42)["p_value"] == 1


def test_resampling_rejects_invalid_units():
    for fn in (paired_bootstrap, paired_randomization):
        for values in ([], [[1, 2]], [0, np.nan], [0, np.inf], [0, -np.inf]):
            with np.testing.assert_raises(ValueError):
                fn(np.array(values), 100, 42)


def test_bootstrap_zero_mass_counts_in_both_tails():
    x = np.array([0., 0., 1.])
    rng = np.random.default_rng(42)
    zero = np.count_nonzero(x[rng.integers(0, 3, (500, 3))].mean(axis=1) == 0)
    for sign in (-1, 1):
        assert paired_bootstrap(sign*x, 500, 42)["p_value"] == min(1., 2*(zero+1)/501)


def test_resampling_guards():
    for fn in (paired_bootstrap, paired_randomization):
        for draws in (0, -1, True, 2.5):
            with np.testing.assert_raises(ValueError):
                fn(np.zeros(3), draws, 42)
        with np.testing.assert_raises(ValueError):
            fn(np.ma.array([1., 2.], mask=[True, False]), 10, 42)
        with np.errstate(over="ignore"), np.testing.assert_raises(FloatingPointError):
            fn(np.full(3, np.finfo(float).max), 10, 42)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Direct checks require enabled assertions")
    checks = [fn for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    for check in checks:
        check()
    print(f"{len(checks)} paired-statistics checks passed")
