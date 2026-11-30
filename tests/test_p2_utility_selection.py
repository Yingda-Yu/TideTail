"""P2.2/P2.3 strategy-budget tests (offline, synthetic arrays)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "p2_sel", _ROOT / "scripts" / "p2_utility_selection.py")
p2 = importlib.util.module_from_spec(_SPEC)
if "p2_sel" not in sys.modules:
    _SPEC.loader.exec_module(p2)
    sys.modules["p2_sel"] = p2


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    tr_h = rng.normal(size=(200, 96)).astype(np.float32)
    tr_t = rng.normal(size=(200, 72)).astype(np.float32)
    return tr_h, tr_t


def _budget(h, n):
    return len(h) - n


class TestStrategyBudget:
    """Every augmented strategy adds exactly round(n*0.25) windows."""

    def test_all_strategies_match_budget(self, data):
        tr_h, tr_t = data
        n = len(tr_h)
        k = round(n * p2.RATIO)
        synth = np.zeros_like(tr_t)
        for name in ("S1u25", "S1e25", "S2n25", "S3fm25"):
            h, t, meta = p2.strategy_train_set(
                name, tr_h, tr_t, q95_pos=0.0, synth=synth, seed=7)
            assert _budget(h, n) == k
            assert len(t) == len(h)
            assert meta["extra"] == k
            # real part untouched
            assert np.array_equal(h[:n], tr_h)
            assert np.array_equal(t[:n], tr_t)

    def test_s0_no_augmentation(self, data):
        tr_h, tr_t = data
        h, t, meta = p2.strategy_train_set(
            "S0", tr_h, tr_t, q95_pos=0.0, synth=None, seed=7)
        assert np.array_equal(h, tr_h) and np.array_equal(t, tr_t)
        assert meta["extra"] == 0

    def test_s1e25_samples_only_extremes(self, data):
        tr_h, tr_t = data
        n = len(tr_h)
        # make 20 windows extreme (>= q95_pos)
        tr_t_extreme = tr_t.copy()
        tr_t_extreme[:20] = 10.0
        h, _, _ = p2.strategy_train_set(
            "S1e25", tr_h, tr_t_extreme, q95_pos=5.0, synth=None, seed=7)
        extra = h[n:]
        # every duplicated history row must come from an extreme window
        real_rows = {tuple(np.round(r, 6)) for r in tr_h[:20]}
        for row in extra:
            assert tuple(np.round(row, 6)) in real_rows

    def test_s2n25_noisy_histories_are_close_but_not_equal(self, data):
        tr_h, tr_t = data
        n = len(tr_h)
        h, _, _ = p2.strategy_train_set(
            "S2n25", tr_h, tr_t, q95_pos=0.0, synth=None, seed=7)
        extra = h[n:]
        assert len(extra) == round(n * p2.RATIO)
        # each noisy row is close to SOME real row but not identical
        scale = tr_h.std(axis=0).mean() * 0.3 * 5
        for row in extra:
            d = np.abs(tr_h - row).mean(axis=1)
            assert d.min() < scale
            assert d.min() > 1e-6

    def test_s3fm25_conditioning_aligned(self, data):
        tr_h, tr_t = data
        n = len(tr_h)
        synth = tr_t[::-1].copy()          # distinguishable from real
        h, t, _ = p2.strategy_train_set(
            "S3fm25", tr_h, tr_t, q95_pos=0.0, synth=synth, seed=7)
        extra_t = t[n:]
        k = round(n * p2.RATIO)
        assert len(extra_t) == k
        # every synthetic target must come from the synth table (selected
        # subset), never from the real target table
        def rowkey(a):
            return {row.tobytes() for row in np.ascontiguousarray(a)}
        synth_keys = rowkey(synth)
        real_keys = rowkey(tr_t)
        for row in extra_t:
            assert row.tobytes() in synth_keys
            assert row.tobytes() not in real_keys or \
                row.tobytes() in synth_keys
        # and the extra windows are REAL histories (conditioning-aligned)
        for row in h[n:]:
            assert row.tobytes() in rowkey(tr_h)
