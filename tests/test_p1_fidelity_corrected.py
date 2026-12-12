"""P1.1 corrected-fidelity helper tests (offline, no checkpoints/GPU)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "p1_fidelity", _ROOT / "scripts" / "p1_fidelity_corrected.py")
p1 = importlib.util.module_from_spec(_SPEC)


def _load_module():
    # heavy module (imports torch + bench chain); loaded once per session
    if not hasattr(_SPEC.loader, "exec_module"):
        pytest.skip("loader unavailable")
    import sys
    if "p1_fidelity" not in sys.modules:
        _SPEC.loader.exec_module(p1)
        sys.modules["p1_fidelity"] = p1
    return p1


class TestNearestNeighborEquivalence:
    """The gemv rewrite must equal the naive broadcast implementation."""

    def test_matches_naive_broadcast(self):
        from tidetail.quality import nearest_neighbor_distance
        rng = np.random.default_rng(7)
        gen = rng.normal(size=(11, 72)).astype(np.float64)
        train = rng.normal(size=(137, 72)).astype(np.float64)
        fast = nearest_neighbor_distance(gen, train)
        scale = train.std(axis=0).mean().clip(min=1e-6)
        naive = float(np.mean([
            np.linalg.norm(train - g, axis=1).min()
            / (scale * np.sqrt(72)) for g in gen]))
        assert fast == pytest.approx(naive, abs=1e-10)

    def test_empty_inputs_nan(self):
        from tidetail.quality import nearest_neighbor_distance
        assert np.isnan(nearest_neighbor_distance(
            np.zeros((0, 72)), np.ones((5, 72))))
        assert np.isnan(nearest_neighbor_distance(
            np.ones((5, 72)), np.zeros((0, 72))))


class TestEventMapping:
    def test_origin_in_span_maps_one_event(self):
        mod = _load_module()
        events = [
            {"event_id": "2024-001",
             "start": pd.Timestamp("2024-03-01 00:00"),
             "end": pd.Timestamp("2024-03-05 00:00"),
             "peak_time": pd.Timestamp("2024-03-03 00:00"),
             "peak_residual_m": 0.7},
            {"event_id": "2024-002",
             "start": pd.Timestamp("2024-04-10 00:00"),
             "end": pd.Timestamp("2024-04-12 00:00"),
             "peak_time": pd.Timestamp("2024-04-11 00:00"),
             "peak_residual_m": 0.5},
        ]
        ts = pd.DatetimeIndex([
            "2024-03-02 12:00",   # inside event 1
            "2024-03-05 00:00",   # inclusive end of event 1
            "2024-03-05 01:00",   # outside -> background
            "2024-04-11 06:00",   # inside event 2
        ])
        mapped = mod.map_windows_to_events(ts, events)
        assert mapped == ["2024-001", "2024-001", None, "2024-002"]

    def test_representative_window_is_peak_per_event(self):
        mod = _load_module()
        peaks = np.array([0.2, 0.9, 0.5, 0.8])
        windows = [0, 1, 2, 3]
        pos_of_window = {w: i for i, w in enumerate(windows)}
        ev = {0: "E1", 1: "E1", 2: "E2", 3: "E2"}
        reps, stats = mod.event_representative_positions(
            pos_of_window, windows, ev, peaks)
        assert stats["n_events"] == 2
        assert stats["n_windows_with_event"] == 4
        # window 1 (peak 0.9) for E1, window 3 (peak 0.8) for E2
        assert reps == [1, 3]

    def test_small_n_flag_threshold(self):
        assert p1.EVENT_LEVEL_MIN_N == 10


class TestSeasonLabel:
    def test_northern_and_southern(self):
        mod = _load_module()
        # ny_bight: January = winter
        assert mod.season_label("ny_bight", 1) == "winter"
        assert mod.season_label("ny_bight", 7) == "summer"
        # southeast_australia: January = austral summer
        assert mod.season_label("southeast_australia", 1) == "summer"
        assert mod.season_label("southeast_australia", 7) == "winter"
