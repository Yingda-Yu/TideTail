"""P1.2 endpoint-evaluation helper tests (offline, synthetic arrays)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "p1_endpoints", _ROOT / "scripts" / "p1_forecast_endpoints.py")
p1 = importlib.util.module_from_spec(_SPEC)
if "p1_endpoints" not in sys.modules:
    _SPEC.loader.exec_module(p1)
    sys.modules["p1_endpoints"] = p1


def _st(n=40):
    rng = np.random.default_rng(0)
    mapping = np.full(n, -999, dtype=np.int64)
    mapping[10:20] = -2          # unit -2
    mapping[20:30] = -3          # unit -3
    elig = {
        "EP-0_with_cluster": {"mask": mapping != -999,
                              "unit": mapping.copy()},
        "EP-1A": {"mask": np.arange(n) < 5, "unit": np.full(n, -2)},
        "EP-1B": {"mask": np.arange(n) < 8, "unit": np.full(n, -2)},
        "EP-2": {"mask": np.zeros(n, dtype=bool), "unit": mapping.copy()},
        "EP-3": {"mask": np.ones(n, dtype=bool), "unit": mapping.copy()},
    }
    return {"elig_origin": elig, "cluster_of": {-2: object(), -3: object()},
            "ep5_threshold_train_q95_m": 10.0}, rng


class TestUnitMae:
    def test_zero_eligible_returns_not_evaluated_with_null_mae(self):
        err = np.zeros((40, 72))
        res = p1._unit_mae(err, np.zeros(40, dtype=bool),
                           np.full(40, -999), {-2: object()})
        assert res["status"] == "NOT_EVALUATED"
        assert res["unit_mae_m"] is None
        assert res["n_units"] == 0
        assert res["unit_mae_m"] != 0.0

    def test_unit_grouping_overlapping_windows_averaged(self):
        rng = np.random.default_rng(1)
        obs = rng.normal(size=(40, 72))
        pred = obs + 0.5            # constant |err| mean = 0.5 per window
        mapping = np.full(40, -999, dtype=np.int64)
        mapping[10:20] = -2
        mapping[20:30] = -3
        mask = mapping != -999
        res = p1._unit_mae(pred - obs, mask, mapping, {-2: 1, -3: 1})
        assert res["status"] == "EVALUATED"
        assert res["n_units"] == 2
        assert res["unit_mae_m"] == pytest.approx(0.5, abs=1e-6)
        assert res["coverage"] == pytest.approx(2 / 2)


class TestPairedComparison:
    def test_identical_predictions_zero_delta(self):
        st, rng = _st()
        obs = rng.normal(size=(40, 72))
        pred = obs + 0.1
        elig = st["elig_origin"]
        c = p1.paired_comparison(st, pred, pred.copy(), obs,
                                 np.full(40, -999), elig, "EP-1A",
                                 rng_seed=3)
        assert c["status"] == "EVALUATED"
        assert c["delta_m"] == pytest.approx(0.0, abs=1e-12)

    def test_harm_and_help_direction_and_ci(self):
        st, rng = _st()
        obs = rng.normal(size=(40, 72))
        a0 = obs + 0.05
        worse = obs + 0.30         # strictly larger error -> B - A > 0
        elig = st["elig_origin"]
        c = p1.paired_comparison(st, a0, worse, obs, np.full(40, -999),
                                 elig, "EP-1A", rng_seed=4)
        assert c["delta_m"] > 0
        assert c["ci95_low_m"] > 0

    def test_zero_eligible_not_evaluated(self):
        st, _ = _st()
        empty = {"EP-1A": {"mask": np.zeros(40, dtype=bool),
                           "unit": np.full(40, -999)}}
        c = p1.paired_comparison(st, np.zeros((40, 72)),
                                 np.zeros((40, 72)), np.zeros((40, 72)),
                                 np.full(40, -999), empty, "EP-1A",
                                 rng_seed=5)
        assert c["status"] == "NOT_EVALUATED"

    def test_ep3_window_level_descriptive(self):
        st, rng = _st()
        obs = rng.normal(size=(40, 72))
        a0 = obs + 0.1
        aug = obs + 0.2
        c = p1.paired_comparison(st, a0, aug, obs, np.full(40, -999),
                                 st["elig_origin"], "EP-3", rng_seed=6)
        assert c["status"] == "EVALUATED"
        assert c["delta_m"] == pytest.approx(0.1, abs=1e-6)
        assert "descriptive" in c["caveat"]


class TestEp5Semantics:
    def test_positive_exceedance_direction_aware(self):
        st, _ = _st()
        st["ep5_threshold_train_q95_m"] = 0.5   # local, synthetic scale
        n = 40
        obs = np.full((n, 72), 0.1)
        obs[0, :] = 1.0             # observed exceedance (positive)
        obs[1, :] = -1.0            # |.| large but NOT an exceedance
        pred = np.full((n, 72), 0.1)
        pred[0, :] = 0.9            # true positive
        pred[2, :] = 1.0            # false positive
        blk = p1.endpoint_block(st, pred, obs, np.full(n, -999),
                                st["elig_origin"], st["cluster_of"])
        ep5 = blk["EP-5_exceedance_detection"]
        assert ep5["true_positive"] == 1
        assert ep5["false_positive"] == 1
        assert ep5["false_negative"] == 0
        assert ep5["precision"] == pytest.approx(0.5)
        assert ep5["recall"] == pytest.approx(1.0)
