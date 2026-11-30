"""Science-Upgrade P0.4 regression tests — event-definition contract.

Pins the audited semantics of the main prediction task's event machinery:
* ``build_expanded_splits``: strict-containment windows, NaN exclusion,
  and the 168 h full-support embargo between partitions;
* ``pot_units``: origin-in-cluster assignment with year-unique labels
  (no cross-year label collisions; unmatched origins are background);
* ``event_level_mae``: unit-level averaging (overlapping windows of the
  same event are one unit, never independent observations).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


w27e = _load("w27e_p04", "scripts/wave27_expanded_eval.py")
w28 = _load("w28_p04", "scripts/wave28_physics_fm.py")


def _synthetic_series(years: int = 10) -> tuple[pd.DatetimeIndex, np.ndarray]:
    ts = pd.date_range("2015-01-01", periods=87600 * years // 10 + 100,
                       freq="h", tz="UTC")
    ts = ts[(ts.year < 2015 + years)]
    rng = np.random.default_rng(0)
    series = rng.normal(0, 0.1, len(ts)).astype(np.float32)
    return pd.DatetimeIndex(ts), series


def test_expanded_splits_boundary_embargo():
    ts, series = _synthetic_series(10)
    spl = w27e.build_expanded_splits(ts, series)
    b = spl["boundary"]
    assert b["train_val_gap_ok"] and b["val_test_gap_ok"]
    # full-support embargo: last train target END row strictly before the
    # first val history start row (span = 96 + 72 = 168)
    assert b["train_last_target_end"] < b["val_first_history_start"]
    assert b["val_last_target_end"] < b["test_first_history_start"]
    # strict containment: no NaN windows when the series is clean
    assert spl["test_nan_windows_excluded"] == 0


def test_expanded_splits_nan_window_exclusion():
    ts, series = _synthetic_series(10)
    # punch a NaN hole inside a contiguous run of test windows
    t0 = ts.searchsorted(pd.Timestamp("2023-06-01", tz="UTC"))
    series[t0 + 50:t0 + 60] = np.nan
    spl = w27e.build_expanded_splits(ts, series)
    assert spl["test_nan_windows_excluded"] >= 10
    assert np.isfinite(spl["test_h"]).all() and np.isfinite(spl["test_t"]).all()


def _decl_stub(tmp_path, monkeypatch, clusters_by_year):
    decl = {"ny_bight": {"pot_clusters": clusters_by_year}}
    path = tmp_path / "multiyear_declustering.json"
    path.write_text(__import__("json").dumps(decl))
    monkeypatch.setattr(w27e, "DECLUSTERING", path)


def test_pot_units_year_unique_labels(tmp_path, monkeypatch):
    """The same cluster_id in two different years must yield two distinct
    unit labels (regression for the naive event_id convention)."""
    _decl_stub(tmp_path, monkeypatch, {
        "2022": [{"cluster_id": 0, "start": "2022-01-05 00:00:00+00:00",
                  "end": "2022-01-06 00:00:00+00:00"}],
        "2023": [{"cluster_id": 0, "start": "2023-01-05 00:00:00+00:00",
                  "end": "2023-01-06 00:00:00+00:00"}],
    })
    origins = pd.DatetimeIndex(pd.to_datetime(
        ["2022-01-05 06:00:00+00:00", "2023-01-05 06:00:00+00:00"]))
    units = w27e.pot_units("ny_bight", origins)
    assert units[0] != units[1]
    assert units[0] != -999 and units[1] != -999


def test_pot_units_origin_in_cluster_span_only(tmp_path, monkeypatch):
    """Origins strictly inside [cluster.start, cluster.end] are event
    windows; earlier/later origins are background (-999)."""
    _decl_stub(tmp_path, monkeypatch, {
        "2022": [{"cluster_id": 3, "start": "2022-02-10 00:00:00+00:00",
                  "end": "2022-02-11 00:00:00+00:00"}],
    })
    origins = pd.DatetimeIndex(pd.to_datetime([
        "2022-02-09 23:00:00+00:00",   # before cluster
        "2022-02-10 05:00:00+00:00",   # inside
        "2022-02-11 00:00:00+00:00",   # inclusive end
        "2022-02-11 01:00:00+00:00",   # after cluster
    ]))
    units = w27e.pot_units("ny_bight", origins)
    assert units[0] == -999
    assert units[1] == -(2022 * 1000 + 3 + 1)
    assert units[2] == -(2022 * 1000 + 3 + 1)
    assert units[3] == -999


def test_event_level_mae_unit_grouping():
    """Overlapping windows of one event are averaged into a single unit;
    the unit-level result must not change when a unit is split into more
    windows with the same mean error."""
    truth = np.full((6, 4), 1.0)
    # unit A: 2 windows with per-window errors 2 and 0 -> unit MAE 1
    # unit B: 1 window with error 1 -> unit MAE 1
    ids = np.array([-2022001, -2022001, -2022002, -999, -999, -999])
    pred = truth[None].copy()
    pred[0, 0] = 3.0   # |3-1| = 2
    pred[0, 1] = 1.0   # |1-1| = 0
    pred[0, 2] = 2.0   # |2-1| = 1
    pred[0, 3] = 0.0   # background, ignored for extreme units
    out = w28.event_level_mae(pred, truth, ids)
    assert out["n_extreme_units"] == 2
    assert np.allclose(out["per_unit_mae"], [1.0, 1.0])
    assert out["extreme_unit_mae"] == 1.0


def test_event_level_mae_background_never_counted():
    truth = np.full((3, 4), 1.0)
    ids = np.array([-999, -999, -999])
    pred = (truth + 5.0)[None]        # huge error everywhere
    out = w28.event_level_mae(pred, truth, ids)
    assert out["n_extreme_units"] == 0
    # P0-residual 1.3: zero eligible units -> NOT_EVALUATED with null MAE,
    # never 0.0 (which could be read as a zero-error forecast)
    assert out["status"] == "NOT_EVALUATED"
    assert out["extreme_unit_mae"] is None
    assert out["per_unit_mae"] == []
    # and arithmetic on the null MAE fails loudly rather than silently
    try:
        _ = out["extreme_unit_mae"] - 0.0
        raise AssertionError("None arithmetic did not raise")
    except TypeError:
        pass


def test_event_level_mae_evaluated_status_present():
    truth = np.full((3, 4), 1.0)
    ids = np.array([-2022001, -2022001, -999])
    pred = truth[None].copy()
    out = w28.event_level_mae(pred, truth, ids)
    assert out["status"] == "EVALUATED"
    assert out["extreme_unit_mae"] is not None
