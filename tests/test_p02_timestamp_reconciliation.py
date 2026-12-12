"""Science-Upgrade P0.2 regression tests — P2 timestamp-index defect.

The Wave 3.0 revised fidelity benchmark passed ``np.arange(n_test)`` (test
array ordinals) to ``build_strata``/``load_test_timestamps``, silently
mapping 2024 test windows onto 2015 timestamps (constant +78,904 h offset
for contiguous splits; a drifting offset across the 9 index gaps of
thames_north_sea). These tests pin the corrected contract:

* window-start lookups must use ACTUAL timeline row indices;
* temporal separation must use actual elapsed hours (gaps matter);
* extreme declustering must be applied ACROSS seasons (same-storm windows
  straddling a season boundary can never both enter all_extreme);
* background selection must enforce the documented >=72 h separation over
  actual elapsed time;
* local (southern-hemisphere) season labels stay correct.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def _load_rev():
    spec = importlib.util.spec_from_file_location(
        "wave28_gen_bench_revised_eval",
        ROOT / "scripts" / "wave28_gen_bench_revised_eval.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


rev = _load_rev()


def _hourly_ts(start: str, n: int) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="h", tz="UTC")


def _write_region(tmp_path: Path, region: str, ts: pd.DatetimeIndex):
    base = tmp_path / region
    base.mkdir(parents=True)
    n = len(ts)
    pd.DataFrame({"timestamp_utc": ts.strftime("%Y-%m-%d %H:%M:%S"),
                  "water_level_m": np.zeros(n)}).to_csv(
        base / "target_timeline_v1.csv", index=False)
    pd.DataFrame({"timestamp_utc": ts.strftime("%Y-%m-%d %H:%M:%S"),
                  "tide_level_m": np.zeros(n)}).to_csv(
        base / "tide_timeline_v1.csv", index=False)
    return base


# ---------------------------------------------------------------------------
# 1. Nonzero test offsets: ordinal != timeline index
# ---------------------------------------------------------------------------

def test_loader_returns_actual_rows_not_ordinals(tmp_path, monkeypatch):
    """A test split starting at timeline row 78,904 (the real 2024 offset)
    must resolve to 2024 timestamps when given the actual rows, and the
    pre-P0.2 ordinal lookup must produce a DIFFERENT (wrong) year."""
    ts = _hourly_ts("2015-01-01", 87672)
    _write_region(tmp_path, "ny_bight", ts)
    monkeypatch.setattr(rev.bench, "DATA_ROOT", tmp_path)
    n_test = 8601
    actual_rows = np.arange(78904, 78904 + n_test)
    correct = rev.load_test_timestamps("ny_bight", actual_rows)
    assert correct[0] == pd.Timestamp("2024-01-01 16:00:00")
    assert correct[-1].year == 2024
    # the defective ordinal lookup lands in 2015 — documented for contrast
    defective = rev.load_test_timestamps("ny_bight", np.arange(n_test))
    assert defective[0].year == 2015


def test_loader_rejects_out_of_range_indices(tmp_path, monkeypatch):
    ts = _hourly_ts("2015-01-01", 100)
    _write_region(tmp_path, "ny_bight", ts)
    monkeypatch.setattr(rev.bench, "DATA_ROOT", tmp_path)
    with pytest.raises(IndexError):
        rev.load_test_timestamps("ny_bight", np.array([150]))


# ---------------------------------------------------------------------------
# 2. Irregular test indices / missing-data gaps: actual elapsed hours
# ---------------------------------------------------------------------------

def test_separation_uses_actual_elapsed_hours():
    """Two windows 100 ordinals apart are 300 actual hours apart when a
    200-row gap (missing data) sits between them; the 168 h declustering
    must judge them separable in ACTUAL time."""
    start_h = np.array([0.0, 100.0, 300.0, 400.0])   # gap 100->300
    order = np.array([0, 1, 2, 3])
    chosen = rev._enforce_separation(order, start_h, 168)
    # 0,100 conflict (100 h apart) -> keep 0, drop 1; 300 ok (300 h from 0);
    # 400 dropped (100 h from 300, two-sided rule)
    assert chosen == [0, 2]


def test_ordinal_separation_would_wrongly_reject():
    """Mirror case: under ordinal indexing the same pair looks 100 h apart
    and would be wrongly declustered. Guard the fixed semantics: with
    actual hours the pair (100, 300) both survive."""
    start_h_actual = np.array([100.0, 300.0])
    order = np.array([0, 1])
    chosen = rev._enforce_separation(order, start_h_actual, 168)
    assert chosen == [0, 1]


# ---------------------------------------------------------------------------
# 3. Southern hemisphere + year boundaries: local season labels
# ---------------------------------------------------------------------------

def test_southern_hemisphere_local_labels():
    assert rev.local_season_label("southeast_australia", "DJF") == "summer"
    assert rev.local_season_label("southeast_australia", "JJA") == "winter"
    assert rev.local_season_label("ny_bight", "DJF") == "winter"
    assert rev.local_season_label("ny_bight", "JJA") == "summer"


def test_year_boundary_window_season(tmp_path, monkeypatch):
    """A window starting 2015-12-31 23:00 (northern winter) and one at
    2016-01-01 01:00 (also winter) — year boundary must not change the
    DJF label; an October window is autumn."""
    ts = _hourly_ts("2015-01-01", 8800)
    _write_region(tmp_path, "ny_bight", ts)
    monkeypatch.setattr(rev.bench, "DATA_ROOT", tmp_path)
    rows = np.array([
        int(np.where(ts == pd.Timestamp("2015-12-31 23:00", tz="UTC"))[0][0]),
        int(np.where(ts == pd.Timestamp("2016-01-01 01:00", tz="UTC"))[0][0]),
        int(np.where(ts == pd.Timestamp("2015-10-15 05:00", tz="UTC"))[0][0]),
    ])
    got = rev.load_test_timestamps("ny_bight", rows)
    assert [t.month for t in got] == [12, 1, 10]
    assert got[0].year == 2015 and got[1].year == 2016


# ---------------------------------------------------------------------------
# 4. Same-storm windows / events crossing a seasonal boundary
# ---------------------------------------------------------------------------

def _synthetic_strata_region(tmp_path, monkeypatch, region, ts,
                             test_rows, peaks):
    """Monkeypatched build_strata over synthetic peaks."""
    _write_region(tmp_path, region, ts)
    monkeypatch.setattr(rev.bench, "DATA_ROOT", tmp_path)
    n = len(test_rows)
    test_t = np.full((n, 72), 0.1, dtype=np.float32)
    for pos, pk in peaks.items():
        test_t[pos, :] = pk
    return rev.build_strata(region, np.asarray(test_rows), test_t)


def _storm_peaks(n: int, storm_pos: list[int],
                 storm_vals: list[float]) -> dict[int, float]:
    """Peak layout with 212 elevated 3.0 windows (>5% of n) so the q95
    threshold lands inside the elevated cluster; the storm pair overrides
    two positions with higher peaks. Declustering then keeps the highest
    storm member and drops its 48 h-later companion."""
    peaks = {int(p): 3.0 for p in np.linspace(0, n - 1, 212)}
    for sp, sv in zip(storm_pos, storm_vals):
        peaks[int(sp)] = sv
    return peaks


def test_same_storm_cross_season_pair_deduplicated(tmp_path, monkeypatch):
    """A storm with q95 windows on Aug 31 12:00 (summer) and Sep 2 12:00
    (autumn) — 48 h apart — must yield at most ONE of them in all_extreme
    under the corrected cross-season declustering (the pre-P0.2 per-season
    rule selected both)."""
    ts = _hourly_ts("2015-01-01", 8760)
    row_aug31 = int(np.where(ts == pd.Timestamp(
        "2015-08-31 12:00", tz="UTC"))[0][0])
    pos_aug31, pos_sep2 = 3900, 3948
    test_rows = np.arange(row_aug31 - pos_aug31,
                          row_aug31 - pos_aug31 + 4200)
    peaks = _storm_peaks(4200, [pos_aug31, pos_sep2], [5.0, 4.0])
    strata = _synthetic_strata_region(tmp_path, monkeypatch, "ny_bight",
                                      ts, test_rows, peaks)
    ex = strata["all_extreme"]
    assert not (pos_aug31 in ex and pos_sep2 in ex), \
        "same-storm windows straddling a season boundary both selected"
    starts = np.asarray(test_rows)[ex]
    hours = (starts - starts[0]).astype(float)
    assert all(abs(hours[a] - hours[b]) >= 168
               for a in range(len(ex)) for b in range(a + 1, len(ex)))
    assert pos_aug31 in strata["summer_extreme"]
    assert pos_sep2 not in strata.get("autumn_extreme", [])


def test_same_season_storm_pair_deduplicated(tmp_path, monkeypatch):
    """Two q95 windows 48 h apart within ONE season: only one selected."""
    ts = _hourly_ts("2015-01-01", 8760)
    row_jun = int(np.where(ts == pd.Timestamp(
        "2015-06-01 00:00", tz="UTC"))[0][0])
    pos_a, pos_b = 216, 264             # Jun 10 and Jun 12 (both summer)
    test_rows = np.arange(row_jun, row_jun + 4200)
    peaks = _storm_peaks(4200, [pos_a, pos_b], [5.0, 4.0])
    strata = _synthetic_strata_region(tmp_path, monkeypatch, "ny_bight",
                                      ts, test_rows, peaks)
    ex = strata["all_extreme"]
    assert pos_a in ex and pos_b not in ex
    assert pos_a in strata["summer_extreme"]


# ---------------------------------------------------------------------------
# 5. Background separation enforced over actual elapsed hours
# ---------------------------------------------------------------------------

def test_background_separation_enforced():
    pool = np.arange(300)                    # hourly origins 0..299
    start_h = np.arange(300).astype(float)
    kept = rev._select_background(pool, start_h, 40, 72)
    # a 300 h span admits at most ceil(300/72) = 5 windows at >=72 h
    assert 4 <= len(kept) <= 5
    h = start_h[kept]
    assert all(abs(h[a] - h[b]) >= 72
               for a in range(len(h)) for b in range(a + 1, len(h)))


def test_background_empty_pool():
    assert rev._select_background(np.array([], dtype=int),
                                  np.array([]), 40, 72) == []


# ---------------------------------------------------------------------------
# 6. Call-site guard: build_strata must receive actual indices
# ---------------------------------------------------------------------------

def test_revised_eval_call_site_uses_actual_indices():
    src = (ROOT / "scripts" / "wave28_gen_bench_revised_eval.py") \
        .read_text()
    assert 'build_strata(region, data["test_start_indices"]' in src
    assert "build_strata(region, np.arange(n_test)" not in src


def test_load_region_exposes_real_start_indices(tmp_path, monkeypatch):
    """load_region must return test_start_indices distinct from arange and
    aligned with the windows it builds."""
    bench_spec = importlib.util.spec_from_file_location(
        "wave28_gen_benchmark_reg",
        ROOT / "scripts" / "wave28_gen_benchmark.py")
    bench_mod = importlib.util.module_from_spec(bench_spec)
    sys.modules[bench_spec.name] = bench_mod
    try:
        bench_spec.loader.exec_module(bench_mod)
    except Exception as exc:  # noqa: BLE001 - heavy optional deps
        pytest.skip(f"wave28_gen_benchmark import failed: {exc}")
    ts = _hourly_ts("2015-01-01", 600)
    base = tmp_path / "ny_bight"
    base.mkdir()
    pd.DataFrame({"timestamp_utc": ts.strftime("%Y-%m-%d %H:%M:%S"),
                  "water_level_m": np.random.default_rng(0).normal(
                      0, 0.1, 600)}).to_csv(
        base / "target_timeline_v1.csv", index=False)
    pd.DataFrame({"timestamp_utc": ts.strftime("%Y-%m-%d %H:%M:%S"),
                  "tide_level_m": np.zeros(600)}).to_csv(
        base / "tide_timeline_v1.csv", index=False)
    wi_rows = {"train_start_indices": np.arange(0, 200),
               "validation_start_indices": np.arange(210, 220),
               "test_start_indices": np.arange(230, 240),
               "all_timestamps_ns": ts.asi8,
               "input_len": 96, "horizon": 72, "window_length": 168}
    np.savez(base / "window_index_v1.npz", **wi_rows)
    monkeypatch.setattr(bench_mod, "DATA_ROOT", tmp_path)
    data = bench_mod.load_region("ny_bight")
    assert (data["test_start_indices"] == np.arange(230, 240)).all()
    assert len(data["test_res_t"]) == 10
    assert "test_start_indices" in data and "timestamps_utc" in data
