"""Hand-computable unit tests for evaluate.py metrics.

Every test uses small arrays where the expected answer can be obtained with
mental arithmetic. This catches formula bugs (wrong denominator, swapped TP/FP,
etc.) that black-box numerical tests would miss.

All tests run with PYTHONPATH=src python3 -m pytest tests/test_evaluate.py -v
"""
from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import numpy as np
import pytest

from tidetail.evaluate import (
    bootstrap_ci,
    lead_time_metrics,
    mae,
    paired_bootstrap_diff,
    peak_magnitude_error,
    peak_timing_error,
    rmse,
    tail_mae,
    tail_rmse,
    threshold_metrics,
)

# ==========================================================================
# Cell-level scalar metrics
# ==========================================================================


class TestScalarMetrics:
    def test_mae_perfect(self):
        assert mae([1, 2, 3], [1, 2, 3]) == 0.0

    def test_mae_hand(self):
        # |(1-3) + (2-2) + (3-1)| / 3 = (2+0+2)/3 = 4/3
        assert abs(mae([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) - 4 / 3) < 1e-12

    def test_mae_all_nan(self):
        assert np.isnan(mae([np.nan, np.nan], [1, 2]))

    def test_mae_partial_nan(self):
        # y[0]=NaN excluded (not in denominator); y[1]=2, yhat[1]=2 → |2-2| = 0
        assert abs(mae([np.nan, 2.0], [1.0, 2.0]) - 0.0) < 1e-12

    def test_rmse_hand(self):
        # sqrt(((1-3)^2 + (2-2)^2 + (3-1)^2)/3) = sqrt((4+0+4)/3) = sqrt(8/3)
        expected = np.sqrt(8 / 3)
        assert abs(rmse([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) - expected) < 1e-12

    def test_tail_mae_tau_q95(self):
        # y=[1,2,3,4,5], yhat=[0,1,2,3,4], tau=4.5 (tail = y>=4.5 → cell 5)
        # |5-4| = 1
        assert abs(tail_mae([1, 2, 3, 4, 5], [0, 1, 2, 3, 4], train_threshold=4.5) - 1.0) < 1e-12

    def test_tail_rmse_hand(self):
        # same tail as above
        expected = 1.0  # sqrt(|5-4|^2/1)
        assert abs(tail_rmse([1, 2, 3, 4, 5], [0, 1, 2, 3, 4], train_threshold=4.5) - expected) < 1e-12

    def test_tail_empty_returns_nan(self):
        assert np.isnan(tail_mae([1, 2, 3], [0, 0, 0], train_threshold=10.0))


# ==========================================================================
# Threshold metrics — contingency table hand-verifiable
# ==========================================================================


class TestThresholdMetrics:
    """
    Contingency table for tau = 3 on finite cells only:

    y = [0, 1, 4, 5, 2, 4, np.nan]
    ŷ = [0, 0, 4, 2, 4, 5, 1]

    Only first 6 cells (all finite):
      i=0: y=0<3, ŷ=0<3 → TN
      i=1: y=1<3, ŷ=0<3 → TN
      i=2: y=4≥3, ŷ=4≥3 → TP
      i=3: y=5≥3, ŷ=2<3 → FN
      i=4: y=2<3, ŷ=4≥3 → FP
      i=5: y=4≥3, ŷ=5≥3 → TP

    TP=2, FP=1, FN=1, TN=2, N_finite=6
    Precision = 2/(2+1) = 2/3
    Recall    = 2/(2+1) = 2/3
    F1        = 2*0.667*0.667/(0.667+0.667) = 2/3
    FPR       = 1/(1+2) = 1/3
    FAR       = 1/(2+1) = 1/3
    """

    def test_full_contingency(self):
        y = np.array([0.0, 1.0, 4.0, 5.0, 2.0, 4.0, np.nan])
        yhat = np.array([0.0, 0.0, 4.0, 2.0, 4.0, 5.0, 1.0])
        tau = 3.0
        m = threshold_metrics(y, yhat, threshold=tau)
        # Finite cells only (indices 0-5):
        #   i=0: y=0<3, ŷ=0<3 → TN
        #   i=1: y=1<3, ŷ=0<3 → TN
        #   i=2: y=4≥3, ŷ=4≥3 → TP
        #   i=3: y=5≥3, ŷ=2<3 → FN
        #   i=4: y=2<3, ŷ=4≥3 → FP
        #   i=5: y=4≥3, ŷ=5≥3 → TP
        assert m["tp"] == 2.0  # i=2, i=5
        assert m["fp"] == 1.0  # i=4
        assert m["fn"] == 1.0  # i=3
        assert m["tn"] == 2.0  # i=0, i=1 (NaN at i=6 excluded)
        assert m["n_finite"] == 6.0
        assert abs(m["precision"] - 2 / 3) < 1e-12
        assert abs(m["recall"] - 2 / 3) < 1e-12
        assert abs(m["f1"] - 2 / 3) < 1e-12
        assert abs(m["fpr"] - 1 / 3) < 1e-12  # FP/(FP+TN) = 1/3
        assert abs(m["far"] - 1 / 3) < 1e-12  # FP/(TP+FP) = 1/3
        assert m["threshold"] == 3.0

    def test_no_finite_cells(self):
        m = threshold_metrics([np.nan], [np.nan], threshold=1.0)
        for k in ["precision", "recall", "f1", "fpr", "far", "tp", "fp", "fn", "tn"]:
            assert np.isnan(m[k]), f"{k} should be NaN with no finite cells"

    def test_no_events_but_all_cells_finite(self):
        # tau=10, no cells exceed it. Predicted all 0.
        m = threshold_metrics([1, 2, 3], [0, 0, 0], threshold=10.0)
        assert m["tp"] == 0.0 and m["fp"] == 0.0 and m["fn"] == 0.0 and m["tn"] == 3.0
        # Precision: NaN (no alarms)
        assert np.isnan(m["precision"])
        # Recall: NaN (no real events)
        assert np.isnan(m["recall"])
        # FPR: 0/3 = 0 (no false alarms, no events)
        assert abs(m["fpr"] - 0.0) < 1e-12
        # FAR: NaN (no alarms)
        assert np.isnan(m["far"])

    def test_all_alarms_no_events(self):
        # tau=2, y=[0,0,0] all < 2; yhat=[5,5,5] all >= 2
        m = threshold_metrics([0, 0, 0], [5, 5, 5], threshold=2.0)
        assert m["tp"] == 0.0 and m["fp"] == 3.0 and m["fn"] == 0.0 and m["tn"] == 0.0
        # Precision = TP/(TP+FP) = 0/(0+3) = 0.0 — correct, not NaN
        assert m["precision"] == 0.0
        # Recall = TP/(TP+FN) = 0/(0+0) → NaN (division by zero)
        assert np.isnan(m["recall"])


# ==========================================================================
# Event-level metrics
# ==========================================================================


class TestEventMetrics:
    def test_peak_magnitude_hand(self):
        # max(y)=5, max(ŷ)=3, |5-3|=2
        assert peak_magnitude_error([1, 5, 2, 4], [0, 3, 0, 2]) == 2.0

    def test_peak_timing_hand(self):
        # argmax(y)=1 (max at index 1 = 5), argmax(ŷ)=3 (max at index 3 = 4), |1-3|=2
        assert peak_timing_error([1, 5, 2, 3], [0, 2, 1, 4]) == 2.0

    def test_peak_timing_all_nan(self):
        assert np.isnan(peak_timing_error([np.nan], [np.nan]))

    def test_peak_timing_tie_takes_first(self):
        # both have ties at indices 0 and 1, argmax returns first → both 0, error 0
        assert peak_timing_error([3, 3, 1], [3, 2, 0]) == 0.0


# ==========================================================================
# Lead-time and station breakdowns
# ==========================================================================


class TestStructuralBreakdowns:
    def test_lead_time_perfect(self):
        y = np.array([[1, 2, 3], [4, 5, 6]])  # 2 forecasts × 3 horizons
        r = lead_time_metrics(y, y)
        assert r["horizon"] == 3
        np.testing.assert_array_equal(r["mae"], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(r["rmse"], [0.0, 0.0, 0.0])

    def test_lead_time_errors(self):
        y = np.array([[1, 2, 3], [4, 5, 6]])
        yhat = np.array([[1, 3, 3], [4, 5, 8]])  # errors: h1=0,h2=1,h3=0 and h1=0,h2=0,h3=2
        r = lead_time_metrics(y, yhat)
        # mae[0] = (0+0)/2=0, mae[1] = (1+0)/2=0.5, mae[2] = (0+2)/2=1
        assert abs(r["mae"][0] - 0.0) < 1e-12
        assert abs(r["mae"][1] - 0.5) < 1e-12
        assert abs(r["mae"][2] - 1.0) < 1e-12
        # rmse[2] = sqrt((0^2 + 2^2)/2) = sqrt(2)
        assert abs(r["rmse"][2] - np.sqrt(2)) < 1e-12


# ==========================================================================
# Bootstrap CI
# ==========================================================================


class TestBootstrapCI:
    def test_too_few_events_returns_nan(self):
        ci = bootstrap_ci([1.0, 2.0], n_boot=50, seed=42)
        assert np.isnan(ci["mean"]) and np.isnan(ci["lo"]) and np.isnan(ci["hi"])
        assert ci["n_events"] == 2.0

    def test_consistent_with_fixed_seed(self):
        # Deterministic seed should produce reproducible results
        ci1 = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_boot=200, seed=42)
        ci2 = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_boot=200, seed=42)
        assert ci1["mean"] == ci2["mean"]
        assert ci1["lo"] == ci2["lo"]
        assert ci1["hi"] == ci2["hi"]

    def test_paired_bootstrap_hand(self):
        # Two methods on 4 storms: A=[1,2,3,4], B=[2,3,4,5]. diffs = [-1,-1,-1,-1]
        # mean diff = -1.0
        result = paired_bootstrap_diff([1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0],
                                       n_boot=500, seed=7)
        assert abs(result["diff_mean"] - (-1.0)) < 1e-12
        assert result["n_pairs"] == 4.0
        # All resampled means of constant -1 are exactly -1
        assert abs(result["diff_lo"] - (-1.0)) < 1e-12
        assert abs(result["diff_hi"] - (-1.0)) < 1e-12


class TestPairedBootstrapAlignment:
    def test_explicit_mask_preserved_when_both_methods_exclude_a_pair(self):
        a = np.ma.array([999, 10, 20, 30], mask=[True, False, False, False])
        b = np.ma.array([0, 10, 20, 30], mask=[True, False, False, False])
        result = paired_bootstrap_diff(a, b, n_boot=50, seed=7)
        assert result == {"diff_mean": 0.0, "diff_lo": 0.0, "diff_hi": 0.0, "n_pairs": 3.0}

    def test_explicit_masks_exclude_pairs_jointly_with_nonfinite_values(self):
        a = np.ma.array([999, 10, 20, 30, np.inf, 50],
                        mask=[True, False, False, False, False, False])
        b = np.ma.array([0, 10, 20, 30, 40, -999],
                        mask=[False, False, False, False, False, True])
        result = paired_bootstrap_diff(a, b, n_boot=50, seed=7)
        assert result == {"diff_mean": 0.0, "diff_lo": 0.0, "diff_hi": 0.0, "n_pairs": 3.0}

    @pytest.mark.parametrize("missing", [np.nan, np.inf, -np.inf])
    def test_asymmetric_missing_events_preserve_pairs(self, missing):
        result = paired_bootstrap_diff(
            [missing, 10, 20, 30, 40], [0, 10, 20, 30, missing],
            n_boot=50, seed=7,
        )
        assert result == {
            "diff_mean": 0.0, "diff_lo": 0.0, "diff_hi": 0.0, "n_pairs": 3.0,
        }

    @pytest.mark.parametrize(
        "a,b,n_pairs",
        [
            ([1, np.nan, 3, 4], [1, 2, np.nan, 4], 2.0),
            ([np.nan, 1, np.nan, 2, np.nan, 3],
             [1, np.nan, 2, np.nan, 3, np.nan], 0.0),
            ([], [], 0.0),
        ],
    )
    def test_insufficient_complete_pairs_return_nan(self, a, b, n_pairs):
        result = paired_bootstrap_diff(a, b, n_boot=50, seed=7)
        assert result["n_pairs"] == n_pairs
        assert all(np.isnan(result[key]) for key in ("diff_mean", "diff_lo", "diff_hi"))

    @pytest.mark.parametrize(
        "a,b", [([1, 2, 3, 4], [1, 2, 3]), ([1, 2, 3], [1, 2, 3, 4])],
    )
    def test_unequal_event_counts_are_rejected(self, a, b):
        with pytest.raises(ValueError):
            paired_bootstrap_diff(a, b, n_boot=50, seed=7)

    def test_non_vector_event_inputs_are_rejected(self):
        with pytest.raises(ValueError):
            paired_bootstrap_diff([[1], [2], [3]], [[1], [2], [3]], n_boot=50, seed=7)


class TestPairedBootstrapInputValidation:
    @pytest.mark.parametrize('kind', ['timedelta64', 'datetime64'])
    @pytest.mark.parametrize('unit', ['D', 's', 'ms', 'us', 'ns'])
    @pytest.mark.parametrize('side', ['a', 'b'])
    def test_temporal_array_rejected_before_object_conversion(self, kind, unit, side):
        temporal = np.array([1, 2, 3], dtype=f'{kind}[{unit}]')
        numeric = np.array([1., 2., 3.])
        a, b = (temporal, numeric) if side == 'a' else (numeric, temporal)
        with pytest.raises(TypeError, match='temporal'):
            paired_bootstrap_diff(a, b, n_boot=3)

    @pytest.mark.parametrize('kind', ['timedelta64', 'datetime64'])
    @pytest.mark.parametrize('unit', ['D', 'ns'])
    @pytest.mark.parametrize('mask', [[True, False, False], [True, True, True]])
    def test_temporal_dtype_rejected_including_masked_nat(self, kind, unit, mask):
        temporal = np.ma.array(np.array(['NaT', 1, 2], dtype=f'{kind}[{unit}]'), mask=mask)
        with pytest.raises(TypeError, match='temporal'):
            paired_bootstrap_diff(temporal, [0, 1, 2], n_boot=3)

    @pytest.mark.parametrize('kind', ['timedelta64', 'datetime64'])
    @pytest.mark.parametrize('unit', ['D', 'ns'])
    def test_unmasked_nat_and_zero_dimensional_masked_temporal_rejected(self, kind, unit):
        temporal = np.array(['NaT', 1, 2], dtype=f'{kind}[{unit}]')
        with pytest.raises(TypeError, match='temporal'):
            paired_bootstrap_diff(temporal, [float('nan'), 1, 2], n_boot=3)
        masked_scalar = np.ma.array(temporal[1], mask=True)
        with pytest.raises(TypeError, match='temporal'):
            paired_bootstrap_diff(masked_scalar, [0, 1, 2], n_boot=3)

    @pytest.mark.parametrize('value', [np.timedelta64(1, 'ns'), np.timedelta64(1, 'D'),
                                       np.timedelta64('NaT'), np.datetime64('2020-01-01', 'ns'),
                                       np.datetime64('2020-01-01', 'D'), np.datetime64('NaT')])
    @pytest.mark.parametrize('container', ['list', 'object', 'scalar'])
    def test_temporal_scalar_rejected(self, value, container):
        if container == 'list':
            values = [value, 1, 2]
        elif container == 'object':
            values = np.array([value, 1, 2], dtype=object)
        else:
            values = value
        with pytest.raises(TypeError, match='temporal'):
            paired_bootstrap_diff(values, [0, 1, 2], n_boot=3)

    def test_temporal_object_payload_masked_on_own_side_is_not_inspected(self):
        a = np.ma.array([np.timedelta64(2, 'ns'), 1, 2, 3], dtype=object,
                        mask=[True, False, False, False])
        result = paired_bootstrap_diff(a, [0, 1, 2, 3], n_boot=3, seed=7)
        np.testing.assert_equal(result, {'diff_mean': 0., 'diff_lo': 0.,
                                        'diff_hi': 0., 'n_pairs': 3.})

    def test_unmasked_temporal_object_not_hidden_by_opposite_mask(self):
        a = np.ma.array([0, 1, 2, 3], mask=[True, False, False, False])
        b = np.array([np.timedelta64(2, 'ns'), 1, 2, 3], dtype=object)
        with pytest.raises(TypeError, match='temporal'):
            paired_bootstrap_diff(a, b, n_boot=3)

    @pytest.mark.parametrize('argument', ['alpha', 'n_boot'])
    def test_temporal_parameters_are_rejected(self, argument):
        kwargs = {argument: np.timedelta64(1, 'ns')}
        with pytest.raises(TypeError):
            paired_bootstrap_diff([1, 2, 3], [1, 2, 3], **kwargs)

    @pytest.mark.parametrize('dtype', [np.int32, np.int64, np.float32, np.float64, object])
    def test_unitless_numeric_arrays_preserve_pairing(self, dtype):
        a = np.array([1, 3, 5, 7], dtype=dtype)
        b = np.array([0, 2, 4, 6], dtype=dtype)
        expected = {'diff_mean': 1., 'diff_lo': 1., 'diff_hi': 1., 'n_pairs': 4.}
        np.testing.assert_equal(paired_bootstrap_diff(a, b, n_boot=20, seed=7), expected)

    @pytest.mark.parametrize("value", [Decimal("1e400"), 10**400, Fraction(10**400, 3)])
    def test_finite_values_overflowing_float64_are_rejected(self, value):
        with np.errstate(all="raise"):
            with pytest.raises(FloatingPointError, match="overflows float64"):
                paired_bootstrap_diff([value, 1, 2, 3], [0, 1, 2, 3], n_boot=3)
            np.testing.assert_equal(np.geterr()["over"], "raise")

    def test_wide_float_overflow_rejected_when_available(self):
        if np.finfo(np.longdouble).max <= np.finfo(np.float64).max:
            pytest.skip("longdouble has no wider exponent range")
        wide = np.longdouble("1e400")
        with np.errstate(all="raise"):
            with pytest.raises(FloatingPointError, match="overflows float64"):
                paired_bootstrap_diff([wide, 1, 2, 3], [0, 1, 2, 3], n_boot=3)

    def test_masked_bad_payload_is_not_converted(self):
        class BadPayload:
            def __float__(self):
                raise AssertionError("masked payload was evaluated")

        a = np.ma.array([10**400, BadPayload(), 1, 2, 3],
                        mask=[True, True, False, False, False], dtype=object)
        result = paired_bootstrap_diff(a, [0, 0, 1, 2, 3], n_boot=3)
        np.testing.assert_equal(result["n_pairs"], 3.0)
        np.testing.assert_equal(result["diff_mean"], 0.0)

    def test_unmasked_invalid_payload_is_not_hidden_by_other_side_mask(self):
        a = np.ma.array([0, 1, 2, 3], mask=[True, False, False, False])
        with pytest.raises(FloatingPointError, match="overflows float64"):
            paired_bootstrap_diff(a, [Decimal("1e400"), 1, 2, 3], n_boot=3)

    @pytest.mark.parametrize("value", ["1", None, object(), 1+0j, Decimal("sNaN")])
    def test_unclassifiable_or_unsupported_values_rejected(self, value):
        with pytest.raises((ValueError, TypeError, FloatingPointError)):
            paired_bootstrap_diff([value, 1, 2, 3], [0, 1, 2, 3], n_boot=3)

    def test_supported_numeric_types_and_nonfinite_values(self):
        a = [1, 2.0, np.float32(3), np.int64(4), Decimal("5.0"), Fraction(6, 1),
             Decimal("NaN"), np.inf]
        b = [1, 2, 3, 4, 5, 6, 7, 8]
        result = paired_bootstrap_diff(a, b, n_boot=np.int64(3), alpha=0.05)
        np.testing.assert_equal(result["n_pairs"], 6.0)
        np.testing.assert_equal(result["diff_mean"], 0.0)

    def test_finite_underflow_stays_a_pair_and_decimal_infinity_is_missing(self):
        result = paired_bootstrap_diff(
            [Decimal("1e-400"), 1, 2, 3, Decimal("Infinity")],
            [0, 1, 2, 3, 4], n_boot=3, alpha=Fraction(1, 20),
        )
        np.testing.assert_equal(result["n_pairs"], 4.0)
        np.testing.assert_equal(result["diff_mean"], 0.0)

    def test_alpha_out_of_range_is_rejected_for_sufficient_pairs(self):
        with pytest.raises(ValueError, match="alpha"):
            paired_bootstrap_diff([1, 2, 3], [1, 2, 3], n_boot=3, alpha=1.5)

    @pytest.mark.parametrize("alpha", [1.5, 0, 1, -0.1, np.nan, np.inf, True, "0.05", Decimal("1e-400")])
    def test_invalid_alpha_rejected_even_with_too_few_pairs(self, alpha):
        with pytest.raises((ValueError, TypeError, FloatingPointError)):
            paired_bootstrap_diff([1], [1], n_boot=1, alpha=alpha)

    @pytest.mark.parametrize("n_boot", [0, -1, 1.0, True, np.bool_(True), None, "5"])
    def test_invalid_n_boot_rejected_even_with_too_few_pairs(self, n_boot):
        with pytest.raises((ValueError, TypeError)):
            paired_bootstrap_diff([1], [1], n_boot=n_boot)


class TestPairedBootstrapArithmetic:
    def test_insufficient_pairs_remain_undefined_without_arithmetic(self):
        result = paired_bootstrap_diff([1e308] * 2, [-1e308] * 2, n_boot=5)
        np.testing.assert_equal(result["n_pairs"], 2.0)
        np.testing.assert_equal(
            np.isnan([result["diff_mean"], result["diff_lo"], result["diff_hi"]]),
            [True, True, True],
        )

    def test_nonfinite_difference_from_finite_operands_fails_closed(self):
        with pytest.raises(FloatingPointError, match="paired differences"):
            paired_bootstrap_diff([1e308] * 3, [-1e308] * 3, n_boot=5)

    def test_nonfinite_observed_mean_fails_closed(self):
        with pytest.raises(FloatingPointError, match="observed mean"):
            paired_bootstrap_diff([1e308] * 3, [0.0] * 3, n_boot=5)

    def test_nonfinite_bootstrap_mean_fails_closed(self, monkeypatch):
        class RepeatingFirst:
            def integers(self, low, high, size):
                return np.zeros(size, dtype=int)

        monkeypatch.setattr(np.random, "default_rng", lambda seed: RepeatingFirst())
        with pytest.raises(FloatingPointError, match="bootstrap mean"):
            paired_bootstrap_diff([1e308, -1e308, 0.0], [0.0] * 3, n_boot=1)

    def test_nonfinite_quantile_fails_closed(self, monkeypatch):
        monkeypatch.setattr(np, "quantile", lambda *args, **kwargs: float("nan"))
        with pytest.raises(FloatingPointError, match="bootstrap quantile"):
            paired_bootstrap_diff([1.0, 2.0, 3.0], [0.0] * 3, n_boot=5)

    def test_global_numpy_raise_policy_does_not_change_failure_class(self):
        with np.errstate(over="raise", invalid="raise"):
            with pytest.raises(FloatingPointError, match="paired differences"):
                paired_bootstrap_diff([1e308] * 3, [-1e308] * 3, n_boot=5)
            np.testing.assert_equal(np.geterr()["over"], "raise")
            np.testing.assert_equal(np.geterr()["invalid"], "raise")

    def test_finite_seeded_result_keeps_original_bootstrap_algorithm(self):
        a = np.array([4.0, 6.0, 8.0, 12.0])
        b = np.array([5.0, 6.0, 10.0, 9.0])
        diffs = a-b
        rng = np.random.default_rng(7)
        samples = sorted(float(np.mean(diffs[rng.integers(0, 4, size=4)]))
                         for _ in range(50))
        expected = [float(np.mean(diffs)), float(np.quantile(samples, 0.025)),
                    float(np.quantile(samples, 0.975)), 4.0]
        result = paired_bootstrap_diff(a, b, n_boot=50, seed=7)
        np.testing.assert_equal([result["diff_mean"], result["diff_lo"],
                                 result["diff_hi"], result["n_pairs"]], expected)


# ==========================================================================
# Reproduce the threshold_metrics hand-calc from audit report
# ==========================================================================


def test_threshold_metrics_audit_example():
    """Original audit probe from PR #19: FP/(FP+TN) as FPR — must be 1/3."""
    y = np.array([0.0, 1.0, 4.0, 5.0, 2.0, 4.0, np.nan])
    yhat = np.array([0.0, 0.0, 4.0, 2.0, 4.0, 5.0, 1.0])
    m = threshold_metrics(y, yhat, threshold=3.0)
    # FPR = FP/(FP+TN) = 1/(1+2) = 0.333 — must NOT be FP/N = 1/6
    assert abs(m["fpr"] - 1 / 3) < 1e-12, "FPR must use FP/(FP+TN), not FP/N"
    # FAR = FP/(TP+FP) = 1/(2+1) = 0.333
    assert abs(m["far"] - 1 / 3) < 1e-12, "FAR must use FP/(TP+FP)"
