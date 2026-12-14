"""Tests for the PELT change-point detector.

Covers both modes, the append-only walk-forward record, event confirmation transitions,
causal truncation invariance (the binding guarantee: the causal mode must not repaint),
index/timestamp mapping, one-to-one matching against CUSUM/BOCPD alarms, determinism,
invalid-input handling, and the multivariate scaling path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

ruptures = pytest.importorskip("ruptures")

from src.change_detection import (  # noqa: E402
    PELTDetector,
    PELTParams,
    STATUS_CONFIRMED,
    STATUS_HISTORICAL,
    STATUS_PROVISIONAL,
    compare_with_cusum_bocpd,
    match_one_to_one,
)

pytestmark = pytest.mark.skipif(
    not hasattr(ruptures, "Pelt"), reason="PELT needs the installed ruptures package"
)


def _signal(values, start="2026-01-01", freq="15min") -> pd.DataFrame:
    index = pd.date_range(start, periods=len(values), freq=freq, tz="UTC")
    return pd.DataFrame({"standardized_return": np.asarray(values, dtype="float64")}, index=index)


def _mean_shift(changepoint=100, n=300, low=0.0, high=1.0):
    return np.concatenate([np.full(changepoint, low), np.full(n - changepoint, high)])


def _default_params(**kw) -> PELTParams:
    base = dict(cost_model="l2", penalty=1.0, min_size=10, jump=1,
                window_length=120, eval_frequency=10,
                confirmation_tolerance_bars=2, confirmation_min_evals=3)
    base.update(kw)
    return PELTParams(**base)


# --------------------------------------------------------------------------------------
# Offline mode
# --------------------------------------------------------------------------------------
def test_offline_finds_a_single_mean_shift_at_the_true_position():
    signal = _signal(_mean_shift(changepoint=100))
    seg = PELTDetector(_default_params()).offline(signal)
    assert seg.n_breakpoints == 1
    row = seg.breakpoints.iloc[0]
    assert int(row["bar_index"]) == 100
    assert int(row["prev_segment_length_bars"]) == 100
    assert int(row["new_segment_length_bars"]) == 200
    # Offline breakpoints are historical by construction and carry no detection time.
    assert row["event_status"] == STATUS_HISTORICAL
    assert pd.isna(row["detection_timestamp"])
    assert pd.isna(row["detection_delay_bars"])


def test_offline_with_cusum_flag_aligns_to_true_position():
    cusum = pd.DataFrame({"bar_index": [101]})
    seg = PELTDetector(_default_params()).offline(
        _signal(_mean_shift(changepoint=100)), cusum_events=cusum
    )
    row = seg.breakpoints.iloc[0]
    assert float(row["cusum_match_bars"]) == 1.0


def test_offline_breakpoint_timestamps_are_tz_aware_and_in_bounds():
    signal = _signal(_mean_shift(changepoint=50, n=200))
    seg = PELTDetector(_default_params()).offline(signal)
    bps = seg.breakpoints
    assert len(bps) == 1
    ts = bps.iloc[0]["timestamp"]
    assert ts.tz is not None
    assert signal.index[0] <= ts <= signal.index[-1]
    assert 0 <= int(bps.iloc[0]["bar_index"]) < len(signal)
    # Segments tile the whole series: first starts at 0, last ends at the final bar.
    assert int(seg.segments.iloc[0]["start_index"]) == 0
    assert int(seg.segments.iloc[-1]["end_index"]) == len(signal) - 1


def test_offline_empty_segmentation_still_keeps_the_full_schema():
    """A quiet window that yields zero breakpoints must not return a column-less frame:
    the UI and the comparison helper read named columns off it."""
    signal = _signal(np.zeros(300))
    seg = PELTDetector(_default_params(penalty=200.0)).offline(signal)
    assert seg.n_breakpoints == 0
    assert {"bar_index", "timestamp", "event_status", "cusum_match_bars"} <= set(seg.breakpoints.columns)


# --------------------------------------------------------------------------------------
# Causal mode: causal correctness is the whole point
# --------------------------------------------------------------------------------------
def test_causal_truncation_invariance():
    """The causal result at bar t must not depend on bars after t."""
    signal = _signal(_mean_shift(changepoint=120))
    params = _default_params()
    full = PELTDetector(params).causal(signal)
    # Truncating mid-walk changes the last evaluation but nothing earlier.
    for cut in (160, 200, 250):
        truncated = PELTDetector(params).causal(signal.iloc[:cut])
        full_eval = full.evaluations[full.evaluations["eval_index"] < cut]
        trunc_eval = truncated.evaluations
        assert len(full_eval) == len(trunc_eval)
        for _, a, b in zip(full_eval.index, full_eval["live_candidate_index"], trunc_eval["live_candidate_index"]):
            a_nan, b_nan = pd.isna(a), pd.isna(b)
            assert (a_nan and b_nan) or (not a_nan and not b_nan and a == b)


def test_future_observations_are_never_inside_a_evaluation_window():
    signal = _signal(_mean_shift(changepoint=100))
    evals = PELTDetector(_default_params()).causal(signal).evaluations
    for _, row in evals.iterrows():
        assert int(row["window_end_index"]) == int(row["eval_index"])
        assert 0 <= int(row["window_start_index"]) <= int(row["eval_index"])
        expected = min(120, int(row["eval_index"]) + 1)
        assert int(row["n_evaluated_bars"]) == expected
        # Estimation/detection times are consistent: detection is always >= the estimate.
        if pd.notna(row["live_candidate_index"]):
            assert int(row["detection_delay_bars"]) >= 0
            assert int(row["live_candidate_index"]) <= int(row["eval_index"])


def test_no_out_of_range_breakpoint_indices_causal():
    signal = _signal(_mean_shift(changepoint=100))
    evals = PELTDetector(_default_params()).causal(signal).evaluations
    for _, row in evals.iterrows():
        for b in row["breakpoints"]:
            assert 0 <= int(b) < len(signal)


def test_confirmation_transition_provisional_to_confirmed():
    params = _default_params(confirmation_min_evals=3, confirmation_tolerance_bars=2)
    events = PELTDetector(params).causal(_signal(_mean_shift(changepoint=120))).events
    # The shift at bar 120 is stable: once a window reveals it, every later evaluation
    # reaffirms the same location, so the tracker crosses the confirmation threshold.
    assert len(events) == 1
    assert events.iloc[0]["status"] == STATUS_CONFIRMED
    # Confirmed on the third consecutive reaffirmation (evals at 129/139/149).
    assert int(events.iloc[0]["confirmed_at_eval_index"]) == 149
    assert int(events.iloc[0]["latest_estimated_index"]) == 120


def test_confirmation_needs_the_configured_evals():
    # Short series: the walk stops after 5 reaffirmations (evals 129..169), below the
    # configured 6, so the candidate can never be more than provisional.
    params = _default_params(confirmation_min_evals=6)
    events = PELTDetector(params).causal(
        _signal(_mean_shift(changepoint=120, n=175))
    ).events
    assert events.iloc[0]["status"] == STATUS_PROVISIONAL


def test_causal_events_record_detection_delay_and_first_seen():
    events = PELTDetector(_default_params()).causal(
        _signal(_mean_shift(changepoint=120))
    ).events
    row = events.iloc[0]
    assert row["status"] == STATUS_CONFIRMED
    assert int(row["detection_delay_bars"]) == 109  # eval 229 - estimate 120
    assert int(row["first_estimated_index"]) == 120


def test_causal_evaluations_are_append_only_and_never_rewritten():
    """A later window cannot rewrite an earlier evaluation record."""
    params = _default_params()
    result = PELTDetector(params).causal(_signal(_mean_shift(changepoint=120, n=400)))
    evals = result.evaluations
    # Row count is one per evaluation position, in order.
    assert list(evals["eval_index"]) == sorted(evals["eval_index"].tolist())
    assert len(evals) == int(result.n_evaluations)
    # The first evaluation that reported the breakpoint is still exactly that evaluation.
    first_report = evals[evals["live_candidate_index"].notna()].iloc[0]
    assert int(first_report["live_candidate_index"]) == 120


def test_causal_pure_noise_yields_no_events():
    rng = np.random.default_rng(7)
    signal = _signal(rng.normal(0.0, 1.0, 400))
    result = PELTDetector(_default_params(penalty=200.0)).causal(signal)
    assert len(result.events) == 0
    assert len(result.evaluations["live_candidate_index"].dropna()) == 0


# --------------------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------------------
def test_determinism_offline_and_causal():
    signal = _signal(_mean_shift(changepoint=90, n=250))
    params = _default_params()
    a = PELTDetector(params).offline(signal).breakpoints
    b = PELTDetector(params).offline(signal).breakpoints
    pd.testing.assert_frame_equal(a, b)
    ca = PELTDetector(params).causal(signal).events
    cb = PELTDetector(params).causal(signal).events
    pd.testing.assert_frame_equal(ca, cb)


# --------------------------------------------------------------------------------------
# Matching (one-to-one, window-bounded)
# --------------------------------------------------------------------------------------
def test_match_one_to_one_bounds_the_window():
    pelt = pd.DataFrame({"bar_index": [100]})
    close_but_outside = pd.DataFrame({"bar_index": [92]})  # 8 bars away -> boundary
    matched = match_one_to_one(pelt, close_but_outside, window_bars=8)
    assert matched.iloc[0]["match_bar_index"] == 92
    assert matched.iloc[0]["match_distance_bars"] == 8.0
    outside = pd.DataFrame({"bar_index": [91]})  # 9 bars away -> no match
    unmatched = match_one_to_one(pelt, outside, window_bars=8)
    assert pd.isna(unmatched.iloc[0]["match_bar_index"])


def test_match_one_to_one_never_double_uses_one_event():
    """A cluster of alarms must not inflate the PELT match count."""
    pelt = pd.DataFrame({"bar_index": [100, 101]})
    single = pd.DataFrame({"bar_index": [100]})
    matched = match_one_to_one(pelt, single, window_bars=8)
    assert matched["match_bar_index"].notna().sum() == 1
    assert matched.iloc[1]["match_bar_index"] != matched.iloc[0]["match_bar_index"]


def test_comparison_classification_and_unmatched_rows():
    pelt = pd.DataFrame({"bar_index": [10, 50], "timestamp": pd.to_datetime(["2026-01-01", "2026-01-02"])})
    cusum = pd.DataFrame({"bar_index": [11, 200]})
    bocpd = pd.DataFrame({"bar_index": [9]})
    result = compare_with_cusum_bocpd(pelt, cusum, bocpd, window_bars=8, span_bars=500)
    classes = result["classifications"].set_index("bar_index")["agreement"].to_dict()
    assert classes[10] == "all_three"      # CUSUM at 11 and BOCPD at 9 both inside window
    assert classes[50] == "pelt_only"      # closest CUSUM event is 150 bars away
    assert "PELT" in result["per_detector"]["detector"].tolist()
    assert "CUSUM" in result["per_detector"]["detector"].tolist()
    assert "BOCPD" in result["per_detector"]["detector"].tolist()
    assert len(result["unmatched_cusum"]) == 1  # the CUSUM event at 200 has no PELT partner
    assert len(result["unmatched_bocpd"]) == 0


# --------------------------------------------------------------------------------------
# Invalid input handling
# --------------------------------------------------------------------------------------
def test_offline_rejects_non_finite_input():
    signal = _signal(_mean_shift(changepoint=50))
    signal.iloc[60, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        PELTDetector(_default_params()).offline(signal)


def test_offline_rejects_too_little_data_for_min_size():
    signal = _signal(np.ones(30))
    with pytest.raises(ValueError, match="min_size"):
        PELTDetector(_default_params(min_size=24)).offline(signal)


def test_params_reject_unknown_cost_model():
    with pytest.raises(ValueError, match="cost model"):
        PELTParams(cost_model="nope", min_size=10, window_length=120)


def test_params_reject_non_finite_penalty():
    with pytest.raises(ValueError, match="penalty"):
        PELTParams(penalty=np.nan, min_size=10, window_length=120)


def test_params_reject_min_size_larger_than_window():
    with pytest.raises(ValueError, match="window_length"):
        PELTParams(min_size=500, window_length=120)


def test_missing_feature_is_a_clear_error():
    signal = _signal(_mean_shift(changepoint=50))
    signal = signal.rename(columns={"standardized_return": "other"})
    with pytest.raises(KeyError, match="feature"):
        PELTDetector(_default_params()).offline(signal)


def test_validate_cost_model_uses_installed_ruptures():
    from src.change_detection.pelt import available_cost_models, validate_cost_model
    models = available_cost_models()
    assert "l2" in models
    assert validate_cost_model("l2") == "l2"
    with pytest.raises(ValueError, match="unavailable"):
        validate_cost_model("not_a_model")


# --------------------------------------------------------------------------------------
# Cost models and multivariate scaling
# --------------------------------------------------------------------------------------
def test_l1_and_rbf_also_find_the_mean_shift():
    signal = _signal(_mean_shift(changepoint=100))
    for cost in ("l1", "rbf"):
        seg = PELTDetector(_default_params(cost_model=cost)).offline(signal)
        assert seg.n_breakpoints == 1, cost
        assert int(seg.breakpoints.iloc[0]["bar_index"]) == 100


def test_multivariate_scaling_makes_columns_comparable():
    rng = np.random.default_rng(3)
    frame = _signal(_mean_shift(changepoint=100))
    frame["realized_vol"] = 5e-4 + rng.uniform(0, 1e-3, len(frame))
    params = PELTParams(feature=("standardized_return", "realized_vol"),
                        cost_model="l2", penalty=5.0, min_size=10, window_length=240)
    seg = PELTDetector(params).offline(frame)
    assert int(seg.breakpoints.iloc[0]["bar_index"]) == 100


def test_causal_can_read_multivariate_input():
    rng = np.random.default_rng(4)
    frame = _signal(_mean_shift(changepoint=120))
    frame["realized_vol"] = 5e-4 + rng.uniform(0, 1e-3, len(frame))
    params = PELTParams(feature=("standardized_return", "realized_vol"),
                        cost_model="l2", penalty=5.0, min_size=10,
                        window_length=240, eval_frequency=24)
    result = PELTDetector(params).causal(frame)
    assert len(result.evaluations) > 0


# --------------------------------------------------------------------------------------
# HMM regime / cross-detector proximity columns
# --------------------------------------------------------------------------------------
def test_events_carry_hmm_regime_when_provided():
    signal = _signal(_mean_shift(changepoint=100))
    regimes = pd.Series("BULL", index=signal.index)
    events = PELTDetector(_default_params()).causal(signal, hmm_regime=regimes).events
    assert events.iloc[0]["hmm_regime"] == "BULL"


def test_events_record_nearby_cusum_bocpd_alarms():
    signal = _signal(_mean_shift(changepoint=100))
    cusum = pd.DataFrame({"bar_index": [101]})
    bocpd = pd.DataFrame({"bar_index": [104]})
    # Matching window 8 bars: both alarms are inside it, so both columns are populated.
    params = _default_params(matching_window_bars=8)
    events = PELTDetector(params).causal(signal, cusum_events=cusum, bocpd_events=bocpd).events
    first = events.iloc[0]
    assert float(first["cusum_match_bars"]) == 1.0
    assert float(first["bocpd_match_bars"]) == 4.0


def test_events_omit_far_away_alarm():
    signal = _signal(_mean_shift(changepoint=100))
    far = pd.DataFrame({"bar_index": [400]})
    params = _default_params(matching_window_bars=8)
    events = PELTDetector(params).causal(signal, cusum_events=far).events
    assert pd.isna(events.iloc[0]["cusum_match_bars"])