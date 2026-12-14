"""Regime decoding, labelling and streaming tests.

The properties here are the ones that would silently corrupt a live signal: the
streaming filter must agree with the batch filter, the state space must stay a proper
probability object, labels must be a bijection onto known keys, and streaming must not
re-consume bars it has already seen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import Config
from src.hmm_model import (
    RegimeModel,
    count_hmm_parameters,
    fit_gaussian_hmm,
    forward_filter,
    hmm_metrics,
    smoothed_posteriors,
)
from src.online_detector import OnlineRegimeFilter, RegimeDetector
from src.regime_interpreter import (
    align_states_by_profile,
    assign_regime_labels,
    compute_state_statistics,
)


VALID_KEYS = {"BULL", "BEAR", "SIDEWAYS", "HIGH_VOL", "LOW_VOL"}


# ---------------------------------------------------------------------------
# Filtering correctness
# ---------------------------------------------------------------------------
def test_streaming_filter_matches_batch_filter(fitted):
    """One-bar-at-a-time must equal the vectorised forward pass, to machine precision.

    This is the single most important equivalence in the codebase: the dashboard and
    the CLI stream, while training and evaluation batch-process. If they disagree, the
    validated model is not the one being traded.
    """
    model, Xs = fitted
    err = OnlineRegimeFilter.from_model(model).self_test(model, Xs.to_numpy(dtype="float64"))
    assert err < 1e-12, f"streaming and batch posteriors differ by {err:.3e}"


def test_batch_and_streaming_agree_on_realistic_posteriors(fitted):
    """Same check, plus a guard against a saturated/degenerate fit hiding a bug.

    If every posterior were 0/1 the comparison would be trivially satisfied, so assert
    the model is actually uncertain somewhere.
    """
    model, Xs = fitted
    posterior, _ = forward_filter(model.hmm, Xs)
    assert 0.2 < float(posterior.max(axis=1).min()), "fixture fit is saturated; test is vacuous"
    assert OnlineRegimeFilter.from_model(model).self_test(model, Xs.to_numpy()) < 1e-12


def test_carried_state_continues_a_single_pass(fitted):
    """Splitting the stream at an arbitrary bar must not change the result."""
    model, Xs = fitted
    values = Xs.to_numpy(dtype="float64")
    single, _ = forward_filter(model.hmm, values)

    for cut in (137, 900, 1500):
        head, _ = forward_filter(model.hmm, values[:cut])
        tail, _ = forward_filter(model.hmm, values[cut:], initial_posterior=head[-1])
        assert np.abs(tail - single[cut:]).max() < 1e-12, f"mismatch when split at {cut}"


def test_filter_starts_from_startprob_not_uniform(fitted):
    model, Xs = fitted
    stream = OnlineRegimeFilter.from_model(model)
    assert np.allclose(stream.startprob, model.hmm.startprob_)

    batch, _ = forward_filter(model.hmm, Xs.iloc[:1])
    assert np.abs(batch[0] - stream.startprob).max() < 1e-12, (
        "the first bar's posterior is not proportional to startprob_ * emission"
    )


def test_posteriors_are_proper_distributions(fitted):
    model, Xs = fitted
    posterior, scales = forward_filter(model.hmm, Xs)
    assert posterior.shape == (len(Xs), model.n_components)
    assert np.all(posterior >= 0.0)
    assert np.allclose(posterior.sum(axis=1), 1.0, atol=1e-9)
    assert np.isfinite(scales).all()


def test_predictive_loglik_is_finite_and_informative(fitted):
    """Per-bar scales are the predictive log-likelihoods; they must be usable."""
    model, Xs = fitted
    _, scales = forward_filter(model.hmm, Xs)
    assert np.isfinite(scales).all()
    assert float(scales.mean()) > -50.0


def test_transition_matrix_rows_sum_to_one(fitted):
    model, _ = fitted
    trans = model.hmm.transmat_
    assert np.allclose(trans.sum(axis=1), 1.0, atol=1e-9)
    assert (trans >= 0).all()


# ---------------------------------------------------------------------------
# Smoothed vs filtered separation
# ---------------------------------------------------------------------------
def test_states_and_probabilities_are_exposed(fitted, features, small_cfg):
    """RegimeModel.filtered/smoothed take *unscaled* features and scale internally.

    Passing an already-scaled matrix here would silently double-scale it (z-scores of
    z-scores), which saturates the posteriors and hides the filtered/smoothed gap.
    """
    model, Xs = fitted
    raw = features.frame.loc[:, features.hmm_columns]

    filtered = model.filtered(raw)
    smoothed = model.smoothed(raw)
    assert filtered.shape == smoothed.shape == (len(raw), model.n_components)
    assert not np.allclose(filtered, smoothed), (
        "smoothed and filtered are identical - smoothing is not being applied"
    )

    # ...and they must match the low-level entry points on the scaled matrix.
    assert np.array_equal(model.filtered(raw), forward_filter(model.hmm, Xs)[0])
    assert np.array_equal(model.smoothed(raw), smoothed_posteriors(model.hmm, Xs))

    states, probs = model.states(raw, kind="filtered")
    assert states.shape == (len(raw),)
    assert set(np.unique(states)) <= set(range(model.n_components))
    assert np.array_equal(probs, filtered)


def test_model_roundtrips_through_disk(fitted, tmp_path, small_cfg):
    model, Xs = fitted
    path = tmp_path / "model.pkl"
    model.save(str(path))
    loaded = RegimeModel.load(str(path))
    assert loaded.n_components == model.n_components
    assert np.allclose(loaded.hmm.transmat_, model.hmm.transmat_)
    assert np.allclose(loaded.filtered(Xs), model.filtered(Xs), atol=1e-12)


# ---------------------------------------------------------------------------
# Labelling
# ---------------------------------------------------------------------------
def test_state_statistics_and_labels(fitted, features, ohlcv, small_cfg):
    model, Xs = fitted
    smoothed = smoothed_posteriors(model.hmm, Xs)
    states = np.argmax(smoothed, axis=1)

    stats = compute_state_statistics(
        states, features.frame.loc[:, features.hmm_columns],
        posteriors=smoothed, ohlcv=ohlcv.reindex(features.frame.index),
    )
    labelled, audits = assign_regime_labels(stats, small_cfg)

    assert len(labelled) == model.n_components
    assert set(labelled["regime_key"]) <= VALID_KEYS
    assert labelled["label"].notna().all()
    assert labelled["regime_key"].notna().all()
    # Occupancy must be a probability distribution over states.
    assert abs(float(labelled["pct_obs"].sum()) - 1.0) < 0.02
    assert len(audits) == model.n_components


def test_labels_are_stable_across_repeated_calls(fitted, features, small_cfg):
    """The same statistics must always produce the same label - no randomness."""
    model, Xs = fitted
    smoothed = smoothed_posteriors(model.hmm, Xs)
    stats = compute_state_statistics(
        np.argmax(smoothed, axis=1), features.frame.loc[:, features.hmm_columns],
        posteriors=smoothed,
    )
    first, _ = assign_regime_labels(stats, small_cfg)
    second, _ = assign_regime_labels(stats, small_cfg)
    pd.testing.assert_frame_equal(first, second)


def test_labelling_tolerates_missing_statistic_columns(small_cfg):
    """The walk-forward path passes a reduced profile; missing fields must not crash."""
    stats = pd.DataFrame({
        "state": [0, 1],
        "annualized_vol": [0.10, 0.80],
        "adx": [15.0, 45.0],
        "mean_return": [0.00001, 0.002],
        "trend_slope": [0.0, 0.5],
        "close_position_in_range": [0.5, 0.9],
        "rsi": [50.0, 65.0],
    })
    labelled, _ = assign_regime_labels(stats, small_cfg)
    assert len(labelled) == 2
    assert set(labelled["regime_key"]) <= VALID_KEYS


def test_align_states_by_profile_is_a_bijection():
    """Renumbering after a refit must map states one-to-one, or a label swaps meaning."""
    reference = {
        0: {"mean_return": 0.002, "annualized_vol": 0.8, "adx": 40.0, "rsi": 65.0,
            "trend_slope": 0.5, "close_position_in_range": 0.8, "avg_duration": 50.0, "pct_obs": 0.3},
        1: {"mean_return": 0.0, "annualized_vol": 0.1, "adx": 15.0, "rsi": 50.0,
            "trend_slope": 0.0, "close_position_in_range": 0.5, "avg_duration": 20.0, "pct_obs": 0.7},
    }
    # Same regimes, permuted indices and jittered statistics.
    candidate = {
        0: {**reference[1], "annualized_vol": 0.11},
        1: {**reference[0], "annualized_vol": 0.79},
    }
    mapping, cost = align_states_by_profile(reference, candidate)

    assert sorted(mapping.keys()) == [0, 1]
    assert sorted(mapping.values()) == [0, 1], "alignment is not a bijection"
    assert mapping[0] == 1, "calm state was not matched to the calm reference state"
    assert mapping[1] == 0
    assert cost.shape == (2, 2)


# ---------------------------------------------------------------------------
# Streaming detector
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def detector(fitted, small_cfg):
    model, _ = fitted
    return RegimeDetector(model, small_cfg)


def test_step_stream_consumes_only_new_bars(detector, ohlcv):
    """Re-feeding the same tail must not advance the filter.

    Regression test: the feature stage always needs a rolling context, so it is easy to
    accidentally re-consume the whole window on every call and double-count history.
    """
    detector.start_stream()
    first = detector.step_stream(ohlcv.iloc[:1200])
    consumed = first["bars_consumed_total"]
    assert first["new_bars_consumed"] > 0

    # Same tail again: nothing new, so it must be rejected rather than double-counted.
    with pytest.raises(ValueError, match="No new bars"):
        detector.step_stream(ohlcv.iloc[:1200])

    # Appending genuinely new bars advances by exactly the number of new rows.
    n_before = consumed
    second = detector.step_stream(ohlcv.iloc[:1250])
    assert second["new_bars_consumed"] == 50
    assert second["bars_consumed_total"] == n_before + 50


def test_streaming_matches_a_single_batch_pass(detector, ohlcv, fitted):
    """Streaming bar-by-bar must agree with filtering the whole history at once."""
    model, Xs = fitted
    detector.start_stream()
    payload = None
    for end in range(1200, 1500, 25):
        payload = detector.step_stream(ohlcv.iloc[:end])

    batch, _ = forward_filter(model.hmm, Xs)
    # Compare the same *timestamp*: the stream stopped early, batch ran to the end.
    row = Xs.index.get_loc(pd.Timestamp(payload["timestamp"]))
    streamed = np.array(
        [payload["state_probabilities"][k] for k in sorted(payload["state_probabilities"])],
        dtype="float64",
    )
    assert np.abs(streamed - batch[row]).max() < 1e-9


def test_detect_returns_live_safe_columns(detector, ohlcv, fitted):
    model, _ = fitted
    out = detector.detect(ohlcv)
    for column in ("filtered_state", "regime_label", "regime_key", "state_probability"):
        assert column in out.columns
    assert (out["posterior_type"] == "filtered").all()
    assert not any("smoothed" in c for c in out.columns), (
        "smoothed output must be opt-in, never the default"
    )

    with_smoothed = detector.detect(ohlcv, include_smoothed=True)
    assert any(c.endswith("_RESEARCH_ONLY") for c in with_smoothed.columns)


def test_detect_current_regime_payload(detector, ohlcv, fitted):
    model, _ = fitted
    payload = detector.detect_current_regime(ohlcv)

    assert payload["posterior_type"] == "filtered"
    assert 0.0 <= payload["regime_probability"] <= 1.0
    probs = np.array(list(payload["state_probabilities"].values()), dtype="float64")
    assert abs(probs.sum() - 1.0) < 1e-9
    # Timestamps are serialised as ISO strings so the payload stays JSON-native.
    assert pd.Timestamp(payload["timestamp"]) == detector.build_features(ohlcv).frame.index[-1]
    assert payload["regime_key"] in VALID_KEYS


def test_current_regime_ignores_smoothed(detector, ohlcv):
    payload = detector.detect_current_regime(ohlcv)
    assert "smoothed" not in str(payload.get("posterior_type", "")).lower()


# ---------------------------------------------------------------------------
# Point-in-time ("what was the regime at 14:15?") queries
# ---------------------------------------------------------------------------
def test_regime_at_matches_the_batch_series(detector, ohlcv, fitted):
    """The headline property: asking about bar T must equal filtering the whole series.

    A point-in-time query is only trustworthy if it is indistinguishable from
    indexing the batch series at the same bar. Any drift would mean the historical
    answer does not describe the model that is actually deployed.
    """
    model, Xs = fitted
    target = Xs.index[1500]

    payload = detector.regime_at(ohlcv, target)
    batch, _ = forward_filter(model.hmm, Xs)
    row = int(Xs.index.get_loc(target))

    assert pd.Timestamp(payload["timestamp"]) == target
    assert payload["posterior_type"] == "filtered"
    assert payload["regime_state"] == int(np.argmax(batch[row]))
    assert abs(payload["regime_probability"] - batch[row].max()) < 1e-12
    streamed = np.array(
        [payload["state_probabilities"][k] for k in sorted(payload["state_probabilities"])],
        dtype="float64",
    )
    assert np.abs(streamed - batch[row]).max() < 1e-12


def test_regime_at_cannot_see_the_future(detector, ohlcv):
    """Truncating the data at T must not change the answer.

    ``regime_at`` truncates before computing anything, so the filter structurally
    cannot consume later bars. This is the test that would fail if someone "optimised"
    it into a full-history filter plus a lookup.
    """
    target = ohlcv.index[1600]
    full = detector.regime_at(ohlcv, target)
    truncated = detector.regime_at(ohlcv.iloc[:1601], target)

    assert full["regime_state"] == truncated["regime_state"]
    assert abs(full["regime_probability"] - truncated["regime_probability"]) < 1e-12
    assert full["n_bars_filtered"] == truncated["n_bars_filtered"] > 0
    # Feature warm-up is excluded, so the count is the truncated history minus warm-up.
    assert truncated["n_bars_filtered"] < 1601


def test_regime_at_agrees_with_live_streaming(detector, ohlcv, features, fitted):
    """Streaming the data bar-by-bar must land on the same reading as the query.

    This ties the historical query to the live path. The stream is anchored to the first
    bar that has usable features, so both recursions start from the same distribution
    and must agree to machine precision.
    """
    model, Xs = fitted
    target = Xs.index[1400]
    first_usable = features.frame.index[0]
    start = ohlcv.index.get_loc(first_usable) + 1
    end = ohlcv.index.get_loc(target) + 1

    detector.start_stream()
    live = None
    for stop in range(start, end + 1, 20):
        live = detector.step_stream(ohlcv.iloc[:stop])

    history = detector.regime_at(ohlcv, target)
    live_probs = np.array(
        [live["state_probabilities"][k] for k in sorted(live["state_probabilities"])],
        dtype="float64",
    )
    hist_probs = np.array(
        [history["state_probabilities"][k] for k in sorted(history["state_probabilities"])],
        dtype="float64",
    )
    assert history["regime_state"] == live["state"]
    assert np.abs(hist_probs - live_probs).max() < 1e-9


def test_a_late_started_stream_is_still_live_safe(detector, ohlcv, fitted):
    """A stream that begins mid-history is still a valid reading, just colder.

    The point-in-time query reconstructs the reading from the full history, while a live
    process that starts late applies the start distribution at its first bar. How far
    the two drift depends on how sticky the fitted model is, so that is deliberately not
    asserted; what must hold is that the cold path still produces a well-formed posterior.
    """
    model, Xs = fitted
    target = Xs.index[1400]
    end = ohlcv.index.get_loc(target) + 1

    detector.start_stream()
    live = None
    for stop in range(end - 200, end + 1, 20):
        live = detector.step_stream(ohlcv.iloc[:stop])

    probs = np.array(
        [live["state_probabilities"][k] for k in sorted(live["state_probabilities"])],
        dtype="float64",
    )
    assert probs.shape == (model.n_components,)
    assert (probs >= 0).all()
    assert abs(probs.sum() - 1.0) < 1e-9
    assert 0 <= live["state"] < model.n_components
    assert live["posterior_type"] == "filtered"

    # A cold stream must not wander far from the full-history reading.
    history = detector.regime_at(ohlcv, target)
    assert history["regime_state"] == live["state"]


def test_regime_at_snaps_off_grid_times(detector, ohlcv):
    """A time between candles resolves to the bar that had already closed."""
    bar = ohlcv.index[1500]
    payload = detector.regime_at(ohlcv, bar + pd.Timedelta(minutes=7))

    assert pd.Timestamp(payload["timestamp"]) == bar
    assert payload["exact_bar"] is False
    assert payload["offset_minutes"] == pytest.approx(7.0)
    requested = pd.Timestamp(payload["requested_timestamp"])
    assert requested == bar + pd.Timedelta(minutes=7)


def test_regime_at_accepts_naive_datetimes_as_utc(detector, ohlcv):
    """A naive timestamp is interpreted as UTC, matching the loader's convention."""
    aware = detector.regime_at(ohlcv, ohlcv.index[1500])
    naive = detector.regime_at(ohlcv, pd.Timestamp(aware["timestamp"]).tz_localize(None))
    assert naive["regime_state"] == aware["regime_state"]
    assert naive["timestamp"] == aware["timestamp"]


def test_regime_at_rejects_times_outside_the_data(detector, ohlcv):
    with pytest.raises(ValueError, match="before the first candle"):
        detector.regime_at(ohlcv, ohlcv.index[0] - pd.Timedelta(days=1))
    with pytest.raises(ValueError, match="after the last candle"):
        detector.regime_at(ohlcv, ohlcv.index[-1] + pd.Timedelta(days=1))


def test_regime_at_explains_the_warm_up_boundary(detector, ohlcv):
    """Too-early bars must fail with an actionable message, not a confusing one."""
    with pytest.raises(ValueError, match="warm-up|build features"):
        detector.regime_at(ohlcv, ohlcv.index[3])


def test_regime_at_keeps_smoothed_out_of_the_default_answer(detector, ohlcv):
    target = ohlcv.index[1500]
    payload = detector.regime_at(ohlcv, target)
    assert payload["posterior_type"] == "filtered"
    assert not any("RESEARCH_ONLY" in k for k in payload)

    with_smoothed = detector.regime_at(ohlcv, target, include_smoothed=True)
    assert "smoothed_regime_RESEARCH_ONLY" in with_smoothed
    assert "look-ahead" in with_smoothed["smoothed_note"]


def test_regime_at_labels_future_returns_as_future(detector, ohlcv):
    """Forward returns are evaluation-only and must be named so they can't be traded on."""
    payload = detector.regime_at(ohlcv, ohlcv.index[1500])
    future = {k: v for k, v in payload.items() if "FUTURE_INFO" in k}
    assert future, "expected forward-return diagnostics"
    assert all(k.endswith("_FUTURE_INFO") for k in future)

    # Turning them off must remove them entirely.
    without = detector.regime_at(ohlcv, ohlcv.index[1500], include_future_outcomes=False)
    assert not any("FUTURE_INFO" in k for k in without)


def test_regime_at_flags_bars_that_follow_a_data_gap(detector, ohlcv):
    """Only bars immediately after a missing candle may be flagged.

    Regression test: the index's stored resolution is not guaranteed to match
    ``Timedelta.value``'s nanoseconds, so comparing a median derived from the raw
    epoch integers against ``Timedelta.value`` inflates every bar into a "gap" and the
    warning fires on every single query.
    """
    ohlcv = ohlcv.copy()
    # Punch a hole in the middle of the series.
    holed = pd.concat([ohlcv.iloc[:1500], ohlcv.iloc[1502:]])

    # The bar immediately after the hole is flagged; the bar before it is not.
    after_gap = detector.regime_at(holed, holed.index[1500])
    before_gap = detector.regime_at(holed, holed.index[1499])
    assert after_gap.get("preceded_by_gap") is True
    assert before_gap.get("preceded_by_gap") is False

    # An intact series has no flagged bars at all - the original failure mode.
    assert detector.regime_at(ohlcv, ohlcv.index[300]).get("preceded_by_gap") is False


def test_regime_at_exposes_the_features_behind_the_call(detector, ohlcv, fitted):
    """The reading must be auditable against the feature values that produced it."""
    model, _ = fitted
    payload = detector.regime_at(ohlcv, ohlcv.index[1500])
    values = payload["feature_values"]
    assert set(model.feature_names) <= set(values)
    assert all(isinstance(v, (int, float)) for v in values.values())


# ---------------------------------------------------------------------------
# Metrics and guards
# ---------------------------------------------------------------------------
def test_hmm_metrics_reports_structure(fitted, small_cfg):
    model, Xs = fitted
    posterior, _ = forward_filter(model.hmm, Xs)
    metrics = hmm_metrics(model.hmm, Xs, sequence=np.argmax(posterior, axis=1))

    # BIC penalises parameters more heavily than AIC once ln(n) > 2, so BIC > AIC.
    # BIC penalises parameters more heavily than AIC once ln(n) > 2, so BIC > AIC.
    assert metrics["bic"] > metrics["aic"]
    assert metrics["bic"] - metrics["aic"] == pytest.approx(
        (np.log(Xs.shape[0]) - 2.0) * count_hmm_parameters(
            model.n_components, Xs.shape[1], str(model.hmm.covariance_type)
        ), rel=1e-6,
    )
    assert 0.0 < metrics["min_occupancy"] <= 1.0
    assert metrics["min_avg_duration"] > 0
    assert len(metrics["per_state"]) == model.n_components
    # pct_obs is the share of bars in each state, so the rows must partition the sample.
    assert abs(sum(s["pct_obs"] for s in metrics["per_state"]) - 1.0) < 1e-9
    assert all(s["n_obs"] > 0 for s in metrics["per_state"])


def test_parameter_count_formula():
    assert count_hmm_parameters(1, 1, "spherical") == 1 + 1
    # A 4-state full-covariance model on 26 features is heavily parameterised.
    assert count_hmm_parameters(4, 26, "full") > 1000
    assert count_hmm_parameters(4, 26, "full") > count_hmm_parameters(4, 26, "diag")


def test_underdetermined_sample_size_is_reported(fitted, small_cfg):
    """The overfitting guard must fire rather than silently producing a bad model."""
    model, Xs = fitted
    cfg = Config(small_cfg.as_dict())
    cfg.set("hmm.min_rows_per_parameter", 10_000)
    _, diag = fit_gaussian_hmm(Xs, 3, cfg, seeds=[42])
    assert diag["sample_size_warning"] is not None
    assert "under-determined" in diag["sample_size_warning"]

    cfg.set("hmm.strict_sample_guard", True)
    with pytest.raises(ValueError, match="under-determined"):
        fit_gaussian_hmm(Xs, 3, cfg, seeds=[42])


def test_warm_restart_reaches_the_same_optimum(fitted, small_cfg):
    """A warm-started restart must not be worse than the cold run it started from."""
    model, Xs = fitted
    values = Xs.to_numpy(dtype="float64")
    cold, diag = fit_gaussian_hmm(Xs, 3, small_cfg, seeds=[7], init_from=None)
    warm, warm_diag = fit_gaussian_hmm(Xs, 3, small_cfg, seeds=[8], init_from=cold)

    assert warm_diag["n_cold_starts"] == 0
    assert diag["n_cold_starts"] == 1
    assert warm.score(values) >= cold.score(values) - 1e-6
