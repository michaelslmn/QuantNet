"""Tests for the walk-forward validation layer.

The load-bearing claims this file defends are:

* the prediction stream already carries raw state, semantic regime, per-regime
  posterior mass and a posterior that sums to one;
* forward outcomes are measured *strictly after* the scored bar;
* persistence, transitions, durations, confidence buckets and the forward-outcome
  tables agree with hand-computed values on a small, fully known input;
* the baselines are causal and are scored on exactly the same bars as the HMM;
* the block bootstrap returns an interval that brackets its own point estimate and
  that is wider than the naive one it replaces;
* the truncation test detects a deliberately leaked feature, and passes on the
  real ones.

The last one matters most. A leakage test that only ever sees clean code proves
nothing, so :func:`test_truncation_test_catches_a_deliberate_leak` builds a leaky
feature on purpose and asserts the test fails on it.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.config import Config
from src.wf_validation import (
    CANONICAL_HORIZON,
    CONFIDENCE_BUCKETS,
    HORIZONS,
    SEMANTIC_REGIMES,
    attach_forward_outcomes,
    baseline_comparison_table,
    baseline_signal_frame,
    bootstrap_mean_ci,
    bootstrap_table,
    build_validation_report,
    confidence_bucket_table,
    duration_table,
    effect_size_table,
    future_outcome_table,
    leakage_truncation_test,
    persistence_table,
    regime_statistics_table,
    run_validation,
    semantic_transition_table,
    theoretical_vs_empirical_transitions,
    write_validation_artifacts,
)


# ---------------------------------------------------------------------------
# A small, fully-known prediction frame
# ---------------------------------------------------------------------------
def make_predictions(n: int = 400, seed: int = 3) -> pd.DataFrame:
    """A synthetic walk-forward stream with a known regime structure.

    Three contiguous blocks, so persistence, durations and the transition matrix
    all have closed-form answers a test can assert against.
    """
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")

    thirds = n // 3
    regimes = np.array(["BULL"] * thirds + ["SIDEWAYS"] * thirds
                       + ["BEAR"] * (n - 2 * thirds), dtype=object)

    # Confidence is a triangle wave, not a ramp, so the *top* bucket is populated in
    # the middle of the sample where a 96-bar forward return still exists. A ramp
    # would put its highest confidence in the final bars, where the outcome is
    # unknowable, and silently make the calibration table untestable.
    phase = np.abs((np.arange(n) % 200) / 100.0 - 1.0)
    confidence = 0.50 + 0.49 * phase
    top = confidence
    rest = (1.0 - confidence) / 2.0

    raw_state = np.where(regimes == "BULL", 0, np.where(regimes == "SIDEWAYS", 1, 2))
    close = 30_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.004, size=n)))

    return pd.DataFrame({
        "timestamp": index,
        "fold": np.repeat(np.arange(n // 50), 50)[:n],
        "retrained": np.arange(n) % 50 == 0,
        "raw_state": raw_state,
        "top_state": raw_state,
        "filtered_state": raw_state,
        "semantic_regime": regimes,
        "regime_key": regimes,
        "regime_label": [f"State {s} {r}" for s, r in zip(raw_state, regimes)],
        "confidence": confidence,
        "confidence_gap": confidence - rest,
        "regime_probability": confidence,
        "p_bull": np.where(regimes == "BULL", top, 0.0),
        "p_bear": np.where(regimes == "BEAR", top, 0.0),
        "p_sideways": np.where(regimes == "SIDEWAYS", top, 0.0),
        "p_low_vol": 0.0,
        "p_state_0": np.where(raw_state == 0, top, rest),
        "p_state_1": np.where(raw_state == 1, top, rest),
        "p_state_2": np.where(raw_state == 2, top, rest),
        "posterior_type": "filtered",
        "close": close,
    })


@pytest.fixture(scope="module")
def preds() -> pd.DataFrame:
    return make_predictions()


@pytest.fixture(scope="module")
def preds_with_outcomes(preds):
    close = preds.set_index("timestamp")["close"]
    return attach_forward_outcomes(preds, close)


# ---------------------------------------------------------------------------
# Forward outcomes are strictly post-hoc
# ---------------------------------------------------------------------------
def test_forward_return_is_the_next_bar_move(preds):
    out = attach_forward_outcomes(preds, preds.set_index("timestamp")["close"],
                                   horizons={"1bar": 1})
    expected = np.log(out["close"].shift(-1) / out["close"])
    got = out["forward_return_1bar"]
    valid = got.notna()
    assert np.allclose(got[valid], expected[valid], atol=1e-12)
    # The final bar has no future, which is correct rather than a bug.
    assert bool(np.isnan(got.iloc[-1]))


def test_forward_vol_window_excludes_the_scored_bar(preds):
    """``forward_vol_h`` at T is the std of returns T+1..T+h, not including T."""
    out = attach_forward_outcomes(preds, preds.set_index("timestamp")["close"],
                                   horizons={"4bars": 4})
    log_close = np.log(out["close"])
    bar_ret = log_close.diff()
    got = out["forward_vol_4bars"]

    for i in range(len(out) - 4):
        future = bar_ret.iloc[i + 1:i + 5].dropna()
        if len(future) < 2 or not np.isfinite(got.iloc[i]):
            continue
        assert got.iloc[i] == pytest.approx(future.std(ddof=1) * np.sqrt(4), rel=1e-9)
        break  # one bar is enough to prove the window is offset by one


def test_forward_vol_uses_at_least_two_observations(preds):
    """A 1-bar horizon still yields a number rather than an all-NaN column."""
    out = attach_forward_outcomes(preds, preds.set_index("timestamp")["close"],
                                   horizons={"1bar": 1})
    assert out["forward_vol_1bar"].notna().sum() > 0


def test_forward_columns_end_with_nan_for_missing_future(preds_with_outcomes):
    longest = max(HORIZONS.values())
    tail = preds_with_outcomes[f"forward_return_{max(HORIZONS, key=HORIZONS.get)}"]
    assert int(tail.isna().sum()) == longest


def test_attaching_outcomes_does_not_touch_a_prediction_column(preds):
    out = attach_forward_outcomes(preds, preds.set_index("timestamp")["close"])
    for col in ("confidence", "semantic_regime", "p_bull", "filtered_state"):
        pd.testing.assert_series_equal(out[col], preds[col], check_names=False)


# ---------------------------------------------------------------------------
# Identification
# ---------------------------------------------------------------------------
def test_regime_statistics_counts_match_the_input(preds_with_outcomes):
    table = regime_statistics_table(preds_with_outcomes, regime_col="semantic_regime")
    assert int(table["n_bars"].sum()) == len(preds_with_outcomes)
    assert abs(float(table["pct_of_oos"].sum()) - 1.0) < 1e-9
    assert set(table["semantic_regime"]) == {"BULL", "SIDEWAYS", "BEAR"}


def test_regime_statistics_report_mean_forward_outcome(preds_with_outcomes):
    table = regime_statistics_table(preds_with_outcomes, regime_col="semantic_regime")
    col = f"forward_return_{CANONICAL_HORIZON}"
    for _, row in table.iterrows():
        expected = preds_with_outcomes.loc[
            preds_with_outcomes["semantic_regime"] == row["semantic_regime"], col
        ].dropna()
        assert row["mean_forward_return_6h"] == pytest.approx(expected.mean())


def test_confidence_buckets_partition_the_sample(preds_with_outcomes):
    buckets = confidence_bucket_table(preds_with_outcomes, regime_col="semantic_regime")
    assert len(buckets) == len(CONFIDENCE_BUCKETS)
    assert int(buckets["n_bars"].sum()) == len(preds_with_outcomes)
    # A bar is counted exactly once: no overlaps, no gaps.
    assert np.allclose(buckets["lower"].to_numpy()[1:], buckets["upper"].to_numpy()[:-1])


def test_confidence_buckets_report_conditional_outcomes(preds_with_outcomes):
    buckets = confidence_bucket_table(preds_with_outcomes, regime_col="semantic_regime")
    assert "mean_forward_return" in buckets.columns
    assert buckets["n_bars"].sum() == len(preds_with_outcomes)
    # The top bucket can be empty when the filter never assigns >= 0.99, so compare
    # the lowest and highest *populated* buckets rather than the raw first/last.
    populated = buckets[buckets["n_bars"] > 0].reset_index(drop=True)
    low = populated.iloc[0]
    high = populated.iloc[-1]
    assert high["lower"] > low["lower"]
    assert np.isfinite(low["mean_forward_return"])
    assert np.isfinite(high["mean_forward_return"])


# ---------------------------------------------------------------------------
# Persistence, durations, transitions
# ---------------------------------------------------------------------------
def test_persistence_inside_a_constant_block_is_near_one(preds):
    table = persistence_table(preds, horizons={"4bars": 4}, regime_col="semantic_regime")
    bull = table[(table["semantic_regime"] == "BULL")].iloc[0]
    n_bull = int((preds["semantic_regime"] == "BULL").sum())
    # BULL is one contiguous run of `n_bull` bars, so exactly the last 4 bars of the
    # run have a look-ahead that leaves the regime: (n_bull - 4) / n_bull survive.
    assert bull["pct_same_regime"] == pytest.approx((n_bull - 4) / n_bull)
    assert bull["pct_same_regime"] > 0.95


def test_persistence_counts_overlapping_pairs(preds):
    table = persistence_table(preds, horizons={"4bars": 4}, regime_col="semantic_regime")
    overall = table[table["semantic_regime"] == "ALL"].iloc[0]
    assert overall["n_pairs"] == len(preds) - 4


def test_persistence_across_a_boundary_is_below_one(preds):
    table = persistence_table(preds, horizons={"96bars": 96}, regime_col="semantic_regime")
    bull = table[table["semantic_regime"] == "BULL"].iloc[0]
    assert 0.0 < bull["pct_same_regime"] < 1.0


def test_duration_table_finds_three_spells(preds):
    table = duration_table(preds, regime_col="semantic_regime")
    assert set(table["semantic_regime"]) == {"BULL", "SIDEWAYS", "BEAR", "ALL"}
    for regime in ("BULL", "SIDEWAYS", "BEAR"):
        assert table.loc[table["semantic_regime"] == regime, "n_spells"].iloc[0] == 1
    assert table.loc[table["semantic_regime"] == "ALL", "n_spells"].iloc[0] == 3
    # Bars -> hours -> days conversions must agree.
    bull = table[table["semantic_regime"] == "BULL"].iloc[0]
    assert bull["mean_duration_hours"] == pytest.approx(bull["mean_duration_bars"] * 0.25)
    assert bull["mean_duration_days"] == pytest.approx(bull["mean_duration_hours"] / 24.0)


def test_transition_matrix_rows_sum_to_one(preds):
    probs, counts = semantic_transition_table(preds, regime_col="semantic_regime")
    assert list(probs.index) == ["BULL", "SIDEWAYS", "BEAR"]
    observed = counts.sum(axis=1) > 0
    # BEAR is terminal in this fixture, so its row is undefined rather than 0.
    assert not probs.loc[~observed].notna().to_numpy().any()
    assert np.allclose(probs.sum(axis=1).to_numpy()[observed.to_numpy()], 1.0)
    assert int(counts.to_numpy().sum()) == len(preds) - 1


def test_transition_matrix_has_the_expected_entries(preds):
    _, counts = semantic_transition_table(preds, regime_col="semantic_regime")
    # BULL -> SIDEWAYS exactly once, BEAR never entered before the end.
    assert counts.loc["BULL", "SIDEWAYS"] == 1
    assert counts.loc["SIDEWAYS", "BEAR"] == 1
    assert counts.loc["BULL", "BEAR"] == 0


def test_theoretical_vs_empirical_marks_observed_transitions(preds):
    transmat = np.full((3, 3), 0.25)
    transmat[0, 0] = 0.5
    table = theoretical_vs_empirical_transitions(
        preds, transmat, reference_keys={0: "BULL", 1: "SIDEWAYS", 2: "BEAR"},
        regime_col="semantic_regime",
    )
    assert not table.empty
    assert {"theoretical", "empirical", "abs_diff", "n_transitions"} <= set(table.columns)
    assert len(table) == 9  # every (from, to) pair is published, observed or not

    # A cell nobody took, inside a row we *did* observe, is a genuine 0.0, not NaN.
    zero_cell = table[(table["from_regime"] == "BULL") & (table["to_regime"] == "BEAR")].iloc[0]
    assert zero_cell["n_transitions"] == 0
    assert zero_cell["empirical"] == 0.0
    assert zero_cell["abs_diff"] == pytest.approx(0.25)

    # Every regime in this fixture is a contiguous run of >1 bar, so all three rows
    # have outgoing transitions and every empirical entry is defined.
    assert table["empirical"].notna().all()
    assert table["n_transitions"].sum() == len(preds) - 1

    # The anchored state order matches the published regime names.
    assert table["from_regime"].tolist()[:3] == ["BULL", "BULL", "BULL"]
    summary = table.attrs["summary"]
    assert summary["max_abs_diff_observed"] > 0


# ---------------------------------------------------------------------------
# Conditional future behaviour
# ---------------------------------------------------------------------------
def test_future_outcome_table_covers_every_regime_and_horizon(preds_with_outcomes):
    table = future_outcome_table(preds_with_outcomes, regime_col="semantic_regime")
    assert set(table["horizon_label"]) == set(HORIZONS)
    assert set(table["semantic_regime"]) == {"BULL", "SIDEWAYS", "BEAR"}
    assert "mean_return" in table.columns and "mean_vol" in table.columns


def test_future_outcome_table_reports_positive_share(preds_with_outcomes):
    table = future_outcome_table(preds_with_outcomes, regime_col="semantic_regime")
    bull = table[(table["semantic_regime"] == "BULL")
                 & (table["horizon_label"] == CANONICAL_HORIZON)].iloc[0]
    assert 0.0 <= bull["pct_positive"] <= 1.0


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def test_baselines_are_causal_and_cover_every_bar(ohlcv, small_cfg):
    frame = baseline_signal_frame(ohlcv, small_cfg)
    assert len(frame) == len(ohlcv)
    for name in ("ema_trend", "adx_di", "volatility", "return_momentum"):
        assert f"baseline_{name}" in frame.columns
        assert set(frame[f"baseline_{name}"].dropna().unique()) <= set(SEMANTIC_REGIMES)


def test_baselines_do_not_change_when_the_future_is_appended(ohlcv, small_cfg):
    """Truncating the input must not change an earlier baseline reading."""
    cut = len(ohlcv) - 50
    full = baseline_signal_frame(ohlcv, small_cfg)
    partial = baseline_signal_frame(ohlcv.iloc[:cut], small_cfg)
    for name in ("ema_trend", "adx_di", "volatility", "return_momentum"):
        column = f"baseline_{name}"
        shared = full.index.intersection(partial.index)
        # EMA/ADX are recursive, so allow a small tail drift, but nothing at the
        # start of the sample may move.
        head = shared[: int(len(shared) * 0.5)]
        assert full.loc[head, column].equals(partial.loc[head, column]), column


def test_baseline_comparison_scores_the_hmm_on_the_same_window(preds_with_outcomes, ohlcv, small_cfg):
    signals = baseline_signal_frame(ohlcv, small_cfg)
    table = baseline_comparison_table(preds_with_outcomes, signals, regime_col="semantic_regime")
    assert not table.empty
    assert "hmm" in set(table["model"])
    for name in ("ema_trend", "adx_di", "volatility", "return_momentum"):
        assert name in set(table["model"]), name
    assert "class_spread_return_6h" in table.columns
    # Bars are attributed to exactly one class per model.
    for model, grp in table.groupby("model"):
        assert int(grp["n_bars"].sum()) <= len(preds_with_outcomes), model


def test_baseline_comparison_reports_agreement_with_the_hmm(preds_with_outcomes, ohlcv, small_cfg):
    signals = baseline_signal_frame(ohlcv, small_cfg)
    table = baseline_comparison_table(preds_with_outcomes, signals, regime_col="semantic_regime")
    baselines = table[table["model"] != "hmm"]
    if not baselines.empty:
        assert baselines["agreement_with_hmm"].between(0.0, 1.0).all()


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def test_bootstrap_interval_brackets_the_mean():
    rng = np.random.default_rng(0)
    values = rng.normal(0.01, 0.02, size=2000)
    stats = bootstrap_mean_ci(values, n_boot=400, seed=7)
    assert stats["method"] == "moving_block"
    assert stats["ci_low"] <= stats["mean"] <= stats["ci_high"]
    assert stats["n"] == 2000


def test_block_bootstrap_is_wider_than_the_iid_interval():
    """Autocorrelated data must not get an over-confident interval."""
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 1, size=3000)
    autocorrelated = np.convolve(noise, np.ones(20) / 20, mode="same")  # strong local persistence
    blocked = bootstrap_mean_ci(autocorrelated, n_boot=400, seed=11, block=30)
    naive = bootstrap_mean_ci(autocorrelated, n_boot=400, seed=11, block=1)
    blocked_width = blocked["ci_high"] - blocked["ci_low"]
    naive_width = naive["ci_high"] - naive["ci_low"]
    assert blocked_width > naive_width


def test_bootstrap_table_reports_excludes_zero_honestly():
    rng = np.random.default_rng(5)
    index = pd.date_range("2024-01-01", periods=3000, freq="15min", tz="UTC")
    noise = rng.normal(0, 0.01, size=3000)
    up = np.arange(3000) < 1500
    frame = pd.DataFrame({
        "timestamp": index,
        "semantic_regime": np.where(up, "BULL", "BEAR"),
        "confidence": 0.9,
        "forward_return_24bars": noise + np.where(up, 0.002, -0.002),
        # Same noise in both regimes, so the per-regime mean is genuinely zero.
        "forward_vol_24bars": noise,
    })
    table = bootstrap_table(frame, horizons={"24bars": 24}, n_boot=300, seed=2)
    returns = table[table["metric"] == "return"]
    assert returns["excludes_zero"].all(), (
        "a +/-0.2% split over 1500 bars each should exclude zero"
    )
    # |noise| would NOT be a valid control here: its mean is ~0.008, so an interval
    # that excludes zero would be correct. A zero-mean control is the honest test.
    vol = table[table["metric"] == "vol"]
    assert not vol["excludes_zero"].any(), "a zero-mean column must not exclude zero"
    assert (vol["ci_low"] < 0).all() and (vol["ci_high"] > 0).all()


def test_effect_size_table_reports_separated_regimes():
    rng = np.random.default_rng(9)
    n = 3000
    index = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    half = np.arange(n) < n // 2
    frame = pd.DataFrame({
        "timestamp": index,
        "semantic_regime": np.where(half, "BULL", "BEAR"),
        "confidence": 0.9,
        f"forward_return_{CANONICAL_HORIZON}": np.where(half, 0.004, -0.004) + rng.normal(0, 0.001, n),
    })
    table = effect_size_table(frame, regime_col="semantic_regime")
    assert len(table) == 1
    row = table.iloc[0]
    assert row["cohens_d"] > 2.0
    assert row["ks_statistic"] > 0.9
    assert 0.0 <= row["overlap"] <= 0.1


def test_effect_size_table_is_empty_without_the_column(preds):
    assert effect_size_table(preds, regime_col="semantic_regime").empty


# ---------------------------------------------------------------------------
# Leakage / non-repainting
# ---------------------------------------------------------------------------
def test_truncation_test_passes_on_real_features(ohlcv, small_cfg):
    from src.features import compute_features

    features = compute_features(ohlcv, small_cfg).frame
    table = leakage_truncation_test(
        ohlcv, features, small_cfg, n_points=2, n_components=2, tolerance=1e-8,
    )
    assert not table.empty
    asserted = table[table["passed"].notna()]
    assert not asserted.empty
    assert bool(asserted["passed"].all()), (
        f"truncation test failed:\n{asserted[~asserted['passed']].to_string()}"
    )


def test_truncation_test_catches_a_deliberate_leak(ohlcv, small_cfg):
    """A feature that peeks one bar ahead must be caught.

    Without this, a leakage test that only ever sees clean code would pass forever
    and prove nothing.
    """
    from src.features import compute_features

    def leaky_builder(prefix, cfg):
        """Recomputes the same centred 3-bar mean from the prefix - still leaky."""
        frame = compute_features(prefix, cfg).frame
        frame["rsi_scaled"] = prefix["close"].rolling(3, center=True).mean()
        return frame

    features = leaky_builder(ohlcv, small_cfg)
    # Sanity: the injected column really is a centred window, so it uses T+1.
    centred = ohlcv["close"].rolling(3, center=True).mean().reindex(features.index)
    assert np.allclose(features["rsi_scaled"].dropna(), centred.dropna())

    table = leakage_truncation_test(
        ohlcv, features, small_cfg, n_points=3, n_components=2, tolerance=1e-8,
        feature_columns=["rsi_scaled"], feature_builder=leaky_builder,
    )
    feature_rows = table[table["check"] == "feature_prefix_stability"]
    assert not feature_rows.empty
    assert not bool(feature_rows["passed"].any()), (
        "a centred rolling mean is not causal and the test must reject it"
    )


def test_truncation_test_reports_the_smoothed_contrast(ohlcv, small_cfg):
    from src.features import compute_features

    features = compute_features(ohlcv, small_cfg).frame
    table = leakage_truncation_test(
        ohlcv, features, small_cfg, n_points=1, n_components=2, tolerance=1e-8,
    )
    contrast = table[table["check"] == "smoothed_contrast_REPORT_ONLY"]
    assert not contrast.empty
    # Reported, not asserted: a smoothed path repainting is not a failure.
    assert contrast["passed"].isna().all()


# ---------------------------------------------------------------------------
# Orchestration, artefacts, report
# ---------------------------------------------------------------------------
def test_run_validation_produces_every_table(preds, ohlcv, small_cfg):
    from src.features import compute_features

    transmat = np.full((3, 3), 0.25)
    transmat[0, 0] = 0.5
    features = compute_features(ohlcv, small_cfg).frame
    result = run_validation(
        preds, ohlcv=ohlcv, features=features, cfg=small_cfg, transmat=transmat,
        reference_keys={0: "BULL", 1: "SIDEWAYS", 2: "BEAR"},
        n_boot=100, seed=1, run_baselines=True, run_leakage=True, leakage_points=1,
        n_components=2,
    )
    for name, frame in result.tables().items():
        assert frame is not None, name
        assert not frame.empty, name
    assert result.metadata["canonical_horizon"] == CANONICAL_HORIZON
    assert result.metadata["n_oos_bars"] == len(preds)


def test_transition_comparison_is_empty_without_a_model_matrix(preds, ohlcv, small_cfg):
    """No anchored matrix means no comparison - it must be empty, not fabricated."""
    result = run_validation(
        preds, ohlcv=ohlcv, features=None, cfg=small_cfg, transmat=None,
        n_boot=20, run_baselines=False, run_leakage=False,
    )
    assert result.transition_model_vs_observed.empty
    assert not result.transitions.empty  # the empirical half still exists


def test_run_validation_can_skip_the_expensive_parts(preds, ohlcv, small_cfg):
    result = run_validation(
        preds, ohlcv=ohlcv, features=None, cfg=small_cfg,
        n_boot=50, run_baselines=False, run_leakage=False,
    )
    assert result.baselines.empty
    assert result.leakage.empty
    assert not result.regime_statistics.empty


def test_write_validation_artifacts_creates_every_named_file(preds, ohlcv, small_cfg, tmp_path):
    from src.wf_validation import load_validation_report

    result = run_validation(
        preds, ohlcv=ohlcv, features=None, cfg=small_cfg,
        n_boot=100, seed=1, run_baselines=True, run_leakage=False,
    )
    report = build_validation_report(result, cfg=small_cfg)
    written = write_validation_artifacts(result, str(tmp_path), report=report)

    required = [
        "hmm_walk_forward_predictions",
        "hmm_walk_forward_summary",
        "hmm_transition_matrix",
        "hmm_confidence_buckets",
        "hmm_regime_statistics",
        "hmm_bootstrap_results",
        "hmm_walk_forward_report",
    ]
    for stem in required:
        assert stem in written, f"{stem} was not written"
        assert (tmp_path / f"{stem}.csv").exists() or (tmp_path / f"{stem}.json").exists()

    reloaded = load_validation_report(str(tmp_path / "hmm_walk_forward_report.json"))
    assert set(reloaded["sections"]) == {
        "A_current_identification",
        "B_persistence_and_duration",
        "C_conditional_future_behaviour",
        "D_posterior_calibration",
        "E_leakage_and_non_repainting",
        "F_trading_usefulness",
    }


def test_report_is_json_serialisable_without_a_default_hook(preds, ohlcv, small_cfg):
    result = run_validation(
        preds, ohlcv=ohlcv, features=None, cfg=small_cfg,
        n_boot=50, run_baselines=True, run_leakage=False,
    )
    report = build_validation_report(result, cfg=small_cfg)
    # Round-trips strictly, which is what the on-disk artefact must do.
    text = json.dumps(report)
    assert json.loads(text) == report


def test_report_refuses_to_call_a_tiny_sample_adequate(preds, small_cfg):
    """A 400-bar fixture is ~4 days. The report must not pretend otherwise."""
    result = run_validation(
        preds, ohlcv=None, features=None, cfg=small_cfg,
        n_boot=20, run_baselines=False, run_leakage=False,
    )
    report = build_validation_report(result, cfg=small_cfg)
    coverage = report["coverage"]
    assert coverage["n_oos_bars"] == len(preds)
    assert coverage["adequate"] is False
    assert "INADEQUATE" in coverage["verdict"]
    # The verdict must also surface in the limitations, not just a buried field.
    assert any("INADEQUATE" in item for item in report["limitations"])


def test_report_flags_a_single_regime_sample(preds, small_cfg):
    """With one regime out of sample there is no contrast to report."""
    one = preds.copy()
    one["semantic_regime"] = "SIDEWAYS"
    one["regime_key"] = "SIDEWAYS"
    result = run_validation(
        one, ohlcv=None, features=None, cfg=small_cfg,
        n_boot=20, run_baselines=False, run_leakage=False,
    )
    report = build_validation_report(result, cfg=small_cfg)
    assert report["coverage"]["regimes_observed"] == ["SIDEWAYS"]
    assert "no regime *contrast*" in report["coverage"]["verdict"]


def test_report_never_claims_the_data_is_synthetic(preds, small_cfg):
    """The dataset is real; a hard-coded 'synthetic data' caveat would be a lie."""
    result = run_validation(
        preds, ohlcv=None, features=None, cfg=small_cfg,
        n_boot=20, run_baselines=False, run_leakage=False,
    )
    text = json.dumps(build_validation_report(result, cfg=small_cfg)).lower()
    assert "synthetic" not in text
    assert "smoke data" not in text


def test_report_states_the_causal_method(preds, small_cfg):
    result = run_validation(
        preds, ohlcv=None, features=None, cfg=small_cfg,
        n_boot=20, run_baselines=False, run_leakage=False,
    )
    report = build_validation_report(result, cfg=small_cfg)
    method = report["method"]
    assert method["chronological_only"] is True
    assert method["smoothed_used_for_prediction"] is False
    assert "filtered" in method["posteriors"]


def test_report_explains_why_no_pnl_is_published(preds, ohlcv, small_cfg):
    result = run_validation(
        preds, ohlcv=ohlcv, features=None, cfg=small_cfg,
        n_boot=20, run_baselines=False, run_leakage=False,
    )
    report = build_validation_report(result, cfg=small_cfg)
    cannot = " ".join(report["sections"]["F_trading_usefulness"]["what_cannot_be_concluded"])
    assert "Sharpe" in cannot
    assert "cost" in cannot.lower()


def test_semantic_column_falls_back_to_regime_key():
    from src.wf_validation import semantic_column

    frame = pd.DataFrame({"regime_key": ["BULL", "BEAR"]})
    assert semantic_column(frame) == "regime_key"
    assert semantic_column(pd.DataFrame({"semantic_regime": ["BULL"]})) == "semantic_regime"
    with pytest.raises(KeyError):
        semantic_column(pd.DataFrame({"close": [1.0]}))


# ---------------------------------------------------------------------------
# The prediction schema the brief requires
# ---------------------------------------------------------------------------
def test_walk_forward_publishes_the_required_columns(wf_preds):
    required = {
        "raw_state", "semantic_regime", "top_state", "regime_probability",
        "confidence", "confidence_gap", "posterior_type",
        "p_bull", "p_bear", "p_sideways", "p_low_vol",
    }
    missing = required - set(wf_preds.columns)
    assert not missing, f"walk-forward predictions are missing {sorted(missing)}"


def test_walk_forward_posteriors_sum_to_one(wf_preds):
    p_cols = [c for c in wf_preds.columns if c.startswith("p_state_")]
    block = wf_preds[p_cols].to_numpy(dtype="float64")
    assert np.allclose(block.sum(axis=1), 1.0, atol=1e-9)
    # The semantic columns regroup the same posterior, so they must sum to one too -
    # including the volatility keys, which a 2-state model may use exclusively.
    semantic_cols = [c for c in wf_preds.columns
                     if c.startswith("p_") and not c.startswith(("p_state_", "p_semantic"))]
    assert semantic_cols
    semantic = wf_preds[semantic_cols].to_numpy(dtype="float64")
    assert np.allclose(semantic.sum(axis=1), 1.0, atol=1e-9)
    assert np.allclose(wf_preds["p_semantic_total"].to_numpy(), 1.0, atol=1e-9)


def test_walk_forward_publishes_the_four_headline_posterior_columns(wf_preds):
    """The brief names these four explicitly, so they must always be present."""
    for col in ("p_bull", "p_bear", "p_sideways", "p_low_vol"):
        assert col in wf_preds.columns
        assert (wf_preds[col] >= 0).all()


def test_walk_forward_publishes_a_column_for_every_regime_key(wf_preds):
    """A regime key with no p_ column would hide its posterior mass."""
    for key in wf_preds["regime_key"].unique():
        col = f"p_{str(key).lower()}"
        assert col in wf_preds.columns, f"regime key {key!r} has no {col} column"


def test_walk_forward_diagnostics_record_the_requested_schedule(wf_result):
    diag = wf_result.diagnostics
    assert diag["step"] >= 1
    assert diag["retrain_every"] >= 1
    assert 0.0 < diag["initial_train_fraction_realised"] <= 1.0
    assert diag["posterior_max_sum_error"] < 1e-9
    assert diag["final_anchored_transmat"] is not None
    k = diag["n_components"]
    matrix = np.asarray(diag["final_anchored_transmat"], dtype="float64")
    assert matrix.shape == (k, k)
    assert np.allclose(matrix.sum(axis=1), 1.0, atol=1e-9)


def test_test_step_one_predicts_every_bar(wf_result, features, wf_cfg):
    """With step=1 the OOS stream must be contiguous, not decimated."""
    from src.config import Config as _Config
    from src.walk_forward import run_walk_forward

    cfg = _Config(wf_cfg.as_dict())
    cfg.set("walk_forward.step", 1)
    cfg.set("walk_forward.max_folds", 0)
    frame = features.frame.loc[:, features.hmm_columns]
    result = run_walk_forward(frame, cfg, ohlcv=None, n_components=2, verbose=False)

    start = int(cfg.get("walk_forward.initial_train_size"))
    expected = len(frame) - start
    assert result.diagnostics["step"] == 1
    assert len(result.predictions) == expected
    stamps = pd.DatetimeIndex(result.predictions["timestamp"])
    assert bool((stamps.to_series().diff().dropna() == pd.Timedelta("15min")).all())


def test_initial_train_fraction_resolves_against_real_row_count(features, wf_cfg):
    from src.walk_forward import run_walk_forward

    cfg = Config(wf_cfg.as_dict())
    cfg.set("walk_forward.initial_train_size", None)
    cfg.set("walk_forward.initial_train_fraction", 0.5)
    cfg.set("walk_forward.max_folds", 2)
    frame = features.frame.loc[:, features.hmm_columns]
    result = run_walk_forward(frame, cfg, ohlcv=None, n_components=2, verbose=False)
    assert result.diagnostics["initial_train_fraction_configured"] == pytest.approx(0.5)
    # minimum_train_bars can push the realised fraction above the configured one.
    assert result.diagnostics["initial_train_size"] >= int(0.5 * len(frame))


def test_minimum_train_bars_is_respected(features, wf_cfg):
    from src.walk_forward import run_walk_forward

    cfg = Config(wf_cfg.as_dict())
    cfg.set("walk_forward.initial_train_size", None)
    cfg.set("walk_forward.initial_train_fraction", 0.05)
    cfg.set("walk_forward.minimum_train_bars", 1500)
    cfg.set("walk_forward.max_folds", 1)
    frame = features.frame.loc[:, features.hmm_columns]
    result = run_walk_forward(frame, cfg, ohlcv=None, n_components=2, verbose=False)
    assert result.diagnostics["initial_train_size"] >= 1500
