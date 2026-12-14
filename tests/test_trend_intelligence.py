"""Tests for the trend-strength intelligence subsystem.

The suite is organised around the guarantees the brief makes, not around private
implementation details:

* the indicators are causal, bounded and warm-up-masked, and survive missing data,
  zero volume, a flat market and a volatility spike;
* strength and direction are separate, so a strong bearish market cannot read bullish;
* targets are forward-only and a target at ``t`` never changes when bars after
  ``t + h`` change;
* features are prefix-stable and contain no target columns;
* the walk-forward is chronological, trains only on matured labels, keeps refit and
  forecast cadence separate, and never scores an immature row;
* predictions are immutable and outcomes live in a separate table;
* the API exposes the documented names with three mutually exclusive probability sets;
* the reporting helpers the page reads do not recompute history from today's model.

Everything runs on synthetic frames with short windows.  Any metric printed by a
test is a property of the fixture, never a benchmark of the models.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from _pytest.monkeypatch import MonkeyPatch

from src.config import Config, load_config
from src.trend_intelligence.api import API_FIELDS, TrendIntelligenceAPI
from src.trend_intelligence.bundle import (
    bundle_exists,
    frame_fingerprint,
    latest_bundle_experiment,
    load_bundle,
)
from src.trend_intelligence.classification import (
    calibrate_thresholds,
    category_from_score,
    category_label,
    label_frame,
    score_components,
    trend_direction,
    trend_score,
)
from src.trend_intelligence.config import (
    DEFAULT_CATEGORIES,
    TrendConfigError,
    model_label,
    settings_are_enabled,
    settings_from_config,
)
from src.trend_intelligence.evaluation import (
    classification_metrics,
    confusion_frame,
    per_class_frame,
)
from src.trend_intelligence.features import (
    BASE_INDICATOR_COLUMNS,
    build_feature_matrix,
)
from src.trend_intelligence.indicators import INDICATOR_DOCS, compute_indicators
from src.trend_intelligence.ledger import (
    PREDICTION_COLUMNS,
    append_outcomes,
    append_predictions,
    join_predictions_outcomes,
    ledger_meta,
    read_outcomes,
    read_predictions,
)
from src.trend_intelligence.refresh import (
    TrendRefreshError,
    refresh_predictions,
)
from src.trend_intelligence.reporting import (
    coverage_summary,
    current_state,
    forecast_matrix,
    forecasts_at_or_before,
    history_and_forecast,
    hmm_comparison_table,
    outcomes_at_or_before,
    probability_sums,
    probability_table,
    staleness,
    trend_history,
)
from src.trend_intelligence.targets import (
    DIRECTION_CLASSES,
    STRENGTH_CLASSES,
    build_target_frame,
    target_leakage_probe,
)
from src.trend_intelligence.walk_forward import TrendRunError, run_walk_forward
from tests.conftest import make_ohlcv

DEFAULT_INDICATORS = {
    "adx_period": 5,
    "adxr_period": 5,
    "aroon_period": 5,
    "efficiency_window": 5,
    "choppiness_period": 5,
    "ema_fast": 5,
    "ema_slow": 8,
    "slope_lookback": 3,
    "r2_window": 10,
    "persistence_window": 5,
    "displacement_window": 5,
    "atr_period": 5,
}


# --------------------------------------------------------------------------------------
# Configuration and fixtures
# --------------------------------------------------------------------------------------
def _build_config() -> Config:
    """Default config with short, still-valid windows for tests."""
    cfg = Config(load_config().as_dict())
    overrides = {
        "data.min_history_bars": 60,
        "walk_forward.initial_train_bars": 320,
        "walk_forward.min_train_bars": 150,
        "walk_forward.forecast_every_bars": 24,
        "walk_forward.refit_every_bars": 96,
        "walk_forward.max_origins": 12,
        "walk_forward.warmup_bars": 60,
        "walk_forward.min_calibration_rows": 50,
        "evaluation.min_samples": 10,
        "evaluation.bootstrap_reps": 40,
        "evaluation.bootstrap_block_bars": 8,
        "regime.enabled": False,
        "models.xgboost.enabled": False,
        "models.catboost.enabled": False,
        "models.lightgbm_regime.enabled": False,
        "models.tcn.enabled": False,
        "models.lstm.enabled": False,
        "models.lightgbm.n_estimators": 40,
        "models.lightgbm.num_leaves": 15,
    }
    for key, value in {**DEFAULT_INDICATORS, **overrides}.items():
        cfg.set(f"trend_intelligence.indicators.{key}" if key in DEFAULT_INDICATORS else f"trend_intelligence.{key}", value)
    return cfg


@pytest.fixture(scope="module")
def trend_settings():
    return settings_from_config(_build_config())


@pytest.fixture(scope="module")
def run_bundle(tmp_path_factory, trend_settings):
    """One small real walk-forward, written to a temporary ledger."""
    mp = MonkeyPatch()
    directory = tmp_path_factory.mktemp("trend_run")
    mp.setenv("QUANTNET_TREND_DIR", str(directory))
    try:
        cfg = _build_config()
        settings = settings_from_config(cfg)
        frame = make_ohlcv(n=1200, seed=23)
        result = run_walk_forward(
            frame,
            cfg=cfg,
            settings=settings,
            experiment_id="pytest-trend",
            write_ledger=True,
            write_artifacts=True,
            max_origins=12,
        )
        yield SimpleNamespace(
            cfg=cfg,
            settings=settings,
            frame=frame,
            result=result,
            directory=directory,
        )
    finally:
        mp.undo()


def _extend_ohlcv(frame: pd.DataFrame, bars: int = 60, seed: int = 9) -> pd.DataFrame:
    """Append plausible bars after ``frame`` without touching the existing rows."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(
        frame.index[-1] + pd.Timedelta(minutes=15), periods=bars, freq="15min"
    )
    steps = rng.normal(0, 0.0015, bars)
    close = float(frame["close"].iloc[-1]) * np.exp(np.cumsum(steps))
    open_ = np.concatenate([[float(frame["close"].iloc[-1])], close[:-1]])
    spread = np.abs(rng.normal(0, 0.0008, bars)) + 0.0002
    extra = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * (1.0 + spread),
            "low": np.minimum(open_, close) * (1.0 - spread),
            "close": close,
            "volume": rng.uniform(1.0, 5.0, bars),
        },
        index=index,
    )
    return pd.concat([frame, extra])


@pytest.fixture(scope="module")
def refresh_bundle(tmp_path_factory):
    """A walk-forward with a saved bundle plus a predict-only refresh of it."""
    mp = MonkeyPatch()
    directory = tmp_path_factory.mktemp("trend_refresh")
    mp.setenv("QUANTNET_TREND_DIR", str(directory))
    try:
        cfg = _build_config()
        cfg.set("trend_intelligence.walk_forward.forecast_every_bars", 1)
        settings = settings_from_config(cfg)
        frame = make_ohlcv(n=900, seed=31)
        result = run_walk_forward(
            frame,
            cfg=cfg,
            settings=settings,
            experiment_id="pytest-refresh",
            max_origins=6,
        )
        extended = _extend_ohlcv(frame, bars=60)
        refreshed = refresh_predictions(
            extended,
            cfg=cfg,
            settings=settings,
            experiment_id="pytest-refresh",
        )
        yield SimpleNamespace(
            cfg=cfg,
            settings=settings,
            frame=frame,
            extended=extended,
            result=result,
            refresh=refreshed,
            directory=directory,
        )
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def trend_indicator_set(trend_settings):
    frame = make_ohlcv(n=900, seed=5)
    indicators = compute_indicators(frame, trend_settings)
    thresholds = calibrate_thresholds(trend_score(indicators.frame, trend_settings), trend_settings)
    state = label_frame(indicators.frame, thresholds, trend_settings)
    return frame, indicators, state, thresholds


def _linear_frame(n: int, slope: float) -> pd.DataFrame:
    """A clean deterministic trend with a small bid-ask spread and no noise."""
    # Start high enough that a negative slope never drives the price through zero,
    # which would make log(close) undefined and is not a market condition.
    close = 1000.0 + float(slope) * np.arange(n, dtype="float64")
    high = close * 1.0005
    low = close * 0.9995
    open_ = np.concatenate([[close[0]], close[:-1]])
    index = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.full(n, 1000.0),
        },
        index=index,
    )


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
def test_settings_resolve_all_five_horizons(trend_settings):
    assert trend_settings.horizon_bars == {
        "1h": 4,
        "3h": 12,
        "6h": 24,
        "12h": 48,
        "24h": 96,
    }
    assert trend_settings.primary_horizon == "6h"
    assert trend_settings.primary_bars == 24
    assert trend_settings.horizon("6h").hours == 6.0
    assert trend_settings.max_horizon_bars == 96
    assert trend_settings.categories == DEFAULT_CATEGORIES


def test_settings_enable_mandatory_baseline_and_disable_optional_networks(trend_settings):
    assert "persistence" in trend_settings.enabled_models
    assert "lightgbm" in trend_settings.enabled_models
    assert "xgboost" not in trend_settings.enabled_models
    assert "catboost" not in trend_settings.enabled_models
    assert "tcn" not in trend_settings.enabled_models
    assert "lstm" not in trend_settings.enabled_models
    assert trend_settings.models["persistence"]["enabled"] is True
    assert model_label("lightgbm_regime") == "LightGBM + causal HMM"


def test_artifacts_directory_can_be_redirected_without_changing_the_hash(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTNET_TREND_DIR", str(tmp_path / "one"))
    first = settings_from_config(_build_config())
    monkeypatch.setenv("QUANTNET_TREND_DIR", str(tmp_path / "two"))
    second = settings_from_config(_build_config())
    assert first.artifacts_dir != second.artifacts_dir
    assert first.config_hash() == second.config_hash()


def test_config_hash_changes_when_a_scored_setting_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTNET_TREND_DIR", str(tmp_path / "trend"))
    base = settings_from_config(_build_config())
    cfg = _build_config()
    cfg.set("trend_intelligence.score.neutral_band", 0.25)
    changed = settings_from_config(cfg)
    assert changed.config_hash() != base.config_hash()


@pytest.mark.parametrize(
    "dotted,value,fragment",
    [
        ("classification.thresholds", [20.0, 40.0, 60.0], "thresholds"),
        ("walk_forward.initial_train_bars", 10, "initial_train_bars"),
        ("score.neutral_band", 2.0, "neutral_band"),
        ("targets.ranging_category", "Impossible", "ranging_category"),
        ("models.tcn.enabled", "maybe", "enabled"),
    ],
)
def test_malformed_config_values_raise_with_the_field_name(tmp_path, monkeypatch, dotted, value, fragment):
    monkeypatch.setenv("QUANTNET_TREND_DIR", str(tmp_path / "trend"))
    cfg = _build_config()
    cfg.set(f"trend_intelligence.{dotted}", value)
    with pytest.raises(TrendConfigError) as info:
        settings_from_config(cfg)
    assert fragment in str(info.value)


def test_disabled_block_is_reported_not_raised(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTNET_TREND_DIR", str(tmp_path / "trend"))
    cfg = _build_config()
    cfg.set("trend_intelligence.enabled", False)
    settings = settings_from_config(cfg)
    assert settings_are_enabled(settings) is False


# --------------------------------------------------------------------------------------
# Indicators
# --------------------------------------------------------------------------------------
def test_indicator_columns_and_documented_formulas(trend_indicator_set, trend_settings):
    _, indicators, _, _ = trend_indicator_set
    required = set(BASE_INDICATOR_COLUMNS) | {
        "adx",
        "adxr",
        "aroon_up",
        "aroon_down",
        "aroon_osc",
        "efficiency_ratio",
        "choppiness",
        "trend_r2",
        "trend_persistence",
        "directional_strength",
        "displacement_atr",
        "atr",
    }
    assert required.issubset(indicators.frame.columns)
    for name in required - {"atr"}:
        assert name in INDICATOR_DOCS, name
    assert indicators.warmup_bars >= 2 * trend_settings.indicators["adx_period"]


def test_warmup_is_missing_not_zero(trend_indicator_set, trend_settings):
    _, indicators, _, _ = trend_indicator_set
    adx = indicators.frame["adx"]
    warm = 2 * int(trend_settings.indicators["adx_period"])
    assert adx.iloc[:warm].isna().all()
    assert np.isfinite(adx.iloc[warm])


def test_indicators_are_bounded(trend_indicator_set):
    _, indicators, _, _ = trend_indicator_set
    frame = indicators.frame
    assert frame["efficiency_ratio"].dropna().between(0.0, 1.0).all()
    assert frame["choppiness"].dropna().between(0.0, 100.0).all()
    assert frame["trend_r2"].dropna().between(0.0, 1.0).all()
    assert frame["trend_persistence"].dropna().between(0.0, 1.0).all()
    assert frame["aroon_osc"].dropna().between(-100.0, 100.0).all()
    assert frame["directional_strength"].dropna().between(-1.0, 1.0).all()


def test_indicators_are_prefix_stable(trend_settings):
    """Appending future bars must not change an already-computed row."""
    frame = make_ohlcv(n=700, seed=31)
    full = compute_indicators(frame, trend_settings)
    prefix = compute_indicators(frame.iloc[:500], trend_settings)
    pd.testing.assert_frame_equal(
        full.frame.iloc[:500],
        prefix.frame,
        check_exact=False,
        rtol=1e-9,
        atol=1e-12,
    )


def test_zero_volume_does_not_change_the_score(trend_settings):
    frame = make_ohlcv(n=700, seed=32)
    zero = frame.copy()
    zero["volume"] = 0.0
    first = compute_indicators(frame, trend_settings)
    second = compute_indicators(zero, trend_settings)
    pd.testing.assert_series_equal(
        trend_score(first.frame, trend_settings),
        trend_score(second.frame, trend_settings),
        check_names=False,
    )


def test_missing_values_do_not_crash_and_recover(trend_settings):
    frame = make_ohlcv(n=800, seed=33)
    broken = frame.copy()
    broken.iloc[350, broken.columns.get_loc("close")] = np.nan
    broken.iloc[350, broken.columns.get_loc("high")] = np.nan
    indicators = compute_indicators(broken, trend_settings)
    score = trend_score(indicators.frame, trend_settings)
    warm = 2 * int(trend_settings.indicators["adx_period"])
    assert score.iloc[:warm].isna().all()
    # After the longest lookback has passed the NaN, values are finite again.
    assert np.isfinite(score.iloc[-1])
    assert indicators.frame.iloc[-1].notna().any()


def test_flat_market_never_raises(trend_settings):
    close = np.full(700, 100.0)
    index = pd.date_range("2024-01-01", periods=700, freq="15min", tz="UTC")
    flat = pd.DataFrame(
        {
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": np.zeros(700),
        },
        index=index,
    )
    indicators = compute_indicators(flat, trend_settings)
    score = trend_score(indicators.frame, trend_settings)
    direction = trend_direction(indicators.frame, trend_settings)
    assert len(score) == len(flat)
    # A constant market can legitimately produce no score; it must never produce a
    # fabricated strong trend.
    latest = score.iloc[-1]
    assert not np.isfinite(latest) or float(latest) < 20.0
    assert direction.iloc[-1] in (None, "NEUTRAL") or pd.isna(direction.iloc[-1])


def test_strong_bull_is_bullish_and_high_scoring(trend_settings):
    frame = _linear_frame(700, slope=0.25)
    indicators = compute_indicators(frame, trend_settings)
    score = trend_score(indicators.frame, trend_settings)
    direction = trend_direction(indicators.frame, trend_settings)
    assert float(score.iloc[-1]) > 40.0
    assert direction.iloc[-1] == "BULL"


def test_strong_bear_is_bearish_never_bullish(trend_settings):
    frame = _linear_frame(700, slope=-0.25)
    indicators = compute_indicators(frame, trend_settings)
    score = trend_score(indicators.frame, trend_settings)
    direction = trend_direction(indicators.frame, trend_settings)
    thresholds = calibrate_thresholds(score, trend_settings)
    state = label_frame(indicators.frame, thresholds, trend_settings)
    latest = state.iloc[-1]
    label = category_label(
        latest["trend_category"],
        latest["trend_direction"],
        ranging_category=trend_settings.targets["ranging_category"],
    )
    assert float(score.iloc[-1]) > 40.0
    assert direction.iloc[-1] == "BEAR"
    assert "bearish" in label.lower()
    assert "bull" not in label.lower()


def test_a_volatility_spike_does_not_break_the_series(trend_settings):
    frame = _linear_frame(700, slope=0.2)
    spike = frame.copy()
    spike.iloc[400, spike.columns.get_loc("high")] *= 6.0
    spike.iloc[400, spike.columns.get_loc("low")] *= 0.2
    spike.iloc[400, spike.columns.get_loc("close")] *= 1.5
    indicators = compute_indicators(spike, trend_settings)
    score = trend_score(indicators.frame, trend_settings)
    assert np.isfinite(score.iloc[-1])
    assert score.dropna().between(0.0, 100.0).all()


def test_score_components_are_bounded_and_weighted(trend_indicator_set, trend_settings):
    _, indicators, _, _ = trend_indicator_set
    components = score_components(indicators.frame, trend_settings)
    assert list(components.columns) == list(
        ("adx", "adxr", "aroon", "efficiency", "choppiness", "ema_separation",
         "slope_atr", "r_squared", "persistence", "directional_movement", "displacement")
    )
    values = components.dropna().to_numpy(dtype="float64")
    assert np.all(values >= -1e-12) and np.all(values <= 1.0 + 1e-12)


# --------------------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------------------
def test_category_cut_points_are_monotonic_and_bounded(trend_indicator_set, trend_settings):
    _, indicators, _, _ = trend_indicator_set
    scores = trend_score(indicators.frame, trend_settings).dropna()
    cuts = calibrate_thresholds(scores, trend_settings)
    assert len(cuts) == 4
    assert all(0.0 <= c <= 100.0 for c in cuts)
    assert all(b > a for a, b in zip(cuts, cuts[1:]))


def test_category_mapping_matches_the_configured_order(trend_settings):
    cuts = [20.0, 40.0, 60.0, 80.0]
    assert category_from_score(0.0, cuts, trend_settings.categories) == "Very Weak"
    assert category_from_score(20.0, cuts, trend_settings.categories) == "Weak"
    assert category_from_score(50.0, cuts, trend_settings.categories) == "Moderate"
    assert category_from_score(75.0, cuts, trend_settings.categories) == "Strong"
    assert category_from_score(99.9, cuts, trend_settings.categories) == "Very Strong"
    assert category_from_score(float("nan"), cuts, trend_settings.categories) is None


def test_direction_and_strength_are_separate_in_the_label():
    assert category_label("Strong", "BEAR") == "Strong bearish"
    assert category_label("Strong", "BULL") == "Strong bullish"
    assert category_label("Very Weak", "BULL") == "Neutral / ranging"
    assert category_label("Moderate", "NEUTRAL") == "Neutral / ranging"
    assert "bull" not in category_label("Very Strong", "BEAR").lower()


# --------------------------------------------------------------------------------------
# Targets
# --------------------------------------------------------------------------------------
def test_target_is_the_future_score(trend_indicator_set, trend_settings):
    _, indicators, state, thresholds = trend_indicator_set
    targets = build_target_frame(
        indicators.frame["close"], indicators.frame["atr"], state, thresholds, trend_settings
    )
    horizon = 24
    frame = targets[horizon].frame
    origin = 500
    expected = state["trend_score"].iloc[origin + horizon]
    actual = frame["target_score"].iloc[origin]
    assert np.isfinite(actual)
    assert actual == pytest.approx(expected)


def test_targets_do_not_look_past_their_own_horizon(trend_indicator_set, trend_settings):
    _, indicators, state, thresholds = trend_indicator_set
    probe = target_leakage_probe(
        indicators.frame["close"],
        indicators.frame["atr"],
        state,
        horizon=24,
        thresholds=thresholds,
        settings=trend_settings,
        cut=500,
    )
    assert probe["n_compared"] > 0
    assert probe["max_abs_diff"] == pytest.approx(0.0, abs=1e-12)


def test_continuation_is_undefined_for_a_neutral_origin(trend_indicator_set, trend_settings):
    _, indicators, state, thresholds = trend_indicator_set
    targets = build_target_frame(
        indicators.frame["close"], indicators.frame["atr"], state, thresholds, trend_settings
    )
    frame = targets[24].frame
    neutral = frame.loc[state["trend_direction"] == "NEUTRAL"]
    if not neutral.empty:
        assert neutral["target_continuation"].isna().all()
        assert neutral["target_reversal"].isna().all()
    directional = frame.loc[state["trend_direction"].isin(["BULL", "BEAR"])].dropna(
        subset=["target_continuation", "target_reversal", "target_ranging"]
    )
    assert set(directional["target_continuation"].unique()).issubset({0.0, 1.0})
    assert (
        directional["target_continuation"]
        + directional["target_reversal"]
        + directional["target_ranging"]
        == 1.0
    ).all()


def test_strength_event_respects_the_threshold(trend_indicator_set, trend_settings):
    _, indicators, state, thresholds = trend_indicator_set
    targets = build_target_frame(
        indicators.frame["close"], indicators.frame["atr"], state, thresholds, trend_settings
    )
    frame = targets[24].frame.dropna(subset=["target_delta_score", "target_strength_event"])
    threshold = float(trend_settings.targets["strength_change_threshold"])
    assert (frame.loc[frame["target_delta_score"] >= threshold, "target_strength_event"] == "strengthening").all()
    assert (frame.loc[frame["target_delta_score"] <= -threshold, "target_strength_event"] == "weakening").all()
    assert set(frame["target_strength_event"].unique()).issubset(set(STRENGTH_CLASSES))


# --------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------
def test_features_are_prefix_stable_and_have_no_targets(trend_indicator_set, trend_settings):
    frame, indicators, state, _ = trend_indicator_set
    full = build_feature_matrix(indicators.frame, state, frame["close"], trend_settings)
    prefix = build_feature_matrix(
        indicators.frame.iloc[:600], state.iloc[:600], frame["close"].iloc[:600], trend_settings
    )
    assert not any(str(c).startswith("target_") for c in full.columns)
    assert not any("future" in str(c).lower() for c in full.columns)
    pd.testing.assert_frame_equal(
        full.iloc[:600], prefix, check_exact=False, rtol=1e-9, atol=1e-12
    )


# --------------------------------------------------------------------------------------
# Walk-forward, ledger, metrics
# --------------------------------------------------------------------------------------
def test_walk_forward_produces_every_horizon_for_every_model(run_bundle):
    result = run_bundle.result
    assert not result.predictions.empty
    assert set(result.predictions["model"].unique()) == {"persistence", "lightgbm"}
    assert set(result.predictions["horizon_label"].unique()) == {"1h", "3h", "6h", "12h", "24h"}
    # The in-memory frame keeps model outputs; the persisted ledger is coerced to
    # the canonical prediction schema.
    stored = read_predictions(run_bundle.settings)
    assert set(PREDICTION_COLUMNS).issubset(stored.columns)
    assert len(stored) == len(result.predictions)
    assert result.metadata["n_segments"] >= 1
    assert len(result.outcomes) < len(result.predictions)


def test_origins_are_chronological_and_respect_the_forecast_cadence(run_bundle):
    result = run_bundle.result
    settings = run_bundle.settings
    every = int(settings.walk_forward["forecast_every_bars"])
    for (_, label), group in result.predictions.groupby(["model", "horizon_label"]):
        stamps = pd.to_datetime(group["timestamp"], utc=True).sort_values()
        assert stamps.is_monotonic_increasing
        deltas = stamps.diff().dropna()
        assert all(int(delta / pd.Timedelta(minutes=settings.bar_minutes)) % every == 0 for delta in deltas)
    origins = pd.to_datetime(result.predictions["timestamp"], utc=True)
    assert origins.min() >= run_bundle.frame.index[int(settings.walk_forward["initial_train_bars"])]


def test_training_rows_end_before_the_forecast_and_before_label_maturity(run_bundle):
    frame = run_bundle.result.predictions
    for _, row in frame.iterrows():
        train_end = pd.Timestamp(row["train_end"])
        origin = pd.Timestamp(row["timestamp"])
        assert train_end < origin
        horizon = int(row["horizon_bars"])
        assert int(row["n_train"]) > 0
        assert int(row["refit_index"]) <= int(row["origin_index"])
        # The fitted label horizon must have matured before the fit origin.
        assert pd.Timestamp(row["refit_timestamp"]) - train_end >= pd.Timedelta(
            minutes=run_bundle.settings.bar_minutes * horizon
        )


def test_outcomes_are_only_attached_when_matured(run_bundle):
    result = run_bundle.result
    outcomes = result.outcomes
    assert outcomes["matured"].astype(bool).all()
    assert outcomes["outcome_timestamp"].notna().all()
    assert (pd.to_datetime(outcomes["outcome_timestamp"], utc=True)
            > pd.to_datetime(outcomes["origin_timestamp"], utc=True)).all()
    joined = join_predictions_outcomes(result.predictions, outcomes)
    matured = pd.to_numeric(joined["matured"], errors="coerce").fillna(0) > 0
    assert matured.sum() == len(outcomes)


def test_metrics_only_use_matured_rows(run_bundle):
    result = run_bundle.result
    metrics = result.metrics
    assert not metrics.empty
    expected = (
        result.outcomes.groupby(["model", "horizon_label"]).size().to_dict()
    )
    for _, row in metrics.iterrows():
        assert int(row["n_matured"]) == int(expected[(row["model"], row["horizon_label"])])


def test_probability_sets_sum_to_one(run_bundle):
    predictions = run_bundle.result.predictions
    strength = predictions[["prob_weakening", "prob_stable", "prob_strengthening"]].sum(axis=1)
    direction = predictions[["prob_bear", "prob_neutral", "prob_bull"]].sum(axis=1)
    assert np.allclose(strength.to_numpy(dtype="float64"), 1.0, atol=1e-6)
    assert np.allclose(direction.to_numpy(dtype="float64"), 1.0, atol=1e-6)
    directional = predictions.loc[predictions["current_direction"].isin(["BULL", "BEAR"])]
    event = directional[["prob_continuation", "prob_reversal", "prob_ranging"]].sum(axis=1)
    assert np.allclose(event.to_numpy(dtype="float64"), 1.0, atol=1e-6)
    neutral = predictions.loc[predictions["current_direction"] == "NEUTRAL"]
    if not neutral.empty:
        assert neutral["prob_continuation"].isna().all()
        assert neutral["prob_reversal"].isna().all()


def test_forecast_rows_carry_provenance(run_bundle):
    frame = run_bundle.result.predictions
    for column in (
        "experiment_id", "model_version", "feature_set", "config_hash",
        "calibration_active", "refit_timestamp", "n_train",
    ):
        assert column in frame.columns
        assert frame[column].notna().all(), column
    assert (frame["config_hash"] == run_bundle.settings.config_hash()).all()


def test_ledger_is_immutable_and_outcomes_are_separate(run_bundle):
    settings = run_bundle.settings
    predictions = read_predictions(settings)
    outcomes = read_outcomes(settings)
    assert len(predictions) == len(run_bundle.result.predictions)
    assert len(outcomes) == len(run_bundle.result.outcomes)
    # The metadata is correct as written by the run itself, before any duplicate
    # re-append refreshes it.
    initial_meta = ledger_meta(settings)
    assert initial_meta["predictions"]["rows"] == len(predictions)
    assert initial_meta["outcomes"]["rows"] == len(outcomes)
    outcomes_meta = ledger_meta(settings)
    assert outcomes_meta["predictions"]["rows"] == len(predictions)
    outcomes_meta_file = json.loads(
        settings.outcomes_path().with_suffix(".meta.json").read_text(encoding="utf-8")
    )
    assert outcomes_meta_file["predictions"]["rows"] == len(predictions)
    assert outcomes_meta_file["outcomes"]["rows"] == len(outcomes)
    # Re-appending identical content is a no-op, not a duplicate.
    summary = append_predictions(run_bundle.result.predictions, settings)
    assert summary["written"] == 0
    assert summary["total"] == len(predictions)
    # Changing one value under the same id is refused.
    changed = run_bundle.result.predictions.iloc[[0]].copy()
    changed.loc[:, "predicted_score"] = changed["predicted_score"] + 1.0
    with pytest.raises(ValueError, match="immutable"):
        append_predictions(changed, settings)
    # Outcomes are written to the outcomes table, never merged back.
    assert "actual_score" not in predictions.columns
    assert "predicted_score" not in outcomes.columns
    meta = ledger_meta(settings)
    assert meta["predictions"]["rows"] == len(predictions)
    assert meta["outcomes"]["rows"] == len(outcomes)


def test_experiment_artifacts_and_metadata_are_written(run_bundle):
    from src.trend_intelligence.artifacts import latest_experiment, list_experiments

    settings = run_bundle.settings
    table = list_experiments(settings)
    assert not table.empty
    assert latest_experiment(settings) == run_bundle.result.experiment_id
    directory = Path(run_bundle.result.artifact_dir)
    assert (directory / "metadata.json").exists()
    assert (directory / "predictions.csv").exists()
    assert (directory / "outcomes.csv").exists()
    meta = run_bundle.result.metadata
    assert meta["experiment_id"] == run_bundle.result.experiment_id
    assert meta["thresholds_calibrated_on"].startswith("quantiles of the training")
    assert "refit_every_bars" in meta and "forecast_every_bars" in meta
    assert meta["refit_every_bars"] != meta["forecast_every_bars"]
    assert meta["failures"] == []


def test_model_bundle_is_saved_and_matches_the_run(refresh_bundle):
    settings = refresh_bundle.settings
    assert bundle_exists(settings, "pytest-refresh")
    assert latest_bundle_experiment(settings) == "pytest-refresh"
    blob = load_bundle(settings, "pytest-refresh")
    meta = refresh_bundle.result.metadata
    assert blob["data_start"] == str(refresh_bundle.frame.index[0])
    assert blob["data_end"] == str(refresh_bundle.frame.index[-1])
    assert blob["data_fingerprint"] == frame_fingerprint(refresh_bundle.frame)
    assert blob["thresholds"] == list(meta["thresholds"])
    assert set(blob["models"]) == set(meta["active_models"])
    assert blob["last_fit_origin"] == int(
        refresh_bundle.result.predictions["refit_index"].max()
    )
    assert blob["settings"].config_hash() == blob["config_hash"]


def test_predict_only_refresh_appends_only_later_bars(refresh_bundle):
    settings = refresh_bundle.settings
    refreshed = refresh_bundle.refresh
    old_last = refresh_bundle.result.predictions["timestamp"].max()
    stored = read_predictions(settings)
    scope = stored.loc[stored["experiment_id"] == "pytest-refresh"]
    appended = scope.loc[scope["timestamp"] > old_last]
    assert refreshed.new_origins > 0
    assert len(appended) == refreshed.new_predictions
    assert refreshed.new_predictions == (
        refreshed.new_origins * len(refreshed.models) * len(settings.horizons)
    )
    assert appended["timestamp"].min() > old_last
    assert appended["timestamp"].max() == refresh_bundle.extended.index[-1]
    assert appended["prediction_id"].is_unique
    # Every appended row points at the same frozen fit, not a new one.
    assert appended["refit_index"].nunique() == 1
    blob = load_bundle(settings, "pytest-refresh")
    assert int(appended["refit_index"].iloc[0]) == blob["last_fit_origin"]
    assert set(appended["config_hash"]) == {blob["config_hash"]}


def test_refresh_is_idempotent_and_leaves_existing_rows_untouched(refresh_bundle):
    settings = refresh_bundle.settings
    old_last = refresh_bundle.result.predictions["timestamp"].max()
    before = read_predictions(settings)
    old_rows = (
        before.loc[before["timestamp"] <= old_last]
        .sort_values("prediction_id")
        .reset_index(drop=True)
    )
    again = refresh_predictions(
        refresh_bundle.extended,
        cfg=refresh_bundle.cfg,
        settings=settings,
        experiment_id="pytest-refresh",
    )
    after = read_predictions(settings)
    old_rows_after = (
        after.loc[after["timestamp"] <= old_last]
        .sort_values("prediction_id")
        .reset_index(drop=True)
    )
    assert again.new_predictions == 0
    assert again.new_origins == 0
    pd.testing.assert_frame_equal(old_rows, old_rows_after)


def test_refresh_refuses_a_window_that_no_longer_matches(refresh_bundle):
    truncated = refresh_bundle.extended.iloc[5:]
    with pytest.raises(TrendRefreshError, match="alignment"):
        refresh_predictions(
            truncated,
            cfg=refresh_bundle.cfg,
            settings=refresh_bundle.settings,
            experiment_id="pytest-refresh",
        )


def test_refresh_refuses_revised_history(refresh_bundle):
    """Appending is allowed; silently mixing a different file is not."""
    tampered = refresh_bundle.extended.copy()
    close = tampered.columns.get_loc("close")
    tampered.iloc[10, close] = float(tampered.iloc[10, close]) * 1.01
    with pytest.raises(TrendRefreshError, match="no longer match"):
        refresh_predictions(
            tampered,
            cfg=refresh_bundle.cfg,
            settings=refresh_bundle.settings,
            experiment_id="pytest-refresh",
        )


def test_coverage_reports_actual_counts_not_the_target(run_bundle):
    coverage = coverage_summary(
        run_bundle.result.predictions,
        run_bundle.result.outcomes,
        run_bundle.settings,
    )
    assert not coverage.empty
    assert set(coverage["model"]) == {"persistence", "lightgbm"}
    # The fixture is far below 1,000 matured points; the flag must be honest.
    assert coverage["meets_1000_oos"].sum() == 0


def test_a_too_short_frame_is_refused_with_a_clear_message(trend_settings):
    frame = make_ohlcv(n=250, seed=44)
    with pytest.raises(TrendRunError):
        run_walk_forward(
            frame,
            settings=trend_settings,
            write_ledger=False,
            write_artifacts=False,
        )


# --------------------------------------------------------------------------------------
# API and reporting helpers
# --------------------------------------------------------------------------------------
def test_api_exposes_the_documented_fields(run_bundle):
    api = TrendIntelligenceAPI(cfg=run_bundle.cfg, settings=run_bundle.settings)
    snapshot = api.snapshot(horizon="6h", last_candle_timestamp=run_bundle.frame.index[-1])
    assert snapshot["available"] is True
    assert snapshot["forecast_horizon"] == "6h"
    for name in API_FIELDS:
        assert name in snapshot, name
        assert snapshot[name] is not None
    assert snapshot["trend_direction"] in DIRECTION_CLASSES
    assert snapshot["trend_strength_category"] in DEFAULT_CATEGORIES
    assert 0.0 <= snapshot["trend_strength_score"] <= 100.0
    sums = snapshot["probabilities_sum"]
    assert sums["strength"] == pytest.approx(1.0, abs=1e-6)
    assert sums["future_direction"] == pytest.approx(1.0, abs=1e-6)
    assert snapshot["stale"] in (True, False)


def test_api_distinguishes_unchecked_freshness_from_stale(run_bundle):
    """No candle timestamp means "unknown", not "stale" and not "fresh"."""
    api = TrendIntelligenceAPI(cfg=run_bundle.cfg, settings=run_bundle.settings)
    snapshot = api.snapshot(horizon="6h")
    assert snapshot["stale"] is None
    assert snapshot["age_bars"] is None
    assert "freshness not checked" in snapshot["note"]


def test_api_returns_unavailable_instead_of_fabricating(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTNET_TREND_DIR", str(tmp_path / "empty"))
    cfg = _build_config()
    api = TrendIntelligenceAPI(cfg=cfg)
    snapshot = api.snapshot(horizon="6h")
    assert snapshot["available"] is False
    assert snapshot["stale"] is True
    assert "no prediction" in snapshot["note"]


def test_reporting_current_state_and_history_are_causal(trend_settings):
    frame = _linear_frame(900, slope=0.2)
    state = current_state(frame, trend_settings)
    assert state["available"] is True
    assert state["trend_direction"] == "BULL"
    assert state["trend_score"] > 40.0
    history = trend_history(frame, trend_settings, tail=200)
    assert len(history) == 200
    assert history["timestamp"].is_monotonic_increasing
    assert history["timestamp"].iloc[-1] == frame.index[-1]
    assert history["trend_score"].dropna().between(0.0, 100.0).all()


def test_reporting_separates_history_and_forecast(run_bundle):
    history, forecast = history_and_forecast(
        run_bundle.frame,
        run_bundle.result.predictions,
        run_bundle.settings,
        model="lightgbm",
        horizon="6h",
        history_tail=300,
    )
    assert not history.empty
    assert not forecast.empty
    assert history["timestamp"].max() <= run_bundle.frame.index[-1]
    row = forecast.iloc[-1]
    assert pd.Timestamp(row["forecast_end"]) > pd.Timestamp(row["timestamp"])
    assert row["horizon_label"] == "6h"


def test_reporting_probability_table_keeps_sets_separate(run_bundle):
    row = run_bundle.result.predictions.iloc[0]
    table = probability_table(row)
    assert set(table["set"]) == {"strength change", "direction outcome"}
    sums = probability_sums(row)
    assert sums["strength"] == pytest.approx(1.0, abs=1e-6)
    assert sums["future_direction"] == pytest.approx(1.0, abs=1e-6)


def test_reporting_staleness_distinguishes_one_bar_from_many():
    fresh = staleness("2024-01-01 00:15", "2024-01-01 00:30", 15)
    assert fresh["stale"] is False
    stale = staleness("2024-01-01 00:00", "2024-01-01 02:00", 15)
    assert stale["stale"] is True
    assert stale["bars_behind"] == 8
    assert "8 bars behind" in stale["note"]


def test_reporting_staleness_rejects_a_positional_index():
    """A bare integer must not become 1970-01-01 and a fake negative age."""
    age = staleness("2024-01-01 00:00", 2200, 15)
    assert age["stale"] is True
    assert age["bars_behind"] is None
    assert age["last_candle"] is None
    assert "not a real timestamp" in age["note"]
    assert "1970" not in age["note"]


def test_reporting_staleness_flags_data_older_than_the_ledger():
    age = staleness("2024-01-02 00:00", "2024-01-01 00:00", 15)
    assert age["stale"] is True
    assert age["bars_behind"] == -96
    assert "earlier than the latest prediction" in age["note"]
    assert "up to date" not in age["note"]


def test_reporting_forecasts_at_or_before_is_strictly_causal():
    frame = pd.DataFrame(
        {
            "prediction_id": ["a", "b", "c"],
            "timestamp": pd.to_datetime(
                ["2024-01-01T01:00Z", "2024-01-02T00:00Z", "2024-01-03T00:00Z"]
            ),
        }
    )
    cutoff = pd.Timestamp("2024-01-02T00:00Z")
    subset = forecasts_at_or_before(frame, cutoff)
    assert list(subset["prediction_id"]) == ["a", "b"]
    assert subset["timestamp"].max() <= cutoff


def test_reporting_forecasts_at_or_before_rejects_a_positional_cutoff():
    frame = pd.DataFrame(
        {
            "prediction_id": ["a", "b"],
            "timestamp": pd.to_datetime(["2024-01-01T00:00Z", "2024-01-02T00:00Z"]),
        }
    )
    # A bare integer is a row position, not an epoch timestamp.
    assert forecasts_at_or_before(frame, 2200).empty


def test_reporting_outcomes_at_or_before_uses_the_maturity_clock():
    frame = pd.DataFrame(
        {
            "prediction_id": ["a", "b", "c"],
            "outcome_timestamp": pd.to_datetime(
                ["2024-01-01T02:00Z", "2024-01-03T02:00Z", None]
            ),
            "matured": [True, True, pd.NA],
            "actual_score": [10.0, 20.0, None],
        }
    )
    cutoff = pd.Timestamp("2024-01-02T00:00Z")
    subset = outcomes_at_or_before(frame, cutoff)
    assert list(subset["prediction_id"]) == ["a"]
    assert subset["actual_score"].notna().all()


def test_reporting_outcomes_at_or_before_excludes_immature_rows():
    frame = pd.DataFrame(
        {
            "prediction_id": ["a"],
            "outcome_timestamp": pd.to_datetime(["2024-01-01T02:00Z"]),
            "matured": [pd.NA],
            "actual_score": [10.0],
        }
    )
    assert outcomes_at_or_before(frame, pd.Timestamp("2024-01-02T00:00Z")).empty


def test_reporting_hmm_comparison_selects_only_the_context_pair():
    frame = pd.DataFrame(
        {
            "model_a": ["lightgbm_regime", "lightgbm_regime", "lightgbm"],
            "model_b": ["lightgbm", "persistence", "persistence"],
            "horizon_label": ["6h", "6h", "6h"],
            "metric": ["mae_score"] * 3,
            "difference_a_minus_b": [-0.1, -0.2, -0.3],
        }
    )
    subset = hmm_comparison_table(frame)
    assert (subset["model_a"] == "lightgbm_regime").all()
    assert len(subset) == 2


def test_reporting_forecast_matrix_has_one_row_per_horizon(run_bundle):
    matrix = forecast_matrix(run_bundle.result.predictions, model="lightgbm")
    assert not matrix.empty
    assert matrix["horizon_label"].is_unique
    assert list(matrix["horizon_label"]) == ["1h", "3h", "6h", "12h", "24h"]
    assert matrix["forecast_end"].notna().all()


def test_classification_helpers_are_consistent():
    actual = ["Very Weak", "Strong", "Very Strong", "Strong"]
    predicted = ["Very Weak", "Strong", "Moderate", "Very Weak"]
    metrics = classification_metrics(actual, predicted, DEFAULT_CATEGORIES)
    assert metrics["n"] == 4
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    table = per_class_frame(actual, predicted, DEFAULT_CATEGORIES)
    assert set(table["label"]) == set(DEFAULT_CATEGORIES)
    assert table["support"].sum() == 4


def test_classification_helpers_do_not_align_on_a_foreign_index():
    """A ledger group keeps its original index; an array does not.

    Aligning them would score only the positions whose indices coincide.  The
    result must be identical to a RangeIndex frame with the same values.
    """
    actual = ["Very Weak", "Strong", "Very Strong", "Strong", "Weak"]
    predicted = ["Very Weak", "Strong", "Moderate", "Weak", "Weak"]
    shifted = pd.Series(actual, index=range(1041, 1041 + len(actual)))
    base = classification_metrics(actual, predicted, DEFAULT_CATEGORIES)
    other = classification_metrics(shifted, predicted, DEFAULT_CATEGORIES)
    assert other["n"] == len(actual)
    assert other == pytest.approx(base)

    frame = per_class_frame(shifted, predicted, DEFAULT_CATEGORIES)
    assert frame["support"].sum() == len(actual)
    confusion = confusion_frame(shifted, predicted, DEFAULT_CATEGORIES)
    assert int(confusion.to_numpy().sum()) == len(actual)
