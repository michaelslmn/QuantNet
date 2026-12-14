"""Tests for the Trend Reversal Intelligence confirmation layer.

The suite checks the guarantees the feature promises: causal features and labels,
mutually exclusive outcomes within a trend, conditional directional reads that are
never summed, chronological walk-forward fitting, immutable ledgers, honest
untrained API responses, and the documented evaluation fields.

All numbers produced here come from synthetic candles.  They are fixture
properties, not performance claims.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from _pytest.monkeypatch import MonkeyPatch

from src.config import Config, load_config
from src.trend_reversal.config import (
    OUTCOME_CLASSES,
    TREND_CLASSES,
    TrendReversalConfigError,
    settings_are_enabled,
    settings_from_config,
)
from src.trend_reversal.evaluation import binary_metrics, evaluate_reversals
from src.trend_reversal.features import build_feature_matrix, ready_mask
from src.trend_reversal.labels import build_targets, detect_reversal_events, outcome_classes
from src.trend_reversal.ledger import (
    append_outcomes,
    append_predictions,
    join_predictions_outcomes,
    read_outcomes,
    read_predictions,
)
from src.trend_reversal.models import model_confidence
from src.trend_reversal.reporting import (
    current_assessment,
    directional_probabilities,
    probability_sets,
    staleness,
)
from src.trend_reversal.walk_forward import _segments, _trend_states, run_walk_forward
from tests.conftest import make_ohlcv

ENV_VAR = "QUANTNET_TREND_REVERSAL_DIR"


def _build_config() -> Config:
    cfg = Config(load_config().as_dict())
    overrides = {
        "trend_reversal.enabled": True,
        "trend_reversal.data.min_history_bars": 200,
        "trend_reversal.labels.require_structure": False,
        "trend_reversal.labels.noise_atr": 0.4,
        "trend_reversal.labels.displacement_atr": 0.3,
        "trend_reversal.labels.cluster_bars": 6,
        "trend_reversal.walk_forward.initial_train_bars": 600,
        "trend_reversal.walk_forward.min_train_bars": 100,
        "trend_reversal.walk_forward.forecast_every_bars": 24,
        "trend_reversal.walk_forward.refit_every_bars": 96,
        "trend_reversal.walk_forward.validation_fraction": 0.15,
        "trend_reversal.walk_forward.warmup_bars": 80,
        "trend_reversal.walk_forward.max_origins": 8,
        "trend_reversal.evaluation.min_samples": 5,
        "trend_reversal.models.lightgbm.enabled": False,
        "trend_reversal.models.xgboost.enabled": False,
        "trend_reversal.models.random_forest.enabled": False,
        "trend_reversal.models.logistic_regression.enabled": True,
    }
    for key, value in overrides.items():
        cfg.set(key, value)
    return cfg


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    """One small walk-forward, replayed from its immutable ledger."""
    patcher = MonkeyPatch()
    directory = tmp_path_factory.mktemp("trend_reversal_run")
    patcher.setenv(ENV_VAR, str(directory))
    try:
        cfg = _build_config()
        settings = settings_from_config(cfg)
        frame = make_ohlcv(n=1200, seed=3)
        result = run_walk_forward(
            frame,
            cfg=cfg,
            settings=settings,
            experiment_id="pytest-trend-reversal",
            write_ledger=True,
            write_artifacts=True,
            max_origins=8,
        )
        assert not result.predictions.empty
        assert not result.outcomes.empty
        yield SimpleNamespace(
            cfg=cfg,
            settings=settings,
            frame=frame,
            result=result,
            directory=directory,
        )
    finally:
        patcher.undo()


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
def test_default_horizons_models_and_risk_bands(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV_VAR, str(tmp_path))
    settings = settings_from_config(Config(load_config().as_dict()))
    assert settings.horizon_bars == {
        "1h": 4,
        "3h": 12,
        "6h": 24,
        "12h": 48,
        "24h": 96,
    }
    assert settings.primary_horizon == "6h"
    assert settings.primary_bars == 24
    assert settings.horizon("6h").hours == 6.0
    assert set(settings.enabled_models) == {
        "logistic_regression", "lightgbm", "xgboost", "random_forest"
    }
    assert settings.calibration == "platt"
    assert settings.risk_bands == (
        (20.0, "Very Low"),
        (40.0, "Low"),
        (60.0, "Moderate"),
        (80.0, "High"),
        (100.0, "Very High"),
    )
    assert settings_are_enabled(settings)


def test_horizon_hours_follow_the_configured_bar_duration(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV_VAR, str(tmp_path))
    cfg = _build_config()
    cfg.set("trend_reversal.timeframe", "5m")
    settings = settings_from_config(cfg)
    assert settings.horizon("6h").bars == 24
    assert settings.horizon("6h").hours == 2.0


@pytest.mark.parametrize(
    "dotted,value,fragment",
    [
        ("trend_reversal.horizons_bars", {"1h": 0}, "horizons_bars.1h"),
        ("trend_reversal.primary_horizon", "2h", "primary_horizon"),
        ("trend_reversal.calibration", "guess", "calibration"),
        ("trend_reversal.labels.noise_atr", -1.0, "labels.noise_atr"),
        ("trend_reversal.risk_bands", [[80, "Partial"]], "risk_bands"),
    ],
)
def test_malformed_settings_name_the_field(tmp_path, monkeypatch, dotted, value, fragment):
    monkeypatch.setenv(ENV_VAR, str(tmp_path))
    cfg = _build_config()
    cfg.set(dotted, value)
    with pytest.raises(TrendReversalConfigError) as excinfo:
        settings_from_config(cfg)
    assert fragment in str(excinfo.value)


def test_disabled_block_is_reported_not_raised(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV_VAR, str(tmp_path))
    cfg = _build_config()
    cfg.set("trend_reversal.enabled", False)
    assert not settings_are_enabled(settings_from_config(cfg))


# --------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------
def test_features_cover_the_documented_families_and_are_causal(bundle):
    frame = bundle.frame
    full = build_feature_matrix(frame, bundle.settings)
    for column in (
        "rsi", "macd_hist", "macd_hist_slope", "stoch_k", "stoch_d",
        "adx", "adx_slope", "ema20_dev", "ema50_dev", "ema200_dev",
        "ema20_50_prox", "atr_pct", "bb_width", "bb_pct_b", "vol_z_96",
        "mfi", "obv_slope", "volume_spike", "buy_sell_pressure",
        "bos_up", "bos_down", "choch_up", "choch_down",
        "div_rsi_bear", "div_rsi_bull", "trend_dir",
    ):
        assert column in full.columns, column
    assert not {"outcome", "actual_outcome", "y_reversal", "confirmation_lag_bars"} & set(full.columns)

    short = build_feature_matrix(frame.iloc[:300], bundle.settings)
    pd.testing.assert_frame_equal(full.iloc[:300], short.iloc[:300], check_dtype=False)

    ready = ready_mask(full, bundle.settings)
    assert not ready[:50].any()
    assert ready[-1]
    assert np.isfinite(full.loc[ready, ["rsi", "adx", "bb_pct_b"]].to_numpy()).sum() > 0


# --------------------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------------------
def test_events_oppose_a_directional_trend_and_cluster_duplicates(bundle):
    events = bundle.result.events
    assert not events.empty
    opposed = events.loc[
        events["from_trend"].isin(["Bullish", "Bearish"]),
        ["direction", "from_trend"],
    ]
    assert (opposed["direction"] != opposed["from_trend"]).all()
    assert set(events["direction"]) <= {"Bullish", "Bearish"}
    gaps = events["index"].diff().dropna()
    assert (gaps >= bundle.settings.labels["cluster_bars"]).all()
    assert events["confirmation_index"].equals(events["index"])


def test_outcomes_are_mutually_exclusive_and_forward_only(bundle):
    states, _ = _trend_states(
        bundle.frame, bundle.settings, bundle.cfg, int(bundle.settings.walk_forward["initial_train_bars"])
    )
    origins = np.arange(80, 300, 12)
    targets = build_targets(
        bundle.result.events, origins, bundle.frame.index, states, bundle.settings
    )
    assert not targets.empty
    assert set(targets["outcome"]) <= set(OUTCOME_CLASSES)
    for trend, allowed in (
        ("Bullish", {"continuation", "to_bearish"}),
        ("Bearish", {"continuation", "to_bullish"}),
        ("Sideways", set(OUTCOME_CLASSES)),
    ):
        rows = targets.loc[targets["trend"] == trend]
        assert set(rows["outcome"]) <= allowed
    reversal = targets.loc[targets["outcome"] != "continuation"]
    assert (reversal["outcome_index"] > reversal["origin_index"]).all()
    assert (reversal["outcome_index"] <= reversal["origin_index"] + reversal["horizon_bars"]).all()
    assert (reversal["confirmation_lag_bars"] > 0).all()
    assert outcome_classes("Sideways") == OUTCOME_CLASSES
    assert outcome_classes("Bullish") == ("continuation", "to_bearish")
    assert outcome_classes("Bearish") == ("continuation", "to_bullish")


def test_event_detection_is_prefix_stable(bundle):
    prefix = bundle.frame.iloc[:400]
    states, _ = _trend_states(prefix, bundle.settings, bundle.cfg, 0)
    before = detect_reversal_events(prefix, bundle.settings, trend_states=states)

    extended = bundle.frame.iloc[:500].copy()
    extended.iloc[400:, extended.columns.get_loc("close")] *= 2.0
    states_extended, _ = _trend_states(extended, bundle.settings, bundle.cfg, 0)
    after = detect_reversal_events(extended, bundle.settings, trend_states=states_extended)
    after = after.loc[after["index"] < 390].reset_index(drop=True)
    before = before.loc[before["index"] < 390].reset_index(drop=True)
    pd.testing.assert_frame_equal(before, after)


# --------------------------------------------------------------------------------------
# Probabilities and conditional reads
# --------------------------------------------------------------------------------------
def test_conditional_reads_are_labelled_active_only_for_the_origin_trend():
    row = {
        "trend": "Sideways",
        "origin_trend": "Bullish",
        "prob_continuation": 0.55,
        "prob_to_bullish": np.nan,
        "prob_to_bearish": 0.45,
        "prob_bullish_to_bearish": 0.45,
        "prob_bearish_to_bullish": np.nan,
        "prob_sideways_to_bullish": np.nan,
        "prob_sideways_to_bearish": np.nan,
    }
    frame = directional_probabilities(row)
    assert len(frame) == 4
    active = frame.loc[frame["active"], "transition"].tolist()
    assert active == ["Bullish -> Bearish"]
    sets = probability_sets(row)
    assert sets["sum"] == pytest.approx(1.0)
    assert np.isnan(sets["to_bullish"])


def test_current_assessment_separates_causal_state_from_ledger_origin(bundle):
    predictions = bundle.result.predictions
    row = predictions.loc[predictions["horizon_label"] == "6h"].iloc[0].to_dict()
    states, _ = _trend_states(
        bundle.frame,
        bundle.settings,
        bundle.cfg,
        len(bundle.frame) - 1,
    )
    current = str(states.iloc[-1])
    other = next(trend for trend in TREND_CLASSES if trend != current)
    row["trend"] = other

    assessment = current_assessment(
        bundle.frame,
        bundle.settings,
        predictions=pd.DataFrame([row]),
        horizon="6h",
    )
    assert assessment["available"]
    assert assessment["trend"] == current
    assert assessment["origin_trend"] == other
    assert assessment["trend_matches_origin"] is False
    assert assessment["as_of_timestamp"] == str(pd.Timestamp(bundle.frame.index[-1]))
    assert assessment["timestamp"] == str(pd.Timestamp(row["timestamp"]))

    stale = staleness(row["timestamp"], bundle.frame.index[-1], bundle.settings.bar_minutes)
    assert stale["bars_behind"] >= 0
    assert "outcome timestamps are separate" in stale["note"]


def test_confidence_ignores_impossible_classes():
    # Confidence is 1 - entropy normalised by the number of *expressible*
    # classes, not by a fixed three-class denominator.
    assert model_confidence([0.99, 0.01, np.nan]) > 0.88
    assert model_confidence([0.7, 0.3, np.nan]) == pytest.approx(
        1.0 + (0.7 * np.log(0.7) + 0.3 * np.log(0.3)) / np.log(2.0),
        abs=1e-12,
    )
    assert np.isnan(model_confidence([np.nan, np.nan, np.nan]))


def test_probability_rows_never_sum_the_four_conditional_reads(bundle):
    rows = bundle.result.predictions
    for _, row in rows.iterrows():
        read = directional_probabilities(row)
        assert len(read) == 4
        finite = pd.to_numeric(read["probability"], errors="coerce").dropna()
        assert len(finite) <= 2
        exclusive = probability_sets(row)
        assert exclusive["sum"] == pytest.approx(1.0, abs=1e-6)
        if row["trend"] == "Bullish":
            assert row["prob_to_bullish"] != row["prob_to_bullish"] or row["prob_to_bullish"] == 0


# --------------------------------------------------------------------------------------
# Walk-forward and leakage
# --------------------------------------------------------------------------------------
def test_segments_are_chronological_and_refit_only_at_the_cadence(bundle):
    origins = np.arange(600, 1200, 24)
    segments = _segments(origins, 96)
    assert [len(segment) for segment in segments] == [4] * 6 + [1]
    assert all(np.all(np.diff(segment) > 0) for segment in segments)
    assert all(int(a[-1]) < int(b[0]) for a, b in zip(segments, segments[1:]))


def test_fit_rows_mature_before_the_origin_and_outcomes_after_it(bundle):
    settings = bundle.settings
    purge = settings.walk_forward["purge_bars"] or settings.max_horizon_bars
    embargo = settings.walk_forward["embargo_bars"]
    predictions = bundle.result.predictions
    outcomes = bundle.result.outcomes
    assert (predictions["train_end"] <= predictions["refit_index"] - purge - embargo).all()
    assert (predictions["timestamp"] < predictions["forecast_end"]).all()
    assert (outcomes["outcome_timestamp"] >= outcomes["origin_timestamp"]).all()
    assert outcomes["matured"].all()
    assert outcomes["actual_outcome"].notna().all()


def test_every_prediction_carries_replayable_provenance(bundle):
    rows = bundle.result.predictions
    required = {
        "prediction_id", "timestamp", "forecast_end", "origin_index", "trend",
        "expected_direction", "horizon_label", "horizon_bars", "model",
        "model_confidence", "feature_snapshot_json", "config_hash",
        "refit_timestamp", "train_start", "train_end", "calibration_active",
    }
    assert required <= set(rows.columns)
    assert rows["prediction_id"].is_unique
    assert (rows["config_hash"] == bundle.settings.config_hash()).all()
    for snapshot in rows["feature_snapshot_json"]:
        assert isinstance(json.loads(snapshot), dict)


def test_metrics_include_discrimination_calibration_and_lead_time(bundle):
    metrics = bundle.result.metrics
    for column in (
        "precision", "recall", "f1", "roc_auc", "pr_auc", "brier", "ece",
        "fpr", "fnr", "avg_warning_lead_hours", "multiclass_brier",
        "multiclass_ece", "n_matured",
    ):
        assert column in metrics.columns
    assert (metrics["n_matured"] > 0).all()
    single_class = metrics.loc[metrics["base_rate"].isin([0.0, 1.0])]
    if not single_class.empty:
        assert single_class["roc_auc"].isna().all()
    binary = binary_metrics([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9], 0.5)
    assert binary["precision"] == 1.0
    assert binary["recall"] == 1.0
    assert binary["brier"] < 0.1


# --------------------------------------------------------------------------------------
# Ledger, artifacts and API
# --------------------------------------------------------------------------------------
def test_ledger_appends_once_and_refuses_a_conflicting_rewrite(bundle):
    settings = bundle.settings
    stored = read_predictions(settings)
    assert len(stored) == len(bundle.result.predictions)
    assert append_predictions(bundle.result.predictions, settings)["written"] == 0

    changed = stored.iloc[[0]].copy()
    changed["prob_reversal"] = 0.123456
    with pytest.raises(ValueError, match="immutable"):
        append_predictions(changed, settings)

    stored_outcomes = read_outcomes(settings)
    assert len(stored_outcomes) == len(bundle.result.outcomes)
    assert append_outcomes(bundle.result.outcomes, settings)["written"] == 0
    changed_outcome = stored_outcomes.iloc[[0]].copy()
    changed_outcome["actual_outcome"] = "to_bullish" if changed_outcome["actual_outcome"].iloc[0] != "to_bullish" else "continuation"
    with pytest.raises(ValueError, match="immutable"):
        append_outcomes(changed_outcome, settings)


def test_join_keeps_immature_rows_without_inventing_outcomes(bundle):
    predictions = bundle.result.predictions
    joined = join_predictions_outcomes(predictions, pd.DataFrame())
    assert len(joined) == len(predictions)
    assert not joined["matured"].any()
    assert joined["actual_outcome"].isna().all()
    metrics = evaluate_reversals(joined, bundle.settings)
    assert metrics["metrics"].empty


def test_api_is_confirmation_only_and_reports_untrained_state(bundle, tmp_path, monkeypatch):
    from src.trend_reversal.api import TrendReversalAPI

    api = TrendReversalAPI(cfg=bundle.cfg, settings=bundle.settings)
    snapshot = api.snapshot(bundle.frame, horizon="6h")
    from src.trend_reversal.api import API_FIELDS

    assert snapshot["available"]
    assert snapshot["origin_trend"] in TREND_CLASSES
    assert set(snapshot["api_fields"]) == set(API_FIELDS)
    assert set(API_FIELDS) <= set(snapshot)
    assert snapshot["horizon"] == snapshot["horizon_label"]
    assert {"trend", "prob_reversal", "risk_class", "stage"} <= set(snapshot)
    assert len(snapshot["directions"]) == 4
    directions = pd.DataFrame(snapshot["directions"])
    active = directions.loc[directions["active"]]
    assert not active.empty
    assert active["probability"].notna().all()
    payload = api.for_signal_engine(bundle.frame, horizon="6h")
    assert payload["action"] == "none"
    assert "unchanged" in payload["note"]

    monkeypatch.setenv(ENV_VAR, str(tmp_path / "never-written"))
    empty_settings = settings_from_config(bundle.cfg)
    empty_api = TrendReversalAPI(settings=empty_settings)
    empty = empty_api.snapshot(bundle.frame, horizon="6h")
    assert not empty["available"]
    assert "prob_reversal" not in empty
    assert empty_api.for_signal_engine(bundle.frame)["action"] == "none"


def test_experiment_artifacts_are_replayable(bundle):
    from src.trend_reversal.artifacts import (
        experiment_dir,
        list_experiments,
        load_experiment,
    )

    settings = bundle.settings
    directory = experiment_dir(settings, "pytest-trend-reversal")
    assert (directory / "predictions.csv").exists()
    assert (directory / "outcomes.csv").exists()
    assert (directory / "metadata.json").exists()
    assert (directory / "config_snapshot.json").exists()
    loaded = load_experiment(settings, "pytest-trend-reversal")
    assert len(loaded["predictions"]) == len(bundle.result.predictions)
    assert len(loaded["metrics"]) == len(bundle.result.metrics)
    listed = list_experiments(settings)
    assert "pytest-trend-reversal" in set(listed["experiment_id"])


def test_settings_hash_changes_with_a_scored_setting(bundle):
    cfg = _build_config()
    cfg.set("trend_reversal.evaluation.warning_probability", 0.55)
    assert settings_from_config(cfg).config_hash() != bundle.settings.config_hash()
