"""Tests for the calibrated expected high-low price-range engine.

These tests check the promises that make the interval defensible: the target is
the future high/low extreme over ``[t+1, t+h]``, features are prefix-stable and
causal, conformal calibration cannot see an immature outcome, the ledgers are
immutable, and every scored outcome has a distinct maturity clock.

Synthetic frames are used throughout.  No reported number here is a forecast
benchmark.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.config import Config, load_config
from src.expected_range.calibration import (
    ConformalState,
    apply_correction,
    conformal_quantile,
    joint_interval_score,
    joint_score,
)
from src.expected_range.config import (
    ExpectedRangeConfigError,
    settings_from_config,
)
from src.expected_range.evaluation import validation_metrics
from src.expected_range.features import build_feature_bundle, build_range_targets
from src.expected_range.ledger import (
    append_outcomes,
    append_predictions,
    join_predictions_outcomes,
    read_outcomes,
    read_predictions,
)
from src.expected_range.reporting import describe_row, matured_rows, validation_summary
from src.expected_range.walk_forward import forecast_latest, run_walk_forward
from tests.conftest import make_ohlcv


def _build_config() -> Config:
    cfg = Config(load_config().as_dict())
    for key, value in {
        "expected_range.enabled": True,
        "expected_range.data.min_history_bars": 200,
        "expected_range.data.require_regular_spacing": True,
        "expected_range.models.quantile.enabled": False,
        "expected_range.models.volatility.enabled": True,
        "expected_range.walk_forward.initial_train_bars": 400,
        "expected_range.walk_forward.min_train_bars": 150,
        "expected_range.walk_forward.forecast_every_bars": 40,
        "expected_range.walk_forward.refit_every_bars": 250,
        "expected_range.walk_forward.validation_fraction": 0.15,
        "expected_range.walk_forward.max_origins": 5,
        "expected_range.calibration.min_samples": 2,
        "expected_range.evaluation.min_samples": 5,
    }.items():
        cfg.set(key, value)
    return cfg


@pytest.fixture(scope="module")
def settings():
    return settings_from_config(_build_config())


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
def test_default_horizons_include_the_canonical_six_hours(settings):
    assert settings.horizon_bars == {
        "1h": 4,
        "3h": 12,
        "6h": 24,
        "12h": 48,
        "24h": 96,
    }
    assert settings.primary_horizon == "6h"
    assert settings.primary_bars == 24
    assert settings.bar_minutes == 15
    assert settings.horizon("6h").hours(15) == 6.0
    assert settings.target_coverage == 0.8
    assert settings.enabled_models == ("volatility",)


def test_artifact_directory_can_be_redirected(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTNET_EXPECTED_RANGE_DIR", str(tmp_path))
    redirected = settings_from_config(_build_config())
    assert str(redirected.artifacts_dir) == str(tmp_path)
    assert redirected.ledger_path().parent == tmp_path


def test_config_hash_changes_with_a_scored_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTNET_EXPECTED_RANGE_DIR", str(tmp_path))
    first = settings_from_config(_build_config())
    cfg = _build_config()
    cfg.set("expected_range.calibration.coverage", 0.9)
    second = settings_from_config(cfg)
    assert first.config_hash() != second.config_hash()


@pytest.mark.parametrize(
    "dotted,value,fragment",
    [
        ("expected_range.horizons_bars", {"2h": 0}, "horizons_bars"),
        ("expected_range.primary_horizon", "7h", "primary_horizon"),
        ("expected_range.targets.quantiles", [0.1, 0.5], "quantiles"),
        ("expected_range.calibration.method", "guessed", "joint_conformal"),
        ("expected_range.walk_forward.train_window", "random", "train_window"),
        ("expected_range.models.volatility.ridge_alpha", -1.0, "ridge_alpha"),
    ],
)
def test_bad_settings_name_the_field(tmp_path, monkeypatch, dotted, value, fragment):
    monkeypatch.setenv("QUANTNET_EXPECTED_RANGE_DIR", str(tmp_path))
    cfg = _build_config()
    cfg.set(dotted, value)
    with pytest.raises(ExpectedRangeConfigError) as excinfo:
        settings_from_config(cfg)
    assert fragment in str(excinfo.value)


# --------------------------------------------------------------------------------------
# Targets and causal features
# --------------------------------------------------------------------------------------
def test_future_extreme_target_uses_the_exclusive_origin_and_inclusive_maturity():
    frame = make_ohlcv(n=80, seed=1)
    target = build_range_targets(frame, 4)
    origin = 10
    window = frame.iloc[origin + 1 : origin + 5]
    expected_high = float(np.log(window["high"].max() / frame["close"].iloc[origin]))
    expected_low = float(np.log(window["low"].min() / frame["close"].iloc[origin]))
    assert target.upper_log[origin] == pytest.approx(expected_high)
    assert target.lower_log[origin] == pytest.approx(expected_low)
    assert target.mature[origin]
    assert not target.mature[-1]
    assert not np.isfinite(target.upper_log[-1])


def test_target_does_not_change_when_a_candle_after_maturity_changes():
    frame = make_ohlcv(n=80, seed=2)
    altered = frame.copy()
    altered.iloc[-1, altered.columns.get_loc("high")] *= 1.5
    first = build_range_targets(frame, 6)
    second = build_range_targets(altered, 6)
    origin = 20
    assert second.upper_log[origin] == first.upper_log[origin]
    assert second.lower_log[origin] == first.lower_log[origin]


def test_target_does_change_when_a_candle_inside_the_horizon_changes():
    frame = make_ohlcv(n=80, seed=3)
    altered = frame.copy()
    altered.iloc[25, altered.columns.get_loc("high")] *= 1.5
    first = build_range_targets(frame, 6)
    second = build_range_targets(altered, 6)
    assert second.upper_log[20] > first.upper_log[20]


def test_features_are_prefix_stable_and_carry_no_future_target_columns(settings):
    frame = make_ohlcv(n=800, seed=4)
    bundle = build_feature_bundle(frame, settings)
    altered = frame.copy()
    altered.iloc[-1, altered.columns.get_loc("close")] *= 1.3
    later = build_feature_bundle(altered, settings)
    row = 700
    pd.testing.assert_series_equal(
        bundle.frame.iloc[row], later.frame.iloc[row], check_names=False
    )
    forbidden = {"target", "upper_log", "lower_log", "future", "actual"}
    assert not [c for c in bundle.columns if any(word in c for word in forbidden)]


def test_invalid_ohlcv_is_rejected_explicitly(settings):
    frame = make_ohlcv(n=100, seed=5)
    broken = frame.copy()
    broken.iloc[10, broken.columns.get_loc("high")] = -1.0
    with pytest.raises(ValueError, match="strictly positive"):
        build_feature_bundle(broken, settings)


# --------------------------------------------------------------------------------------
# Conformal calibration and scoring
# --------------------------------------------------------------------------------------
def test_joint_score_is_driven_by_the_worse_escaping_extreme():
    assert joint_score(-0.01, 0.01, -0.005, 0.005) <= 0
    assert joint_score(-0.01, 0.01, -0.02, 0.005) == pytest.approx(0.01)
    assert joint_score(-0.01, 0.01, -0.005, 0.03) == pytest.approx(0.02)


def test_conformal_quantile_is_a_finite_sample_order_statistic():
    scores = [0.3, -0.1, 0.1, 0.2]
    assert conformal_quantile(scores, 0.5) == pytest.approx(0.2)
    assert conformal_quantile(scores, 0.75) == pytest.approx(0.3)


def test_calibration_correction_ignores_unmatured_and_future_scores():
    state = ConformalState(coverage=0.8, min_samples=2, selection_window=5)
    assert state.correction() is None
    lower, upper = apply_correction(-0.01, 0.01, state.correction())
    assert (lower, upper) == pytest.approx((-0.01, 0.01))
    for value in (-0.01, 0.0, 0.01, 0.02):
        state.add(
            SimpleNamespace(
                prediction_id="p",
                outcome_timestamp=pd.Timestamp("2024-01-01", tz="UTC"),
                raw_lower=-0.01,
                raw_upper=0.01,
                lower=-0.01,
                upper=0.01,
                actual_low=-0.01,
                actual_high=0.01,
                interval_score=value,
                upper_hit=True,
                lower_hit=True,
                joint_hit=True,
                calibrated=False,
                method="volatility",
            )
        )
    before = state.correction()
    assert before is not None
    state.add(
        SimpleNamespace(
            prediction_id="future",
            outcome_timestamp=pd.Timestamp("2099-01-01", tz="UTC"),
            raw_lower=-0.01,
            raw_upper=0.01,
            lower=-0.01,
            upper=0.01,
            actual_low=-5.0,
            actual_high=5.0,
            interval_score=99.0,
            upper_hit=False,
            lower_hit=False,
            joint_hit=False,
            calibrated=True,
            method="volatility",
        )
    )
    assert state.correction() > before


def test_interval_score_penalizes_upper_and_lower_misses_separately():
    covered = joint_interval_score(-0.1, 0.1, -0.05, 0.05, 0.2)
    upper_miss = joint_interval_score(-0.1, 0.1, -0.05, 0.2, 0.2)
    lower_miss = joint_interval_score(-0.1, 0.1, -0.2, 0.05, 0.2)
    assert covered["interval_score"] == pytest.approx(0.2)
    assert upper_miss["upper_interval_score"] > covered["upper_interval_score"]
    assert lower_miss["lower_interval_score"] > covered["lower_interval_score"]
    assert upper_miss["lower_interval_score"] == pytest.approx(covered["lower_interval_score"])


def test_validation_separates_joint_upper_and_lower_coverage(settings):
    joined = pd.DataFrame(
        {
            "joint_hit": [True, False, False, True],
            "upper_hit": [True, True, False, True],
            "lower_hit": [True, False, True, True],
            "upper_log": [0.02] * 4,
            "lower_log": [-0.02] * 4,
            "range_width_pct": [0.04] * 4,
            "interval_score": [0.2] * 4,
            "calibrated": [True] * 4,
        }
    )
    metrics = validation_metrics(joined, settings)
    assert metrics["picp_joint"] == pytest.approx(0.5)
    assert metrics["picp_upper"] == pytest.approx(0.75)
    assert metrics["picp_lower"] == pytest.approx(0.75)
    assert metrics["coverage_deviation"] == pytest.approx(-0.3)
    assert metrics["mpiw_pct"] == pytest.approx(0.04)


# --------------------------------------------------------------------------------------
# Ledger immutability
# --------------------------------------------------------------------------------------
def test_ledger_appends_once_and_refuses_to_overwrite(tmp_path, monkeypatch, settings):
    monkeypatch.setenv("QUANTNET_EXPECTED_RANGE_DIR", str(tmp_path))
    local = settings_from_config(_build_config())
    row = {
        "prediction_id": "p1",
        "timestamp": pd.Timestamp("2024-01-01", tz="UTC"),
        "horizon_label": "6h",
        "horizon_bars": 24,
        "btc_price": 100.0,
        "expected_high": 102.0,
        "expected_low": 98.0,
        "upper_log": np.log(1.02),
        "lower_log": np.log(0.98),
        "range_width_pct": 0.04,
        "target_coverage": 0.8,
        "calibrated": False,
        "selected_method": "volatility",
    }
    first = append_predictions([row], local)
    second = append_predictions([row], local)
    assert first["written"] == 1
    assert second["written"] == 0
    assert len(read_predictions(local)) == 1
    changed = dict(row, expected_high=999.0)
    with pytest.raises(ValueError, match="immutable"):
        append_predictions([changed], local)


def test_outcomes_live_in_a_separate_table_and_immature_rows_have_none(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("QUANTNET_EXPECTED_RANGE_DIR", str(tmp_path))
    local = settings_from_config(_build_config())
    frame = make_ohlcv(n=1000, seed=6)
    result = run_walk_forward(
        frame,
        cfg=_build_config(),
        settings=local,
        experiment_id="pytest-range-immature",
        max_origins=3,
    )
    outcomes = read_outcomes(local)
    assert len(result.predictions) == 5 * result.n_origins
    assert len(outcomes) > 0
    assert set(outcomes["prediction_id"]).issubset(set(result.predictions["prediction_id"]))
    joined = join_predictions_outcomes(result.predictions, outcomes)
    assert len(joined) == len(result.predictions)
    assert joined["joint_hit"].notna().sum() == len(outcomes)


# --------------------------------------------------------------------------------------
# Walk-forward integrity
# --------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def run_bundle(tmp_path_factory):
    from _pytest.monkeypatch import MonkeyPatch

    mp = MonkeyPatch()
    directory = tmp_path_factory.mktemp("expected_range_run")
    mp.setenv("QUANTNET_EXPECTED_RANGE_DIR", str(directory))
    try:
        cfg = _build_config()
        settings = settings_from_config(cfg)
        frame = make_ohlcv(n=1200, seed=9)
        result = run_walk_forward(
            frame,
            cfg=cfg,
            settings=settings,
            experiment_id="pytest-expected-range",
            max_origins=5,
        )
        yield SimpleNamespace(
            cfg=cfg, settings=settings, frame=frame, result=result, directory=directory
        )
    finally:
        mp.undo()


def test_walk_forward_is_chronological_and_uses_distinct_maturity(run_bundle):
    predictions = run_bundle.result.predictions
    outcomes = run_bundle.result.outcomes
    assert predictions["timestamp"].is_monotonic_increasing
    assert predictions["prediction_id"].is_unique
    expected_end = pd.to_datetime(predictions["timestamp"]) + pd.to_timedelta(
        predictions["horizon_bars"] * 15, unit="m"
    )
    pd.testing.assert_series_equal(
        pd.to_datetime(predictions["forecast_end"]), expected_end, check_names=False
    )
    actual_end = pd.to_datetime(outcomes["outcome_timestamp"])
    origins = pd.to_datetime(outcomes["origin_timestamp"])
    assert (actual_end >= origins).all()
    assert (actual_end > origins).all()
    assert (actual_end <= run_bundle.frame.index[-1]).all()


def test_walk_forward_reports_only_matured_joint_outcomes(run_bundle):
    bundle = run_bundle.result
    matured = matured_rows(bundle.joined)
    assert len(matured) == len(bundle.outcomes)
    assert set(("upper_hit", "lower_hit", "joint_hit", "interval_score")).issubset(
        matured.columns
    )
    assert (
        matured["joint_hit"].astype(bool)
        == (matured["upper_hit"] & matured["lower_hit"]).astype(bool)
    ).all()
    summary = validation_summary(bundle.joined, run_bundle.settings)
    assert 0.0 <= summary["picp_joint"] <= 1.0
    assert 0.0 <= summary["picp_upper"] <= 1.0
    assert 0.0 <= summary["picp_lower"] <= 1.0


def test_price_interval_is_built_from_log_boundaries(run_bundle):
    row = run_bundle.result.predictions.iloc[0]
    details = describe_row(row)
    assert details["expected_high"] == pytest.approx(
        float(row["btc_price"]) * np.exp(float(row["upper_log"]))
    )
    assert details["expected_low"] == pytest.approx(
        float(row["btc_price"]) * np.exp(float(row["lower_log"]))
    )
    assert details["expected_median"] < details["expected_high"]
    assert details["expected_median"] > details["expected_low"]
    assert details["range_width_pct"] > 0


def test_latest_forecast_uses_the_newest_closed_bar(run_bundle, tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTNET_EXPECTED_RANGE_DIR", str(tmp_path))
    local = settings_from_config(_build_config())
    result = forecast_latest(run_bundle.frame, settings=local, write_artifacts=False)
    assert set(result.predictions["horizon_label"]) == set(local.horizon_bars)
    assert (
        pd.to_datetime(result.predictions["timestamp"])
        == run_bundle.frame.index[-1]
    ).all()
    assert result.outcomes.empty
