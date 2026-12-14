"""Tests for the expected-return forecasting engine.

The suite targets the guarantees the brief makes, not private helpers:

* the target is ``ln(C[t+h] / C[t])`` and a target at ``t`` never changes when
  bars after ``t + h`` change;
* features are prefix-stable, trailing-only and contain no target columns;
* the walk-forward is chronological, purges overlapping training labels, and
  scores only matured outcomes;
* the ledger is immutable and outcomes live in a separate table;
* reporting selectors and the API enforce the forecast-origin clock and the
  outcome-maturity clock independently;
* volatility is stored in full-horizon log-return units, not per-bar units.

Everything runs on synthetic frames with short windows.  No number printed here
is a benchmark of the models.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from _pytest.monkeypatch import MonkeyPatch

from src.config import Config, load_config
from src.expected_return.api import ExpectedReturnAPI, get_expected_return
from src.expected_return.artifacts import list_experiments
from src.expected_return.config import (
    ExpectedReturnConfigError,
    model_label,
    settings_are_enabled,
    settings_from_config,
)
from src.expected_return.features import build_feature_matrix
from src.expected_return.ledger import (
    append_predictions,
    join_predictions_outcomes,
    read_outcomes,
    read_predictions,
)
from src.expected_return.reporting import (
    causal_join,
    coverage_table,
    forecasts_at_or_before,
    model_comparison,
    outcomes_at_or_before,
    readiness_summary,
    resolve_cutoff,
)
from src.expected_return.targets import (
    build_target_frame,
    direction_labels,
    forward_log_return,
    log_to_simple,
)
from src.expected_return.walk_forward import ExpectedReturnRunError, run_walk_forward
from tests.conftest import make_ohlcv


# --------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------
def _build_config() -> Config:
    """Default config with short windows, two models and no HMM context."""
    cfg = Config(load_config().as_dict())
    overrides = {
        "expected_return.enabled": True,
        "expected_return.data.min_history_bars": 200,
        "expected_return.data.require_regular_spacing": True,
        "expected_return.regime.enabled": False,
        "expected_return.walk_forward.initial_train_bars": 400,
        "expected_return.walk_forward.min_train_bars": 150,
        "expected_return.walk_forward.forecast_every_bars": 40,
        "expected_return.walk_forward.refit_every_bars": 200,
        "expected_return.walk_forward.validation_fraction": 0.15,
        "expected_return.walk_forward.warmup_bars": 50,
        "expected_return.walk_forward.max_origins": 6,
        "expected_return.evaluation.min_samples": 5,
        "expected_return.evaluation.bootstrap_reps": 20,
        "expected_return.evaluation.bootstrap_block_bars": 8,
        "expected_return.models.lightgbm.enabled": False,
        "expected_return.models.xgboost.enabled": False,
        "expected_return.models.quantile.enabled": False,
        "expected_return.models.catboost.enabled": False,
        "expected_return.models.ensemble.mode": "off",
        "expected_return.models.ridge.enabled": True,
        "expected_return.models.zero.enabled": True,
    }
    for key, value in overrides.items():
        cfg.set(key, value)
    return cfg


@pytest.fixture(scope="module")
def er_settings():
    return settings_from_config(_build_config())


@pytest.fixture(scope="module")
def run_bundle(tmp_path_factory, er_settings):
    """One small real walk-forward written to a temporary ledger."""
    mp = MonkeyPatch()
    directory = tmp_path_factory.mktemp("expected_return_run")
    mp.setenv("QUANTNET_EXPECTED_RETURN_DIR", str(directory))
    try:
        cfg = _build_config()
        settings = settings_from_config(cfg)
        frame = make_ohlcv(n=1200, seed=23)
        result = run_walk_forward(
            frame,
            cfg=cfg,
            settings=settings,
            experiment_id="pytest-expected-return",
            write_ledger=True,
            write_artifacts=True,
            max_origins=6,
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


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
def test_settings_resolve_the_five_horizons(er_settings):
    assert er_settings.horizon_bars == {
        "1h": 4,
        "3h": 12,
        "6h": 24,
        "12h": 48,
        "24h": 96,
    }
    assert er_settings.primary_horizon == "6h"
    assert er_settings.primary_bars == 24
    assert set(er_settings.enabled_models) == {"zero", "ridge"}
    assert settings_are_enabled(er_settings)


def test_config_hash_changes_with_a_scored_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTNET_EXPECTED_RETURN_DIR", str(tmp_path))
    first = settings_from_config(_build_config())
    cfg = _build_config()
    cfg.set("expected_return.models.ridge.alpha", 2.5)
    second = settings_from_config(cfg)
    assert first.config_hash() != second.config_hash()


def test_artifacts_directory_can_be_redirected(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTNET_EXPECTED_RETURN_DIR", str(tmp_path))
    settings = settings_from_config(_build_config())
    assert str(settings.artifacts_dir) == str(tmp_path)
    assert settings.ledger_path().parent == tmp_path


@pytest.mark.parametrize(
    "dotted,value,fragment",
    [
        ("expected_return.horizons_bars", {"1h": 0}, "horizons_bars.1h"),
        ("expected_return.primary_horizon", "2h", "primary_horizon"),
        ("expected_return.features.groups", ["momentum", "astrology"], "groups"),
        ("expected_return.volatility.method", "ouija", "volatility.method"),
        ("expected_return.models.ridge.alpha", -1.0, "ridge.alpha"),
    ],
)
def test_malformed_settings_raise_with_the_field_name(
    tmp_path, monkeypatch, dotted, value, fragment
):
    monkeypatch.setenv("QUANTNET_EXPECTED_RETURN_DIR", str(tmp_path))
    cfg = _build_config()
    cfg.set(dotted, value)
    with pytest.raises(ExpectedReturnConfigError) as excinfo:
        settings_from_config(cfg)
    assert fragment in str(excinfo.value)


def test_disabled_block_is_reported_not_raised(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTNET_EXPECTED_RETURN_DIR", str(tmp_path))
    cfg = _build_config()
    cfg.set("expected_return.enabled", False)
    settings = settings_from_config(cfg)
    assert not settings_are_enabled(settings)


def test_model_labels_cover_every_documented_model():
    from src.expected_return.config import MODEL_ORDER

    for model_id in MODEL_ORDER:
        assert model_label(model_id) != model_id or model_id in {"zero", "ridge"}


# --------------------------------------------------------------------------------------
# Targets
# --------------------------------------------------------------------------------------
def test_forward_log_return_matches_the_definition():
    close = pd.Series(
        [100.0, 101.0, 99.0, 102.0, 98.0],
        index=pd.date_range("2024-01-01", periods=5, freq="15min", tz="UTC"),
    )
    target = forward_log_return(close, 2)
    assert target.iloc[0] == pytest.approx(np.log(99.0 / 100.0))
    assert target.iloc[2] == pytest.approx(np.log(98.0 / 99.0))
    assert target.iloc[3:].isna().all()


def test_target_frame_is_maturity_masked(er_settings):
    close = pd.Series(
        30_000.0 * np.exp(np.cumsum(np.full(120, 0.0002))),
        index=pd.date_range("2024-01-01", periods=120, freq="15min", tz="UTC"),
    )
    targets = build_target_frame(close, er_settings)
    assert set(targets) == {4, 12, 24, 48, 96}
    for horizon, wrapped in targets.items():
        frame = wrapped.frame
        assert frame["mature"].iloc[: len(frame) - horizon].all()
        assert not frame["mature"].iloc[len(frame) - horizon :].any()
        assert frame["target_log_return"].iloc[len(frame) - horizon :].isna().all()
        assert frame["target_end_index"].iloc[-1] == -1


def test_a_target_never_looks_past_its_own_horizon(er_settings):
    close = pd.Series(
        30_000.0 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.001, 80))),
        index=pd.date_range("2024-01-01", periods=80, freq="15min", tz="UTC"),
    )
    horizon = 8
    origin = 10
    before = forward_log_return(close, horizon)
    changed = close.copy()
    changed.iloc[origin + horizon + 1 :] *= 1.35  # only bars after origin + h change
    after = forward_log_return(changed, horizon)
    assert before.iloc[origin] == pytest.approx(after.iloc[origin])
    changed_inside = close.copy()
    changed_inside.iloc[origin + horizon] *= 1.35  # the target bar itself changes
    after_inside = forward_log_return(changed_inside, horizon)
    assert not np.isclose(before.iloc[origin], after_inside.iloc[origin])


def test_direction_labels_use_the_neutral_band():
    log_returns = pd.Series([0.01, -0.01, 0.0001, -0.0001, np.nan])
    labels = direction_labels(log_returns, 0.0005)
    assert list(labels.iloc[:4]) == ["UP", "DOWN", "NEUTRAL", "NEUTRAL"]
    assert pd.isna(labels.iloc[4])


def test_simple_return_conversion_is_exp_minus_one():
    values = np.array([0.0, np.log(1.1), -np.log(1.2)])
    assert np.allclose(log_to_simple(values), [0.0, 0.1, 1 / 1.2 - 1.0])


# --------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------
def test_features_are_prefix_stable_and_have_no_targets(er_settings):
    frame = make_ohlcv(n=600, seed=31)
    full = build_feature_matrix(frame, er_settings)
    prefix = build_feature_matrix(frame.iloc[:400], er_settings)
    assert "target_log_return" not in full.frame.columns
    assert not any(column.startswith("target_") for column in full.frame.columns)
    assert set(full.columns).issubset(set(full.frame.columns))
    common = prefix.frame.index.intersection(full.frame.index)
    assert len(common) == len(prefix.frame)
    numeric = [
        column
        for column in prefix.frame.columns
        if pd.api.types.is_numeric_dtype(prefix.frame[column])
    ]
    pd.testing.assert_frame_equal(
        prefix.frame.loc[common, numeric],
        full.frame.loc[common, numeric],
        check_exact=False,
        rtol=1e-10,
        atol=1e-12,
    )


def test_feature_groups_are_selectable(er_settings):
    frame = make_ohlcv(n=300, seed=5)
    bundle = build_feature_matrix(frame, er_settings)
    selected = bundle.select(["momentum"])
    assert selected
    assert all(column in bundle.frame.columns for column in selected)
    assert set(selected).issubset(set(bundle.columns))


# --------------------------------------------------------------------------------------
# Walk-forward
# --------------------------------------------------------------------------------------
def test_run_produces_every_horizon_for_every_enabled_model(run_bundle):
    predictions = run_bundle.result.predictions
    assert not predictions.empty
    assert set(predictions["horizon_label"]) == {"1h", "3h", "6h", "12h", "24h"}
    assert set(predictions["model"]) == {"zero", "ridge"}
    assert predictions["prediction_id"].is_unique
    assert run_bundle.result.n_predictions == len(predictions)


def test_origins_are_chronological_and_follow_the_cadence(run_bundle):
    predictions = run_bundle.result.predictions
    origins = np.sort(predictions["origin_index"].unique())
    assert (np.diff(origins) > 0).all()
    assert origins.min() >= 400
    cadence = int(run_bundle.settings.walk_forward["forecast_every_bars"])
    assert ((origins - origins[0]) % cadence == 0).all()


def test_training_labels_are_purged_before_the_forecast(run_bundle):
    predictions = run_bundle.result.predictions
    index = run_bundle.frame.index
    for _, row in predictions.iterrows():
        assert int(row["refit_index"]) <= int(row["origin_index"])
        train_end = pd.Timestamp(row["train_end"])
        train_position = int(index.get_loc(train_end))
        assert train_position + int(row["horizon_bars"]) <= int(row["origin_index"])
        assert int(row["n_train"]) > 0


def test_validation_rows_are_matured_and_purged(run_bundle):
    predictions = run_bundle.result.predictions
    ridge = predictions.loc[predictions["model"] == "ridge"]
    assert (ridge["n_validation"] > 0).all()
    index = run_bundle.frame.index
    from src.expected_return.walk_forward import _training_validation_indices

    for _, row in predictions.iterrows():
        train, val = _training_validation_indices(
            int(row["refit_index"]), int(row["horizon_bars"]), run_bundle.settings
        )
        assert val.size > 0
        assert val[-1] + int(row["horizon_bars"]) <= int(row["refit_index"])
        assert train[-1] + int(row["horizon_bars"]) <= val[0]
        assert index[train[-1]] == pd.Timestamp(row["train_end"])


def test_forecast_end_is_the_origin_plus_the_horizon(run_bundle):
    predictions = run_bundle.result.predictions
    index = run_bundle.frame.index
    for _, row in predictions.iterrows():
        position = int(row["origin_index"]) + int(row["horizon_bars"])
        if position < len(index):
            expected = index[position]
        else:
            expected = pd.Timestamp(row["timestamp"]) + pd.Timedelta(
                minutes=15 * int(row["horizon_bars"])
            )
        assert pd.Timestamp(row["forecast_end"]) == expected


def test_outcomes_exist_only_for_matured_horizons(run_bundle):
    result = run_bundle.result
    outcomes = result.outcomes
    index = run_bundle.frame.index
    assert not outcomes.empty
    assert outcomes["matured"].astype(bool).all()
    assert set(outcomes["prediction_id"]).issubset(set(result.predictions["prediction_id"]))
    joined = result.joined
    assert set(joined.loc[joined["actual_log_return"].notna(), "prediction_id"]) == set(
        outcomes["prediction_id"]
    )
    # Every outcome is the close at origin + h, and no prediction without a
    # future close has one.
    for _, row in result.predictions.iterrows():
        matured = int(row["origin_index"]) + int(row["horizon_bars"]) < len(index)
        actual = result.joined.loc[
            result.joined["prediction_id"] == row["prediction_id"], "actual_log_return"
        ]
        if not matured:
            assert actual.isna().all()
        else:
            assert actual.notna().all()


def test_probabilities_are_a_distribution(run_bundle):
    predictions = run_bundle.result.predictions
    total = (
        predictions["prob_down"].astype(float)
        + predictions["prob_neutral"].astype(float)
        + predictions["prob_up"].astype(float)
    )
    assert np.allclose(total.to_numpy(), 1.0, atol=1e-8)


def test_uncertainty_is_horizon_aligned(run_bundle):
    predictions = run_bundle.result.predictions
    assert (predictions["forecast_uncertainty"].astype(float) > 0).all()
    assert predictions["sigma_method"].notna().all()
    medians = (
        predictions.groupby("horizon_bars")["forecast_uncertainty"]
        .median()
        .sort_index()
    )
    # A 24h sigma is a full-horizon quantity, so it must dwarf the 1h sigma.
    assert medians.loc[96] > 1.2 * medians.loc[4]
    mean_rows = predictions.loc[predictions["model"] != "quantile"]
    assert (
        mean_rows["interval_low"].astype(float)
        <= mean_rows["predicted_log_return"].astype(float) + 1e-12
    ).all()
    assert (
        mean_rows["interval_high"].astype(float)
        >= mean_rows["predicted_log_return"].astype(float) - 1e-12
    ).all()


def test_forecast_rows_carry_provenance(run_bundle):
    predictions = run_bundle.result.predictions
    for column in ("experiment_id", "model_version", "config_hash", "refit_timestamp"):
        assert predictions[column].notna().all()
    assert predictions["config_hash"].nunique() == 1


def test_metrics_and_comparison_are_written(run_bundle):
    result = run_bundle.result
    assert not result.metrics.empty
    assert not result.comparison.empty
    assert set(result.comparison["model"]).issubset({"zero", "ridge"})
    assert (result.comparison["n"] > 0).all()


def test_experiment_artifacts_and_ledger_are_written(run_bundle):
    settings = run_bundle.settings
    result = run_bundle.result
    stored = read_predictions(settings)
    assert len(stored) == len(result.predictions)
    assert len(read_outcomes(settings)) == len(result.outcomes)
    experiments = list_experiments(settings)
    assert not experiments.empty
    assert result.experiment_id in set(experiments["experiment_id"])
    directory = settings.experiments_dir() / result.experiment_id
    assert (directory / "manifest.json").exists()
    assert (directory / "predictions.parquet").exists()
    assert (directory / "outcomes.parquet").exists()


def test_ledger_is_immutable_and_outcomes_are_separate(run_bundle):
    settings = run_bundle.settings
    predictions = run_bundle.result.predictions
    outcomes = run_bundle.result.outcomes
    assert "actual_log_return" not in predictions.columns
    assert "outcome_timestamp" in outcomes.columns

    before = read_predictions(settings)
    report = append_predictions(predictions, settings)
    after = read_predictions(settings)
    assert report["written"] == 0
    assert len(after) == len(before)
    pd.testing.assert_frame_equal(before, after)

    tampered = predictions.iloc[[0]].copy()
    tampered.loc[tampered.index[0], "predicted_log_return"] = 123.0
    with pytest.raises(ValueError, match="immutable|overwrite"):
        append_predictions(tampered, settings)


def test_a_too_short_frame_is_refused(er_settings, tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTNET_EXPECTED_RETURN_DIR", str(tmp_path))
    frame = make_ohlcv(n=50, seed=2)
    with pytest.raises(ExpectedReturnRunError, match="min_history_bars|no forecast origin"):
        run_walk_forward(
            frame,
            cfg=_build_config(),
            settings=er_settings,
            write_ledger=False,
            write_artifacts=False,
        )


# --------------------------------------------------------------------------------------
# Reporting and the API
# --------------------------------------------------------------------------------------
def test_resolve_cutoff_rejects_a_bare_number():
    with pytest.raises(TypeError, match="timestamp|1970"):
        resolve_cutoff(0)
    stamp = resolve_cutoff("2024-01-01T00:00:00")
    assert stamp.tzinfo is not None


def test_forecasts_at_or_before_is_strictly_causal(run_bundle):
    predictions = run_bundle.result.predictions
    cutoff = pd.Timestamp(predictions["timestamp"].sort_values().iloc[5])
    causal = forecasts_at_or_before(predictions, cutoff)
    assert (pd.to_datetime(causal["timestamp"], utc=True) <= cutoff).all()
    assert len(causal) < len(predictions)
    assert forecasts_at_or_before(predictions, predictions["timestamp"].max()).shape[0] == len(
        predictions
    )


def test_outcomes_at_or_before_uses_the_maturity_clock(run_bundle):
    outcomes = run_bundle.result.outcomes
    cutoff = pd.Timestamp(outcomes["outcome_timestamp"].sort_values().iloc[0])
    causal = outcomes_at_or_before(outcomes, cutoff)
    assert (pd.to_datetime(causal["outcome_timestamp"], utc=True) <= cutoff).all()
    assert len(causal) < len(outcomes)

    synthetic = outcomes.iloc[:3].copy()
    synthetic["matured"] = True
    synthetic.loc[synthetic.index[0], "outcome_timestamp"] = pd.Timestamp(
        "2099-01-01", tz="UTC"
    )
    filtered = outcomes_at_or_before(synthetic, cutoff)
    assert synthetic.index[0] not in filtered.index
    synthetic["matured"] = False
    assert outcomes_at_or_before(synthetic, cutoff).empty


def test_causal_join_never_exposes_an_unmatured_outcome(run_bundle):
    predictions = run_bundle.result.predictions
    outcomes = run_bundle.result.outcomes
    cutoff = pd.Timestamp(predictions["timestamp"].min())
    joined = causal_join(predictions, outcomes, cutoff)
    assert (pd.to_datetime(joined["timestamp"], utc=True) <= cutoff).all()
    assert joined["actual_log_return"].isna().all()


def test_model_comparison_uses_matured_rows_only(run_bundle):
    joined = run_bundle.result.joined
    table = model_comparison(joined, run_bundle.settings, horizon_label="6h")
    assert not table.empty
    matured = joined.loc[
        (joined["horizon_label"] == "6h") & joined["actual_log_return"].notna()
    ]
    assert int(table["n"].sum()) == len(matured)
    assert set(table["model"]) == set(matured["model"])


def test_coverage_reports_realised_not_nominal_counts(run_bundle):
    coverage = coverage_table(run_bundle.result.joined, run_bundle.settings)
    assert not coverage.empty
    assert (coverage["nominal_coverage"] == 0.8).all()
    assert np.allclose(
        coverage["gap"], coverage["interval_coverage"] - coverage["nominal_coverage"],
        equal_nan=True,
    )


def test_readiness_summary_reflects_the_ledger(run_bundle):
    summary = readiness_summary(run_bundle.settings)
    assert summary["predictions"] == len(run_bundle.result.predictions)
    assert summary["matured"] == len(run_bundle.result.outcomes)
    assert summary["primary_horizon"] == "6h"


def test_api_reads_the_ledger_with_a_causal_cutoff(run_bundle):
    api = ExpectedReturnAPI(run_bundle.settings)
    predictions = run_bundle.result.predictions
    origin = pd.Timestamp(predictions["timestamp"].sort_values().iloc[1])
    snapshot = api.latest(horizon="6h", model="ridge", as_of=origin)
    assert pd.Timestamp(snapshot.origin_timestamp) <= origin
    assert snapshot.horizon_label == "6h"
    assert snapshot.horizon_bars == 24
    assert snapshot.model == "ridge"
    assert snapshot.sigma_method
    assert snapshot.prob_up + snapshot.prob_neutral + snapshot.prob_down == pytest.approx(1.0)


def test_api_flags_a_stale_snapshot_instead_of_replacing_it(run_bundle):
    api = ExpectedReturnAPI(run_bundle.settings)
    predictions = run_bundle.result.predictions
    latest_origin = pd.Timestamp(predictions["timestamp"].max())
    later = latest_origin + pd.Timedelta(minutes=15 * 500)
    snapshot = api.latest(horizon="6h", model="ridge", as_of=later)
    assert pd.Timestamp(snapshot.origin_timestamp) == latest_origin
    assert snapshot.age_bars == 500
    assert snapshot.is_stale
    assert snapshot.notes


def test_api_returns_every_horizon(run_bundle):
    api = ExpectedReturnAPI(run_bundle.settings)
    as_of = pd.Timestamp(run_bundle.result.predictions["timestamp"].max())
    snapshots = api.latest_all(as_of=as_of, model="ridge")
    assert {item.horizon_label for item in snapshots} == {
        "1h",
        "3h",
        "6h",
        "12h",
        "24h",
    }


def test_api_dictionary_wrapper_never_fabricates(run_bundle, tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTNET_EXPECTED_RETURN_DIR", str(tmp_path))
    empty = settings_from_config(_build_config())
    with pytest.raises(LookupError, match="empty"):
        get_expected_return(horizon="6h", settings=empty)
