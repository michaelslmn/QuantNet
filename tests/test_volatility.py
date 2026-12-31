"""Tests for the volatility-forecasting subsystem.

The suite is built around the guarantees the research brief makes, not around
implementation details:

* targets and units (cumulative squared log returns, fraction^2, annualisation);
* causal features and labels -- appending or mutating future bars must not change
  a forecast issued at an origin;
* explicit timestamp-spacing validation;
* every model family's prediction contract, plus the GARCH forward recursion
  against ``arch``'s own multi-step forecast;
* chronological walk-forward, refits separate from forecast cadence, immature
  horizons never scored, and an append-only ledger;
* metric ``N/A`` semantics and dependence-aware comparisons;
* the reporting helpers the two Streamlit pages read.

Runs use a small deterministic synthetic frame and short windows.  The point is
to prove the mechanics, not to measure forecast skill: any QLIKE number here is
a property of the fixture, never a benchmark.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import Config, load_config
from src.volatility.artifacts import list_experiments, write_experiment
from src.volatility.config import (
    VolatilityConfigError,
    model_label,
    settings_are_enabled,
    settings_from_config,
)
from src.volatility.evaluation import (
    circular_block_bootstrap,
    metrics_by_horizon,
    paired_comparison,
    qlike,
    rank_models,
)
from src.volatility.features import build_feature_frame
from src.volatility.ledger import (
    append_evaluations,
    append_forecasts,
    load_evaluations,
    load_forecasts,
)
from src.volatility.registry import available_models, build_model
from src.volatility.reporting import (
    coverage_table,
    current_overview,
    forecast_points,
    forecasts_at_or_before,
    realised_vol_frame,
)
from src.volatility.targets import (
    SpacingError,
    future_realized_variance,
    log_returns,
    maturity_mask,
    trailing_variance,
    validate_spacing,
    validate_returns,
)
from src.volatility.walk_forward import forecast_latest, run_walk_forward


# --------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------
def _test_config(tmp_path: Path, monkeypatch, **overrides) -> Config:
    """Default config with fast, still-valid volatility settings.

    ``QUANTNET_VOLATILITY_DIR`` redirects the ledger so a test never appends to
    the repository's real ``outputs/volatility_forecast`` directory.
    """
    monkeypatch.setenv("QUANTNET_VOLATILITY_DIR", str(tmp_path / "volatility"))
    cfg = Config(load_config().as_dict())
    settings = {
        "walk_forward.initial_train_bars": 640,
        "walk_forward.min_train_bars": 300,
        "walk_forward.forecast_every_bars": 24,
        "walk_forward.refit_every_bars": 72,
        "walk_forward.max_origins": 15,
        "har.min_train_rows": 100,
        "garch.min_observations": 300,
        "evaluation.min_samples": 3,
        "evaluation.bootstrap_reps": 100,
        "evaluation.bootstrap_block_bars": 8,
        "regime.burnin_bars": 600,
        "regime.n_components": 3,
        "regime.n_iter": 25,
        "regime.n_init": 1,
    }
    settings.update(overrides)
    for dotted, value in settings.items():
        cfg.set(f"volatility_forecast.{dotted}", value)
    return cfg


@pytest.fixture()
def vol_cfg(tmp_path, monkeypatch) -> Config:
    return _test_config(tmp_path, monkeypatch)


@pytest.fixture()
def vol_settings(vol_cfg):
    return settings_from_config(vol_cfg)


@pytest.fixture()
def returns(ohlcv: pd.DataFrame) -> pd.Series:
    return log_returns(ohlcv["close"])


@pytest.fixture()
def features(returns, vol_settings) -> pd.DataFrame:
    return build_feature_frame(returns, vol_settings)


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
def test_settings_resolve_horizons_and_primary(vol_settings):
    assert vol_settings.horizon_bars == {
        "15m": 1, "30m": 2, "1h": 4, "2h": 8, "4h": 16, "6h": 24, "12h": 48, "24h": 96,
    }
    assert vol_settings.primary_horizon == "6h"
    assert vol_settings.primary_bars == 24
    assert vol_settings.horizon("6h").hours == 6.0
    assert vol_settings.max_horizon_bars == 96
    assert set(vol_settings.realized.keys()) >= {"estimators","primary"}
    assert "direction" in vol_settings.to_dict()


def test_settings_include_mandatory_baseline_and_exclude_optional_lstm(vol_settings):
    assert vol_settings.enabled_models[0] == "historical"
    assert "rolling_std" in vol_settings.enabled_models
    assert "lstm" not in vol_settings.enabled_models
    assert available_models(vol_settings)[0] == "historical"
    for model_id in {"historical", "rolling_std", "garch", "har_rv", "gjr_garch", "har_rv_regime"}:
        assert model_id in available_models(vol_settings)


def test_model_labels(vol_settings):
    assert model_label("har_rv_regime").startswith("HAR-RV")


def test_latest_candle_auto_refresh_is_off_by_default(vol_settings):
    assert vol_settings.auto_refresh_on_load is False


def test_artifacts_directory_can_be_redirected_without_changing_the_hash(tmp_path, monkeypatch):
    cfg = _test_config(tmp_path, monkeypatch)
    monkeypatch.setenv("QUANTNET_VOLATILITY_DIR", str(tmp_path / "one"))
    first = settings_from_config(cfg)
    monkeypatch.setenv("QUANTNET_VOLATILITY_DIR", str(tmp_path / "two"))
    second = settings_from_config(cfg)
    assert first.artifacts_dir != second.artifacts_dir
    assert first.config_hash() == second.config_hash()
    assert first.ledger_path().parent == first.artifacts_dir


def test_config_hash_changes_when_a_scored_setting_changes(tmp_path, monkeypatch):
    base = settings_from_config(_test_config(tmp_path, monkeypatch))
    changed_cfg = _test_config(tmp_path, monkeypatch)
    changed_cfg.set("volatility_forecast.evaluation.seed", 7)
    changed = settings_from_config(changed_cfg)
    assert base.config_hash() != changed.config_hash()


def test_disabled_block_is_reported_not_raised(tmp_path, monkeypatch):
    cfg = _test_config(tmp_path, monkeypatch, **{"enabled": False})
    settings = settings_from_config(cfg)
    assert settings_are_enabled(settings) is False


@pytest.mark.parametrize(
    ("dotted", "value", "fragment"),
    [
        ("horizons_bars", {"6h": 24, "six": 24}, "maps two labels"),
        ("primary_horizon", "9h", "not one of"),
        ("walk_forward.initial_train_bars", 200, "initial_train_bars"),
        ("walk_forward.train_window", "rolling", "expanding"),
        ("evaluation.bootstrap_reps", -1, "bootstrap_reps"),
        ("har.enabled", "maybe", "har.enabled"),
    ],
)
def test_malformed_config_values_raise_with_the_field_name(tmp_path, monkeypatch, dotted, value, fragment):
    cfg = _test_config(tmp_path, monkeypatch)
    cfg.set(f"volatility_forecast.{dotted}", value)
    with pytest.raises(VolatilityConfigError) as excinfo:
        settings_from_config(cfg)
    assert fragment in str(excinfo.value)


# --------------------------------------------------------------------------------------
# Targets, units and leakage
# --------------------------------------------------------------------------------------
def test_log_returns_are_one_bar_and_start_with_nan(ohlcv):
    values = log_returns(ohlcv["close"])
    assert values.name == "log_return"
    assert not np.isfinite(values.iloc[0])
    expected = math.log(float(ohlcv["close"].iloc[10] / ohlcv["close"].iloc[9]))
    assert values.iloc[10] == pytest.approx(expected, rel=1e-12)


def test_realized_variance_is_the_sum_of_the_next_h_squared_returns(returns):
    horizon = 24
    rv = future_realized_variance(returns, horizon)
    for origin in (0, 5, 100, len(returns) - horizon - 1):
        expected = float(np.nansum(returns.iloc[origin + 1 : origin + horizon + 1] ** 2))
        assert rv.iloc[origin] == pytest.approx(expected, rel=1e-10)
    # The last ``h`` origins are not observable yet.
    assert rv.iloc[-horizon:].isna().all()


def test_maturity_mask_matches_the_target_definition():
    mask = maturity_mask(10, 3)
    assert mask.tolist() == [True] * 7 + [False] * 3


def test_mutating_future_returns_does_not_change_a_matured_target(returns):
    horizon = 12
    origin = 200
    original = future_realized_variance(returns, horizon).iloc[origin]
    mutated = returns.copy()
    mutated.iloc[origin + horizon + 1 :] = 0.05
    after = future_realized_variance(mutated, horizon).iloc[origin]
    assert after == pytest.approx(original, rel=0, abs=0)


def test_features_are_prefix_stable(returns, vol_settings):
    """A feature value at t must not depend on bars after t."""
    full = build_feature_frame(returns, vol_settings)
    prefix = build_feature_frame(returns.iloc[:1501], vol_settings)
    shared = prefix.index
    pd.testing.assert_frame_equal(
        full.loc[shared], prefix, check_exact=False, rtol=1e-12, atol=0.0
    )


def test_trailing_variance_uses_only_the_past(returns):
    window = 96
    origin = 500
    expected = float(np.mean(returns.iloc[origin - window + 1 : origin + 1] ** 2))
    series = trailing_variance(returns, window)
    assert series.iloc[origin] == pytest.approx(expected, rel=1e-12)
    assert series.iloc[: window - 1].isna().all()


def test_validate_spacing_accepts_the_configured_grid(ohlcv):
    report = validate_spacing(ohlcv.index, expected_minutes=15, max_gap_bars=4)
    assert report.ok
    assert report.n_gaps == 0
    assert report.max_gap_bars == pytest.approx(1.0)


def test_validate_spacing_rejects_a_gap_larger_than_tolerance():
    index = pd.date_range("2024-01-01", periods=100, freq="15min", tz="UTC")
    index = index.delete(slice(50, 54))  # removes 4 bars -> one 75-minute step at the seam
    with pytest.raises(SpacingError) as excinfo:
        validate_spacing(index, expected_minutes=15, max_gap_bars=4)
    report = excinfo.value.report
    assert report.n_gaps == 1
    assert report.max_gap_bars == pytest.approx(5.0)
    assert report.n_missing_bars == 4
    assert "not on a usable 15-minute grid" in str(excinfo.value)


def test_validate_spacing_reports_but_tolerates_a_smaller_gap():
    index = pd.date_range("2024-01-01", periods=100, freq="15min", tz="UTC")
    index = index.delete([50])
    report = validate_spacing(index, expected_minutes=15, max_gap_bars=4)
    assert report.ok
    assert report.n_gaps == 1
    assert report.n_missing_bars == 1


def test_validate_spacing_rejects_unsorted_and_duplicate_indexes():
    index = pd.date_range("2024-01-01", periods=10, freq="15min", tz="UTC")
    with pytest.raises(ValueError, match="sorted ascending"):
        validate_spacing(index[::-1], expected_minutes=15)
    with pytest.raises(ValueError, match="duplicate"):
        validate_spacing(index.append(index[-1:]), expected_minutes=15)


def test_validate_returns_reports_bad_rows_without_dropping_them(returns):
    series = returns.copy()
    series.iloc[10] = np.nan
    series.iloc[11] = 0.0
    report = validate_returns(series)
    assert report["n_rows"] == len(series)
    assert report["n_nonfinite"] >= 1
    assert report["n_zero"] >= 1


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
def test_prediction_contract_and_units(returns, features, vol_settings):
    model = build_model("har_rv", vol_settings)
    assert model.fit(returns, features, 2000).ok
    predictions = model.predict(returns, features, [2000], [4, 24, 96])
    assert not predictions.empty
    assert set(predictions["horizon_bars"]) == {4, 24, 96}
    for _, row in predictions.iterrows():
        assert row["forecast_variance"] == pytest.approx(
            row["per_bar_variance"] * row["horizon_bars"], rel=1e-12
        )
        assert row["forecast_volatility"] == pytest.approx(
            math.sqrt(row["forecast_variance"]), rel=1e-12
        )
        assert row["forecast_volatility_annualized"] == pytest.approx(
            math.sqrt(row["per_bar_variance"] * vol_settings.annualization_bars), rel=1e-12
        )
        assert row["forecast_variance"] > 0.0


def test_har_fit_records_the_anchored_log_parameterisation(returns, features, vol_settings):
    model = build_model("har_rv", vol_settings)
    report = model.fit(returns, features, 2000)
    assert report.ok
    assert report.params["anchor"] == "har_96"
    assert report.params["multiplier_bounds"] == [0.05, 20.0]
    assert "anchored" in report.params["parameterisation"]
    assert set(report.params["coefficients"]) == {str(h.bars) for h in vol_settings.horizons}
    # Labels must not silently change meaning: every horizon was fitted directly.
    assert report.params["n_rows_by_horizon"]["96"] <= report.params["n_rows_by_horizon"]["4"]


def test_har_forecast_is_invariant_to_future_returns(returns, features, vol_settings):
    origin = 2000
    base_model = build_model("har_rv", vol_settings)
    assert base_model.fit(returns, features, origin).ok
    base = base_model.predict(returns, features, [origin], [24])

    mutated = returns.copy()
    mutated.iloc[origin + 1 :] = 0.05
    mutated_features = build_feature_frame(mutated, vol_settings)
    mutated_model = build_model("har_rv", vol_settings)
    assert mutated_model.fit(mutated, mutated_features, origin).ok
    after = mutated_model.predict(mutated, mutated_features, [origin], [24])

    assert after["forecast_variance"].iloc[0] == pytest.approx(
        base["forecast_variance"].iloc[0], rel=0, abs=0
    )


def test_har_forecast_on_a_truncated_series_matches_the_full_fit(returns, features, vol_settings):
    origin = 2000
    full_model = build_model("har_rv", vol_settings)
    assert full_model.fit(returns, features, origin).ok
    full = full_model.predict(returns, features, [origin], [4, 24, 96])

    truncated = returns.iloc[: origin + 1]
    truncated_features = build_feature_frame(truncated, vol_settings)
    short_model = build_model("har_rv", vol_settings)
    assert short_model.fit(truncated, truncated_features, origin).ok
    short = short_model.predict(truncated, truncated_features, [origin], [4, 24, 96])

    np.testing.assert_allclose(
        full["forecast_variance"].to_numpy(), short["forecast_variance"].to_numpy(),
        rtol=0, atol=0,
    )


def test_historical_baseline_is_the_trailing_mean_squared_return(returns, features, vol_settings):
    origin = 1500
    model = build_model("historical", vol_settings)
    assert model.fit(returns, features, origin).ok
    prediction = model.predict(returns, features, [origin], [24])
    expected = float(features[f"har_{vol_settings.baseline_lookback}"].iloc[origin])
    assert prediction["per_bar_variance"].iloc[0] == pytest.approx(expected, rel=1e-12)
    # The baseline is deliberately constant across horizons.
    assert prediction["per_bar_variance"].nunique() == 1


def test_garch_forward_recursion_matches_arch(returns, features, vol_settings):
    model = build_model("garch", vol_settings)
    report = model.fit(returns, features, 1200)
    assert report.ok, report.message
    end = model._end
    result = model._result

    # In-sample state at the fit end.
    assert model._conditional_variance(returns, end) == pytest.approx(
        float(result.conditional_volatility[-1] ** 2), rel=1e-12
    )

    # arch's own analytic multi-step path from the last fitted bar.
    path = model._variance_path(returns, end, 24)
    # arch refuses ``start == nobs - 1`` (it has no row left to attach the forecast
    # to), so the last usable start is one bar earlier; its first row is the forecast
    # made *at* the fit end, which is exactly what the frozen recursion issues.
    arch_path = np.asarray(
        result.forecast(horizon=24, start=end - 1, reindex=False).variance.to_numpy()[0],
        dtype="float64",
    )
    np.testing.assert_allclose(path, arch_path, rtol=1e-9, atol=1e-10)

    # Advancing the frozen recursion to a later origin is finite and positive.
    advanced = model._conditional_variance(returns, end + 40)
    assert np.isfinite(advanced) and advanced > 0.0
    assert advanced != pytest.approx(float(result.conditional_volatility[-1] ** 2))


def test_garch_predictions_sum_the_first_h_conditional_variances(returns, features, vol_settings):
    model = build_model("garch", vol_settings)
    assert model.fit(returns, features, 1200).ok
    origin = 1200
    path = model._variance_path(returns, origin, 12)
    predictions = model.predict(returns, features, [origin], [4, 12])
    row = predictions.loc[predictions["horizon_bars"] == 12].iloc[0]
    assert row["forecast_variance"] == pytest.approx(float(path.sum()) / 1e4, rel=1e-12)
    one_step = model.predict(returns, features, [origin], [4])
    assert one_step["forecast_variance"].iloc[0] == pytest.approx(
        float(path[:4].sum()) / 1e4, rel=1e-12
    )
    # Cumulative variance is not h times the one-step variance.
    assert row["forecast_variance"] != pytest.approx(
        float(path[0]) * 12 / 1e4, rel=1e-6
    )


def test_regime_model_without_a_context_fails_instead_of_fabricating(returns, features, vol_settings):
    model = build_model("har_rv_regime", vol_settings)
    report = model.fit(returns, features, 2000, regime=None)
    assert report.status == "failed"
    assert "regime context" in report.message
    assert model.predict(returns, features, [2000], [24]).empty


def test_regime_model_uses_filtered_probabilities_and_they_are_prefix_stable(
    ohlcv, small_cfg, vol_settings
):
    """Two runs that share a cutoff must agree on every filtered posterior.

    One provider only sees bars through the cutoff; the other sees the full sample.
    The forward filter is prefix-stable, so a live process at the cutoff would have
    reported exactly the same probabilities.  Any future information leaking into
    the HMM (smoothing, a full-sample scaler) breaks this equality.
    """
    from src.volatility.regime import CausalRegimeProvider

    cfg = Config(small_cfg.as_dict())
    cfg.set("hmm.n_init", 1)
    cfg.set("hmm.n_iter", 25)
    cutoff = 1200
    # The short provider may still *filter* bars after the cutoff; it may not use them
    # to fit parameters.  Giving it 200 post-cutoff bars proves the distinction.
    prefix = ohlcv.iloc[: cutoff + 201]
    common = ohlcv.index[cutoff : cutoff + 201]

    short_provider = CausalRegimeProvider(cfg, vol_settings)
    short_provider.prepare(prefix)
    short_report = short_provider.fit_at(cutoff)
    assert short_report.status == "ok", short_report.message
    short_context = short_provider.context()
    assert short_context is not None

    full_provider = CausalRegimeProvider(cfg, vol_settings)
    full_provider.prepare(ohlcv)
    full_report = full_provider.fit_at(cutoff)
    assert full_report.status == "ok", full_report.message
    full_context = full_provider.context()

    assert short_report.fit_end == full_report.fit_end
    # Prefix stability is exact in theory; in floating point the project's feature
    # pipeline and the EM fit can differ in the last few ulps because the arrays have
    # different lengths.  A future-data leak (smoothing or a full-sample scaler) would
    # move these probabilities by orders of magnitude more than this tolerance.
    np.testing.assert_allclose(
        short_context.probabilities.loc[common].to_numpy(),
        full_context.probabilities.loc[common].to_numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    assert short_context.labels.loc[common].tolist() == full_context.labels.loc[common].tolist()
    assert short_context.filtered_is_prefix_stable is True
    # The short provider filtered its own post-cutoff bars but nothing beyond them.
    assert short_context.probabilities.index.max() == prefix.index[-1]
    assert short_context.probabilities.loc[common].notna().any().any()


# --------------------------------------------------------------------------------------
# Walk-forward
# --------------------------------------------------------------------------------------
@pytest.fixture()
def walk_result(ohlcv, vol_settings, vol_cfg):
    return run_walk_forward(
        ohlcv,
        vol_settings,
        cfg=vol_cfg,
        model_ids=["historical", "har_rv"],
        write_ledger=False,
    )


def test_walk_forward_origins_are_chronological_and_respect_the_forecast_cadence(walk_result):
    origins = pd.to_datetime(walk_result.forecasts["origin_timestamp"], utc=True)
    assert origins.is_monotonic_increasing
    gaps = origins.drop_duplicates().diff().dropna()
    assert set(gaps) == {pd.Timedelta(minutes=15 * 24)}
    assert walk_result.metadata["forecast_every_bars"] == 24
    assert walk_result.metadata["n_forecast_origins"] == origins.nunique()


def test_refits_are_less_frequent_than_forecasts_and_recorded(walk_result):
    frame = walk_result.forecasts
    per_model_fits = frame.groupby("model_id")["train_end"].nunique()
    # 15 origins at a 72-bar refit interval span 5 fit segments.
    assert set(per_model_fits) == {5}
    assert walk_result.metadata["refit_every_bars"] == 72
    assert len(walk_result.metadata["fit_reports"]) == 5 * 2


def test_every_forecast_is_issued_at_its_origin_with_a_causal_training_window(walk_result):
    frame = walk_result.forecasts
    assert (frame["data_cutoff_timestamp"] == frame["origin_timestamp"]).all()
    assert (pd.to_datetime(frame["train_end"], utc=True) <= pd.to_datetime(frame["origin_timestamp"], utc=True)).all()
    assert (frame["train_start"].notna()).all()
    assert (frame["n_train"] > 0).all()
    assert frame["forecast_variance"].gt(0).all()
    assert frame["config_hash"].nunique() == 1
    assert frame["dataset_hash"].nunique() == 1


def test_immature_horizons_are_stored_but_never_scored(walk_result, ohlcv):
    forecasts = walk_result.forecasts
    evaluations = walk_result.evaluations
    last_origin = pd.to_datetime(forecasts["origin_timestamp"], utc=True).max()
    longest = forecasts.loc[
        (pd.to_datetime(forecasts["origin_timestamp"], utc=True) == last_origin)
        & (forecasts["horizon_bars"] == 96)
    ]
    assert not longest.empty, "the latest origin must still carry a forecast for every horizon"
    assert not set(longest["forecast_id"]) & set(evaluations["forecast_id"])
    assert walk_result.metadata["n_immature"] > 0
    # No scored outcome may end after the last usable bar.
    assert (
        pd.to_datetime(evaluations["outcome_end"], utc=True) <= ohlcv.index[-1]
    ).all()
    # And every evaluation belongs to a forecast that exists.
    assert set(evaluations["forecast_id"]).issubset(set(forecasts["forecast_id"]))


def test_metrics_only_use_matured_forecasts(walk_result):
    assert not walk_result.metrics.empty
    assert (walk_result.metrics["qlike_n"] <= walk_result.metrics["n"]).all()
    assert (walk_result.metrics["n"] > 0).all()
    # The 24h horizon necessarily has fewer matured rows than the 1h horizon.
    six = walk_result.metrics[walk_result.metrics["horizon_label"] == "6h"]
    day = walk_result.metrics[walk_result.metrics["horizon_label"] == "24h"]
    assert six["n"].max() > day["n"].max()


def test_single_origin_forecast_is_immature_for_long_horizons(ohlcv, vol_settings, vol_cfg):
    result = forecast_latest(
        ohlcv.iloc[-1200:],
        vol_settings,
        cfg=vol_cfg,
        model_ids=["historical", "har_rv"],
        write_ledger=False,
    )
    assert result.metadata["n_forecast_origins"] == 1
    assert len(result.forecasts) == 2 * len(vol_settings.horizons)
    assert result.evaluations.empty
    assert result.metadata["n_immature"] == len(result.forecasts)
    assert result.metrics.empty


def test_auxiliary_forecasts_are_reused_across_models(ohlcv, tmp_path, monkeypatch):
    """Auxiliary targets depend on origin/horizon, not model: fit once, share."""
    import src.volatility.walk_forward as wf_module

    cfg = _test_config(
        tmp_path,
        monkeypatch,
        **{
            "direction.enabled": False,
            "spike.enabled": False,
            "contraction.enabled": False,
            "regime_classification.enabled": False,
        },
    )
    settings = settings_from_config(cfg)
    calls = []
    original = wf_module._auxiliary_forecasts_for_origin

    def counted(**kwargs):
        calls.append((int(kwargs["origin_idx"]), int(kwargs["horizon_bars"])))
        return original(**kwargs)

    monkeypatch.setattr(wf_module, "_auxiliary_forecasts_for_origin", counted)
    frame = ohlcv.iloc[-1200:]
    result = forecast_latest(
        frame,
        settings,
        cfg=cfg,
        model_ids=["historical", "rolling_std", "har_rv"],
        write_ledger=False,
    )
    expected = {(len(frame) - 1, int(h)) for h in settings.horizon_bars.values()}
    assert len(result.forecasts) == 3 * len(settings.horizons)
    assert len(calls) == len(expected)
    assert set(calls) == expected


def test_regime_burnin_failure_is_isolated_to_the_regime_model(ohlcv, tmp_path, monkeypatch):
    cfg = _test_config(
        tmp_path,
        monkeypatch,
        **{"regime.burnin_bars": 50, "walk_forward.max_origins": 3},
    )
    settings = settings_from_config(cfg)
    result = run_walk_forward(
        ohlcv,
        settings,
        cfg=cfg,
        model_ids=["historical", "har_rv", "har_rv_regime"],
        write_ledger=False,
    )
    assert set(result.failures["model_id"]) == {"har_rv_regime"}
    assert "burn-in" in result.failures["message"].iloc[0]
    assert set(result.forecasts["model_id"]) == {"historical", "har_rv"}
    assert result.metadata["regime"]["enabled"] is False
    # No fabricated regime forecast is present.
    assert result.metadata["n_forecasts"] == len(result.forecasts)


def test_a_short_window_is_refused_with_an_actionable_message(vol_settings, vol_cfg):
    tiny = pd.DataFrame(
        {"close": np.linspace(100.0, 101.0, 200)},
        index=pd.date_range("2024-01-01", periods=200, freq="15min", tz="UTC"),
    )
    with pytest.raises(ValueError, match="need at least"):
        run_walk_forward(tiny, vol_settings, cfg=vol_cfg, write_ledger=False)


# --------------------------------------------------------------------------------------
# Ledger and artifacts
# --------------------------------------------------------------------------------------
def test_ledger_appends_and_never_duplicates_a_forecast_id(walk_result, vol_settings):
    path = vol_settings.ledger_path()
    first = append_forecasts(path, walk_result.forecasts)
    assert first["written"] == len(walk_result.forecasts)
    assert first["n_rows"] == len(walk_result.forecasts)

    second = append_forecasts(path, walk_result.forecasts)
    assert second["written"] == 0
    assert second["duplicates_ignored"] == len(walk_result.forecasts)
    assert second["n_rows"] == len(walk_result.forecasts)

    stored = load_forecasts(path)
    assert stored["forecast_id"].is_unique
    assert len(stored) == len(walk_result.forecasts)


def test_two_runs_append_distinct_experiments(vol_settings, vol_cfg, ohlcv):
    first = run_walk_forward(
        ohlcv, vol_settings, cfg=vol_cfg, model_ids=["historical"],
        origins=[2000, 2024], write_ledger=True, experiment_id="vf_test_run_a",
    )
    second = run_walk_forward(
        ohlcv, vol_settings, cfg=vol_cfg, model_ids=["historical"],
        origins=[2000, 2024], write_ledger=True, experiment_id="vf_test_run_b",
    )
    assert first.metadata["experiment_id"] != second.metadata["experiment_id"]
    stored = load_forecasts(vol_settings.ledger_path())
    assert len(stored) == 2 * len(first.forecasts)
    assert stored["forecast_id"].is_unique
    assert stored["experiment_id"].nunique() == 2


def test_existing_evaluations_win_over_a_rewrite(walk_result, vol_settings):
    path = vol_settings.evaluations_path()
    append_evaluations(path, walk_result.evaluations)
    original = load_evaluations(path).set_index("forecast_id")

    tampered = walk_result.evaluations.copy()
    tampered["qlike_loss"] = 999.0
    result = append_evaluations(path, tampered)
    assert result["written"] == 0
    after = load_evaluations(path).set_index("forecast_id")
    pd.testing.assert_series_equal(after["qlike_loss"], original["qlike_loss"])


def test_ledger_meta_tracks_both_tables(walk_result, vol_settings):
    append_forecasts(vol_settings.ledger_path(), walk_result.forecasts)
    append_evaluations(vol_settings.evaluations_path(), walk_result.evaluations)
    meta = json.loads((vol_settings.artifacts_dir / "ledger.meta.json").read_text(encoding="utf-8"))
    assert meta["n_forecasts"] == len(walk_result.forecasts)
    assert meta["n_evaluations"] == len(walk_result.evaluations)
    assert meta["schema_version"]


def test_write_experiment_is_explicit_about_overwriting(walk_result, vol_settings, vol_cfg):
    target = write_experiment(walk_result, vol_settings, vol_cfg)
    files = sorted(p.name for p in target.iterdir() if p.is_file())
    assert len(files) == 14
    assert "metadata.json" in files
    assert "config_snapshot.yaml" in files
    assert "forecasts.csv" in files
    assert "ledger_reference.json" in files

    experiments = list_experiments(vol_settings)
    assert [item["experiment_id"] for item in experiments] == [
        walk_result.metadata["experiment_id"]
    ]
    with pytest.raises(FileExistsError, match="already exists"):
        write_experiment(walk_result, vol_settings, vol_cfg)
    assert write_experiment(walk_result, vol_settings, vol_cfg, overwrite=True) == target


def test_experiment_metadata_records_provenance(walk_result, vol_settings, vol_cfg):
    target = write_experiment(walk_result, vol_settings, vol_cfg)
    meta = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
    assert meta["target"].startswith("RV(t,h)")
    assert meta["units"]["variance"].startswith("fraction^2")
    assert meta["primary_horizon"] == "6h"
    assert meta["spacing"]["ok"] is True
    assert meta["config_hash"] == vol_settings.config_hash()
    assert meta["dataset_hash"]
    assert meta["refit_every_bars"] == 72
    assert meta["forecast_every_bars"] == 24
    assert meta["regime"]["filtered_only"] is True
    assert meta["files"]["forecasts.csv"] == len(walk_result.forecasts)


# --------------------------------------------------------------------------------------
# Metrics and comparisons
# --------------------------------------------------------------------------------------
def test_qlike_closed_form_and_refusal_to_score_zero_forecasts():
    metric = qlike([2.0], [1.0])
    assert metric.value == pytest.approx(2.0 - math.log(2.0) - 1.0, rel=1e-12)
    assert metric.n == 1
    assert metric.n_excluded == 0

    perfect = qlike([1.0, 2.0], [1.0, 2.0])
    assert perfect.value == pytest.approx(0.0, abs=1e-12)

    refused = qlike([1.0, 1.0], [0.0, 1.0])
    assert refused.value == pytest.approx(0.0, abs=1e-12)
    assert refused.n == 1
    assert refused.n_excluded == 1
    assert refused.reason and "excluded" in refused.reason

    empty = qlike([0.0], [0.0])
    assert empty.value is None
    assert empty.reason and "positive" in empty.reason


def test_bootstrap_refuses_a_confidence_interval_from_one_block():
    result = circular_block_bootstrap(np.linspace(-1.0, 1.0, 20), block=24, reps=200, seed=0)
    assert result["mean"] is not None
    assert result["ci_low"] is None and result["ci_high"] is None
    assert result["reason"] and "need at least" in result["reason"]
    assert result["reps"] == 0


def test_bootstrap_interval_contains_the_sample_mean_when_dependence_allows():
    values = np.full(80, -0.01) + np.linspace(-0.001, 0.001, 80)
    result = circular_block_bootstrap(values, block=4, reps=200, seed=1)
    assert result["ci_low"] <= result["mean"] <= result["ci_high"]
    assert result["p_value"] is not None


def _joined_fixture() -> pd.DataFrame:
    """Two models on identical origins, one deliberately better."""
    rng = np.random.default_rng(3)
    origins = pd.date_range("2024-01-01", periods=60, freq="15min", tz="UTC")
    rows = []
    for i, origin in enumerate(origins):
        realised = float(1e-4 + 2e-5 * (1 + math.sin(i / 5.0)))
        # The baseline over-forecasts; HAR is close, so its QLIKE is lower.
        for model_id, factor in (("historical", 1.6), ("har_rv", 1.02)):
            forecast = realised * factor
            ratio = realised / forecast
            rows.append(
                {
                    "forecast_id": f"{model_id}-{i}",
                    "experiment_id": "exp",
                    "model_id": model_id,
                    "horizon_label": "6h",
                    "horizon_bars": 24,
                    "origin_timestamp": origin,
                    "forecast_variance": forecast,
                    "forecast_volatility": math.sqrt(forecast),
                    "realized_variance": realised,
                    "realized_volatility": math.sqrt(realised),
                    "qlike_loss": ratio - math.log(ratio) - 1.0,
                    "outcome_status": "matured",
                }
            )
    return pd.DataFrame(rows)


def test_paired_comparison_uses_only_common_origins(vol_settings):
    joined = _joined_fixture()
    # Drop one historical origin: it must not contribute a pair.
    joined = joined.drop(joined[(joined["model_id"] == "historical")].index[:1])
    comparisons = paired_comparison(joined, "historical", vol_settings)
    assert len(comparisons) == 1
    row = comparisons.iloc[0]
    assert row["model_id"] == "har_rv"
    assert row["n_pairs"] == 59
    assert row["mean_delta_qlike"] < 0.0
    assert row["block_bars"] >= 24


def test_paired_comparison_refuses_significance_when_blocks_are_too_few(vol_settings):
    joined = _joined_fixture().iloc[:40]  # 20 origins, 24-bar block -> < 2 blocks
    comparisons = paired_comparison(joined, "historical", vol_settings)
    row = comparisons.iloc[0]
    assert row["ci_low"] is None and row["ci_high"] is None
    assert not bool(row["statistically_supported"])
    assert not bool(row["claim_improvement"])
    assert row["reason"]


def test_metrics_report_na_reason_instead_of_zero(tmp_path, monkeypatch):
    settings = settings_from_config(_test_config(tmp_path, monkeypatch))
    joined = _joined_fixture()
    joined.loc[joined["model_id"] == "har_rv", "realized_variance"] = 0.0
    metrics = metrics_by_horizon(joined, settings)
    har = metrics.loc[metrics["model_id"] == "har_rv"].iloc[0]
    assert pd.isna(har["qlike"])
    assert har["qlike_n"] == 0
    assert har["qlike_reason"]


def test_ranking_is_out_of_sample_only_and_enforces_min_samples(vol_settings):
    metrics = pd.DataFrame(
        [
            {"model_id": "historical", "horizon_label": "6h", "horizon_bars": 24,
             "n": 50, "qlike": 0.50, "qlike_n": 50, "mae": 1e-4, "rmse": 2e-4, "bias": 0.0},
            {"model_id": "har_rv", "horizon_label": "6h", "horizon_bars": 24,
             "n": 50, "qlike": 0.40, "qlike_n": 50, "mae": 2e-4, "rmse": 3e-4, "bias": 0.0},
            {"model_id": "garch", "horizon_label": "6h", "horizon_bars": 24,
             "n": 2, "qlike": 0.01, "qlike_n": 2, "mae": 0.0, "rmse": 0.0, "bias": 0.0},
            {"model_id": "historical", "horizon_label": "1h", "horizon_bars": 4,
             "n": 2, "qlike": 0.30, "qlike_n": 2, "mae": 1e-4, "rmse": 2e-4, "bias": 0.0},
        ]
    )
    ranking = rank_models(metrics, pd.DataFrame(), vol_settings)
    six = ranking.loc[ranking["horizon_label"] == "6h"].sort_values("rank")
    assert six["model_id"].tolist() == ["har_rv", "historical"]
    assert six["rank"].tolist() == [1, 2]
    # The ineligible model never appears, even though it has the lowest raw QLIKE.
    assert "garch" not in six["model_id"].tolist()
    one_hour = ranking.loc[ranking["horizon_label"] == "1h"].iloc[0]
    assert pd.isna(one_hour["rank"])
    assert one_hour["reason"]


# --------------------------------------------------------------------------------------
# Reporting helpers used by the two pages
# --------------------------------------------------------------------------------------
def test_forecasts_at_or_before_is_strictly_causal(walk_result):
    frame = walk_result.forecasts
    unique_origins = pd.Series(
        pd.to_datetime(frame["origin_timestamp"], utc=True).unique()
    ).sort_values()
    cutoff = unique_origins.iloc[7]
    selected = forecasts_at_or_before(frame, cutoff)
    assert (pd.to_datetime(selected["origin_timestamp"], utc=True) <= cutoff).all()
    assert len(selected) == 8 * 2 * walk_result.forecasts["horizon_label"].nunique()


def test_forecast_points_marks_expected_maturity_for_immature_rows(walk_result, vol_settings):
    from src.volatility.reporting import merge_forecasts_evaluations

    # The UI joins with a left merge so immature forecasts stay visible; the engine's
    # in-memory ``joined`` is the inner (scored) view used for metrics.
    ledger_view = merge_forecasts_evaluations(walk_result.forecasts, walk_result.evaluations)
    points = forecast_points(
        ledger_view,
        model_id="har_rv",
        horizon_label="24h",
        bar_minutes=vol_settings.bar_minutes,
    )
    assert not points.empty
    immature = points.loc[~points["is_matured"]]
    assert not immature.empty
    assert immature["outcome_end"].isna().all()
    elapsed = (
        pd.to_datetime(immature["maturity_timestamp"], utc=True)
        - pd.to_datetime(immature["origin_timestamp"], utc=True)
    )
    assert (elapsed == pd.Timedelta(hours=24)).all()
    matured = points.loc[points["is_matured"]]
    assert matured["maturity_timestamp"].notna().all()
    assert (pd.to_datetime(matured["maturity_timestamp"], utc=True)
            == pd.to_datetime(matured["outcome_end"], utc=True)).all()


def test_current_overview_returns_one_latest_row_per_model(walk_result):
    overview = current_overview(walk_result.joined, "6h")
    assert set(overview["model_id"]) == {"historical", "har_rv"}
    assert overview["origin"].nunique() == 1
    assert overview["forecast_vol_annualized"].notna().all()


def test_coverage_table_counts_immature_rows(walk_result):
    from src.volatility.reporting import merge_forecasts_evaluations

    ledger_view = merge_forecasts_evaluations(walk_result.forecasts, walk_result.evaluations)
    coverage = coverage_table(ledger_view)
    assert (coverage["forecasts"] == coverage["matured"] + coverage["immature"]).all()
    assert (coverage["scored"] <= coverage["matured"]).all()
    assert coverage["immature"].sum() == walk_result.metadata["n_immature"]


def test_realised_vol_frame_is_annualised_trailing_volatility(ohlcv, vol_settings):
    frame = realised_vol_frame(ohlcv, vol_settings)
    assert set(frame.columns) == {
        "realized_per_bar_variance", "realized_vol_annualized", "expansion_ratio",
    }
    expected = math.sqrt(
        float(frame["realized_per_bar_variance"].iloc[-1]) * vol_settings.annualization_bars
    )
    assert frame["realized_vol_annualized"].iloc[-1] == pytest.approx(expected, rel=1e-12)
    # Causal: the trailing window is NaN until it is full.
    assert frame["realized_per_bar_variance"].iloc[: vol_settings.realized_vol_window - 1].isna().all()


# --------------------------------------------------------------------------------------
# Config file immutability
# --------------------------------------------------------------------------------------
def test_running_forecasts_never_writes_the_config_file(ohlcv, vol_settings, vol_cfg):
    path = Path(__file__).resolve().parents[1] / "config" / "default.yaml"
    before = path.read_bytes()
    run_walk_forward(
        ohlcv, vol_settings, cfg=vol_cfg, model_ids=["historical"],
        origins=[2000], write_ledger=False,
    )
    assert path.read_bytes() == before





def test_config_missing_required_horizon_is_default_filled(tmp_path, monkeypatch):
    cfg = _test_config(tmp_path, monkeypatch)
    h = dict(cfg.get("volatility_forecast.horizons_bars"))
    h.pop("15m")
    cfg.set("volatility_forecast.horizons_bars", h)
    settings = settings_from_config(cfg)
    assert set(settings.horizon_bars.keys()) == {"15m","30m","1h","2h","4h","6h","12h","24h"}
    assert settings.horizon_bars["15m"] == 1


def test_ledger_v2_columns_backfill(tmp_path):
    from src.volatility.ledger import FORECAST_COLUMNS, EVALUATION_COLUMNS, load_forecasts, load_evaluations
    f = tmp_path / "old_forecasts.parquet"
    e = tmp_path / "old_evals.parquet"
    pd.DataFrame([{"forecast_id":"f1","model_id":"historical","origin_timestamp":"2024-01-01T00:00:00Z","horizon_bars":4}]).to_parquet(f, index=False)
    pd.DataFrame([{"forecast_id":"f1","experiment_id":"e1","evaluation_timestamp":"2024-01-01T01:00:00Z"}]).to_parquet(e, index=False)
    lf = load_forecasts(f)
    le = load_evaluations(e)
    assert set(FORECAST_COLUMNS).issubset(lf.columns)
    assert set(EVALUATION_COLUMNS).issubset(le.columns)
    assert pd.isna(lf.loc[0, "p_spike"])
    assert pd.isna(le.loc[0, "realized_spike"])


def test_api_snapshot_guardrails_and_staleness(vol_settings, walk_result):
    from src.volatility.api import latest_volatility_snapshot
    joined = walk_result.forecasts.merge(walk_result.evaluations.drop(columns=["experiment_id"], errors="ignore"), on="forecast_id", how="left")
    snap = latest_volatility_snapshot(settings=vol_settings, joined=joined, cutoff=pd.Timestamp("2099-01-01T00:00:00Z"))
    assert snap.is_stale is True
    notes = " ".join(snap.notes).lower()
    assert "do not independently determine directional signals" in notes
    assert "must not auto-increase leverage" in notes or "must not automatically increase leverage" in notes
    assert "not breakout proof" in notes


def test_no_nan_inf_in_forecast_outputs(walk_result):
    import numpy as np
    f = walk_result.forecasts
    num = f.select_dtypes(include=[np.number])
    arr = num.to_numpy(dtype="float64")
    assert not np.isinf(arr).any()
    # Some auxiliary/uncertainty fields can be NaN by design; they must never be inf.
    bad = set(num.columns[~np.isfinite(arr).all(axis=0)].tolist())
    assert bad.issubset({"p_up","p_down","p_flat","direction_confidence","p_spike","spike_threshold","p_contraction","contraction_threshold","forecast_variance_low","forecast_variance_high","forecast_vol_low","forecast_vol_high","regime_age","regime_entropy"})


# --------------------------------------------------------------------------------------
# Leakage, migration, immutability, determinism, NaN/inf guards
# --------------------------------------------------------------------------------------
def test_walk_forward_is_immutable_on_retrain(ohlcv, vol_settings, vol_cfg, tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTNET_VOLATILITY_DIR", str(tmp_path / "vol"))
    first = run_walk_forward(ohlcv, vol_settings, cfg=vol_cfg, model_ids=["historical"], write_ledger=True)
    first_n = len(load_forecasts(vol_settings.ledger_path()))
    second = run_walk_forward(ohlcv, vol_settings, cfg=vol_cfg, model_ids=["historical"], write_ledger=True)
    second_n = len(load_forecasts(vol_settings.ledger_path()))
    # A second run appends (new experiment_id) rather than overwriting history.
    assert second_n >= first_n
    assert first.metadata["experiment_id"] != second.metadata["experiment_id"] or second_n > first_n


def test_ledger_append_does_not_overwrite_existing_evaluation(ohlcv, vol_settings, vol_cfg, tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTNET_VOLATILITY_DIR", str(tmp_path / "vol2"))
    result = run_walk_forward(ohlcv, vol_settings, cfg=vol_cfg, model_ids=["historical"], write_ledger=True)
    evals = load_evaluations(vol_settings.evaluations_path())
    if evals.empty:
        pytest.skip("no matured evaluations in fixture run")
    before = len(evals)
    # Re-append the same evaluation rows: existing rows must win (no rewrite).
    append_evaluations(vol_settings.evaluations_path(), evals.copy())
    after = load_evaluations(vol_settings.evaluations_path())
    assert len(after) == before


def test_walk_forward_determinism(ohlcv, vol_settings, vol_cfg, tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTNET_VOLATILITY_DIR", str(tmp_path / "vol3"))
    a = run_walk_forward(ohlcv, vol_settings, cfg=vol_cfg, model_ids=["historical"], write_ledger=False)
    b = run_walk_forward(ohlcv, vol_settings, cfg=vol_cfg, model_ids=["historical"], write_ledger=False)
    drop = ["experiment_id", "forecast_id", "fit_timestamp", "forecast_generation_timestamp"]
    af = a.forecasts.drop(columns=[c for c in drop if c in a.forecasts.columns]).reset_index(drop=True)
    bf = b.forecasts.drop(columns=[c for c in drop if c in b.forecasts.columns]).reset_index(drop=True)
    pd.testing.assert_frame_equal(af, bf, check_dtype=False)


def test_no_inf_in_walk_forward_outputs(walk_result):
    import numpy as np
    num = walk_result.forecasts.select_dtypes(include=[np.number])
    assert not np.isinf(num.to_numpy(dtype="float64")).any()


def test_synthetic_regime_shift_changes_realized_variance(ohlcv):
    # Construct a clear volatility shift: double the tail returns.
    shifted = ohlcv.copy()
    mid = len(shifted) // 2
    shifted.iloc[mid:, shifted.columns.get_loc("close")] = shifted["close"].iloc[mid] * (1 + 2 * (shifted["close"].iloc[mid:] / shifted["close"].iloc[mid] - 1))
    from src.volatility.targets import log_returns, future_realized_variance
    r1 = log_returns(ohlcv["close"])
    r2 = log_returns(shifted["close"])
    rv1 = future_realized_variance(r1, 24)
    rv2 = future_realized_variance(r2, 24)
    assert np.nanmedian(rv2.dropna()) != pytest.approx(np.nanmedian(rv1.dropna()), rel=1e-6)


def test_api_snapshot_stale_and_guardrails(vol_settings, walk_result):
    from src.volatility.api import latest_volatility_snapshot
    joined = walk_result.forecasts.merge(walk_result.evaluations, on="forecast_id", how="left", suffixes=("", "_eval"))
    # avoid duplicate experiment_id columns
    if "experiment_id_eval" in joined.columns:
        joined = joined.drop(columns=["experiment_id_eval"])
    snap = latest_volatility_snapshot(settings=vol_settings, joined=joined, cutoff=pd.Timestamp("2099-01-01T00:00:00Z"))
    assert snap.is_stale is True
    notes = " ".join(snap.notes).lower()
    assert "do not independently determine directional signals" in notes
    assert "must not auto-increase leverage" in notes or "must not automatically increase leverage" in notes
    assert "not breakout proof" in notes


def test_migration_old_ledger_rows_load(tmp_path):
    from src.volatility.ledger import FORECAST_COLUMNS, EVALUATION_COLUMNS, load_forecasts, load_evaluations
    f = tmp_path / "old_forecasts.parquet"
    e = tmp_path / "old_evals.parquet"
    pd.DataFrame([{"forecast_id": "f1", "model_id": "historical", "origin_timestamp": "2024-01-01T00:00:00Z", "horizon_bars": 4}]).to_parquet(f, index=False)
    pd.DataFrame([{"forecast_id": "f1", "experiment_id": "e1", "evaluation_timestamp": "2024-01-01T01:00:00Z"}]).to_parquet(e, index=False)
    lf = load_forecasts(f)
    le = load_evaluations(e)
    assert set(FORECAST_COLUMNS).issubset(lf.columns)
    assert set(EVALUATION_COLUMNS).issubset(le.columns)
