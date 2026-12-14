"""Chronological walk-forward engine for expected-return forecasts.

Design
------
* Origins are strictly increasing.  A model fitted at origin ``F`` only sees
  rows whose label is observed by ``F``; an embargo (``max_horizon_bars``)
  purges overlapping labels between the training and validation slices.
* Features are causal by construction (trailing windows only).  The HMM context
  is fitted on a burn-in window and filtered forward; it is never smoothed.
* Adding rows does not change an existing forecast.  Predictions are written to
  an immutable ledger before any evaluation; outcomes are attached later.
* The engine never reads a future bar for a feature, a scaler, a split or a
  hyper-parameter.  Hyper-parameters come from configuration, not from OOS
  scores.

Only the *forecast origin* row is passed to the models.  Training rows are the
matured history behind that origin.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..config import Config, load_config
from . import evaluation as evaluation_module
from .artifacts import new_experiment_id, write_experiment
from .config import ExpectedReturnSettings, settings_are_enabled, settings_from_config
from .features import FeatureBundle, build_feature_matrix
from .ledger import (
    append_outcomes,
    append_predictions,
    join_predictions_outcomes,
    prediction_id,
)
from .models import (
    BaseExpectedReturnModel,
    ExpectedReturnModelError,
    FitReport,
    build_model,
)
from .targets import build_target_frame
from .volatility import (
    HorizonVolatility,
    VolatilityCurve,
    direction_probabilities,
    har_curve,
    garch_curve,
)

LOGGER = logging.getLogger(__name__)

ENSEMBLE_MODELS: Tuple[str, ...] = ("ensemble_equal", "ensemble_weighted")
_Z_80 = 1.2815515655446004


class ExpectedReturnRunError(RuntimeError):
    """The walk-forward cannot produce an honest forecast."""


@dataclass
class ExpectedReturnRunResult:
    experiment_id: str
    n_origins: int
    n_predictions: int
    n_outcomes: int
    predictions: pd.DataFrame
    outcomes: pd.DataFrame
    joined: pd.DataFrame
    metrics: pd.DataFrame
    comparison: pd.DataFrame
    feature_importance: pd.DataFrame
    fit_reports: pd.DataFrame
    manifest: Dict[str, Any] = field(default_factory=dict)
    failures: List[Dict[str, Any]] = field(default_factory=list)


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def _validate_ohlcv(ohlcv: pd.DataFrame, settings: ExpectedReturnSettings) -> None:
    if ohlcv is None or ohlcv.empty:
        raise ExpectedReturnRunError("OHLCV input is empty")
    required = {"open", "high", "low", "close", "volume"}
    missing = required.difference(ohlcv.columns)
    if missing:
        raise ExpectedReturnRunError(f"OHLCV is missing columns: {sorted(missing)}")
    if not isinstance(ohlcv.index, pd.DatetimeIndex):
        raise ExpectedReturnRunError("OHLCV index must be a DatetimeIndex")
    if not ohlcv.index.is_monotonic_increasing:
        raise ExpectedReturnRunError("OHLCV index must be sorted ascending")
    if ohlcv.index.has_duplicates:
        raise ExpectedReturnRunError("OHLCV index contains duplicate timestamps")
    close = pd.to_numeric(ohlcv["close"], errors="coerce")
    if not np.isfinite(close.to_numpy(dtype="float64")).all() or (close <= 0).any():
        raise ExpectedReturnRunError("OHLCV close must be finite and positive")
    if len(ohlcv) < int(settings.min_history_bars):
        raise ExpectedReturnRunError(
            f"only {len(ohlcv):,} bars; min_history_bars is {settings.min_history_bars}"
        )
    if settings.require_regular_spacing:
        deltas = ohlcv.index.to_series().diff().dropna()
        if not deltas.empty:
            modal = deltas.mode()
            expected = (
                pd.Timedelta(minutes=int(settings.bar_minutes))
                if modal.empty
                else modal.iloc[0]
            )
            limit = expected * int(max(1, settings.max_gap_bars))
            gaps = deltas[deltas > limit]
            if not gaps.empty:
                raise ExpectedReturnRunError(
                    f"{len(gaps)} spacing gap(s) exceed {settings.max_gap_bars} bars; "
                    f"first at {gaps.index[0]} ({gaps.iloc[0]})"
                )


def _thin_origins(origins: np.ndarray, max_origins: Optional[int]) -> np.ndarray:
    if max_origins is None or len(origins) <= int(max_origins):
        return origins
    step = int(np.ceil(len(origins) / float(max_origins)))
    thinned = origins[::step]
    if thinned[-1] != origins[-1]:
        thinned = np.append(thinned, origins[-1])
    return thinned


def _segments(origins: np.ndarray, refit_every: Optional[int]) -> List[Tuple[int, np.ndarray]]:
    if not refit_every or len(origins) == 0:
        return [(int(origins[0]), origins)] if len(origins) else []
    out: List[Tuple[int, np.ndarray]] = []
    current: List[int] = []
    last_fit = int(origins[0])
    for origin in origins:
        origin = int(origin)
        if current and origin - last_fit >= int(refit_every):
            out.append((last_fit, np.asarray(current, dtype="int64")))
            current = []
            last_fit = origin
        current.append(origin)
    if current:
        out.append((last_fit, np.asarray(current, dtype="int64")))
    return out


def _training_validation_indices(
    fit_origin: int,
    horizon: int,
    settings: ExpectedReturnSettings,
) -> Tuple[np.ndarray, np.ndarray]:
    """Purged chronological train/validation positions for one horizon."""
    last_label_position = int(fit_origin) - int(horizon)
    if last_label_position < 0:
        return np.empty(0, dtype="int64"), np.empty(0, dtype="int64")
    eligible = np.arange(0, last_label_position + 1, dtype="int64")
    max_train = settings.walk_forward.get("max_train_bars")
    if settings.walk_forward.get("train_window") == "rolling" and max_train:
        eligible = eligible[-int(max_train) :]
    if eligible.size < 2:
        return eligible, np.empty(0, dtype="int64")
    fraction = float(settings.walk_forward.get("validation_fraction", 0.15))
    n_val = max(1, int(round(eligible.size * fraction)))
    n_val = min(n_val, max(1, eligible.size // 3))
    val = eligible[-n_val:]
    train = eligible[:-n_val]
    if train.size == 0:
        return train, val
    val_start = int(val[0])
    # Purge training rows whose label window reaches into the validation block.
    train = train[train + int(horizon) <= val_start]
    return train, val


def _feature_columns(bundle: FeatureBundle, settings: ExpectedReturnSettings) -> List[str]:
    selected = bundle.select(list(settings.features.get("groups", [])))
    frame = bundle.frame
    keep: List[str] = []
    for column in selected:
        if column not in frame.columns:
            continue
        values = frame[column]
        if values.isna().all():
            continue
        keep.append(column)
    return keep


def _safe_float(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _prediction_row(
    *,
    experiment_id: str,
    created_at: str,
    index: pd.DatetimeIndex,
    origin: int,
    horizon: "Horizon",
    close: pd.Series,
    model_id: str,
    model_version: str,
    predicted_log_return: float,
    sigma: float,
    sigma_method: str,
    quantiles: Mapping[float, float],
    probabilities: Mapping[str, float],
    config_hash: str,
    feature_set: str,
    fit_origin: int,
    fit_timestamp: str,
    train_start: Any,
    train_end: Any,
    n_train: int,
    n_validation: int,
    regime: Mapping[str, Any],
    market_regime: Any,
    vol_regime: Any,
    neutral_band_bps: float,
    bar_minutes: int,
) -> Dict[str, Any]:
    mean = float(predicted_log_return)
    sigma = float(max(sigma, 1e-8))
    q10 = _safe_float(quantiles.get(0.1))
    q50 = _safe_float(quantiles.get(0.5))
    q90 = _safe_float(quantiles.get(0.9))
    if q10 is not None and q90 is not None and q10 <= q90:
        interval_low, interval_high = q10, q90
    else:
        interval_low, interval_high = mean - _Z_80 * sigma, mean + _Z_80 * sigma
    band = float(neutral_band_bps) / 10_000.0
    if mean > band:
        direction = "UP"
    elif mean < -band:
        direction = "DOWN"
    else:
        direction = "NEUTRAL"
    forecast_index = int(origin) + int(horizon.bars)
    if forecast_index < len(index):
        forecast_end = index[forecast_index]
    else:
        forecast_end = index[origin] + timedelta(minutes=int(bar_minutes) * int(horizon.bars))
    return {
        "prediction_id": prediction_id(
            experiment_id, model_id, index[origin], horizon.bars, config_hash
        ),
        "experiment_id": experiment_id,
        "created_at": created_at,
        "timestamp": index[origin],
        "origin_index": int(origin),
        "forecast_end": forecast_end,
        "btc_price": float(close.iloc[origin]),
        "horizon_label": horizon.label,
        "horizon_bars": int(horizon.bars),
        "predicted_log_return": mean,
        "predicted_simple_return": float(np.expm1(mean)),
        "predicted_direction": direction,
        "prob_down": float(probabilities.get("DOWN", np.nan)),
        "prob_neutral": float(probabilities.get("NEUTRAL", np.nan)),
        "prob_up": float(probabilities.get("UP", np.nan)),
        "forecast_uncertainty": sigma,
        "interval_low": float(interval_low),
        "interval_high": float(interval_high),
        "pred_q10": q10,
        "pred_q50": q50,
        "pred_q90": q90,
        "sigma_method": sigma_method,
        "model": model_id,
        "model_version": model_version,
        "feature_set": feature_set,
        "config_hash": config_hash,
        "refit_timestamp": fit_timestamp,
        "refit_index": int(fit_origin),
        "train_start": train_start,
        "train_end": train_end,
        "n_train": int(n_train),
        "n_validation": int(n_validation),
        "hmm_regime": regime.get("hmm_regime"),
        "hmm_regime_age": regime.get("hmm_regime_age"),
        "hmm_prob_transition": regime.get("hmm_prob_transition"),
        "hmm_probabilities_json": (
            None
            if not regime.get("hmm_probabilities")
            else __import__("json").dumps(regime["hmm_probabilities"], sort_keys=True)
        ),
        "market_regime": market_regime,
        "vol_regime": vol_regime,
        "neutral_band_bps": float(neutral_band_bps),
    }


def _outcome_rows(
    predictions: pd.DataFrame,
    *,
    index: pd.DatetimeIndex,
    close: pd.Series,
    settings: ExpectedReturnSettings,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if predictions is None or predictions.empty:
        return rows
    attached_at = _utc_now()
    band = float(settings.evaluation.get("neutral_band_bps", 5.0)) / 10_000.0
    for record in predictions.to_dict("records"):
        origin = int(record["origin_index"])
        horizon = int(record["horizon_bars"])
        target = origin + horizon
        if target >= len(index):
            continue
        actual_log = float(np.log(float(close.iloc[target])) - np.log(float(close.iloc[origin])))
        predicted = _safe_float(record.get("predicted_log_return"))
        direction = (
            "UP" if actual_log > band else "DOWN" if actual_log < -band else "NEUTRAL"
        )
        low = _safe_float(record.get("interval_low"))
        high = _safe_float(record.get("interval_high"))
        rows.append(
            {
                "prediction_id": record["prediction_id"],
                "experiment_id": record.get("experiment_id"),
                "model": record.get("model"),
                "horizon_label": record.get("horizon_label"),
                "horizon_bars": horizon,
                "origin_timestamp": record["timestamp"],
                "outcome_timestamp": index[target],
                "attached_at": attached_at,
                "actual_price": float(close.iloc[target]),
                "actual_log_return": actual_log,
                "actual_simple_return": float(np.expm1(actual_log)),
                "actual_direction": direction,
                "abs_error": (
                    abs(predicted - actual_log) if predicted is not None else np.nan
                ),
                "sq_error": (
                    (predicted - actual_log) ** 2 if predicted is not None else np.nan
                ),
                "direction_correct": (
                    bool(record.get("predicted_direction") == direction)
                    if record.get("predicted_direction") is not None
                    else np.nan
                ),
                "interval_hit": (
                    bool(low <= actual_log <= high)
                    if low is not None and high is not None
                    else np.nan
                ),
                "matured": True,
            }
        )
    return rows


def _fit_one(
    model_id: str,
    settings: ExpectedReturnSettings,
    features: pd.DataFrame,
    columns: Sequence[str],
    y: np.ndarray,
    train: np.ndarray,
    val: np.ndarray,
    index: pd.DatetimeIndex,
) -> Tuple[BaseExpectedReturnModel, FitReport, Optional[float]]:
    model = build_model(model_id, settings)
    if hasattr(model, "set_feature_names"):
        model.set_feature_names(list(columns))
    X = features.loc[:, list(columns)]
    X_train = X.iloc[train].to_numpy(dtype="float64")
    y_train = y[train]
    X_val = X.iloc[val].to_numpy(dtype="float64") if val.size else None
    y_val = y[val] if val.size else None
    report = model.fit(
        X_train,
        y_train,
        X_val=X_val,
        y_val=y_val,
        train_index=index[train] if train.size else None,
        validation_index=index[val] if val.size else None,
    )
    mse: Optional[float] = None
    if X_val is not None and len(X_val):
        try:
            pred = model.predict(X_val)
            mse = float(np.mean((pred - y_val) ** 2))
        except Exception:  # noqa: BLE001 - validation score is optional
            mse = None
    return model, report, mse


def run_walk_forward(
    ohlcv: pd.DataFrame,
    *,
    cfg: Optional[Config] = None,
    settings: Optional[ExpectedReturnSettings] = None,
    experiment_id: Optional[str] = None,
    write_ledger: bool = True,
    write_artifacts: bool = True,
    max_origins: Optional[int] = None,
    origins: Optional[Sequence[int]] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> ExpectedReturnRunResult:
    """Run the full chronological walk-forward and persist its artefacts."""
    started = time.perf_counter()
    cfg = cfg or load_config()
    settings = settings or settings_from_config(cfg)
    if not settings_are_enabled(settings):
        raise ExpectedReturnRunError("expected_return.enabled is false in the configuration")
    _validate_ohlcv(ohlcv, settings)

    experiment_id = experiment_id or new_experiment_id("exp_ret")
    config_hash = settings.config_hash()
    bar_minutes = int(settings.bar_minutes)
    index = ohlcv.index
    close = ohlcv["close"].astype("float64")
    n_bars = len(ohlcv)
    horizons = list(settings.horizons)
    horizon_by_bars = {h.bars: h for h in horizons}
    logs = _clean_log_returns(close)

    def note(message: str) -> None:
        LOGGER.info(message)
        if progress is not None:
            progress(message)

    initial_train = int(settings.walk_forward["initial_train_bars"])
    forecast_every = int(settings.walk_forward["forecast_every_bars"])
    refit_every = settings.walk_forward.get("refit_every_bars")
    if origins is None:
        origin_list = np.arange(initial_train, n_bars, forecast_every, dtype="int64")
        if origin_list.size == 0:
            raise ExpectedReturnRunError(
                "no forecast origin is available after the initial training window"
            )
        origin_list = _thin_origins(
            origin_list, max_origins or settings.walk_forward.get("max_origins")
        )
    else:
        origin_list = np.asarray(
            sorted({int(o) for o in origins if 0 <= int(o) < n_bars}), dtype="int64"
        )
        if origin_list.size == 0:
            raise ExpectedReturnRunError("no usable forecast origin was provided")
    origins = origin_list
    note(
        f"{len(origins):,} forecast origins from {index[origins[0]]} to {index[origins[-1]]} "
        f"every {forecast_every} bars; refit every {refit_every} bars"
    )

    # ---- causal HMM context --------------------------------------------------
    regime_provider = None
    regime_context = None
    regime_meta: Dict[str, Any] = {"enabled": False}
    burnin_end: Optional[int] = None
    if bool(settings.regime.get("enabled", False)):
        try:
            from .regime import ExpectedReturnRegimeProvider

            regime_provider = ExpectedReturnRegimeProvider(cfg, settings)
            regime_provider.prepare(ohlcv)
            burnin_end = int(
                min(
                    max(100, int(settings.regime.get("burnin_bars", 2000))),
                    max(100, initial_train - settings.max_horizon_bars - 1),
                )
            )
            note(f"fitting causal HMM with a burn-in ending at bar {burnin_end:,}")
            regime_provider.fit_at(burnin_end)
            regime_context = regime_provider.context()
            regime_meta = regime_provider.fit_report()
            regime_meta["burnin_end_index"] = burnin_end
            regime_meta["burnin_end_timestamp"] = str(index[burnin_end])
            regime_meta["probabilities_present"] = bool(regime_context is not None)
        except Exception as exc:  # noqa: BLE001 - the HMM is optional context
            LOGGER.warning("HMM context unavailable: %s", exc)
            regime_meta = {
                "enabled": True,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
            regime_context = None

    note("building causal feature matrix")
    features = build_feature_matrix(ohlcv, settings, regime=regime_context)
    feature_columns = _feature_columns(features, settings)
    if not feature_columns:
        raise ExpectedReturnRunError("no finite feature column is available")
    feature_set = "+".join(settings.features.get("groups", []))

    targets = build_target_frame(close, settings)
    target_by_bars = {
        h.bars: targets[h.bars].frame["target_log_return"].to_numpy(dtype="float64")
        for h in horizons
    }

    base_ids = [m for m in settings.enabled_models if m not in ENSEMBLE_MODELS]
    ensemble_equal = "ensemble_equal" in settings.enabled_models
    ensemble_weighted = "ensemble_weighted" in settings.enabled_models

    models: Dict[int, Dict[str, BaseExpectedReturnModel]] = {h.bars: {} for h in horizons}
    versions: Dict[int, Dict[str, str]] = {h.bars: {} for h in horizons}
    validation_mse: Dict[int, Dict[str, float]] = {h.bars: {} for h in horizons}
    all_predictions: List[Dict[str, Any]] = []
    outcomes: List[Dict[str, Any]] = []
    fit_reports: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    importance_rows: List[Dict[str, Any]] = []

    segments = _segments(origins, refit_every)
    note(f"{len(segments)} walk-forward segment(s)")
    regime_refit_every = settings.regime.get("refit_every_bars") if regime_provider else None
    last_regime_fit = int(origins[0])
    volatility_method = str(settings.volatility.get("method", "har")).lower()
    garch_window = int(settings.volatility.get("garch_window_bars", 4000))
    deadline = started + float(settings.runtime.get("max_seconds", 3600))
    truncated = False

    for segment_number, (fit_origin, segment_origins) in enumerate(segments, start=1):
        fit_origin = int(fit_origin)

        # ---- optional HMM refit ---------------------------------------------
        if (
            regime_provider is not None
            and regime_refit_every
            and segment_number > 1
            and fit_origin - last_regime_fit >= int(regime_refit_every)
        ):
            try:
                note(f"refitting HMM at {index[fit_origin]}")
                regime_provider.fit_at(fit_origin)
                regime_context = regime_provider.context()
                features = build_feature_matrix(ohlcv, settings, regime=regime_context)
                feature_columns = _feature_columns(features, settings)
                last_regime_fit = fit_origin
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("HMM refit failed at %s: %s", index[fit_origin], exc)
                failures.append(
                    {
                        "segment": segment_number,
                        "fit_origin": str(index[fit_origin]),
                        "model": "hmm",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

        # ---- segment volatility curve --------------------------------------
        vol_curve: Optional[VolatilityCurve] = None
        if volatility_method in {"garch", "gjr_garch", "auto"}:
            try:
                vol_history = logs.loc[: index[fit_origin]].iloc[-garch_window:]
                vol_curve = garch_curve(
                    vol_history,
                    [h.bars for h in horizons],
                    window=garch_window,
                    gjr=volatility_method == "gjr_garch",
                    bar_minutes=bar_minutes,
                )
                note(f"GARCH volatility curve fitted at {index[fit_origin]}")
            except Exception as exc:  # noqa: BLE001 - documented fallback
                LOGGER.warning("GARCH curve failed at %s: %s", index[fit_origin], exc)
                vol_curve = None

        # ---- segment fits ----------------------------------------------------
        fit_timestamp = _utc_now()
        for horizon in horizons:
            h = int(horizon.bars)
            models[h] = {}
            versions[h] = {}
            validation_mse[h] = {}
            y_all = target_by_bars[h]
            train_idx, val_idx = _training_validation_indices(fit_origin, h, settings)
            if train_idx.size < int(settings.walk_forward.get("min_train_bars", 1000)):
                failures.append(
                    {
                        "segment": segment_number,
                        "fit_origin": str(index[fit_origin]),
                        "horizon": horizon.label,
                        "model": "*",
                        "error": (
                            f"only {train_idx.size} training rows after purging; "
                            f"need {settings.walk_forward.get('min_train_bars')}"
                        ),
                    }
                )
                continue
            finite_y = np.isfinite(y_all[train_idx])
            train_idx = train_idx[finite_y]
            if val_idx.size:
                val_idx = val_idx[np.isfinite(y_all[val_idx])]
            for model_id in base_ids:
                try:
                    model, report, mse = _fit_one(
                        model_id,
                        settings,
                        features.frame,
                        feature_columns,
                        y_all,
                        train_idx,
                        val_idx,
                        index,
                    )
                except Exception as exc:  # noqa: BLE001 - isolate model failures
                    failures.append(
                        {
                            "segment": segment_number,
                            "fit_origin": str(index[fit_origin]),
                            "horizon": horizon.label,
                            "model": model_id,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    if str(settings.runtime.get("on_model_failure", "continue")) == "fail":
                        raise ExpectedReturnRunError(
                            f"model {model_id} failed at {index[fit_origin]} "
                            f"for {horizon.label}: {exc}"
                        ) from exc
                    continue
                models[h][model_id] = model
                versions[h][model_id] = report.version
                if mse is not None and np.isfinite(mse):
                    validation_mse[h][model_id] = float(mse)
                fit_reports.append(
                    {
                        "segment": segment_number,
                        "horizon_label": horizon.label,
                        "horizon_bars": h,
                        **report.to_dict(),
                    }
                )
                if report.ok:
                    importance = model.feature_importance()
                    for feature, value in importance.items():
                        importance_rows.append(
                            {
                                "model": model_id,
                                "horizon_label": horizon.label,
                                "feature": feature,
                                "importance": float(value),
                            }
                        )

        if not any(models.values()):
            recent = failures[-3:] if failures else "no recorded failure"
            raise ExpectedReturnRunError(
                f"no model could be fitted at {index[fit_origin]}: {recent}"
            )

        note(
            f"segment {segment_number}/{len(segments)}: fit at {index[fit_origin]}, "
            f"{len(segment_origins):,} origins, models "
            f"{sorted(models[horizons[0].bars])}"
        )

        # ---- segment predictions --------------------------------------------
        for origin in segment_origins:
            origin = int(origin)
            if time.perf_counter() > deadline:
                truncated = True
                note("runtime limit reached; stopping the walk-forward")
                break
            origin_features = features.frame.iloc[[origin]]
            regime_snapshot = (
                regime_provider.snapshot(origin)
                if regime_provider is not None
                else {}
            )
            market_regime = (
                features.market_regime.iloc[origin]
                if origin < len(features.market_regime)
                else None
            )
            vol_regime = (
                features.vol_regime.iloc[origin]
                if origin < len(features.vol_regime)
                else None
            )
            if pd.isna(market_regime):
                market_regime = None
            if pd.isna(vol_regime):
                vol_regime = None

            per_horizon: Dict[int, Dict[str, Dict[str, Any]]] = {}
            for horizon in horizons:
                h = int(horizon.bars)
                active = models.get(h, {})
                if not active:
                    continue
                sigma, sigma_method = _sigma_for_origin(
                    logs,
                    index[origin],
                    h,
                    vol_curve,
                    volatility_method,
                    bar_minutes,
                    settings,
                )
                horizon_predictions: Dict[str, Dict[str, Any]] = {}
                for model_id, model in active.items():
                    try:
                        mean = float(model.predict(origin_features.to_numpy(dtype="float64"))[0])
                    except Exception as exc:  # noqa: BLE001
                        failures.append(
                            {
                                "segment": segment_number,
                                "origin": str(index[origin]),
                                "horizon": horizon.label,
                                "model": model_id,
                                "error": f"predict failed: {type(exc).__name__}: {exc}",
                            }
                        )
                        continue
                    quantiles: Dict[float, float] = {}
                    try:
                        q_pred = model.predict_quantiles(
                            origin_features.to_numpy(dtype="float64")
                        )
                        quantiles = {
                            float(q): float(v[0])
                            for q, v in q_pred.items()
                            if np.isfinite(v[0])
                        }
                    except Exception:  # noqa: BLE001 - quantiles are optional
                        quantiles = {}
                    horizon_predictions[model_id] = {
                        "mean": mean,
                        "quantiles": quantiles,
                        "model_version": versions[h].get(model_id, model.version()),
                    }
                if not horizon_predictions:
                    continue
                # Ensembles use only genuine base models, never the zero baseline.
                members = {
                    k: v
                    for k, v in horizon_predictions.items()
                    if k not in {"zero"} and np.isfinite(v["mean"])
                }
                if ensemble_equal and members:
                    mean = float(np.mean([v["mean"] for v in members.values()]))
                    horizon_predictions["ensemble_equal"] = {
                        "mean": mean,
                        "quantiles": {},
                        "model_version": _ensemble_version("equal", members),
                    }
                if ensemble_weighted and members:
                    weights = _ensemble_weights(validation_mse.get(h, {}), members)
                    mean = float(
                        np.sum([weights[k] * v["mean"] for k, v in members.items()])
                    )
                    horizon_predictions["ensemble_weighted"] = {
                        "mean": mean,
                        "quantiles": {},
                        "model_version": _ensemble_version("weighted", members),
                    }
                per_horizon[h] = {
                    "sigma": sigma,
                    "sigma_method": sigma_method,
                    "predictions": horizon_predictions,
                }

            for horizon in horizons:
                h = int(horizon.bars)
                payload = per_horizon.get(h)
                if not payload:
                    continue
                sigma = payload["sigma"]
                for model_id, output in payload["predictions"].items():
                    probabilities = direction_probabilities(
                        output["mean"],
                        sigma,
                        float(settings.evaluation.get("neutral_band_bps", 5.0)) / 10_000.0,
                    )
                    report = next(
                        (
                            r
                            for r in fit_reports
                            if r["segment"] == segment_number
                            and r["horizon_label"] == horizon.label
                            and r["model_id"] == model_id
                        ),
                        None,
                    )
                    all_predictions.append(
                        _prediction_row(
                            experiment_id=experiment_id,
                            created_at=_utc_now(),
                            index=index,
                            origin=origin,
                            horizon=horizon,
                            close=close,
                            model_id=model_id,
                            model_version=output["model_version"],
                            predicted_log_return=output["mean"],
                            sigma=sigma,
                            sigma_method=payload["sigma_method"],
                            quantiles=output["quantiles"],
                            probabilities=probabilities,
                            config_hash=config_hash,
                            feature_set=feature_set,
                            fit_origin=fit_origin,
                            fit_timestamp=fit_timestamp,
                            train_start=report.get("train_start") if report else None,
                            train_end=report.get("train_end") if report else None,
                            n_train=report.get("n_train", 0) if report else 0,
                            n_validation=report.get("n_validation", 0) if report else 0,
                            regime=regime_snapshot,
                            market_regime=market_regime,
                            vol_regime=vol_regime,
                            neutral_band_bps=float(
                                settings.evaluation.get("neutral_band_bps", 5.0)
                            ),
                            bar_minutes=bar_minutes,
                        )
                    )
        if truncated:
            break

    predictions_frame = pd.DataFrame(all_predictions)
    if predictions_frame.empty:
        raise ExpectedReturnRunError("the walk-forward produced no forecast")
    # Normalise dtypes through the ledger schema.
    from .ledger import _coerce_prediction_frame

    predictions_frame = _coerce_prediction_frame(predictions_frame)
    outcomes = _outcome_rows(
        predictions_frame, index=index, close=close, settings=settings
    )
    outcomes_frame = pd.DataFrame(outcomes)
    if not outcomes_frame.empty:
        from .ledger import _coerce_outcome_frame

        outcomes_frame = _coerce_outcome_frame(outcomes_frame)
    else:
        from .ledger import empty_outcomes

        outcomes_frame = empty_outcomes()
    joined = join_predictions_outcomes(predictions_frame, outcomes_frame)
    matured = joined.loc[joined["actual_log_return"].notna()].copy()
    metrics = evaluation_module.metric_table(matured, settings)
    comparison = _comparison_table(metrics, settings)
    evaluation_bundle = evaluation_module.build_evaluation_bundle(matured, settings)
    feature_importance = _importance_frame(importance_rows)
    fit_reports_frame = pd.DataFrame(fit_reports)

    ledger_summary: Dict[str, Any] = {}
    if write_ledger:
        pred_summary = append_predictions(predictions_frame, settings)
        out_summary = append_outcomes(outcomes_frame, settings) if not outcomes_frame.empty else {"written": 0}
        ledger_summary = {"predictions": pred_summary, "outcomes": out_summary}
        note(
            f"ledger: {pred_summary.get('written', 0):,} new predictions, "
            f"{out_summary.get('written', 0):,} new outcomes"
        )

    manifest = {
        "experiment_id": experiment_id,
        "created_at": _utc_now(),
        "symbol": settings.symbol,
        "timeframe": settings.timeframe,
        "bar_minutes": bar_minutes,
        "horizons": {h.label: h.bars for h in horizons},
        "primary_horizon": settings.primary_horizon,
        "n_bars": int(n_bars),
        "n_origins": int(len(origins)),
        "origin_start": str(index[origins[0]]),
        "origin_end": str(index[origins[-1]]),
        "n_predictions": int(len(predictions_frame)),
        "n_outcomes": int(len(outcomes_frame)),
        "models": list(base_ids),
        "ensembles": [
            m for m in ENSEMBLE_MODELS if m in settings.enabled_models
        ],
        "feature_set": feature_set,
        "feature_columns": list(feature_columns),
        "config_hash": config_hash,
        "enabled_models": list(settings.enabled_models),
        "regime": regime_meta,
        "volatility": {
            "method": volatility_method,
            "note": (
                "sigma_h is the horizon-aligned log-return standard deviation; "
                "GARCH curves are refreshed at each refit, HAR curves at each origin."
            ),
        },
        "ledger": ledger_summary,
        "failures": failures[:200],
        "truncated_by_runtime_limit": bool(truncated),
        "runtime_seconds": float(time.perf_counter() - started),
        "research_only": True,
    }

    artifacts_dir = None
    if write_artifacts:
        artifacts_dir = write_experiment(
            settings,
            experiment_id,
            predictions=predictions_frame,
            outcomes=outcomes_frame,
            joined=joined,
            metrics=metrics,
            comparison=comparison,
            evaluation=evaluation_bundle,
            feature_importance=feature_importance,
            fit_reports=fit_reports_frame,
            feature_columns=feature_columns,
            manifest=manifest,
        )
        manifest["artifacts_dir"] = str(artifacts_dir)
        note(f"artefacts written to {artifacts_dir}")

    return ExpectedReturnRunResult(
        experiment_id=experiment_id,
        n_origins=int(len(origins)),
        n_predictions=int(len(predictions_frame)),
        n_outcomes=int(len(outcomes_frame)),
        predictions=predictions_frame,
        outcomes=outcomes_frame,
        joined=joined,
        metrics=metrics,
        comparison=comparison,
        feature_importance=feature_importance,
        fit_reports=fit_reports_frame,
        manifest=manifest,
        failures=failures,
    )


def forecast_latest(
    ohlcv: pd.DataFrame,
    *,
    cfg: Optional[Config] = None,
    settings: Optional[ExpectedReturnSettings] = None,
    write_ledger: bool = True,
    write_artifacts: bool = True,
    progress: Optional[Callable[[str], None]] = None,
) -> ExpectedReturnRunResult:
    """Issue one expected-return forecast at the newest closed candle."""
    settings = settings or settings_from_config(cfg or load_config())
    if ohlcv is None or ohlcv.empty:
        raise ExpectedReturnRunError("OHLCV frame is empty")
    return run_walk_forward(
        ohlcv,
        cfg=cfg,
        settings=settings,
        origins=[len(ohlcv) - 1],
        write_ledger=write_ledger,
        write_artifacts=write_artifacts,
        progress=progress,
    )


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _clean_log_returns(close: pd.Series) -> pd.Series:
    log_close = np.log(close.astype("float64").where(close > 0))
    returns = log_close.diff()
    return returns.replace([np.inf, -np.inf], np.nan).dropna()


def _sigma_for_origin(
    logs: pd.Series,
    origin_timestamp: pd.Timestamp,
    horizon_bars: int,
    vol_curve: Optional[VolatilityCurve],
    method: str,
    bar_minutes: int,
    settings: ExpectedReturnSettings,
) -> Tuple[float, str]:
    if vol_curve is not None:
        value: HorizonVolatility = vol_curve.get(horizon_bars)
        return float(value.sigma), value.method
    window = int(settings.volatility.get("har_window_bars", 5000))
    history = logs.loc[:origin_timestamp].iloc[-window:]
    curve = har_curve(
        history,
        [horizon_bars],
        windows=tuple(
            int(w) for w in settings.volatility.get("har_windows_bars", [1, 4, 24, 96])
        ),
        bar_minutes=bar_minutes,
    )
    value = curve.get(horizon_bars)
    return float(value.sigma), value.method


def _ensemble_weights(
    mse: Mapping[str, float], members: Mapping[str, Mapping[str, Any]]
) -> Dict[str, float]:
    scores = {
        model_id: (1.0 / max(float(value), 1e-12))
        for model_id, value in mse.items()
        if model_id in members and np.isfinite(value) and value > 0
    }
    if not scores:
        return {model_id: 1.0 / len(members) for model_id in members}
    total = float(sum(scores.values()))
    return {model_id: scores.get(model_id, 0.0) / total for model_id in members}


def _ensemble_version(
    kind: str, members: Mapping[str, Mapping[str, Any]]
) -> str:
    import hashlib
    import json

    payload = json.dumps(
        {k: v.get("model_version") for k, v in sorted(members.items())},
        sort_keys=True,
    ).encode("utf-8")
    return f"ensemble_{kind}-{hashlib.sha256(payload).hexdigest()[:10]}"


def _comparison_table(
    metrics: pd.DataFrame, settings: ExpectedReturnSettings
) -> pd.DataFrame:
    if metrics is None or metrics.empty:
        return pd.DataFrame()
    frame = metrics.copy()
    if "model" not in frame.columns or "horizon_label" not in frame.columns:
        return frame
    order = {label: index for index, label in enumerate(settings.horizon_bars)}
    frame["_horizon_order"] = frame["horizon_label"].map(order).fillna(99)
    frame = frame.sort_values(["mae", "_horizon_order", "model"], na_position="last")
    frame = frame.drop(columns=["_horizon_order"])
    return frame.reset_index(drop=True)


def _importance_frame(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(list(rows))
    if frame.empty:
        return pd.DataFrame(columns=["model", "horizon_label", "feature", "importance", "share"])
    totals = frame.groupby(["model", "horizon_label"])["importance"].transform("sum")
    frame["share"] = np.where(totals > 0, frame["importance"] / totals, 0.0)
    return frame.sort_values(
        ["horizon_label", "model", "importance"], ascending=[True, True, False]
    ).reset_index(drop=True)
