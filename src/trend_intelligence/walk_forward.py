"""Strictly chronological walk-forward engine for trend intelligence.

Order of operations
-------------------
1. Indicators, score, direction, targets and features are computed once from the
   candle history with causal operators only.
2. Category thresholds are calibrated on **scores strictly before the first
   forecast origin** and then frozen.  If ``refit_thresholds`` is enabled they are
   recalibrated at a refit using data available at that refit only.
3. At a refit origin ``F`` every enabled model is fitted on rows ending at
   ``F - h`` for horizon ``h``, so every training label has matured before the
   parameters are used.  The chronological tail of that window is held out for
   probability calibration and residual quantiles; it never selects a
   hyper-parameter.
4. Predictions for every origin in the segment are generated **before** any
   outcome is attached.  Between refits the fitted parameters are reused.
5. Only after the forecast pass are matured outcomes joined by ``prediction_id``.
   An immature horizon gets no outcome row.
6. Metrics are computed on the matured, out-of-sample rows of this experiment
   only.  Model ranking is a reporting device; it never feeds back.

Refit cadence and forecast cadence are independent
--------------------------------------------------
``walk_forward.refit_every_bars`` controls how often parameters are re-estimated;
``walk_forward.forecast_every_bars`` controls how often a forecast is issued.
Setting ``refit_every_bars: null`` fits once at the first origin and never again.

If ``max_origins`` is set and the schedule produces more origins, the engine takes
a deterministic, evenly spaced subset.  This is a compute budget, not a selection
rule: it is applied before any forecast is made and is recorded in metadata.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..config import Config, load_config
from . import diagnostics as diag
from . import evaluation as ev
from . import ledger
from .artifacts import write_experiment
from .classification import (
    calibrate_thresholds,
    category_label,
    label_frame,
    trend_score,
)
from .config import TrendSettings, settings_from_config, settings_are_enabled
from .features import build_feature_matrix
from .indicators import INDICATOR_DOCS, compute_indicators
from .registry import build_model, registry_summary
from .targets import build_target_frame, target_documentation

LOGGER = logging.getLogger(__name__)


class TrendRunError(RuntimeError):
    """The run cannot proceed (bad data, no usable origins, ...)."""


@dataclass
class TrendRunResult:
    experiment_id: str
    predictions: pd.DataFrame
    outcomes: pd.DataFrame
    metrics: pd.DataFrame
    comparisons: pd.DataFrame
    diagnostics: pd.DataFrame
    cost_sensitivity: pd.DataFrame
    tables: Dict[str, pd.DataFrame]
    metadata: Dict[str, Any]
    fit_reports: Dict[str, Any]
    artifact_dir: Optional[str] = None

    @property
    def joined(self) -> pd.DataFrame:
        return ledger.join_predictions_outcomes(self.predictions, self.outcomes)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_ohlcv(ohlcv: pd.DataFrame, settings: TrendSettings) -> None:
    required = {"open", "high", "low", "close", "volume"}
    missing = required.difference(ohlcv.columns)
    if missing:
        raise TrendRunError(f"OHLCV data is missing columns: {sorted(missing)}")
    if not isinstance(ohlcv.index, pd.DatetimeIndex):
        raise TrendRunError("OHLCV data must be indexed by a DatetimeIndex")
    if not ohlcv.index.is_monotonic_increasing:
        raise TrendRunError("OHLCV index must be sorted ascending")
    if not ohlcv.index.is_unique:
        raise TrendRunError("OHLCV index contains duplicate timestamps")
    if settings.require_regular_spacing:
        deltas = ohlcv.index.to_series().diff().dropna()
        if not deltas.empty:
            expected = pd.Timedelta(minutes=settings.bar_minutes)
            gaps = deltas[deltas > expected * settings.max_gap_bars]
            if not gaps.empty:
                raise TrendRunError(
                    "OHLCV data has an irregular gap wider than "
                    f"{settings.max_gap_bars} bars at {gaps.index[0]} "
                    f"(delta={gaps.iloc[0]}); resample or repair the data first"
                )
    if len(ohlcv) < int(settings.walk_forward["initial_train_bars"]) + settings.max_horizon_bars:
        raise TrendRunError(
            f"need at least {int(settings.walk_forward['initial_train_bars']) + settings.max_horizon_bars} "
            f"bars for the configured initial training window plus the largest horizon, "
            f"got {len(ohlcv)}"
        )


def _segment_origins(
    origins: np.ndarray,
    refit_every: Optional[int],
) -> List[Tuple[int, np.ndarray]]:
    """Split origins into ``(fit_origin_index, origins)`` segments."""
    if origins.size == 0:
        return []
    if refit_every is None or int(refit_every) <= 0:
        return [(int(origins[0]), origins)]
    segments: List[Tuple[int, np.ndarray]] = []
    start = int(origins[0])
    current: List[int] = []
    for origin in origins:
        origin = int(origin)
        if current and origin >= start + int(refit_every):
            segments.append((start, np.asarray(current, dtype="int64")))
            start = origin
            current = []
        current.append(origin)
    if current:
        segments.append((start, np.asarray(current, dtype="int64")))
    return segments


def _thin_origins(origins: np.ndarray, max_origins: Optional[int]) -> np.ndarray:
    if max_origins is None or len(origins) <= int(max_origins):
        return origins
    step = int(np.ceil(len(origins) / float(max_origins)))
    thinned = origins[::step]
    if thinned[-1] != origins[-1]:
        thinned = np.append(thinned, origins[-1])
    return thinned


def _state_and_targets(
    indicators: pd.DataFrame,
    close: pd.Series,
    atr: pd.Series,
    thresholds: Sequence[float],
    settings: TrendSettings,
) -> tuple[pd.DataFrame, Dict[int, Any]]:
    state = label_frame(indicators, thresholds, settings)
    targets = build_target_frame(close, atr, state, thresholds, settings)
    return state, targets


def _prediction_payload(
    frame: pd.DataFrame,
    *,
    index: pd.DatetimeIndex,
    close: pd.Series,
    state: pd.DataFrame,
    regime_context: Any,
    model_id: str,
    model_version: str,
    feature_set: str,
    experiment_id: str,
    config_hash: str,
    fit_origin: int,
    report: Any,
    settings: TrendSettings,
    created_at: str,
    report_for: Optional[Callable[[int], Any]] = None,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    bar_minutes = int(settings.bar_minutes)
    for record in frame.to_dict("records"):
        origin = int(record["origin_index"])
        horizon_bars = int(record["horizon_bars"])
        timestamp = pd.Timestamp(index[origin])
        state_row = state.iloc[origin]
        hmm: Dict[str, Any] = {}
        if regime_context is not None and not regime_context.empty:
            try:
                hmm = regime_context.row(origin)
            except Exception:  # noqa: BLE001 - missing context is not fatal
                hmm = {}
        predicted_score = float(record["forecast_score"])
        predicted_category = record["forecast_category"]
        predicted_direction = record["predicted_direction"]
        predicted_label = category_label(
            predicted_category,
            predicted_direction,
            ranging_category=settings.targets["ranging_category"],
        )
        current_category = state_row.get("trend_category")
        current_label = state_row.get("trend_label")
        row_report = report_for(horizon_bars) if report_for is not None else report
        record.update(
            {
                "prediction_id": ledger.prediction_id(
                    experiment_id, model_id, timestamp, horizon_bars, config_hash
                ),
                "experiment_id": experiment_id,
                "created_at": created_at,
                "timestamp": timestamp,
                "forecast_end": timestamp + pd.Timedelta(minutes=bar_minutes * horizon_bars),
                "btc_price": float(close.iloc[origin]),
                "horizon_label": settings.horizon_for_bars(horizon_bars).label,  # type: ignore[union-attr]
                "current_score": float(state_row["trend_score"]),
                "current_direction": state_row["trend_direction"],
                "current_category": current_category,
                "current_label": current_label,
                "predicted_score": predicted_score,
                "predicted_category": predicted_category,
                "predicted_label": predicted_label,
                "model": model_id,
                "model_version": model_version,
                "feature_set": feature_set,
                "config_hash": config_hash,
                "refit_index": int(fit_origin),
                "refit_timestamp": pd.Timestamp(index[fit_origin]),
                "train_start": getattr(row_report, "train_start", None),
                "train_end": getattr(row_report, "train_end", None),
                "n_train": getattr(row_report, "n_train", None),
                "hmm_regime": hmm.get("hmm_regime"),
                "hmm_regime_age": hmm.get("hmm_regime_age"),
                "hmm_prob_transition": hmm.get("hmm_prob_transition"),
                "hmm_probabilities_json": (
                    json.dumps(hmm.get("hmm_probabilities", {}), sort_keys=True)
                    if hmm
                    else None
                ),
            }
        )
        rows.append(record)
    return rows


def _outcome_payload(
    predictions: pd.DataFrame,
    targets: Mapping[int, Any],
    close: pd.Series,
    index: pd.DatetimeIndex,
    settings: TrendSettings,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    attached_at = _utc_now()
    for record in predictions.to_dict("records"):
        origin = int(record["origin_index"])
        horizon = int(record["horizon_bars"])
        target = targets.get(horizon)
        if target is None or origin + horizon >= len(index):
            continue
        target_frame = target.frame
        if not bool(target_frame.iloc[origin]["mature"]):
            continue
        actual_score = target_frame.iloc[origin]["target_score"]
        if not np.isfinite(float(actual_score)):
            continue
        actual_price = float(close.iloc[origin + horizon])
        predicted_score = float(record["predicted_score"])
        predicted_category = record["predicted_category"]
        predicted_direction = record["predicted_direction"]
        actual_delta = float(target_frame.iloc[origin]["target_delta_score"])
        predicted_delta = float(record.get("expected_delta_score", np.nan))
        actual_event = target_frame.iloc[origin]["target_strength_event"]
        predicted_event = ("weakening", "stable", "strengthening")[
            int(
                np.argmax(
                    [
                        record["prob_weakening"],
                        record["prob_stable"],
                        record["prob_strengthening"],
                    ]
                )
            )
        ]
        rows.append(
            {
                "prediction_id": record["prediction_id"],
                "experiment_id": record["experiment_id"],
                "model": record["model"],
                "horizon_label": record["horizon_label"],
                "horizon_bars": horizon,
                "origin_timestamp": record["timestamp"],
                "outcome_timestamp": pd.Timestamp(index[origin + horizon]),
                "attached_at": attached_at,
                "actual_price": actual_price,
                "actual_return": float(
                    np.log(actual_price / float(record["btc_price"]))
                ),
                "actual_score": float(actual_score),
                "actual_direction": target_frame.iloc[origin]["target_direction"],
                "actual_category": target_frame.iloc[origin]["target_category"],
                "actual_delta_score": actual_delta,
                "actual_strength_event": actual_event,
                "actual_continuation": target_frame.iloc[origin]["target_continuation"],
                "actual_reversal": target_frame.iloc[origin]["target_reversal"],
                "actual_ranging": target_frame.iloc[origin]["target_ranging"],
                "actual_efficiency": target_frame.iloc[origin]["target_efficiency"],
                "actual_displacement_atr": target_frame.iloc[origin]["target_displacement_atr"],
                "actual_persistence": target_frame.iloc[origin]["target_persistence"],
                "actual_consistency": target_frame.iloc[origin]["target_consistency"],
                "abs_error": abs(float(actual_score) - predicted_score),
                "sq_error": (float(actual_score) - predicted_score) ** 2,
                "direction_change_correct": bool(
                    np.sign(actual_delta) == np.sign(predicted_delta)
                )
                if np.isfinite(predicted_delta) and actual_delta != 0
                else pd.NA,
                "category_correct": bool(predicted_category == target_frame.iloc[origin]["target_category"]),
                "direction_correct": bool(
                    predicted_direction == target_frame.iloc[origin]["target_direction"]
                ),
                "strength_event_correct": bool(predicted_event == actual_event),
                "matured": True,
            }
        )
    return pd.DataFrame(rows)


def _comparison_table(
    joined: pd.DataFrame, settings: TrendSettings, model_ids: Sequence[str]
) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for model_id in model_ids:
        if model_id == "persistence":
            continue
        frames.append(
            ev.compare_models_paired(
                joined, settings, model_a=model_id, model_b="persistence"
            )
        )
    if "lightgbm_regime" in model_ids and "lightgbm" in model_ids:
        frames.append(
            ev.compare_models_paired(
                joined, settings, model_a="lightgbm_regime", model_b="lightgbm"
            )
        )
    non_empty = [f for f in frames if f is not None and not f.empty]
    if not non_empty:
        return pd.DataFrame(
            columns=[
                "horizon_label",
                "model_a",
                "model_b",
                "metric",
                "difference_a_minus_b",
                "ci_low",
                "ci_high",
                "n",
                "share_a_better",
            ]
        )
    return pd.concat(non_empty, ignore_index=True)


def _indicator_docs_markdown() -> str:
    lines = ["# Trend indicator formulas", ""]
    for name, text in INDICATOR_DOCS.items():
        lines.append(f"**{name}** -- {text}")
        lines.append("")
    return "\n".join(lines)


def run_walk_forward(
    ohlcv: pd.DataFrame,
    *,
    cfg: Optional[Config] = None,
    settings: Optional[TrendSettings] = None,
    experiment_id: Optional[str] = None,
    write_ledger: bool = True,
    write_artifacts: bool = True,
    max_origins: Optional[int] = None,
    overwrite_artifacts: bool = False,
    progress: Optional[Callable[[str], None]] = None,
) -> TrendRunResult:
    """Run the full chronological walk-forward and persist its artefacts."""
    from .artifacts import new_experiment_id

    started = time.perf_counter()
    cfg = cfg or load_config()
    settings = settings or settings_from_config(cfg)
    if not settings_are_enabled(settings):
        raise TrendRunError("trend_intelligence.enabled is false in the configuration")
    _validate_ohlcv(ohlcv, settings)

    experiment_id = experiment_id or new_experiment_id("trend")
    config_hash = settings.config_hash()
    bar_minutes = int(settings.bar_minutes)
    index = ohlcv.index
    close = ohlcv["close"].astype("float64")
    n_bars = len(ohlcv)
    horizons = [h.bars for h in settings.horizons]
    horizon_labels = {h.bars: h.label for h in settings.horizons}

    def note(message: str) -> None:
        LOGGER.info(message)
        if progress is not None:
            progress(message)

    note(f"computing indicators on {n_bars:,} bars")
    indicators = compute_indicators(ohlcv, settings)
    scores = trend_score(indicators.frame, settings)
    atr = indicators.frame["atr"]

    initial_train = int(settings.walk_forward["initial_train_bars"])
    forecast_every = int(settings.walk_forward["forecast_every_bars"])
    refit_every = settings.walk_forward.get("refit_every_bars")
    origins = np.arange(initial_train, n_bars, forecast_every, dtype="int64")
    if origins.size == 0:
        raise TrendRunError("no forecast origin is available after the initial training window")
    origins = _thin_origins(origins, max_origins)
    note(
        f"{len(origins):,} forecast origins from {index[origins[0]]} to {index[origins[-1]]} "
        f"every {forecast_every} bars; refit every {refit_every} bars"
    )

    thresholds = calibrate_thresholds(scores.iloc[: max(1, int(origins[0]))], settings)
    threshold_history: List[Dict[str, Any]] = [
        {"fit_origin": int(origins[0]), "timestamp": str(index[origins[0]]), "thresholds": list(thresholds)}
    ]
    state, targets = _state_and_targets(indicators.frame, close, atr, thresholds, settings)
    thresholds_key = tuple(round(float(t), 8) for t in thresholds)

    regime_provider = None
    regime_context = None
    burnin_end: Optional[int] = None
    regime_meta: Dict[str, Any] = {"enabled": False}
    if bool(settings.regime.get("enabled", False)):
        try:
            from .regime import TrendRegimeProvider

            regime_provider = TrendRegimeProvider(cfg, settings)
            regime_provider.prepare(ohlcv)
            # Fit on an early burn-in window that ends before the first forecast
            # origin and before the first training label matures.  The filter is
            # then advanced causally, so training rows *do* have HMM features
            # without any of them depending on data after their own bar.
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
            regime_meta = {"enabled": True, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            regime_context = None

    note("building causal feature matrix")
    features = build_feature_matrix(
        indicators.frame, state, close, settings, regime=regime_context
    )

    models = {model_id: build_model(model_id, settings) for model_id in settings.enabled_models}
    model_meta = registry_summary(settings)

    all_predictions: List[Dict[str, Any]] = []
    prediction_slices: List[Tuple[int, int, Mapping[int, Any]]] = []
    fit_reports: Dict[str, Any] = {}
    failures: List[Dict[str, Any]] = []
    segments = _segment_origins(origins, refit_every)
    note(f"{len(segments)} walk-forward segment(s)")

    regime_refit_every = settings.regime.get("refit_every_bars") if isinstance(settings.regime, Mapping) else None
    last_regime_fit = int(origins[0])

    for segment_number, (fit_origin, segment_origins) in enumerate(segments, start=1):
        fit_origin = int(fit_origin)

        # -- optional threshold recalibration (training data only) -------------
        if bool(settings.classification.get("refit_thresholds", False)) and segment_number > 1:
            new_thresholds = calibrate_thresholds(scores.iloc[:fit_origin], settings)
            new_key = tuple(round(float(t), 8) for t in new_thresholds)
            if new_key != thresholds_key:
                thresholds = new_thresholds
                thresholds_key = new_key
                state, targets = _state_and_targets(
                    indicators.frame, close, atr, thresholds, settings
                )
                features = build_feature_matrix(
                    indicators.frame, state, close, settings, regime=regime_context
                )
                threshold_history.append(
                    {
                        "fit_origin": fit_origin,
                        "timestamp": str(index[fit_origin]),
                        "thresholds": list(thresholds),
                    }
                )

        # -- optional HMM refit, with feature rebuild --------------------------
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
                features = build_feature_matrix(
                    indicators.frame, state, close, settings, regime=regime_context
                )
                last_regime_fit = fit_origin
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("HMM refit failed at %s: %s", index[fit_origin], exc)
                failures.append(
                    {
                        "segment": segment_number,
                        "fit_origin": fit_origin,
                        "model": "hmm",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

        created_at = _utc_now()
        active: List[str] = []
        for model_id, model in models.items():
            try:
                report = model.fit(
                    features,
                    state,
                    targets,
                    fit_origin,
                    regime_context,
                    thresholds=thresholds,
                )
            except Exception as exc:  # noqa: BLE001 - isolate model failures
                report = None
                failures.append(
                    {
                        "segment": segment_number,
                        "fit_origin": fit_origin,
                        "model": model_id,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                if str(settings.runtime.get("on_model_failure", "continue")) == "fail":
                    raise TrendRunError(
                        f"model {model_id} failed at {index[fit_origin]}: {exc}"
                    ) from exc
            if report is not None:
                fit_reports.setdefault(model_id, []).append(
                    {"segment": segment_number, **report.to_dict()}
                )
                if report.ok:
                    active.append(model_id)
                else:
                    failures.append(
                        {
                            "segment": segment_number,
                            "fit_origin": fit_origin,
                            "model": model_id,
                            "error": f"fit not usable: {report.message}",
                        }
                    )

        note(
            f"segment {segment_number}/{len(segments)}: fit at {index[fit_origin]}, "
            f"{len(segment_origins):,} origins, active models {active}"
        )
        segment_start = len(all_predictions)
        for model_id in active:
            model = models[model_id]
            if getattr(model, "requires_regime", False) and regime_context is None:
                failures.append(
                    {
                        "segment": segment_number,
                        "fit_origin": fit_origin,
                        "model": model_id,
                        "error": "regime features were requested but the HMM context is unavailable",
                    }
                )
                continue
            try:
                predictions = model.predict(
                    features, state, segment_origins, horizons, regime_context
                )
            except Exception as exc:  # noqa: BLE001
                failures.append(
                    {
                        "segment": segment_number,
                        "fit_origin": fit_origin,
                        "model": model_id,
                        "error": f"predict failed: {type(exc).__name__}: {exc}",
                    }
                )
                if str(settings.runtime.get("on_model_failure", "continue")) == "fail":
                    raise TrendRunError(
                        f"model {model_id} prediction failed at {index[fit_origin]}: {exc}"
                    ) from exc
                continue
            if predictions is None or predictions.empty:
                failures.append(
                    {
                        "segment": segment_number,
                        "fit_origin": fit_origin,
                        "model": model_id,
                        "error": "model returned no prediction rows",
                    }
                )
                continue
            all_predictions.extend(
                _prediction_payload(
                    predictions,
                    index=index,
                    close=close,
                    state=state,
                    regime_context=regime_context,
                    model_id=model_id,
                    model_version=model.version,
                    feature_set=model.feature_set,
                    experiment_id=experiment_id,
                    config_hash=config_hash,
                    fit_origin=fit_origin,
                    report=models[model_id].report,
                    report_for=models[model_id].report_for,
                    settings=settings,
                    created_at=created_at,
                )
            )
        prediction_slices.append((segment_start, len(all_predictions), targets))

    if not all_predictions:
        raise TrendRunError("no model produced a prediction; see failures for details")
    predictions = pd.DataFrame(all_predictions)
    note(f"{len(predictions):,} prediction rows generated; attaching matured outcomes")
    outcome_parts: List[pd.DataFrame] = []
    for start, end, target_set in prediction_slices:
        if end <= start:
            continue
        part = _outcome_payload(
            predictions.iloc[start:end], target_set, close, index, settings
        )
        if not part.empty:
            outcome_parts.append(part)
    outcomes = (
        pd.concat(outcome_parts, ignore_index=True)
        if outcome_parts
        else pd.DataFrame(columns=ledger.OUTCOME_COLUMNS)
    )
    joined = ledger.join_predictions_outcomes(predictions, outcomes)

    tables = ev.evaluate_run(joined, settings)
    comparison_models = [m for m in models if m != "persistence"]
    comparisons = _comparison_table(joined, settings, comparison_models)
    trade = diag.conditional_diagnostics(joined, settings)
    costs = diag.cost_sensitivity(joined, settings)

    matured_counts = (
        outcomes.groupby(["model", "horizon_label"]).size().to_dict() if not outcomes.empty else {}
    )
    coverage: List[Dict[str, Any]] = []
    for model_id in sorted(predictions["model"].unique()):
        for horizon in settings.horizons:
            key = (model_id, horizon.label)
            coverage.append(
                {
                    "model": model_id,
                    "horizon_label": horizon.label,
                    "n_predictions": int(
                        (
                            (predictions["model"] == model_id)
                            & (predictions["horizon_label"] == horizon.label)
                        ).sum()
                    ),
                    "n_matured": int(matured_counts.get(key, 0)),
                    "meets_1000_oos": bool(matured_counts.get(key, 0) >= 1000),
                }
            )
    coverage_frame = pd.DataFrame(coverage)

    metadata = {
        "experiment_id": experiment_id,
        "created_at": _utc_now(),
        "config_hash": config_hash,
        "symbol": settings.symbol,
        "timeframe": settings.timeframe,
        "bar_minutes": bar_minutes,
        "n_bars": int(n_bars),
        "data_start": str(index[0]),
        "data_end": str(index[-1]),
        "n_predictions": int(len(predictions)),
        "n_matured": int(len(outcomes)),
        "models": [m for m in models],
        "active_models": sorted(set(predictions["model"].unique())),
        "horizons": settings.horizon_bars,
        "thresholds": list(thresholds),
        "threshold_history": threshold_history,
        "thresholds_calibrated_on": (
            "quantiles of the training score distribution, frozen before the first "
            "forecast origin"
            if not bool(settings.classification.get("refit_thresholds", False))
            else "recalibrated at each refit on scores available before that refit"
        ),
        "initial_train_bars": initial_train,
        "min_train_bars": int(settings.walk_forward["min_train_bars"]),
        "train_window": settings.walk_forward["train_window"],
        "max_train_bars": settings.walk_forward.get("max_train_bars"),
        "refit_every_bars": refit_every,
        "forecast_every_bars": forecast_every,
        "n_segments": len(segments),
        "n_origins": int(len(origins)),
        "max_origins": max_origins,
        "origins_thinned": bool(max_origins is not None and len(origins) < len(np.arange(initial_train, n_bars, forecast_every))),
        "warmup_bars": int(indicators.warmup_bars),
        "regime": regime_meta,
        "registry": model_meta,
        "failures": failures,
        "runtime_seconds": round(time.perf_counter() - started, 2),
        "calibration": (
            "The chronological tail of each training window is held out for isotonic "
            "calibration and residual quantiles. It is never used for hyper-parameters."
        ),
        "uncertainty": (
            "forecast_uncertainty is the half-width of the empirical 10th-90th residual "
            "interval divided by 1.2816 (a normal-equivalent marginal standard deviation). "
            "It is not conditioned on the regime."
        ),
        "ranking_policy": (
            "Best-model-per-horizon is computed after all out-of-sample forecasts exist "
            "and is reported only. It never feeds back into a prediction."
        ),
        "caveats": diag.diagnostics_caveats(),
    }

    ledger_info: Dict[str, Any] = {}
    if write_ledger:
        note("appending immutable predictions to the ledger")
        prediction_info = ledger.append_predictions(predictions, settings)
        outcome_info = ledger.append_outcomes(outcomes, settings)
        ledger_info = {
            "predictions": prediction_info,
            "outcomes": outcome_info,
            "path": str(settings.ledger_path()),
        }
        metadata["ledger"] = ledger_info

    # Persist the *last* segment's fitted models so later candles can be scored
    # without repeating every refit.  This is a derived cache, not a second
    # ledger: the bundle is only allowed to append rows after the last origin,
    # using parameters that were fitted strictly before them.
    if write_ledger:
        try:
            from .bundle import frame_fingerprint, save_bundle

            active_models = sorted(str(m) for m in predictions["model"].unique())
            bundle_manifest = save_bundle(
                settings,
                experiment_id,
                {
                    "config_hash": config_hash,
                    "config": cfg.as_dict() if hasattr(cfg, "as_dict") else {},
                    "settings": settings,
                    "data_start": str(index[0]),
                    "data_end": str(index[-1]),
                    "data_fingerprint": frame_fingerprint(ohlcv),
                    "n_bars": int(n_bars),
                    "thresholds": list(thresholds),
                    "threshold_history": threshold_history,
                    "initial_train": int(initial_train),
                    "forecast_every": int(forecast_every),
                    "refit_every": refit_every,
                    "last_fit_origin": int(segments[-1][0]),
                    "last_fit_timestamp": str(index[int(segments[-1][0])]),
                    "active_models": active_models,
                    "models": {
                        model_id: models[model_id]
                        for model_id in active_models
                        if model_id in models
                    },
                    "regime": {
                        "enabled": regime_provider is not None,
                        "last_fit_index": (
                            int(last_regime_fit) if regime_provider is not None else None
                        ),
                        "last_fit_timestamp": (
                            str(index[int(last_regime_fit)])
                            if regime_provider is not None
                            else None
                        ),
                        "burnin_end_index": burnin_end,
                    },
                },
            )
            metadata["bundle"] = bundle_manifest
            note(
                "saved model bundle "
                f"({bundle_manifest['bundle_bytes'] / 1e6:.1f} MB) for predict-only refreshes"
            )
        except Exception as exc:  # noqa: BLE001 - a cache failure must not lose the run
            LOGGER.warning("could not save the model bundle: %s", exc)

    artifact_dir: Optional[str] = None
    if write_artifacts:
        note(f"writing experiment artefacts for {experiment_id}")
        try:
            directory = write_experiment(
                settings,
                experiment_id,
                predictions=predictions,
                outcomes=outcomes,
                tables={
                    **{k: v for k, v in tables.items()},
                    "comparisons": comparisons,
                    "diagnostics": trade,
                    "cost_sensitivity": costs,
                    "coverage": coverage_frame,
                },
                metadata=metadata,
                fit_reports=fit_reports,
                indicator_docs=_indicator_docs_markdown(),
                target_docs=target_documentation(settings),
                overwrite=overwrite_artifacts,
            )
            artifact_dir = str(directory)
        except FileExistsError:
            LOGGER.warning("experiment %s already exists; artefacts not overwritten", experiment_id)

    return TrendRunResult(
        experiment_id=experiment_id,
        predictions=predictions,
        outcomes=outcomes,
        metrics=tables["metrics"],
        comparisons=comparisons,
        diagnostics=trade,
        cost_sensitivity=costs,
        tables={**tables, "coverage": coverage_frame},
        metadata=metadata,
        fit_reports=fit_reports,
        artifact_dir=artifact_dir,
    )
