"""Chronological, purged walk-forward engine for reversal probabilities.

No shuffling, random split or future candle is used.  Training rows end before
the label window of the fit origin matures; the chronological validation tail
is used for model selection and calibration only.  Every out-of-sample row is
appended to the immutable ledger with its full provenance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..config import Config, load_config
from .artifacts import new_experiment_id, write_experiment
from .config import TREND_CLASSES, TrendReversalSettings, settings_from_config
from .evaluation import (
    coverage_summary,
    detection_rate,
    evaluate_reversals,
    warning_diagnostics,
)
from .features import base_feature_columns, build_feature_matrix, feature_snapshot, ready_mask
from .labels import build_targets, detect_reversal_events, label_documentation
from .ledger import append_outcomes, append_predictions, join_predictions_outcomes
from .models import FittedClassifier, fit_classifier, model_confidence


class TrendReversalRunError(RuntimeError):
    """The walk-forward run cannot be completed honestly."""


@dataclass
class ReversalRunResult:
    experiment_id: str
    predictions: pd.DataFrame
    outcomes: pd.DataFrame
    events: pd.DataFrame
    metrics: pd.DataFrame
    reliability: pd.DataFrame
    warnings: Dict[str, pd.DataFrame]
    coverage: pd.DataFrame
    tables: Dict[str, pd.DataFrame]
    metadata: Dict[str, Any]
    artifact_dir: Optional[str] = None

    @property
    def joined(self) -> pd.DataFrame:
        return join_predictions_outcomes(self.predictions, self.outcomes)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _thin_origins(origins: np.ndarray, limit: Optional[int]) -> np.ndarray:
    if limit is None or len(origins) <= limit:
        return origins
    positions = np.linspace(0, len(origins) - 1, int(limit)).round().astype(int)
    return np.unique(origins[np.unique(positions)])


def _validate_ohlcv(ohlcv: pd.DataFrame, settings: TrendReversalSettings) -> None:
    if not isinstance(ohlcv.index, pd.DatetimeIndex):
        raise TrendReversalRunError("ohlcv must have a UTC DatetimeIndex")
    if not ohlcv.index.is_monotonic_increasing or ohlcv.index.has_duplicates:
        raise TrendReversalRunError("ohlcv index must be sorted and unique")
    needed = {"open", "high", "low", "close", "volume"}
    missing = needed.difference(ohlcv.columns)
    if missing:
        raise TrendReversalRunError(f"ohlcv is missing columns {sorted(missing)}")
    if len(ohlcv) < settings.data["min_history_bars"]:
        raise TrendReversalRunError(
            f"need at least {settings.data['min_history_bars']} candles, got {len(ohlcv)}"
        )


def _trend_states(
    ohlcv: pd.DataFrame,
    settings: TrendReversalSettings,
    cfg: Optional[Config],
    first_origin: int,
) -> Tuple[pd.Series, pd.Series]:
    """Reuse Trend Intelligence's causal trend state when available."""
    try:
        from ..trend_intelligence.classification import calibrate_thresholds, label_frame
        from ..trend_intelligence.config import settings_from_config as ti_settings
        from ..trend_intelligence.indicators import compute_indicators

        ti_cfg = cfg or load_config()
        ti = ti_settings(ti_cfg)
        indicators = compute_indicators(ohlcv, ti)
        thresholds = calibrate_thresholds(indicators.frame["trend_score"].iloc[:first_origin], ti)
        state = label_frame(indicators.frame, thresholds, ti)
        direction = state["trend_direction"].astype(str)
        states = direction.map(
            {"BULL": "Bullish", "BEAR": "Bearish", "NEUTRAL": "Sideways"}
        ).fillna("Sideways")
        return states, pd.Series(state["trend_score"], index=ohlcv.index)
    except Exception:
        # Deterministic causal fallback; documented in the run metadata.
        from .indicators import trend_direction

        atr_proxy = (ohlcv["high"] - ohlcv["low"]).rolling(14, min_periods=1).mean()
        direction = trend_direction(
            ohlcv["high"],
            ohlcv["low"],
            ohlcv["close"],
            atr_proxy,
            ema_fast=int(settings.features["ema_fast"]),
            ema_slow=int(settings.features["ema_slow"]),
            adx_period=int(settings.features["adx_period"]),
            adx_threshold=float(settings.trend["adx_threshold"]),
            sideways_atr_band=float(settings.trend["sideways_atr_band"]),
        )
        states = pd.Series(
            np.where(direction > 0, "Bullish", np.where(direction < 0, "Bearish", "Sideways")),
            index=ohlcv.index,
        )
        return states, pd.Series(np.nan, index=ohlcv.index)


def _segments(origins: np.ndarray, refit_every: Optional[int]) -> List[np.ndarray]:
    if not len(origins):
        return []
    if refit_every is None or refit_every <= 0:
        return [origins]
    out: List[List[int]] = []
    last_fit = -10**9
    for origin in origins:
        if int(origin) - last_fit >= int(refit_every) or not out:
            out.append([])
            last_fit = int(origin)
        out[-1].append(int(origin))
    return [np.array(group, dtype="int64") for group in out]


def _outcome_from_target(row: Any) -> str:
    value = getattr(row, "outcome", "continuation")
    return str(value) if pd.notna(value) else "continuation"


def _stage(probability: float, observed_event: bool, settings: TrendReversalSettings) -> str:
    if observed_event:
        return "confirmed reversal"
    if not np.isfinite(probability):
        return "continuation"
    if probability >= float(settings.stages["confirmed_prob"]):
        return "potential reversal"
    if probability >= float(settings.stages["weakening_prob"]):
        return "weakening"
    return "continuation"


def _expected_direction(trend: str, probs: Mapping[str, float]) -> str:
    choices = {"continuation": trend, "to_bullish": "Bullish", "to_bearish": "Bearish"}
    allowed = [c for c in ("continuation", "to_bullish", "to_bearish") if c in probs]
    if not allowed:
        return trend
    best = max(allowed, key=lambda key: float(probs.get(key, 0.0)) if np.isfinite(probs.get(key, 0.0)) else -1.0)
    return str(choices.get(best, trend))


def run_walk_forward(
    ohlcv: pd.DataFrame,
    *,
    cfg: Optional[Config] = None,
    settings: Optional[TrendReversalSettings] = None,
    experiment_id: Optional[str] = None,
    write_ledger: bool = True,
    write_artifacts: bool = True,
    max_origins: Optional[int] = None,
    overwrite_artifacts: bool = False,
    progress: Optional[Callable[[str], None]] = None,
) -> ReversalRunResult:
    """Run a causal walk-forward evaluation and optionally persist it."""
    if settings is None:
        settings = settings_from_config(cfg)
    if not settings.raw.get("_enabled", True):
        raise TrendReversalRunError("trend_reversal.enabled is false")
    _validate_ohlcv(ohlcv, settings)

    def emit(message: str) -> None:
        if progress is not None:
            progress(message)

    n = len(ohlcv)
    wf = settings.walk_forward
    max_h = settings.max_horizon_bars
    warmup = int(wf["warmup_bars"])
    first_origin = int(wf["initial_train_bars"])
    if first_origin + max_h + warmup + 2 > n:
        raise TrendReversalRunError(
            f"need at least {first_origin + max_h + warmup + 2} candles for the configured "
            f"walk-forward, got {n}"
        )
    limit = int(max_origins) if max_origins is not None else wf.get("max_origins")
    origins = np.arange(first_origin, n - max_h, int(wf["forecast_every_bars"]), dtype="int64")
    origins = _thin_origins(origins, limit)
    if not len(origins):
        raise TrendReversalRunError("no forecast origins are available")

    emit("computing causal trend state and reversal events")
    states, strengths = _trend_states(ohlcv, settings, cfg, int(origins[0]))
    features = build_feature_matrix(ohlcv, settings, trend_state=states)
    events = detect_reversal_events(ohlcv, settings, trend_states=states)
    targets = build_targets(events, np.arange(n), ohlcv.index, states, settings)
    target_lookup: Dict[Tuple[int, str], pd.Series] = {
        (int(row.origin_index), str(row.horizon_label)): row
        for row in targets.itertuples(index=False)
    }
    observed = events["index"].astype(int).to_numpy() if not events.empty else np.array([], dtype=int)

    all_indices = np.arange(n)
    ready = ready_mask(features, settings)
    feature_columns = tuple(base_feature_columns(features))
    fitted: Dict[Tuple[str, str, str], FittedClassifier] = {}
    failures: List[Dict[str, str]] = []
    purge = int(wf.get("purge_bars") or max_h)
    embargo = int(wf["embargo_bars"])
    val_fraction = float(wf["validation_fraction"])

    prediction_rows: List[Dict[str, Any]] = []
    experiment = str(experiment_id or new_experiment_id())
    config_hash = settings.config_hash()
    created_at = _utc_now()

    for segment_no, segment in enumerate(_segments(origins, wf.get("refit_every_bars"))):
        fit_origin = int(segment[0])
        emit(f"refit {segment_no + 1}: fitting on data ending before bar {fit_origin}")
        eligible = all_indices[
            (all_indices >= warmup)
            & (all_indices <= fit_origin - purge - embargo)
            & ready
        ]
        if len(eligible) < int(wf["min_train_bars"]):
            failures.append({"stage": "fit", "model": "-", "message": "insufficient training rows"})
            continue
        n_val = max(1, min(len(eligible) // 3, int(round(len(eligible) * val_fraction))))
        val_idx = eligible[-n_val:]
        train_idx = eligible[:-n_val]
        val_start = int(val_idx[0])
        if wf.get("train_window") == "rolling" and wf.get("max_train_bars"):
            train_idx = train_idx[-int(wf["max_train_bars"]):]
        # All eligible labels mature before ``fit_origin``; the train/validation
        # boundary only needs an embargo gap.  Overlapping historical label
        # windows on the two sides are not look-ahead into the OOS test set.
        train_idx = train_idx[train_idx <= val_start - embargo - 1]

        for trend in wf["trends"]:
            for horizon in settings.horizons:
                def _labelled(indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                    rows, labels = [], []
                    for idx in indices:
                        key = (int(idx), horizon.label)
                        target = target_lookup.get(key)
                        if target is None or not bool(target.matured):
                            continue
                        if str(target.trend) != trend:
                            continue
                        label = _outcome_from_target(target)
                        if label not in {"continuation", "to_bullish", "to_bearish"}:
                            continue
                        rows.append(idx)
                        labels.append(label)
                    return np.asarray(rows, dtype=int), np.asarray(labels)

                tr_idx, tr_labels = _labelled(train_idx)
                va_idx, va_labels = _labelled(val_idx)
                if len(tr_idx) < 20 or len(np.unique(tr_labels)) < 2:
                    continue
                for model_id in settings.enabled_models:
                    try:
                        fitted_model = fit_classifier(
                            model_id,
                            features.iloc[tr_idx],
                            pd.Series(tr_labels),
                            settings,
                            validation_frame=features.iloc[va_idx] if len(va_idx) else None,
                            validation_labels=pd.Series(va_labels) if len(va_idx) else None,
                        )
                        fitted[(trend, horizon.label, model_id)] = fitted_model
                    except Exception as exc:
                        failures.append(
                            {
                                "stage": "fit",
                                "model": f"{model_id}/{trend}/{horizon.label}",
                                "message": str(exc)[:300],
                            }
                        )
                        if settings.runtime.get("on_model_failure") == "fail":
                            raise TrendReversalRunError(str(exc)) from exc

        emit(f"refit {segment_no + 1}: scoring {len(segment)} origins")
        for origin in segment:
            origin = int(origin)
            trend = str(states.iloc[origin])
            stamp = pd.Timestamp(ohlcv.index[origin])
            if stamp.tzinfo is None:
                stamp = stamp.tz_localize("UTC")
            row_features = features.iloc[[origin]]
            for horizon in settings.horizons:
                for model_id in settings.enabled_models:
                    model = fitted.get((trend, horizon.label, model_id))
                    if model is None:
                        continue
                    probs = model.predict_proba(row_features).iloc[0].to_dict()
                    prob_continuation = float(probs.get("continuation", np.nan))
                    prob_up = float(probs.get("to_bullish", np.nan))
                    prob_down = float(probs.get("to_bearish", np.nan))
                    if trend == "Bullish":
                        prob_reversal, prob_target = prob_down, prob_down
                    elif trend == "Bearish":
                        prob_reversal, prob_target = prob_up, prob_up
                    else:
                        # A sideway model may have seen only one of the two breakout
                        # classes.  Use whichever finite reversal class it can express;
                        # if neither exists, leave the probability unstated.
                        candidates = [
                            float(value)
                            for value in (prob_up, prob_down)
                            if np.isfinite(value)
                        ]
                        prob_reversal = float(max(candidates)) if candidates else np.nan
                        prob_target = prob_reversal
                    p_b2b = prob_down if trend == "Bullish" else np.nan
                    p_b2u = prob_up if trend == "Bearish" else np.nan
                    p_s2u = prob_up if trend == "Sideways" else np.nan
                    p_s2b = prob_down if trend == "Sideways" else np.nan
                    observed_now = bool((observed == origin).any())
                    confidence = model_confidence(
                        [prob_continuation, prob_up, prob_down]
                    )
                    strength = strengths.iloc[origin] if strengths is not None else np.nan
                    prediction_rows.append(
                        {
                            "prediction_id": "",
                            "experiment_id": experiment,
                            "created_at": created_at,
                            "timestamp": stamp,
                            "origin_index": origin,
                            "forecast_end": stamp + pd.Timedelta(minutes=settings.bar_minutes * horizon.bars),
                            "btc_price": float(ohlcv["close"].iloc[origin]),
                            "horizon_label": horizon.label,
                            "horizon_bars": horizon.bars,
                            "trend": trend,
                            "expected_direction": _expected_direction(trend, probs),
                            "stage": _stage(prob_reversal, observed_now, settings),
                            "risk_class": settings.risk_class(prob_reversal) if np.isfinite(prob_reversal) else "Unknown",
                            "prob_continuation": prob_continuation,
                            "prob_to_bullish": prob_up,
                            "prob_to_bearish": prob_down,
                            "prob_reversal": prob_reversal,
                            "prob_target": prob_target,
                            "prob_bullish_to_bearish": p_b2b,
                            "prob_bearish_to_bullish": p_b2u,
                            "prob_sideways_to_bullish": p_s2u,
                            "prob_sideways_to_bearish": p_s2b,
                            "model_confidence": confidence,
                            "trend_strength": float(strength) if pd.notna(strength) else np.nan,
                            "model": model_id,
                            "model_version": model.version,
                            "feature_set": "reversal-v1",
                            "config_hash": config_hash,
                            "calibration_active": bool(model.report.calibration_active),
                            "refit_timestamp": model.report.fit_timestamp,
                            "refit_index": fit_origin,
                            "train_start": int(train_idx.min()) if len(train_idx) else np.nan,
                            "train_end": int(train_idx.max()) if len(train_idx) else np.nan,
                            "n_train": int(len(tr_idx)),
                            "n_validation": int(len(va_idx)),
                            "feature_snapshot_json": pd.Series(
                                feature_snapshot(row_features.iloc[0])
                            ).to_json(),
                        }
                    )

    if not prediction_rows:
        raise TrendReversalRunError(
            "no predictions were produced; check min_train_bars, model enablement and label density"
        )
    from .ledger import prediction_id

    predictions = pd.DataFrame(prediction_rows)
    predictions["prediction_id"] = [
        prediction_id(row.experiment_id, row.model, row.timestamp, row.horizon_bars, row.trend, config_hash)
        for row in predictions.itertuples(index=False)
    ]

    outcome_rows: List[Dict[str, Any]] = []
    threshold = float(settings.evaluation["warning_probability"])
    for row in predictions.itertuples(index=False):
        target = target_lookup.get((int(row.origin_index), str(row.horizon_label)))
        if target is None or not bool(target.matured):
            continue
        actual = _outcome_from_target(target)
        warn = bool(np.isfinite(row.prob_reversal) and row.prob_reversal >= threshold)
        outcome_rows.append(
            {
                "prediction_id": row.prediction_id,
                "experiment_id": experiment,
                "model": row.model,
                "horizon_label": row.horizon_label,
                "horizon_bars": row.horizon_bars,
                "origin_timestamp": row.timestamp,
                "outcome_timestamp": row.forecast_end,
                "attached_at": _utc_now(),
                "actual_outcome": actual,
                "actual_direction": "Bullish" if actual == "to_bullish" else ("Bearish" if actual == "to_bearish" else row.trend),
                "event_id": target.event_id if pd.notna(target.event_id) else None,
                "confirmation_timestamp": target.confirmation_timestamp,
                "confirmation_lag_bars": target.confirmation_lag_bars,
                "warning": warn,
                "warning_correct": bool(warn and actual != "continuation"),
                "matured": True,
            }
        )
    outcomes = pd.DataFrame(outcome_rows)
    if outcomes.empty:
        from .ledger import empty_outcomes

        outcomes = empty_outcomes()

    joined = join_predictions_outcomes(predictions, outcomes)
    evaluation = evaluate_reversals(joined, settings)
    warnings = warning_diagnostics(joined, events, settings)
    coverage = coverage_summary(joined, settings)
    tables = {
        "metrics": evaluation["metrics"],
        "reliability": evaluation["reliability"],
        "events": events,
        "labels": label_documentation(),
        "false_warnings": warnings["false_warnings"],
        "missed_reversals": warnings["missed_reversals"],
        "coverage": coverage,
    }
    metadata: Dict[str, Any] = {
        "experiment_id": experiment,
        "created_at": created_at,
        "config_hash": config_hash,
        "symbol": settings.symbol,
        "timeframe": settings.timeframe,
        "horizons": settings.horizon_bars,
        "n_predictions": int(len(predictions)),
        "n_outcomes": int(len(outcomes)),
        "n_events": int(len(events)),
        "n_origins": int(len(origins)),
        "origin_start": str(pd.Timestamp(origins[0])),
        "origin_end": str(pd.Timestamp(origins[-1])),
        "enabled_models": list(settings.enabled_models),
        "calibration": settings.calibration,
        "trend_source": "trend_intelligence" if strengths.notna().any() else "causal_fallback",
        "reversal_detection_rate": detection_rate(joined, events),
        "failures": failures,
        "research_only": True,
        "note": "Confirmation layer only. No signal, forecast or risk setting is changed.",
    }

    if write_ledger:
        emit("appending immutable ledger rows")
        append_predictions(predictions, settings)
        if not outcomes.empty:
            append_outcomes(outcomes, settings)
    artifact_dir = None
    if write_artifacts:
        emit("writing experiment artifacts")
        path = write_experiment(
            settings,
            experiment,
            predictions=predictions,
            outcomes=outcomes,
            tables=tables,
            metadata=metadata,
            overwrite=overwrite_artifacts,
        )
        artifact_dir = str(path)

    return ReversalRunResult(
        experiment_id=experiment,
        predictions=predictions,
        outcomes=outcomes,
        events=events,
        metrics=evaluation["metrics"],
        reliability=evaluation["reliability"],
        warnings=warnings,
        coverage=coverage,
        tables=tables,
        metadata=metadata,
        artifact_dir=artifact_dir,
    )


__all__ = ["ReversalRunResult", "TrendReversalRunError", "run_walk_forward"]
