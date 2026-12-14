"""Chronological walk-forward engine for expected high-low price ranges.

No random split, shuffle or future candle is used.  Models are fitted on labels
that had fully matured before each refit origin; conformal calibration uses only
outcomes that had matured at or before a forecast origin.  Immature forecasts
remain in the prediction ledger with no outcome row.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..config import Config, load_config
from ..volatility.targets import validate_spacing
from .artifacts import new_experiment_id, write_experiment
from .calibration import (
    CalibrationRecord,
    ConformalState,
    apply_correction,
    joint_interval_score,
)
from .config import MODEL_ORDER, ExpectedRangeSettings, settings_from_config
from .evaluation import build_validation_bundle
from .features import FeatureBundle, RangeTarget, build_feature_bundle, build_range_targets
from .ledger import (
    append_outcomes,
    append_predictions,
    join_predictions_outcomes,
    prediction_id,
    read_outcomes,
    read_predictions,
)
from .models import (
    CandidateModel,
    build_candidate,
    horizon_design_frame,
    quantile_columns,
    volatility_columns,
)

LOGGER = logging.getLogger(__name__)

ProgressFn = Callable[[str], None]


class ExpectedRangeRunError(RuntimeError):
    """The range walk-forward could not produce an honest result."""


@dataclass
class ExpectedRangeRunResult:
    experiment_id: str
    n_origins: int
    n_predictions: int
    n_outcomes: int
    predictions: pd.DataFrame
    outcomes: pd.DataFrame
    joined: pd.DataFrame
    validation: Dict[str, Any]
    manifest: Dict[str, Any]
    failures: List[Dict[str, Any]] = field(default_factory=list)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _thin_origins(origins: np.ndarray, max_origins: Optional[int]) -> np.ndarray:
    if max_origins is None or len(origins) <= int(max_origins):
        return origins
    step = int(np.ceil(len(origins) / float(max_origins)))
    thinned = origins[::step]
    if thinned[-1] != origins[-1]:
        thinned = np.append(thinned, origins[-1])
    return thinned


def _segments(origins: np.ndarray, refit_every: int) -> List[Tuple[int, np.ndarray]]:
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


def _training_indices(
    fit_origin: int, horizon_bars: int, settings: ExpectedRangeSettings
) -> Tuple[np.ndarray, np.ndarray]:
    """Purged chronological train/validation positions for one horizon."""
    last_label = int(fit_origin) - int(horizon_bars)
    if last_label < 0:
        return np.empty(0, dtype="int64"), np.empty(0, dtype="int64")
    eligible = np.arange(0, last_label + 1, dtype="int64")
    max_train = settings.walk_forward.get("max_train_bars")
    if settings.walk_forward.get("train_window") == "rolling" and max_train:
        eligible = eligible[-int(max_train) :]
    if eligible.size < 2:
        return eligible, np.empty(0, dtype="int64")
    fraction = float(settings.walk_forward["validation_fraction"])
    n_val = max(1, int(round(eligible.size * fraction)))
    n_val = min(n_val, max(1, eligible.size // 3))
    val = eligible[-n_val:]
    train = eligible[:-n_val]
    val_start = int(val[0])
    train = train[train + int(horizon_bars) <= val_start]
    return train, val


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _make_calibration_record(
    *,
    prediction: Mapping[str, Any],
    candidate: Mapping[str, Any],
    actual_low: float,
    actual_high: float,
    alpha: float,
    bar_minutes: int,
) -> CalibrationRecord:
    lower = float(candidate["lower"])
    upper = float(candidate["upper"])
    scores = joint_interval_score(lower, upper, actual_low, actual_high, alpha)
    return CalibrationRecord(
        prediction_id=str(prediction["prediction_id"]),
        outcome_timestamp=pd.Timestamp(prediction["timestamp"]) + pd.Timedelta(
            minutes=float(bar_minutes) * int(prediction["horizon_bars"])
        ),
        raw_lower=float(candidate["raw_lower"]),
        raw_upper=float(candidate["raw_upper"]),
        lower=lower,
        upper=upper,
        actual_low=float(actual_low),
        actual_high=float(actual_high),
        interval_score=float(scores["interval_score"]),
        upper_hit=bool(actual_high <= upper),
        lower_hit=bool(actual_low >= lower),
        joint_hit=bool(lower <= actual_low <= actual_high <= upper),
        calibrated=bool(candidate.get("calibrated", False)),
        method=str(candidate.get("method", prediction.get("selected_method"))),
    )


def _seed_states_from_ledger(
    settings: ExpectedRangeSettings,
    states: Dict[Tuple[str, str], ConformalState],
    cutoff: pd.Timestamp,
    alpha: float,
    note: Callable[[str], None],
) -> int:
    predictions = read_predictions(settings)
    outcomes = read_outcomes(settings)
    if predictions.empty or outcomes.empty:
        return 0
    joined = join_predictions_outcomes(predictions, outcomes)
    if joined.empty or "actual_high_log" not in joined.columns:
        return 0
    stamp = pd.to_datetime(joined["outcome_timestamp"], utc=True, errors="coerce")
    joined = joined.loc[stamp.notna() & (stamp <= cutoff)].copy()
    seeded = 0
    for record in joined.to_dict("records"):
        bounds = record.get("candidate_bounds_json")
        if bounds is None:
            continue
        try:
            parsed = json.loads(bounds) if isinstance(bounds, str) else dict(bounds)
        except (TypeError, ValueError):
            continue
        actual_low = _safe_float(record.get("actual_low_log"))
        actual_high = _safe_float(record.get("actual_high_log"))
        if actual_low is None or actual_high is None:
            continue
        horizon_label = str(record.get("horizon_label"))
        for method, payload in parsed.items():
            state = states.get((horizon_label, str(method)))
            if state is None or not isinstance(payload, Mapping):
                continue
            raw_lower = _safe_float(payload.get("raw_lower"))
            raw_upper = _safe_float(payload.get("raw_upper"))
            lower = _safe_float(payload.get("lower"))
            upper = _safe_float(payload.get("upper"))
            if None in (raw_lower, raw_upper, lower, upper):
                continue
            item = {
                **payload,
                "method": str(method),
                "lower": lower,
                "upper": upper,
                "raw_lower": raw_lower,
                "raw_upper": raw_upper,
            }
            calibration_record = _make_calibration_record(
                prediction={**record, "timestamp": record.get("origin_timestamp")},
                candidate=item,
                actual_low=actual_low,
                actual_high=actual_high,
                alpha=alpha,
                bar_minutes=settings.bar_minutes,
            )
            state.add(calibration_record)
            seeded += 1
    if seeded:
        note(f"seeded conformal calibration from {seeded:,} matured ledger records")
    return seeded


def _validate_inputs(
    ohlcv: pd.DataFrame, settings: ExpectedRangeSettings, note: ProgressFn
) -> pd.DatetimeIndex:
    if settings.data.get("require_regular_spacing", True):
        report = validate_spacing(
            ohlcv.index,
            expected_minutes=float(settings.bar_minutes),
            max_gap_bars=int(float(settings.data["max_gap_bars"])),
            require_regular=True,
        )
        note(
            f"spacing: {report.n_gaps} gap(s), max {report.max_gap_bars:.2f} bars, ok={report.ok}"
        )
    else:
        report = validate_spacing(
            ohlcv.index,
            expected_minutes=float(settings.bar_minutes),
            max_gap_bars=int(float(settings.data["max_gap_bars"])),
            require_regular=False,
        )
    if len(ohlcv) < int(settings.data["min_history_bars"]):
        raise ExpectedRangeRunError(
            f"need at least {settings.data['min_history_bars']:,} candles, got {len(ohlcv):,}"
        )
    return ohlcv.index


def run_walk_forward(
    ohlcv: pd.DataFrame,
    *,
    cfg: Optional[Config] = None,
    settings: Optional[ExpectedRangeSettings] = None,
    experiment_id: Optional[str] = None,
    write_ledger: bool = True,
    write_artifacts: bool = True,
    max_origins: Optional[int] = None,
    origins: Optional[Sequence[int]] = None,
    seed_from_ledger: bool = False,
    progress: Optional[ProgressFn] = None,
) -> ExpectedRangeRunResult:
    """Run the causal walk-forward and optionally persist its ledger/artifacts."""
    started = time.perf_counter()
    cfg = cfg or load_config()
    settings = settings or settings_from_config(cfg)
    if not settings.enabled:
        raise ExpectedRangeRunError("expected_range.enabled is false in the configuration")
    index = _validate_inputs(ohlcv, settings, lambda message: LOGGER.info(message))

    def note(message: str) -> None:
        LOGGER.info(message)
        if progress is not None:
            progress(message)

    experiment_id = experiment_id or new_experiment_id("erange")
    config_hash = settings.config_hash()
    close = ohlcv["close"].astype("float64")
    high = ohlcv["high"].astype("float64")
    low = ohlcv["low"].astype("float64")
    high_values = high.to_numpy(dtype="float64")
    low_values = low.to_numpy(dtype="float64")
    close_values = close.to_numpy(dtype="float64")
    n_bars = len(ohlcv)
    horizons = list(settings.horizons)
    quantiles = [float(q) for q in settings.targets["quantiles"]]
    alpha = float(settings.alpha)

    note("building causal features and future high/low targets")
    bundle: FeatureBundle = build_feature_bundle(ohlcv, settings)
    targets: Dict[int, RangeTarget] = {
        h.bars: build_range_targets(ohlcv, h.bars) for h in horizons
    }
    design_frames: Dict[int, pd.DataFrame] = {
        h.bars: horizon_design_frame(bundle, h.bars, settings) for h in horizons
    }

    if origins is None:
        initial = int(settings.walk_forward["initial_train_bars"])
        every = int(settings.walk_forward["forecast_every_bars"])
        raw = np.arange(initial, n_bars, every, dtype="int64")
        if raw.size == 0:
            raise ExpectedRangeRunError("no forecast origin after the initial training window")
        origin_list = _thin_origins(
            raw, max_origins or settings.walk_forward.get("max_origins")
        )
    else:
        origin_list = np.asarray(sorted({int(o) for o in origins if 0 <= int(o) < n_bars}), dtype="int64")
    if origin_list.size == 0:
        raise ExpectedRangeRunError("no usable forecast origin")
    note(
        f"{len(origin_list):,} origins from {index[origin_list[0]]} to {index[origin_list[-1]]}"
    )

    states: Dict[Tuple[str, str], ConformalState] = {}
    for horizon in horizons:
        for method in settings.enabled_models:
            states[(horizon.label, method)] = ConformalState(
                coverage=float(settings.target_coverage),
                min_samples=int(settings.calibration["min_samples"]),
                selection_window=int(settings.calibration["selection_window"]),
            )
    if seed_from_ledger:
        _seed_states_from_ledger(
            settings, states, pd.Timestamp(index[origin_list[0]]), alpha, note
        )

    models: Dict[Tuple[str, str], CandidateModel] = {}
    fit_reports: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    segments = _segments(origin_list, int(settings.walk_forward["refit_every_bars"]))
    deadline = started + float(settings.runtime["max_seconds"])
    truncated = False

    for segment_no, (fit_origin, segment_origins) in enumerate(segments, start=1):
        if time.perf_counter() > deadline:
            truncated = True
            break
        fit_origin = int(fit_origin)
        fit_stamp = str(index[fit_origin])
        note(f"refit segment {segment_no}/{len(segments)} at {fit_stamp}")
        for horizon in horizons:
            target = targets[horizon.bars]
            train, val = _training_indices(fit_origin, horizon.bars, settings)
            finite = (
                np.isfinite(target.lower_log)
                & np.isfinite(target.median_log)
                & np.isfinite(target.upper_log)
            )
            train = train[finite[train]]
            if len(train) < int(settings.walk_forward["min_train_bars"]):
                failures.append(
                    {
                        "segment": segment_no,
                        "horizon": horizon.label,
                        "error": f"only {len(train)} usable training rows",
                    }
                )
                continue
            fit_reports.append(
                {
                    "segment": segment_no,
                    "horizon": horizon.label,
                    "fit_origin": fit_stamp,
                    "fit_origin_index": int(fit_origin),
                    "train_start": str(index[train[0]]),
                    "train_end": str(index[train[-1]]),
                    "n_train": int(len(train)),
                    "n_validation": int(len(val)),
                }
            )
            target_map = {
                "lower": target.lower_log,
                "median": target.median_log,
                "upper": target.upper_log,
            }
            frame = design_frames[horizon.bars]
            for method in settings.enabled_models:
                try:
                    if method == "volatility":
                        columns = volatility_columns(frame)
                    elif method == "quantile":
                        columns = quantile_columns(frame, settings)
                    else:  # pragma: no cover - config validation prevents this
                        raise ExpectedRangeRunError(f"unknown candidate {method!r}")
                    columns = [c for c in columns if frame[c].notna().any()]
                    if not columns:
                        raise ExpectedRangeRunError("no finite feature column")
                    model = build_candidate(method, settings)
                    model.fit(frame, columns, train, target_map, settings)
                    models[(horizon.label, method)] = model
                except Exception as exc:  # noqa: BLE001 - isolate model failures
                    failures.append(
                        {
                            "segment": segment_no,
                            "horizon": horizon.label,
                            "method": method,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    if settings.runtime["on_model_failure"] == "fail":
                        raise ExpectedRangeRunError(
                            f"{method} failed for {horizon.label}: {exc}"
                        ) from exc

    if not models:
        details = "; ".join(
            f"{item.get('horizon')}/{item.get('method', '-')}: {item.get('error')}"
            for item in failures[:6]
        )
        raise ExpectedRangeRunError(
            "no candidate model could be fitted" + (f" ({details})" if details else "")
        )

    pending: List[Dict[str, Any]] = []
    prediction_rows: List[Dict[str, Any]] = []
    outcome_rows: List[Dict[str, Any]] = []

    def promote(cutoff_index: int) -> None:
        nonlocal pending
        remaining: List[Dict[str, Any]] = []
        for item in pending:
            target_index = int(item["target_index"])
            if target_index > cutoff_index:
                remaining.append(item)
                continue
            origin = int(item["origin_index"])
            horizon_bars = int(item["horizon_bars"])
            target = targets[horizon_bars]
            actual_low = float(target.lower_log[origin])
            actual_high = float(target.upper_log[origin])
            if not (np.isfinite(actual_low) and np.isfinite(actual_high)):
                continue
            prediction = item["prediction"]
            selected = str(prediction["selected_method"])
            chosen = dict(item["candidates"][selected])
            record = _make_calibration_record(
                prediction=prediction,
                candidate=chosen,
                actual_low=actual_low,
                actual_high=actual_high,
                alpha=alpha,
                bar_minutes=settings.bar_minutes,
            )
            low_price = float(np.exp(actual_low) * float(prediction["btc_price"]))
            high_price = float(np.exp(actual_high) * float(prediction["btc_price"]))
            outcome_rows.append(
                {
                    "prediction_id": prediction["prediction_id"],
                    "experiment_id": experiment_id,
                    "horizon_label": prediction["horizon_label"],
                    "horizon_bars": horizon_bars,
                    "origin_timestamp": prediction["timestamp"],
                    "outcome_timestamp": index[target_index],
                    "attached_at": _utc_now(),
                    "actual_high": high_price,
                    "actual_low": low_price,
                    "actual_high_log": actual_high,
                    "actual_low_log": actual_low,
                    "actual_end_close": float(target.end_price[origin]),
                    "upper_hit": record.upper_hit,
                    "lower_hit": record.lower_hit,
                    "joint_hit": record.joint_hit,
                    "interval_score": record.interval_score,
                    "upper_interval_score": float(
                        joint_interval_score(
                            chosen["lower"], chosen["upper"], actual_low, actual_high, alpha
                        )["upper_interval_score"]
                    ),
                    "lower_interval_score": float(
                        joint_interval_score(
                            chosen["lower"], chosen["upper"], actual_low, actual_high, alpha
                        )["lower_interval_score"]
                    ),
                    "range_width_pct": prediction["range_width_pct"],
                    "lower_log": chosen["lower"],
                    "upper_log": chosen["upper"],
                    "calibrated": chosen["calibrated"],
                    "selected_method": selected,
                    "market_regime": prediction["market_regime"],
                    "vol_regime": prediction["vol_regime"],
                }
            )
            for method, candidate in item["candidates"].items():
                state = states.get((str(prediction["horizon_label"]), str(method)))
                if state is None:
                    continue
                state.add(
                    _make_calibration_record(
                        prediction=prediction,
                        candidate=candidate,
                        actual_low=actual_low,
                        actual_high=actual_high,
                        alpha=alpha,
                        bar_minutes=settings.bar_minutes,
                    )
                )
        pending = remaining

    for origin in origin_list:
        origin = int(origin)
        promote(origin)
        row_time = index[origin]
        market_regime = bundle.market_regime.iloc[origin]
        vol_regime = bundle.vol_regime.iloc[origin]
        if pd.isna(market_regime):
            market_regime = "UNKNOWN"
        if pd.isna(vol_regime):
            vol_regime = "UNKNOWN"
        for horizon in horizons:
            candidates: Dict[str, Dict[str, Any]] = {}
            for method in settings.enabled_models:
                model = models.get((horizon.label, method))
                if model is None:
                    continue
                state = states[(horizon.label, method)]
                columns = model.feature_columns
                values = design_frames[horizon.bars].iloc[origin][columns].to_numpy(dtype="float64")
                try:
                    raw = model.predict_one(values)
                except Exception as exc:  # noqa: BLE001
                    failures.append(
                        {
                            "origin": str(row_time),
                            "horizon": horizon.label,
                            "method": method,
                            "error": f"predict failed: {type(exc).__name__}: {exc}",
                        }
                    )
                    continue
                if not all(np.isfinite(raw[key]) for key in ("lower", "median", "upper")):
                    continue
                correction = state.correction()
                lower, upper = apply_correction(raw["lower"], raw["upper"], correction)
                candidates[method] = {
                    "method": method,
                    "raw_lower": float(raw["lower"]),
                    "raw_median": float(raw["median"]),
                    "raw_upper": float(raw["upper"]),
                    "lower": float(lower),
                    "upper": float(upper),
                    "median": float(raw["median"]),
                    "correction": _safe_float(correction),
                    "calibrated": correction is not None,
                    "score": state.recent_mean_score(),
                    "n_calibration": state.n_records(),
                    "regime_adjustment": model.regime_adjustment(),
                }
            if not candidates:
                continue
            priority = [m for m in MODEL_ORDER if m in candidates]
            scored = [
                (candidates[name]["score"] if candidates[name]["score"] is not None else float("inf"), pos, name)
                for pos, name in enumerate(priority)
            ]
            _, _, selected = min(scored, key=lambda item: (item[0], item[1]))
            chosen = candidates[selected]
            price = float(close.iloc[origin])
            upper_price = float(np.exp(chosen["upper"]) * price)
            lower_price = float(np.exp(chosen["lower"]) * price)
            median_price = float(np.exp(chosen["median"]) * price)
            width_pct = (upper_price - lower_price) / price
            forecast_index = origin + horizon.bars
            forecast_end = (
                index[forecast_index]
                if forecast_index < n_bars
                else index[origin] + pd.Timedelta(minutes=settings.bar_minutes * horizon.bars)
            )
            fit_report = next(
                (
                    report
                    for report in reversed(fit_reports)
                    if report["horizon"] == horizon.label and report["fit_origin"] <= str(row_time)
                ),
                {},
            )
            score_value = chosen["score"]
            reason = (
                f"lowest out-of-sample interval score ({score_value:.6g}) over "
                f"{chosen['n_calibration']:,} matured rows"
                if score_value is not None
                else "no matured candidate scores; used configured model priority"
            )
            row = {
                "prediction_id": prediction_id(
                    experiment_id, selected, row_time, horizon.bars, config_hash
                ),
                "experiment_id": experiment_id,
                "created_at": _utc_now(),
                "timestamp": row_time,
                "origin_index": origin,
                "forecast_end": forecast_end,
                "btc_price": price,
                "horizon_label": horizon.label,
                "horizon_bars": int(horizon.bars),
                "expected_high": upper_price,
                "expected_low": lower_price,
                "expected_median": median_price,
                "upper_log": chosen["upper"],
                "lower_log": chosen["lower"],
                "median_log": chosen["median"],
                "raw_upper_log": chosen["raw_upper"],
                "raw_lower_log": chosen["raw_lower"],
                "raw_median_log": chosen["raw_median"],
                "range_width_pct": float(width_pct),
                "conformal_correction": chosen["correction"],
                "calibrated": bool(chosen["calibrated"]),
                "target_coverage": float(settings.target_coverage),
                "lower_quantile": quantiles[0],
                "median_quantile": quantiles[1],
                "upper_quantile": quantiles[2],
                "selected_method": selected,
                "candidate_bounds_json": _json(
                    {
                        name: {
                            key: value
                            for key, value in payload.items()
                            if key != "regime_adjustment"
                        }
                        for name, payload in candidates.items()
                    }
                ),
                "candidate_scores_json": _json(
                    {name: payload["score"] for name, payload in candidates.items()}
                ),
                "selection_reason": reason,
                "market_regime": str(market_regime),
                "vol_regime": str(vol_regime),
                "regime_adjustment_json": _json(chosen["regime_adjustment"]),
                "atr_pct": _safe_float(bundle.atr_pct.iloc[origin]),
                "expected_sigma_h": _safe_float(
                    design_frames[horizon.bars]["expected_sigma_h"].iloc[origin]
                ),
                "model_version": models[(horizon.label, selected)].version(),
                "config_hash": config_hash,
                "refit_index": int(fit_report.get("fit_origin_index", origin)),
                "refit_timestamp": fit_report.get("train_end"),
                "train_start": fit_report.get("train_start"),
                "train_end": fit_report.get("train_end"),
                "n_train": int(fit_report.get("n_train", 0) or 0),
                "n_validation": int(fit_report.get("n_validation", 0) or 0),
            }
            prediction_rows.append(row)
            pending.append(
                {
                    "target_index": forecast_index,
                    "origin_index": origin,
                    "horizon_bars": int(horizon.bars),
                    "prediction": row,
                    "candidates": candidates,
                }
            )

    promote(n_bars - 1)
    if not prediction_rows:
        raise ExpectedRangeRunError("the walk-forward produced no forecast")

    prediction_frame = pd.DataFrame(prediction_rows)
    outcome_frame = pd.DataFrame(outcome_rows)
    joined = join_predictions_outcomes(prediction_frame, outcome_frame)
    validation = build_validation_bundle(joined, settings)
    ledger_write: Dict[str, Any] = {}
    if write_ledger:
        prediction_write = append_predictions(prediction_frame, settings)
        outcome_write = append_outcomes(outcome_frame, settings)
        ledger_write = {"predictions": prediction_write, "outcomes": outcome_write}
        note(
            f"ledger: {prediction_write.get('written', 0):,} predictions, "
            f"{outcome_write.get('written', 0):,} outcomes appended"
        )

    summary = validation["summary"]
    note(
        f"validation: n={summary['n']}, joint PICP={summary['picp_joint']:.4f}, "
        f"target={summary['target_coverage']:.2f}, interval score={summary['mean_interval_score']:.6g}"
    )
    manifest: Dict[str, Any] = {
        "experiment_id": experiment_id,
        "created_at": _utc_now(),
        "symbol": settings.symbol,
        "timeframe": settings.timeframe,
        "bar_minutes": settings.bar_minutes,
        "horizons": {h.label: h.bars for h in horizons},
        "primary_horizon": settings.primary_horizon,
        "n_bars": n_bars,
        "n_origins": int(len(origin_list)),
        "origin_start": str(index[origin_list[0]]),
        "origin_end": str(index[origin_list[-1]]),
        "n_predictions": int(len(prediction_frame)),
        "n_outcomes": int(len(outcome_frame)),
        "enabled_models": list(settings.enabled_models),
        "quantiles": quantiles,
        "confidence": float(settings.target_coverage),
        "calibration_method": settings.calibration["method"],
        "config_hash": config_hash,
        "validation": summary,
        "ledger": ledger_write,
        "failures": failures[:200],
        "truncated_by_runtime_limit": bool(truncated),
        "runtime_seconds": float(time.perf_counter() - started),
    }
    if write_artifacts:
        target = write_experiment(
            settings,
            experiment_id,
            predictions=prediction_frame,
            outcomes=outcome_frame,
            joined=joined,
            validation=validation,
            manifest=manifest,
        )
        manifest["artifacts_dir"] = str(target)
        note(f"artifacts written to {target}")

    return ExpectedRangeRunResult(
        experiment_id=experiment_id,
        n_origins=int(len(origin_list)),
        n_predictions=int(len(prediction_frame)),
        n_outcomes=int(len(outcome_frame)),
        predictions=prediction_frame,
        outcomes=outcome_frame,
        joined=joined,
        validation=validation,
        manifest=manifest,
        failures=failures,
    )


def forecast_latest(
    ohlcv: pd.DataFrame,
    *,
    cfg: Optional[Config] = None,
    settings: Optional[ExpectedRangeSettings] = None,
    write_ledger: bool = True,
    write_artifacts: bool = True,
    progress: Optional[ProgressFn] = None,
) -> ExpectedRangeRunResult:
    """Issue one forecast at the newest closed candle, seeded from ledger history."""
    settings = settings or settings_from_config(cfg or load_config())
    result = run_walk_forward(
        ohlcv,
        cfg=cfg,
        settings=settings,
        origins=[len(ohlcv) - 1],
        write_ledger=write_ledger,
        write_artifacts=write_artifacts,
        seed_from_ledger=True,
        progress=progress,
    )
    # A latest-origin refresh has no newly matured outcomes.  Reporting PICP over
    # those five pending rows would fabricate 0% coverage, so replace the batch
    # validation with the matured history of the same configuration.
    if write_ledger:
        predictions = read_predictions(settings)
        outcomes = read_outcomes(settings)
        predictions = predictions.loc[
            predictions["config_hash"] == settings.config_hash()
        ].copy()
        outcomes = outcomes.loc[outcomes["prediction_id"].isin(predictions["prediction_id"])]
        joined = join_predictions_outcomes(predictions, outcomes)
        historical = build_validation_bundle(joined, settings)
        result.validation = historical
        result.manifest["validation_source"] = "full_ledger_same_config"
        result.manifest["n_batch_outcomes"] = int(result.n_outcomes)
        result.manifest["validation"] = historical["summary"]
    return result
