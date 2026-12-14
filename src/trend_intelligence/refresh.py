"""Predict-only extension of an existing trend experiment.

The problem
-----------
Trend forecasts are a batch artefact.  Every time candles are appended the page
reports that the newest ledger row is behind the last candle, even though nothing
is wrong with the models.  Refitting the whole walk-forward takes minutes and is
usually unnecessary: the last segment's parameters remain valid for bars that
arrived after the run.

What a refresh does
-------------------
1. Loads the saved bundle for one experiment (see :mod:`bundle`).
2. Rebuilds indicators, labels and features on the same window plus new bars.
3. Advances the causal HMM filter with the same frozen fit index.
4. Scores only origins **strictly after** the last ledger origin.
5. Appends those predictions, then attaches outcomes for every prediction of the
   experiment that has now matured and has no outcome yet.

What it deliberately refuses to do
----------------------------------
* Refit any model, recalibrate a threshold, or change an existing row.
* Score a bar that precedes the last ledger origin.
* Pretend a bundle from a different data window is usable; the window start must
  still be present so positional target alignment stays exact.

Predictions appended this way are still out-of-sample with respect to the fitted
parameters (the fit ended before them), but they are an *extension*, not a replay
of the original evaluation schedule.  The ledger records the same ``refit_index``
and ``refit_timestamp``, so the provenance is exact.  The refresh log records what
was appended and when.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from ..config import Config, load_config
from . import ledger
from .artifacts import experiment_dir
from .bundle import frame_fingerprint, load_bundle
from .config import TrendSettings, settings_from_config
from .features import build_feature_matrix
from .indicators import compute_indicators
from .walk_forward import (
    _outcome_payload,
    _prediction_payload,
    _state_and_targets,
    _validate_ohlcv,
)

LOGGER = logging.getLogger(__name__)


class TrendRefreshError(RuntimeError):
    """The ledger cannot be extended safely (data, bundle or alignment problem)."""


@dataclass
class TrendRefreshResult:
    experiment_id: str
    data_start: str
    last_candle: str
    previous_origin: str
    latest_origin: Optional[str]
    new_origins: int
    new_predictions: int
    new_outcomes: int
    models: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    ledger: Dict[str, Any] = field(default_factory=dict)
    note: str = ""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _progress(callback: Optional[Callable[[str], None]], message: str) -> None:
    LOGGER.info(message)
    if callback is not None:
        callback(message)


def _feature_hash(settings: TrendSettings) -> str:
    """Hash only the settings that change the feature/target definitions.

    Walk-forward cadence and the enabled-model list are deliberately excluded:
    a refresh reuses the stored fitted objects, so those differences are
    harmless and would otherwise warn on every CLI-produced experiment.
    """
    payload = {
        "symbol": settings.symbol,
        "timeframe": settings.timeframe,
        "bar_minutes": settings.bar_minutes,
        "horizons": [[h.label, h.bars] for h in settings.horizons],
        "primary_horizon": settings.primary_horizon,
        "indicators": settings.indicators,
        "score": settings.score,
        "classification": settings.classification,
        "targets": settings.targets,
        "regime": settings.regime,
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _record_refresh(
    settings: TrendSettings, experiment_id: str, entry: Dict[str, Any]
) -> Optional[Path]:
    """Append the refresh to a JSON list beside the experiment artefacts."""
    directory = experiment_dir(settings, experiment_id)
    if not directory.exists():
        return None
    path = directory / "refresh_log.json"
    history: List[Dict[str, Any]] = []
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                history = loaded
        except (OSError, json.JSONDecodeError):
            history = []
    history.append(entry)
    path.write_text(json.dumps(history, indent=2, default=str), encoding="utf-8")
    return path


def refresh_predictions(
    ohlcv: pd.DataFrame,
    *,
    cfg: Optional[Config] = None,
    settings: Optional[TrendSettings] = None,
    experiment_id: Optional[str] = None,
    write_ledger: bool = True,
    progress: Optional[Callable[[str], None]] = None,
) -> TrendRefreshResult:
    """Extend one experiment's ledger with forecasts for newly arrived bars."""
    current_settings = settings or settings_from_config(cfg or load_config())
    blob = load_bundle(current_settings, experiment_id)
    run_settings: TrendSettings = blob["settings"]
    # Paths are deployment concerns and may legitimately differ from the run
    # (for example ``QUANTNET_TREND_DIR``).  Model and feature parameters must
    # stay exactly as they were fitted, so those come from the bundle.
    run_settings.artifacts_dir = current_settings.artifacts_dir
    run_cfg = Config(blob.get("config") or {})

    experiment_id = str(blob["experiment_id"])
    warnings: List[str] = []
    if _feature_hash(current_settings) != _feature_hash(run_settings):
        warnings.append(
            "the trend feature/score configuration changed since this experiment was "
            "fitted; the refresh used the stored run settings so the feature matrix still "
            "matches the model. Run a fresh walk-forward if you want the new settings"
        )

    data_start = pd.Timestamp(blob["data_start"])
    frame = ohlcv.loc[ohlcv.index >= data_start].copy()
    if frame.empty:
        raise TrendRefreshError(
            f"the loaded data ends before this experiment's window start ({data_start}); "
            "load the full candle history"
        )
    if frame.index[0] != data_start:
        raise TrendRefreshError(
            "the experiment window starts at "
            f"{data_start}, but the loaded data starts at {frame.index[0]}. Positional "
            "target alignment would be wrong; run a fresh walk-forward instead"
        )
    _validate_ohlcv(frame, run_settings)

    # Appending candles leaves the overlapping rows byte-for-byte identical.  If
    # they differ, this is a different dataset (or a revised history) and mixing
    # the two would produce a forecast that cannot be traced to one source.
    expected_fingerprint = blob.get("data_fingerprint")
    if expected_fingerprint:
        overlap = frame.loc[frame.index <= pd.Timestamp(blob["data_end"])]
        actual_fingerprint = frame_fingerprint(overlap)
        if actual_fingerprint != expected_fingerprint:
            raise TrendRefreshError(
                "the loaded candles no longer match the rows this experiment was "
                f"fitted on (expected {expected_fingerprint}, got {actual_fingerprint}). "
                "The file was edited or replaced; run a fresh walk-forward instead of "
                "mixing datasets"
            )

    predictions = ledger.read_predictions(run_settings)
    scope = predictions.loc[predictions["experiment_id"] == experiment_id].copy()
    if scope.empty:
        raise TrendRefreshError(
            f"the ledger has no rows for experiment {experiment_id!r}; run a walk-forward first"
        )
    last_timestamp = pd.to_datetime(scope["timestamp"], utc=True).max()
    index = frame.index
    last_position = int(index.get_indexer([last_timestamp])[0])
    if last_position < 0:
        raise TrendRefreshError(
            f"the last ledger origin ({last_timestamp}) is not present in the loaded data"
        )
    if last_position > 0 and index[-1] < last_timestamp:
        raise TrendRefreshError(
            "the loaded data ends before the last ledger origin; refusing to extend backwards"
        )

    forecast_every = max(1, int(blob["forecast_every"]))
    initial_train = int(blob["initial_train"])
    positions = np.arange(last_position + 1, len(index), dtype="int64")
    positions = positions[(positions - initial_train) % forecast_every == 0]

    previous_origin = str(last_timestamp)
    last_candle = str(index[-1])
    if positions.size == 0:
        result = TrendRefreshResult(
            experiment_id=experiment_id,
            data_start=str(data_start),
            last_candle=last_candle,
            previous_origin=previous_origin,
            latest_origin=None,
            new_origins=0,
            new_predictions=0,
            new_outcomes=0,
            warnings=warnings,
            note="the ledger already reaches the last candle; nothing to append",
        )
        if write_ledger:
            _record_refresh(
                run_settings,
                experiment_id,
                {
                    "refreshed_at": _utc_now(),
                    "mode": "predict_only",
                    "data_end": last_candle,
                    "previous_origin": previous_origin,
                    "new_origins": 0,
                    "new_predictions": 0,
                    "new_outcomes": 0,
                    "note": result.note,
                },
            )
        return result

    _progress(
        progress,
        f"scoring {positions.size:,} new origins after {last_timestamp} "
        f"with the saved model from {blob['last_fit_timestamp']}",
    )

    indicators = compute_indicators(frame, run_settings)
    close = frame["close"].astype("float64")
    atr = indicators.frame["atr"]
    thresholds = [float(value) for value in blob["thresholds"]]
    state, targets = _state_and_targets(indicators.frame, close, atr, thresholds, run_settings)

    regime_context = None
    regime_info = dict(blob.get("regime") or {})
    if bool(regime_info.get("enabled")):
        try:
            from .regime import TrendRegimeProvider

            provider = TrendRegimeProvider(run_cfg, run_settings)
            provider.prepare(frame)
            _progress(
                progress,
                f"advancing the frozen causal HMM fit from "
                f"{regime_info.get('last_fit_timestamp')}",
            )
            provider.fit_at(int(regime_info["last_fit_index"]))
            regime_context = provider.context()
        except Exception as exc:  # noqa: BLE001 - models needing it are skipped below
            warnings.append(
                f"HMM context could not be rebuilt ({type(exc).__name__}: {exc})"
            )
            regime_context = None

    features = build_feature_matrix(
        indicators.frame, state, close, run_settings, regime=regime_context
    )
    horizons = [h.bars for h in run_settings.horizons]
    created_at = _utc_now()

    rows: List[Dict[str, Any]] = []
    models_used: List[str] = []
    failures: List[str] = []
    for model_id in list(blob.get("active_models") or []):
        model = (blob.get("models") or {}).get(model_id)
        if model is None:
            failures.append(f"{model_id}: no fitted object in the bundle")
            continue
        if getattr(model, "requires_regime", False) and regime_context is None:
            failures.append(f"{model_id}: requires HMM features but the context is unavailable")
            continue
        try:
            frame_predictions = model.predict(
                features, state, positions, horizons, regime_context
            )
        except Exception as exc:  # noqa: BLE001 - isolate one model
            failures.append(f"{model_id}: {type(exc).__name__}: {exc}")
            continue
        if frame_predictions is None or frame_predictions.empty:
            failures.append(f"{model_id}: returned no prediction rows")
            continue
        rows.extend(
            _prediction_payload(
                frame_predictions,
                index=index,
                close=close,
                state=state,
                regime_context=regime_context,
                model_id=model_id,
                model_version=model.version,
                feature_set=model.feature_set,
                experiment_id=experiment_id,
                config_hash=str(blob["config_hash"]),
                fit_origin=int(blob["last_fit_origin"]),
                report=model.report,
                report_for=model.report_for,
                settings=run_settings,
                created_at=created_at,
            )
        )
        models_used.append(model_id)

    if not rows:
        detail = "; ".join(failures) if failures else "no model produced rows"
        raise TrendRefreshError(f"refresh generated no predictions: {detail}")
    warnings.extend(failures)

    prediction_info: Dict[str, Any] = {"written": 0, "total": int(len(predictions))}
    if write_ledger:
        _progress(progress, f"appending {len(rows):,} immutable prediction rows")
        prediction_info = ledger.append_predictions(rows, run_settings)

    # Attach outcomes for every prediction of this experiment that is now mature
    # and still missing one.  This includes rows from the original run that were
    # too young when it finished, not just the rows added above.
    all_predictions = ledger.read_predictions(run_settings)
    all_predictions = all_predictions.loc[
        all_predictions["experiment_id"] == experiment_id
    ].copy()
    existing_outcomes = ledger.read_outcomes(run_settings)
    existing_outcomes = existing_outcomes.loc[
        existing_outcomes["experiment_id"] == experiment_id
    ]
    known = set(existing_outcomes["prediction_id"]) if not existing_outcomes.empty else set()
    pending = all_predictions.loc[~all_predictions["prediction_id"].isin(known)].copy()
    outcome_info: Dict[str, Any] = {"written": 0, "total": int(len(existing_outcomes))}
    new_outcomes = pd.DataFrame()
    if not pending.empty:
        aligned = index.get_indexer(pd.to_datetime(pending["timestamp"], utc=True))
        keep = aligned >= 0
        pending = pending.loc[keep].copy()
        pending["origin_index"] = aligned[keep]
        new_outcomes = _outcome_payload(
            pending, targets, close, index, run_settings
        )
        if write_ledger and not new_outcomes.empty:
            _progress(progress, f"attaching {len(new_outcomes):,} newly matured outcomes")
            outcome_info = ledger.append_outcomes(new_outcomes, run_settings)

    latest_origin = str(
        pd.to_datetime(all_predictions["timestamp"], utc=True).max()
    )
    result = TrendRefreshResult(
        experiment_id=experiment_id,
        data_start=str(data_start),
        last_candle=last_candle,
        previous_origin=previous_origin,
        latest_origin=latest_origin,
        new_origins=int(positions.size),
        new_predictions=int(prediction_info.get("written", 0)),
        new_outcomes=int(outcome_info.get("written", 0)),
        models=models_used,
        warnings=warnings,
        ledger={"predictions": prediction_info, "outcomes": outcome_info},
        note=(
            "extended with the previously fitted models; no refit and no threshold "
            "recalibration"
        ),
    )
    if write_ledger:
        _record_refresh(
            run_settings,
            experiment_id,
            {
                "refreshed_at": _utc_now(),
                "mode": "predict_only",
                "data_end": last_candle,
                "previous_origin": previous_origin,
                "latest_origin": latest_origin,
                "new_origins": result.new_origins,
                "new_predictions": result.new_predictions,
                "new_outcomes": result.new_outcomes,
                "models": models_used,
                "warnings": warnings,
                "note": result.note,
            },
        )
    return result
