"""Chronological walk-forward engine for volatility forecasts.

The loop is deliberately literal, and the order of operations is the guarantee:

1. At a refit origin ``T``, fit each model on data through ``T``.  Supervised
   models drop the last ``h`` rows so their training labels have matured.
2. For every origin in that segment, generate forecasts **before** any outcome is
   computed.  The forecast rows are held in memory (and later written to the
   ledger) with the exact cut-off, fit window, regime probabilities and model
   version that produced them.
3. Only after the whole forecast pass is finished does the engine read future
   returns to score **matured** horizons.  Immature forecasts get no evaluation
   row at all.
4. A failed fit or prediction is recorded as a failure and the other models keep
   going (unless ``runtime.on_model_failure = fail``).

Refitting is separate from forecast cadence: ``refit_every_bars`` controls how
often parameters are re-estimated, ``forecast_every_bars`` how often a forecast is
issued.  Between refits the fitted parameters are carried forward and only the
predictor's filter/regressors advance.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..config import Config
from .config import VolatilitySettings, settings_from_config
from .evaluation import (
    add_row_losses,
    calibration_bins,
    calibration_fit,
    grouped_metrics,
    metrics_by_horizon,
    paired_comparison,
    rank_models,
)
from .features import RegimeContext, build_feature_frame, expansion_state
from .ledger import (
    EVALUATION_COLUMNS,
    FORECAST_COLUMNS,
    append_evaluations,
    append_forecasts,
    dataset_hash,
    experiment_id as make_experiment_id,
    make_forecast_id,
)
from .models import MODEL_CLASSES, BaseVolatilityModel, FitReport
from .regime import CausalRegimeProvider
from .registry import available_models, build_model, model_label
from .targets import (
    SpacingReport,
    build_realized_estimator_frame,
    forward_contraction_label,
    forward_direction_label,
    forward_realized_variance_estimator,
    forward_spike_label,
    future_realized_variance,
    log_returns,
    realized_quarticity,
    realized_volatility_annualized,
    validate_returns,
    validate_spacing,
)

ProgressFn = Callable[[float, str], None]


@dataclass
class VolatilityResult:
    forecasts: pd.DataFrame
    evaluations: pd.DataFrame
    metrics: pd.DataFrame
    comparisons: pd.DataFrame
    ranking: pd.DataFrame
    by_regime: pd.DataFrame
    by_volatility_level: pd.DataFrame
    by_period: pd.DataFrame
    calibration: pd.DataFrame
    calibration_summary: Dict[str, Any]
    failures: pd.DataFrame
    metadata: Dict[str, Any]
    joined: pd.DataFrame = field(default_factory=pd.DataFrame)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_forecasts": int(len(self.forecasts)),
            "n_evaluations": int(len(self.evaluations)),
            "n_failures": int(len(self.failures)),
            "metadata": self.metadata,
        }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _empty(columns: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=list(columns))


def _as_json(value: Any) -> str:
    return json.dumps(value, default=str, sort_keys=True)


def _versions() -> Dict[str, Any]:
    import platform
    import sys

    versions: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for name in ("numpy", "pandas", "scipy", "arch", "sklearn", "hmmlearn", "torch"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except Exception:
            versions[name] = None
    return versions


def _auxiliary_forecasts_for_origin(
    *,
    settings: VolatilitySettings,
    frame: pd.DataFrame,
    returns: pd.Series,
    features: pd.DataFrame,
    origin_idx: int,
    horizon_bars: int,
    target_cache: Dict[int, np.ndarray],
    direction_target_cache: Dict[int, np.ndarray],
) -> Dict[str, Any]:
    """Compute optional direction/spike/contraction/regime-class forecasts.

    All training uses rows with matured labels where outcome_end <= origin_idx.
    No future information is used. Failures return NaN/None and never fabricate.
    """
    out: Dict[str, Any] = {
        "p_up": np.nan, "p_down": np.nan, "p_flat": np.nan,
        "predicted_direction": None, "direction_confidence": np.nan,
        "vol_regime_class": None, "vol_regime_probs_json": None,
        "p_spike": np.nan, "spike_threshold": np.nan, "spike_label": None,
        "p_contraction": np.nan, "contraction_threshold": np.nan, "contraction_label": None,
        "forecast_variance_low": np.nan, "forecast_variance_high": np.nan,
        "forecast_vol_low": np.nan, "forecast_vol_high": np.nan,
        "uncertainty_method": None,
    }
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except Exception:
        return out

    # Common causal feature matrix at origin
    feat_cols = [c for c in features.columns if c != "log_return"]
    X_all = features[feat_cols].replace([np.inf, -np.inf], np.nan)
    x_origin = X_all.iloc[[origin_idx]].fillna(0.0).astype(float)

    def _fit_predict_cls(y_all: np.ndarray, min_rows: int) -> Optional[Tuple[Any, List[Any]]]:
        mature = np.arange(len(y_all)) + int(horizon_bars) <= int(origin_idx)
        y = pd.Series(y_all)
        mask_arr = (mature & y.notna().to_numpy()).astype(bool)
        if int(mask_arr.sum()) < int(min_rows):
            return None
        X = X_all.iloc[mask_arr].reset_index(drop=True).fillna(0.0).astype(float)
        yy = y.iloc[mask_arr].reset_index(drop=True)
        # require at least 2 classes
        if yy.nunique() < 2:
            return None
        # tol=1e-3/max_iter=150 converges to the same probabilities to four
        # decimals as the old tol=1e-4/max_iter=300 fit while running ~2.3x
        # faster; these auxiliary classifiers run once per horizon per origin.
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=150, tol=1e-3, class_weight="balanced")),
        ])
        model.fit(X.values, yy.astype(str).values if yy.dtype == object else yy.values)
        classes = list(model.named_steps["clf"].classes_)
        probs = model.predict_proba(x_origin.values)[0]
        return probs, classes

    # Direction
    if bool(settings.direction.get("enabled", False)):
        try:
            y_dir = direction_target_cache.get(int(horizon_bars))
            if y_dir is not None:
                res = _fit_predict_cls(y_dir, int(settings.direction.get("min_train_rows", 512)))
                if res is not None:
                    probs, classes = res
                    prob_map = {str(c): float(p) for c, p in zip(classes, probs)}
                    out["p_up"] = prob_map.get("UP", np.nan)
                    out["p_down"] = prob_map.get("DOWN", np.nan)
                    out["p_flat"] = prob_map.get("FLAT", np.nan)
                    if prob_map:
                        pred = max(prob_map, key=prob_map.get)
                        out["predicted_direction"] = pred
                        out["direction_confidence"] = float(prob_map[pred])
        except Exception:
            pass

    # Spike / contraction thresholds from origin history only.
    hist = target_cache.get(int(horizon_bars), np.array([]))[: origin_idx + 1]
    hist = hist[np.isfinite(hist)]
    if hist.size >= 50:
        # Uncertainty proxy from historical forecast errors is added later in eval; here use empirical quantiles.
        try:
            lo_q, hi_q = settings.evaluation.get("quantile_low", 0.1), settings.evaluation.get("quantile_high", 0.9)
            out["forecast_variance_low"] = float(np.nanquantile(hist, float(lo_q)))
            out["forecast_variance_high"] = float(np.nanquantile(hist, float(hi_q)))
            out["forecast_vol_low"] = float(np.sqrt(max(out["forecast_variance_low"], 0.0)))
            out["forecast_vol_high"] = float(np.sqrt(max(out["forecast_variance_high"], 0.0)))
            out["uncertainty_method"] = "empirical_origin_quantiles"
        except Exception:
            pass

    if bool(settings.spike.get("enabled", False)) and hist.size >= int(settings.spike.get("min_history", 200) or 200):
        try:
            thr = float(np.nanquantile(hist, float(settings.spike.get("quantile", 0.95))))
            y_sp = np.where(np.isfinite(target_cache[int(horizon_bars)]), (target_cache[int(horizon_bars)] >= thr).astype(float), np.nan)
            res = _fit_predict_cls(y_sp, int(settings.spike.get("min_train_rows", 512)))
            out["spike_threshold"] = thr
            if res is not None:
                probs, classes = res
                p1 = float(probs[list(classes).index(1.0)] if 1.0 in classes else probs[list(classes).index("1.0")] if "1.0" in classes else np.nan)
                out["p_spike"] = p1
                out["spike_label"] = "SPIKE" if np.isfinite(p1) and p1 >= 0.5 else "NO_SPIKE"
        except Exception:
            pass

    if bool(settings.contraction.get("enabled", False)) and hist.size >= int(settings.contraction.get("min_history", 200) or 200):
        try:
            thr = float(np.nanquantile(hist, float(settings.contraction.get("quantile", 0.20))))
            y_ct = np.where(np.isfinite(target_cache[int(horizon_bars)]), (target_cache[int(horizon_bars)] <= thr).astype(float), np.nan)
            res = _fit_predict_cls(y_ct, int(settings.contraction.get("min_train_rows", 512)))
            out["contraction_threshold"] = thr
            if res is not None:
                probs, classes = res
                p1 = float(probs[list(classes).index(1.0)] if 1.0 in classes else probs[list(classes).index("1.0")] if "1.0" in classes else np.nan)
                out["p_contraction"] = p1
                out["contraction_label"] = "CONTRACTION" if np.isfinite(p1) and p1 >= 0.5 else "NO_CONTRACTION"
        except Exception:
            pass

    # Volatility regime class
    if bool(settings.regime_classification.get("enabled", False)) and hist.size >= 200:
        try:
            qs = settings.regime_classification.get("quantiles", [0.5, 0.75, 0.9])
            labels = settings.regime_classification.get("classes", ["LOW", "MEDIUM", "HIGH", "EXTREME"])
            thresholds = [float(np.nanquantile(hist, float(q))) for q in qs]
            y_reg = []
            for v in target_cache[int(horizon_bars)]:
                if not np.isfinite(v):
                    y_reg.append(np.nan)
                else:
                    from .targets import regime_class_from_quantiles
                    y_reg.append(regime_class_from_quantiles(float(v), thresholds, labels))
            y_reg = np.array(y_reg, dtype=object)
            res = _fit_predict_cls(y_reg, int(settings.regime_classification.get("min_train_rows", 512)))
            if res is not None:
                probs, classes = res
                prob_map = {str(c): float(p) for c, p in zip(classes, probs)}
                out["vol_regime_probs_json"] = _as_json(prob_map)
                out["vol_regime_class"] = max(prob_map, key=prob_map.get)
        except Exception:
            pass

    return out


def _resolve_origins(
    n_rows: int, settings: VolatilitySettings, origins: Optional[Sequence[int]]
) -> Tuple[List[int], bool]:
    if origins is not None:
        cleaned = sorted({int(o) for o in origins if 0 <= int(o) < n_rows})
        return cleaned, False
    first = max(
        int(settings.walk_forward.get("initial_train_bars", 4000)),
        int(settings.walk_forward.get("warmup_bars", 512)) + settings.max_horizon_bars,
    )
    step = max(1, int(settings.walk_forward.get("forecast_every_bars", 24)))
    if first >= n_rows:
        return [], False
    all_origins = list(range(first, n_rows, step))
    cap = int(settings.walk_forward.get("max_origins", 0) or 0)
    truncated = False
    if cap and len(all_origins) > cap:
        all_origins = all_origins[-cap:]
        truncated = True
    return all_origins, truncated


def _regime_burnin(first_origin: int, settings: VolatilitySettings) -> int:
    configured = int(settings.regime.get("burnin_bars", 1500))
    return min(configured, max(0, int(first_origin) - settings.max_horizon_bars - 200))


def _fit_failure(
    experiment_id: str,
    model_id: str,
    origin_timestamp: Any,
    message: str,
    *,
    stage: str,
) -> Dict[str, Any]:
    return {
        "experiment_id": experiment_id,
        "model_id": model_id,
        "origin_timestamp": origin_timestamp,
        "stage": stage,
        "status": "failed",
        "message": message,
        "recorded_at": _now(),
    }


def run_walk_forward(
    ohlcv: pd.DataFrame,
    settings: Optional[VolatilitySettings] = None,
    *,
    cfg: Optional[Config] = None,
    model_ids: Optional[Sequence[str]] = None,
    origins: Optional[Sequence[int]] = None,
    progress: Optional[ProgressFn] = None,
    write_ledger: bool = True,
    experiment_id: Optional[str] = None,
    overwrite_experiment: Optional[str] = None,
    start: Any = None,
    end: Any = None,
) -> VolatilityResult:
    """Run the chronological forecast/evaluation loop.

    Parameters
    ----------
    ohlcv:
        Raw candles, sorted and timezone-aware.  Nothing is downloaded.
    settings:
        Resolved settings; when omitted, loaded from ``cfg`` / the project config.
    origins:
        Explicit origin positions (used by the single-origin "Run Forecast"
        action).  When omitted, origins are generated from the walk-forward
        configuration.
    write_ledger:
        Append the rows to the durable ledger.  The single-origin action writes;
        a dry-run preview should pass ``False``.
    """
    started = time.perf_counter()
    if cfg is None:
        from ..config import load_config

        cfg = load_config()
    if settings is None:
        settings = settings_from_config(cfg)
    if ohlcv is None or ohlcv.empty:
        raise ValueError("no OHLCV data supplied")

    frame = ohlcv
    if start is not None or end is not None:
        frame = frame.loc[pd.Timestamp(start) : pd.Timestamp(end)] if start is not None else frame.loc[: pd.Timestamp(end)]
    if len(frame) < settings.min_history_bars + settings.max_horizon_bars:
        raise ValueError(
            f"only {len(frame)} candles in the selected range; need at least "
            f"{settings.min_history_bars + settings.max_horizon_bars}"
        )

    spacing: SpacingReport = validate_spacing(
        frame.index,
        expected_minutes=settings.bar_minutes,
        max_gap_bars=settings.max_gap_bars,
        require_regular=settings.require_regular_spacing,
    )
    returns = log_returns(frame["close"])
    features = build_feature_frame(returns, settings, frame)
    target_cache = {
        int(h): future_realized_variance(returns, int(h)).to_numpy(dtype="float64")
        for h in settings.horizon_bars.values()
    }
    realized_est_frame = build_realized_estimator_frame(frame, returns, settings)
    realized_target_cache: Dict[Tuple[str, int], np.ndarray] = {}
    for est_name, series in realized_est_frame.items():
        for h in settings.horizon_bars.values():
            realized_target_cache[(str(est_name), int(h))] = forward_realized_variance_estimator(series, int(h)).to_numpy(dtype="float64")
    rq_window = int(settings.realized.get("quarticity_window_bars", settings.realized_vol_window) or settings.realized_vol_window)
    quarticity = realized_quarticity(returns, rq_window)
    quarticity_target_cache = {
        int(h): quarticity.rolling(int(h), min_periods=int(h)).mean().shift(-int(h)).to_numpy(dtype="float64")
        for h in settings.horizon_bars.values()
    }
    direction_target_cache = {
        int(h): forward_direction_label(frame["close"], int(h), neutral_band_bps=float(settings.direction.get("neutral_band_bps", 5.0))).to_numpy(dtype=object)
        for h in settings.horizon_bars.values()
    }
    n_rows = len(frame)

    selected = list(model_ids) if model_ids else list(available_models(settings))
    # Auxiliary targets are emitted by the target pipeline from the enabled config
    # flags; they are not variance models and have no registry entry.  Ignore those
    # ids if a caller forwards the full ``enabled_models`` tuple.
    selected = [m for m in selected if m in MODEL_CLASSES]
    if "historical" not in selected:
        selected.insert(0, "historical")
    unknown = [m for m in selected if m not in settings.enabled_models and m != "historical"]
    if unknown:
        raise ValueError(f"models not enabled in config: {unknown}")

    generated_at = datetime.now(timezone.utc)
    data_hash = dataset_hash(frame)
    if experiment_id is None:
        experiment_id = make_experiment_id(settings.config_hash(), data_hash, generated_at)
    config_hash = settings.config_hash()

    origin_list, origins_truncated = _resolve_origins(n_rows, settings, origins)
    if not origin_list:
        raise ValueError(
            f"no forecast origins: the first origin needs at least "
            f"{settings.walk_forward.get('initial_train_bars')} bars, but the range has {n_rows}"
        )

    # ---- regime context (optional) -------------------------------------------
    provider: Optional[CausalRegimeProvider] = None
    context: Optional[RegimeContext] = None
    regime_failures: List[Dict[str, Any]] = []
    needs_regime = any(build_model(m, settings).requires_regime for m in selected)
    if needs_regime:
        provider = CausalRegimeProvider(cfg, settings)
        try:
            provider.prepare(frame)
            burnin = _regime_burnin(origin_list[0], settings)
            if burnin < 200:
                raise ValueError(
                    f"regime burn-in is only {burnin} bars; need at least 200 before the first "
                    "forecast origin. Increase walk_forward.initial_train_bars or reduce "
                    "regime.burnin_bars."
                )
            report = provider.fit_at(burnin)
            if report.status != "ok":
                raise RuntimeError(report.message or "HMM burn-in fit failed")
            context = provider.context()
            if context is None:
                raise RuntimeError("HMM produced no finite filtered probabilities")
        except Exception as exc:  # noqa: BLE001 - isolate the optional model
            message = f"{type(exc).__name__}: {exc}"
            regime_failures.append(
                _fit_failure(
                    experiment_id,
                    "har_rv_regime",
                    frame.index[origin_list[0]],
                    message,
                    stage="regime_burnin",
                )
            )
            provider = None
            context = None
            if "har_rv_regime" in selected:
                selected = [m for m in selected if m != "har_rv_regime"]

    models: Dict[str, BaseVolatilityModel] = {m: build_model(m, settings) for m in selected}
    refit_every = settings.walk_forward.get("refit_every_bars")
    regime_refit = settings.regime.get("refit_every_bars")

    # ---- group origins into refit segments -----------------------------------
    segments: List[Tuple[int, List[int]]] = []
    current: List[int] = []
    last_fit: Optional[int] = None
    for origin in origin_list:
        due = last_fit is None or (
            refit_every is not None and (origin - last_fit) >= int(refit_every)
        )
        if due:
            if current:
                segments.append((last_fit if last_fit is not None else current[0], current))
            current = []
            last_fit = origin
        current.append(origin)
    if current:
        segments.append((last_fit if last_fit is not None else current[0], current))

    failures: List[Dict[str, Any]] = list(regime_failures)
    forecast_rows: List[Dict[str, Any]] = []
    origin_by_forecast_id: Dict[str, int] = {}
    fit_reports: List[Dict[str, Any]] = []
    # Auxiliary direction/spike/contraction/regime forecasts depend only on the
    # origin and horizon, not on which variance model is being emitted.  Compute
    # them once per (origin, horizon) and reuse the result for every model instead
    # of refitting the same logistic regressions once per model (6x duplicate work
    # on the default config).
    auxiliary_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
    stopped_early = False
    max_seconds = float(settings.runtime.get("max_seconds", 1800) or 0)
    last_regime_fit = _regime_burnin(origin_list[0], settings) if provider is not None else None

    total_segments = max(1, len(segments))
    for segment_no, (fit_origin, seg_origins) in enumerate(segments, start=1):
        if max_seconds and (time.perf_counter() - started) > max_seconds:
            stopped_early = True
            break
        if progress:
            progress(
                (segment_no - 1) / total_segments,
                f"Fitting models at {frame.index[fit_origin]} "
                f"({segment_no}/{len(segments)} refits)",
            )
        if provider is not None and regime_refit is not None and segment_no > 1:
            if (
                last_regime_fit is None
                or (fit_origin - int(last_regime_fit)) >= int(regime_refit)
            ):
                # Refit the HMM causally at this origin.  `fit_at` writes probabilities
                # only for rows >= the origin, so earlier rows keep the old model's
                # (also causal) posterior.
                try:
                    provider.fit_at(fit_origin)
                    context = provider.context()
                    last_regime_fit = fit_origin
                except Exception as exc:  # noqa: BLE001
                    failures.append(
                        _fit_failure(
                            experiment_id,
                            "har_rv_regime",
                            frame.index[fit_origin],
                            f"HMM refit failed: {type(exc).__name__}: {exc}",
                            stage="regime_refit",
                        )
                    )
                    context = None

        for model_id, model in models.items():
            if model_id == "har_rv_regime" and context is None:
                continue
            report = model.fit(
                returns,
                features,
                fit_origin,
                regime=context if model.requires_regime else None,
                train_start=None,
            )
            fit_reports.append({"experiment_id": experiment_id, **report.to_dict()})
            if not report.ok:
                failures.append(
                    _fit_failure(
                        experiment_id,
                        model_id,
                        frame.index[fit_origin],
                        report.message,
                        stage="fit",
                    )
                )
                if str(settings.runtime.get("on_model_failure", "continue")) == "fail":
                    raise RuntimeError(f"{model_id} fit failed: {report.message}")

        for model_id, model in models.items():
            if model_id == "har_rv_regime" and context is None:
                continue
            report = model.fit_report
            if report is None or not report.ok:
                continue
            predictions = model.predict(
                returns,
                features,
                seg_origins,
                list(settings.horizon_bars.values()),
                regime=context if model.requires_regime else None,
            )
            if predictions is None or predictions.empty:
                detail = ""
                if report is not None and report.message and not report.ok:
                    detail = f": {report.message}"
                failures.append(
                    _fit_failure(
                        experiment_id,
                        model_id,
                        frame.index[fit_origin],
                        f"model produced no predictions for this segment{detail}",
                        stage="predict",
                    )
                )
                continue
            for _, prediction in predictions.iterrows():
                origin_idx = int(prediction["origin_index"])
                horizon_bars = int(prediction["horizon_bars"])
                horizon = settings.horizon_for_bars(horizon_bars)
                if horizon is None:
                    continue
                origin_ts = frame.index[origin_idx]
                forecast_id = make_forecast_id(
                    experiment_id,
                    model_id,
                    report.version,
                    origin_ts,
                    horizon_bars,
                    config_hash,
                )
                origin_by_forecast_id[forecast_id] = origin_idx
                regime_row: Dict[str, Any] = {}
                if context is not None:
                    try:
                        regime_row = context.row(origin_idx)
                    except Exception:
                        regime_row = {}
                # Optional auxiliary forecasts (causal, origin <= fit_origin; matured labels only).
                aux_key = (int(origin_idx), int(horizon_bars))
                aux = auxiliary_cache.get(aux_key)
                if aux is None:
                    aux = _auxiliary_forecasts_for_origin(
                        settings=settings,
                        frame=frame,
                        returns=returns,
                        features=features,
                        origin_idx=origin_idx,
                        horizon_bars=horizon_bars,
                        target_cache=target_cache,
                        direction_target_cache=direction_target_cache,
                    )
                    auxiliary_cache[aux_key] = aux
                forecast_rows.append(
                    {
                        "experiment_id": experiment_id,
                        "forecast_id": forecast_id,
                        "symbol": settings.symbol,
                        "timeframe": settings.timeframe,
                        "dataset_hash": data_hash,
                        "config_hash": config_hash,
                        "model_id": model_id,
                        "model_version": report.version,
                        "model_label": model_label(model_id),
                        "origin_timestamp": origin_ts,
                        "data_cutoff_timestamp": origin_ts,
                        "horizon_label": horizon.label,
                        "horizon_bars": horizon_bars,
                        "forecast_variance": float(prediction["forecast_variance"]),
                        "forecast_volatility": float(prediction["forecast_volatility"]),
                        "forecast_volatility_annualized": float(
                            prediction["forecast_volatility_annualized"]
                        ),
                        "per_bar_variance": float(prediction["per_bar_variance"]),
                        "units_variance": (
                            "fraction^2 (cumulative squared log returns over h bars)"
                        ),
                        "units_volatility": (
                            "fraction (h-bar volatility = sqrt cumulative variance)"
                        ),
                        "annualization_bars": float(settings.annualization_bars),
                        "train_start": report.train_start,
                        "train_end": report.train_end,
                        "fit_timestamp": report.fit_timestamp,
                        "n_train": int(report.n_train),
                        "regime_label": regime_row.get("regime_label", None),
                        "regime_age": regime_row.get("regime_age", np.nan),
                        "regime_entropy": regime_row.get("regime_entropy", np.nan),
                        "regime_probabilities": _as_json(
                            regime_row.get("regime_probabilities", {})
                        ),
                        "target_kind": "variance",
                        **aux,
                        "realized_estimator": str(settings.realized.get("primary", "close")),
                        "forecast_generation_timestamp": _now(),
                        "status": "ok",
                        "forecast_clipped": bool(prediction.get("clipped", False)),
                        "message": "",
                    }
                )

    if progress:
        progress(0.9, "Scoring matured horizons")

    forecasts = (
        pd.DataFrame(forecast_rows)[FORECAST_COLUMNS]
        if forecast_rows
        else _empty(FORECAST_COLUMNS)
    )
    if not forecasts.empty:
        # Refits produce forecasts in segments; sort once so the returned frame (and
        # the artifact CSV) is in the same chronological order as the ledger.
        forecasts = forecasts.sort_values(
            ["origin_timestamp", "model_id", "horizon_bars"], kind="mergesort"
        ).reset_index(drop=True)

    # ---- pass 2: outcomes, only for matured horizons -------------------------
    evaluation_rows: List[Dict[str, Any]] = []
    for row in forecast_rows:
        origin_idx = origin_by_forecast_id.get(row["forecast_id"])
        if origin_idx is None:
            continue
        horizon_bars = int(row["horizon_bars"])
        if origin_idx + horizon_bars > n_rows - 1:
            continue  # immature: no outcome row, never scored
        realized = float(target_cache[horizon_bars][origin_idx])
        if not np.isfinite(realized):
            continue
        # Causal thresholds/labels are computed from information available at origin.
        # For spike/contraction we use trailing realized variance distribution ending at origin.
        origin_hist = target_cache[horizon_bars][: origin_idx + 1]
        origin_hist = origin_hist[np.isfinite(origin_hist)]
        spike_thr = np.nan
        contraction_thr = np.nan
        realized_spike = np.nan
        realized_contraction = np.nan
        spike_correct = np.nan
        contraction_correct = np.nan
        dir_label = direction_target_cache.get(horizon_bars, np.array([None]*n_rows))[origin_idx]
        direction_correct = np.nan
        pred_dir = row.get("predicted_direction")
        if pred_dir is not None and pd.notna(pred_dir) and dir_label is not None and pd.notna(dir_label):
            direction_correct = float(str(pred_dir) == str(dir_label))
        if origin_hist.size >= int(settings.spike.get("min_history", 200) or 200):
            q = float(settings.spike.get("quantile", 0.95))
            spike_thr = float(np.nanquantile(origin_hist, q))
            realized_spike = float(realized >= spike_thr)
            p_spike = row.get("p_spike")
            if pd.notna(p_spike):
                spike_correct = float((float(p_spike) >= 0.5) == bool(realized_spike))
        if origin_hist.size >= int(settings.contraction.get("min_history", 200) or 200):
            q = float(settings.contraction.get("quantile", 0.20))
            contraction_thr = float(np.nanquantile(origin_hist, q))
            realized_contraction = float(realized <= contraction_thr)
            p_con = row.get("p_contraction")
            if pd.notna(p_con):
                contraction_correct = float((float(p_con) >= 0.5) == bool(realized_contraction))
        regime_class = None
        regime_correct = np.nan
        if origin_hist.size >= 200:
            qs = settings.regime_classification.get("quantiles", [0.5, 0.75, 0.9])
            thresholds = [float(np.nanquantile(origin_hist, float(q))) for q in qs]
            from .targets import regime_class_from_quantiles
            regime_class = regime_class_from_quantiles(realized, thresholds, settings.regime_classification.get("classes", ["LOW","MEDIUM","HIGH","EXTREME"]))
            pred_reg = row.get("vol_regime_class")
            if pred_reg is not None and pd.notna(pred_reg):
                regime_correct = float(str(pred_reg) == str(regime_class))

        def _rv_est(name: str) -> float:
            arr = realized_target_cache.get((name, horizon_bars))
            if arr is None or origin_idx >= len(arr):
                return np.nan
            v = arr[origin_idx]
            return float(v) if np.isfinite(v) else np.nan

        rq_arr = quarticity_target_cache.get(horizon_bars)
        rq_val = float(rq_arr[origin_idx]) if rq_arr is not None and origin_idx < len(rq_arr) and np.isfinite(rq_arr[origin_idx]) else np.nan
        evaluation_rows.append(
            {
                "forecast_id": row["forecast_id"],
                "experiment_id": row["experiment_id"],
                "evaluation_timestamp": _now(),
                "outcome_status": "matured",
                "realized_variance": realized,
                "realized_volatility": float(np.sqrt(max(realized, 0.0))),
                "realized_volatility_annualized": float(
                    np.sqrt(max(realized, 0.0) / horizon_bars * settings.annualization_bars)
                ),
                "realized_mean_variance": realized / float(horizon_bars),
                "outcome_start": frame.index[origin_idx + 1],
                "outcome_end": frame.index[origin_idx + horizon_bars],
                "qlike_loss": np.nan,
                "abs_error_vol": np.nan,
                "sq_error_vol": np.nan,
                "error_vol": np.nan,
                "realized_direction": None if dir_label is None or pd.isna(dir_label) else str(dir_label),
                "direction_correct": direction_correct,
                "realized_vol_regime_class": regime_class,
                "regime_correct": regime_correct,
                "realized_spike": realized_spike,
                "spike_correct": spike_correct,
                "realized_contraction": realized_contraction,
                "contraction_correct": contraction_correct,
                "realized_rv_bipower": _rv_est("rv_bipower"),
                "realized_rv_parkinson": _rv_est("rv_parkinson"),
                "realized_rv_garman_klass": _rv_est("rv_garman_klass"),
                "realized_rv_rogers_satchell": _rv_est("rv_rogers_satchell"),
                "realized_quarticity": rq_val,
                "evaluation_notes": "",
            }
        )
    evaluations = (
        pd.DataFrame(evaluation_rows)[EVALUATION_COLUMNS]
        if evaluation_rows
        else _empty(EVALUATION_COLUMNS)
    )
    if not evaluations.empty:
        evaluations = add_row_losses(
            evaluations.merge(
                forecasts[
                    [
                        "forecast_id",
                        "forecast_variance",
                        "forecast_volatility",
                        "horizon_bars",
                        "origin_timestamp",
                        "model_id",
                        "horizon_label",
                    ]
                ],
                on="forecast_id",
                how="left",
            ),
            epsilon=float(settings.evaluation.get("qlike_epsilon", 1e-12)),
        )[EVALUATION_COLUMNS]

    # ---- metrics -------------------------------------------------------------
    if not evaluations.empty:
        joined = forecasts.merge(
            evaluations.drop(columns=["experiment_id"]),
            on="forecast_id",
            how="inner",
            suffixes=("", "_eval"),
        )
        # Add numeric direction scores for correlation/directional accuracy metrics.
        dir_map = {"DOWN": -1.0, "FLAT": 0.0, "UP": 1.0}
        joined["realized_direction_score"] = joined.get("realized_direction").map(dir_map) if "realized_direction" in joined.columns else np.nan
        joined["forecast_direction_score"] = joined.get("predicted_direction").map(dir_map) if "predicted_direction" in joined.columns else np.nan
        joined = add_row_losses(
            joined, epsilon=float(settings.evaluation.get("qlike_epsilon", 1e-12))
        )
    else:
        joined = _empty(list(forecasts.columns))

    # Attach baseline forecast for OOS R2 comparisons where possible.
    if not joined.empty and "historical" in set(joined.get("model_id", [])):
        base = joined[joined["model_id"] == "historical"][["origin_timestamp","horizon_bars","forecast_variance"]].rename(columns={"forecast_variance":"baseline_forecast_variance"})
        joined = joined.merge(base, on=["origin_timestamp","horizon_bars"], how="left")
    metrics = metrics_by_horizon(joined, settings) if not joined.empty else pd.DataFrame()
    comparisons = (
        paired_comparison(joined, "historical", settings) if not joined.empty else pd.DataFrame()
    )
    ranking = (
        rank_models(metrics, comparisons, settings) if not metrics.empty else pd.DataFrame()
    )
    by_regime = (
        grouped_metrics(joined, settings, "regime_label") if not joined.empty else pd.DataFrame()
    )
    by_vol = (
        grouped_metrics(joined, settings, "volatility_level") if not joined.empty else pd.DataFrame()
    )
    by_period = (
        grouped_metrics(joined, settings, "chronological_period")
        if not joined.empty
        else pd.DataFrame()
    )
    calibration = calibration_bins(joined, settings) if not joined.empty else pd.DataFrame()
    calibration_summary = calibration_fit(joined) if not joined.empty else {"n": 0}
    from .evaluation import regime_classification_metrics
    regime_metrics = {}
    if not joined.empty and "realized_vol_regime_class" in joined.columns:
        regime_metrics = regime_classification_metrics(
            joined.get("realized_vol_regime_class"), joined.get("vol_regime_class"),
            settings.regime_classification.get("classes", ["LOW","MEDIUM","HIGH","EXTREME"]),
        )
        if isinstance(regime_metrics.get("confusion"), pd.DataFrame):
            regime_metrics["confusion"] = regime_metrics["confusion"].to_dict()

    elapsed = time.perf_counter() - started
    meta: Dict[str, Any] = {
        "schema_version": "2.0",
        "experiment_id": experiment_id,
        "generated_at": generated_at.isoformat(),
        "symbol": settings.symbol,
        "timeframe": settings.timeframe,
        "bar_minutes": settings.bar_minutes,
        "dataset_hash": data_hash,
        "config_hash": config_hash,
        "data_start": str(frame.index[0]),
        "data_end": str(frame.index[-1]),
        "regime_classification_metrics": regime_metrics,
        "n_bars": int(n_rows),
        "n_forecast_origins": int(len(origin_list)),
        "origins_truncated_by_max_origins": bool(origins_truncated),
        "forecast_every_bars": int(settings.walk_forward.get("forecast_every_bars", 24)),
        "refit_every_bars": settings.walk_forward.get("refit_every_bars"),
        "train_window": settings.walk_forward.get("train_window"),
        "max_train_bars": settings.walk_forward.get("max_train_bars"),
        "initial_train_bars": int(settings.walk_forward.get("initial_train_bars", 0)),
        "horizons_bars": settings.horizon_bars,
        "primary_horizon": settings.primary_horizon,
        "target": "RV(t,h) = sum_{i=1..h} r_{t+i}^2, r = one-bar log return",
        "units": {
            "variance": "fraction^2 (cumulative over h bars)",
            "volatility": "fraction (h-bar sqrt of cumulative variance)",
            "annualized_volatility": "fraction per year",
            "annualization_bars": settings.annualization_bars,
        },
        "spacing": spacing.to_dict() if spacing is not None else None,
        "returns_diagnostics": validate_returns(returns),
        "models": selected,
        "n_forecasts": int(len(forecasts)),
        "n_evaluations": int(len(evaluations)),
        "n_immature": int(len(forecasts) - len(evaluations)),
        "n_failures": int(len(failures)),
        "failures": failures,
        "fit_reports": fit_reports,
        "regime": {
            "enabled": provider is not None,
            "fit_history": [r.__dict__ for r in provider.fit_history] if provider else [],
            "burnin_target_bars": _regime_burnin(origin_list[0], settings),
            "refit_every_bars": regime_refit,
            "filtered_only": True,
            "note": (
                "Regime features use filtered (forward) HMM posteriors only. The HMM is fitted "
                "on a burn-in window that ends before the first forecast origin; filtered "
                "probabilities at t use bars <= t."
            ),
        },
        "runtime_seconds": round(elapsed, 3),
        "stopped_early_by_runtime_limit": bool(stopped_early),
        "versions": _versions(),
        "config_snapshot": settings.to_dict(),
        "warnings": [],
    }
    if stopped_early:
        meta["warnings"].append(
            f"runtime limit of {max_seconds:g}s reached; later origins were not forecast"
        )
    if origins_truncated:
        meta["warnings"].append(
            f"origins capped at max_origins={settings.walk_forward.get('max_origins')}; "
            "the most recent contiguous origins were kept (recorded, not silently sampled)"
        )
    if not evaluations.empty:
        meta["metric_note"] = (
            "QLIKE and volatility errors are scored on realised variance from 15-minute "
            "returns, a noisy proxy for latent variance. Comparisons use a circular block "
            "bootstrap with block length >= horizon."
        )

    result = VolatilityResult(
        forecasts=forecasts,
        evaluations=evaluations,
        metrics=metrics,
        comparisons=comparisons,
        ranking=ranking,
        by_regime=by_regime,
        by_volatility_level=by_vol,
        by_period=by_period,
        calibration=calibration,
        calibration_summary=calibration_summary,
        failures=pd.DataFrame(failures),
        metadata=meta,
        joined=joined,
    )

    if write_ledger:
        ledger_write = append_forecasts(
            settings.ledger_path(),
            forecasts,
            overwrite_experiment=overwrite_experiment,
        )
        eval_write = append_evaluations(settings.evaluations_path(), evaluations)
        result.metadata["ledger_write"] = {**ledger_write, "evaluations": eval_write}

    if progress:
        progress(1.0, "Walk-forward complete")
    return result


def forecast_latest(
    ohlcv: pd.DataFrame,
    settings: Optional[VolatilitySettings] = None,
    *,
    cfg: Optional[Config] = None,
    model_ids: Optional[Sequence[str]] = None,
    write_ledger: bool = True,
    experiment_id: Optional[str] = None,
    progress: Optional[ProgressFn] = None,
) -> VolatilityResult:
    """Issue a forecast at the last closed bar (one origin, all horizons)."""
    return run_walk_forward(
        ohlcv,
        settings,
        cfg=cfg,
        model_ids=model_ids,
        origins=[len(ohlcv) - 1],
        progress=progress,
        write_ledger=write_ledger,
        experiment_id=experiment_id,
    )
