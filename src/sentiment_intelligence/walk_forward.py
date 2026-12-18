"""Strict chronological walk-forward + leakage-safe historical replay."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from .calibration import calibration_metrics
from .config import SentimentIntelligenceSettings, settings_from_config
from .features import build_sentiment_features
from .ledger import append_forecasts, append_outcomes, forecast_id, load_table, join_forecasts_outcomes, FORECAST_COLS, OUTCOME_COLS
from .models import available_models, make_model, predict_model
from .targets import build_targets


@dataclass
class SentimentResult:
    settings: SentimentIntelligenceSettings
    forecasts: pd.DataFrame
    outcomes: pd.DataFrame
    joined: pd.DataFrame
    metrics: pd.DataFrame
    failures: List[Dict[str, Any]] = field(default_factory=list)


TASK_COL = {
    "market_sentiment": "y_market_sentiment_h{h}",
    "fear_greed": "y_fear_greed_h{h}",
    "news_sentiment": "y_news_sentiment_h{h}",
    "social_sentiment": "y_social_sentiment_h{h}",
    "sentiment_divergence": "y_sentiment_divergence_h{h}",
    "crowd_positioning": "y_crowd_positioning_h{h}",
    "panic_probability": "y_panic_h{h}",
    "euphoria_probability": "y_euphoria_h{h}",
}
CLASSIFICATION_TASKS = {"market_sentiment", "sentiment_divergence", "crowd_positioning", "panic_probability", "euphoria_probability"}
EXCLUDE_FEATURES = {"combined_sentiment_score", "sentiment_regime"}


def _feature_cols(df: pd.DataFrame, min_rows: int) -> List[str]:
    cols = []
    for c in df.columns:
        if c.startswith("y_") or c.startswith("fwd_") or c in EXCLUDE_FEATURES or c == "fear_greed_age_h":
            continue
        if pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().sum() >= max(10, min_rows // 5):
            cols.append(c)
    return cols


def _origins(n: int, max_h: int, settings: SentimentIntelligenceSettings) -> List[int]:
    wf = settings.walk_forward
    initial = int(wf.get("initial_train_rows", 500))
    minimum = int(wf.get("min_train_rows", 200))
    step = max(1, int(wf.get("forecast_every_rows", 4)))
    max_o = int(wf.get("max_origins", 200))
    last = n - max_h - 1
    if last < max(minimum - 1, initial - 1):
        return []
    start = max(minimum - 1, initial - 1)
    rows = list(range(start, last + 1, step))
    return rows[-max_o:] if len(rows) > max_o else rows


def run_walk_forward(bars: pd.DataFrame, settings: Optional[SentimentIntelligenceSettings] = None, *, persist: bool = True) -> SentimentResult:
    settings = settings or settings_from_config()
    settings.ensure_dirs()
    feat = build_sentiment_features(bars, settings)
    if feat.empty:
        return SentimentResult(settings, pd.DataFrame(columns=FORECAST_COLS), pd.DataFrame(columns=OUTCOME_COLS), pd.DataFrame(), pd.DataFrame(), [{"stage": "data", "message": "No canonical OHLCV bars supplied."}])
    horizons = [h.bars for h in settings.horizons]
    labeled = build_targets(feat, bars, horizons, settings)
    feature_cols = _feature_cols(feat, int(settings.walk_forward.get("min_train_rows", 200)))
    if len(feature_cols) < 5:
        return SentimentResult(settings, pd.DataFrame(columns=FORECAST_COLS), pd.DataFrame(columns=OUTCOME_COLS), pd.DataFrame(), pd.DataFrame(), [{"stage": "features", "message": "Insufficient causal feature columns."}])
    origins = _origins(len(labeled), max(horizons), settings)
    if not origins:
        return SentimentResult(settings, pd.DataFrame(columns=FORECAST_COLS), pd.DataFrame(columns=OUTCOME_COLS), pd.DataFrame(), pd.DataFrame(), [{"stage": "walk_forward", "message": "Not enough real observations to create a first origin."}])

    avail = available_models()
    model_ids = [m for m in settings.enabled_models if avail.get(m, False) or m == "baseline"] or ["baseline"]
    frows: List[Dict[str, Any]] = []
    orows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    cfg_hash = settings.config_hash()
    max_h = max(horizons)
    embargo = int(settings.walk_forward.get("embargo_rows") or max_h)
    for i in origins:
        origin_ts = pd.Timestamp(labeled.index[i])
        for h in horizons:
            train_end = i - embargo
            if train_end < int(settings.walk_forward.get("min_train_rows", 200)):
                continue
            train_start = 0
            if settings.walk_forward.get("train_window") == "rolling" and settings.walk_forward.get("max_train_rows"):
                train_start = max(0, train_end - int(settings.walk_forward["max_train_rows"]))
            train = labeled.iloc[train_start:train_end]
            X_train = train[feature_cols]
            X_pred = labeled.iloc[[i]][feature_cols]
            for task, tcol_tpl in TASK_COL.items():
                ycol = tcol_tpl.format(h=h)
                if ycol not in labeled.columns:
                    continue
                y = pd.to_numeric(train[ycol], errors="coerce").dropna()
                if len(y) < 40:
                    continue
                X_task = X_train.loc[y.index]
                kind = "classification" if task in CLASSIFICATION_TASKS else "regression"
                y_train = (y > 0).astype(float) if kind == "classification" and task not in ("panic_probability", "euphoria_probability") else y
                if kind == "classification" and task in ("panic_probability", "euphoria_probability"):
                    y_train = y.astype(float)
                    if y_train.nunique() < 2:
                        continue
                for model_id in model_ids:
                    fid = forecast_id({"config_hash": cfg_hash, "model_version": "v1", "timestamp": origin_ts.isoformat(), "horizon_bars": h, "task": task, "model": model_id, "feature_set": "sentiment-core"})
                    try:
                        model = make_model(model_id, kind, settings.models.get(model_id, {}))
                        model.fit(X_task, y_train)
                        pred, proba = predict_model(model, kind, X_pred)
                        pv = float(np.asarray(pred)[0]) if len(pred) else np.nan
                        pp = float(np.asarray(proba)[0]) if proba is not None and len(proba) else np.nan
                        prob_bull = pp if kind == "classification" else np.nan
                        frows.append({
                            "forecast_id": fid, "experiment_id": "sentiment-wf-v1", "config_hash": cfg_hash, "model_version": "v1",
                            "symbol": settings.symbol, "timeframe": settings.timeframe, "timestamp": origin_ts.isoformat(),
                            "origin_index": i, "forecast_end": (origin_ts + pd.Timedelta(minutes=settings.bar_minutes * h)).isoformat(),
                            "horizon_label": next((x.label for x in settings.horizons if x.bars == h), str(h)), "horizon_bars": h,
                            "btc_price": float(pd.to_numeric(bars.reindex([origin_ts]).get("close", pd.Series([np.nan])).iloc[0])) if origin_ts in bars.index else np.nan,
                            "task": task, "model": model_id, "pred_value": pv, "pred_proba": pp, "pred_label": str(pv),
                            "prob_bullish": prob_bull, "prob_bearish": (1 - prob_bull) if np.isfinite(prob_bull) else np.nan, "prob_neutral": np.nan,
                            "confidence": float(max(pp, 1 - pp)) if np.isfinite(pp) else np.nan,
                            "interval_low": np.nan, "interval_high": np.nan, "feature_set": "sentiment-core",
                            "source_coverage": float(pd.to_numeric(labeled.iloc[i].get("source_coverage", np.nan))),
                            "data_freshness": float(pd.to_numeric(labeled.iloc[i].get("fear_greed_age_h", np.nan))),
                            "train_start": str(labeled.index[train_start]), "train_end": str(labeled.index[train_end - 1]), "n_train": int(len(train)),
                            "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
                            "notes": "causal walk-forward; embargoed labels; no shuffled training",
                        })
                        actual = pd.to_numeric(labeled.iloc[i][ycol], errors="coerce")
                        if pd.notna(actual):
                            orows.append({
                                "forecast_id": fid, "outcome_timestamp": (origin_ts + pd.Timedelta(minutes=settings.bar_minutes * h)).isoformat(),
                                "actual_value": float(actual), "actual_label": str(actual), "matured": True, "censored": False,
                                "hit": int((pv > 0) == (float(actual) > 0)) if kind == "classification" else np.nan,
                                "error": float(pv - float(actual)) if kind == "regression" else np.nan,
                                "abs_error": float(abs(pv - float(actual))) if kind == "regression" else np.nan,
                                "direction_correct": int(np.sign(pv) == np.sign(float(actual))),
                                "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
                            })
                    except Exception as e:
                        failures.append({"stage": "model", "task": task, "horizon": h, "model": model_id, "message": f"{type(e).__name__}: {e}"})
    forecasts = pd.DataFrame(frows)
    outcomes = pd.DataFrame(orows)
    if persist and not forecasts.empty:
        append_forecasts(settings.ledger_path(), frows)
        append_outcomes(settings.outcomes_path(), orows)
    forecasts = load_table(settings.ledger_path(), FORECAST_COLS)
    outcomes = load_table(settings.outcomes_path(), OUTCOME_COLS)
    joined = join_forecasts_outcomes(forecasts, outcomes)
    rows = []
    if not joined.empty:
        for (task, horizon), g in joined.groupby(["task", "horizon_label"]):
            if task in CLASSIFICATION_TASKS and {"pred_proba", "actual_value"}.issubset(g.columns):
                y_bin = (pd.to_numeric(g["actual_value"], errors="coerce") > 0).astype(float)
                m = calibration_metrics(y_bin, pd.to_numeric(g["pred_proba"], errors="coerce"))
            else:
                err = pd.to_numeric(g["abs_error"], errors="coerce").dropna()
                m = {"n": int(len(g)), "mae": float(err.mean()) if len(err) else np.nan}
            rows.append({"task": task, "horizon": horizon, **m})
    return SentimentResult(settings, forecasts, outcomes, joined, pd.DataFrame(rows), failures)
