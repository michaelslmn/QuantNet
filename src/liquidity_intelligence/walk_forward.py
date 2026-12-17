"""Walk-forward forecasting for liquidity intelligence.

Uses only real derived feature rows (collected from Binance). No synthetic order-book
history is fabricated. When there is insufficient real history, the API/page reports it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .config import LiquidityIntelligenceSettings, settings_from_config
from .evaluation import score_frame
from .features import add_rolling_features
from .ledger import FORECAST_COLS, OUTCOME_COLS, append_forecasts, append_outcomes, forecast_id, join_forecasts_outcomes, load_table
from .models import available_models, fit_model, predict_model
from .score import compute_liquidity_score
from .targets import build_targets, classify_liquidity_score


@dataclass
class LIResult:
    settings: LiquidityIntelligenceSettings
    forecasts: pd.DataFrame
    outcomes: pd.DataFrame
    joined: pd.DataFrame
    metrics: pd.DataFrame
    failures: List[Dict[str, Any]] = field(default_factory=list)


TASK_KIND = {
    "liquidity_score": "regression",
    "liquidity_regime": "multiclass",
    "bid_ask_spread_bps": "regression",
    "spread_expansion": "classification",
    "order_book_imbalance": "regression",
    "buy_side_pressure": "regression",
    "sell_side_pressure": "regression",
    "order_book_depth": "regression",
    "market_impact_bps": "regression",
    "slippage_bps": "regression",
    "liquidity_depletion": "classification",
    "large_order_activity": "regression",
    "large_trade_event": "classification",
    "liquidation_cascade": "classification",
}

TASK_TARGET = {
    "liquidity_score": "y_liquidity_score",
    "liquidity_regime": "y_liquidity_regime",
    "bid_ask_spread_bps": "y_spread_bps",
    "spread_expansion": "y_spread_expansion",
    "order_book_imbalance": "y_imbalance",
    "buy_side_pressure": "y_buy_pressure",
    "sell_side_pressure": "y_sell_pressure",
    "order_book_depth": "y_total_depth_qty",
    "market_impact_bps": "y_market_impact_bps",
    "slippage_bps": "y_slippage_bps",
    "liquidity_depletion": "y_depletion",
    "large_order_activity": "y_large_trade_intensity",
    "large_trade_event": "y_large_trade_event",
    "liquidation_cascade": "y_liquidation_cascade",
}

FEATURE_EXCLUDE = {
    "feature_time", "symbol", "exchange", "book_synced", "feature_source",
    "liquidity_regime", "timestamp",
}
TARGET_PREFIXES = ("y_", "target_mature")


def _is_feature_col(col: str) -> bool:
    if col in FEATURE_EXCLUDE:
        return False
    if col.startswith(TARGET_PREFIXES):
        return False
    return True


def load_derived_features(settings: LiquidityIntelligenceSettings) -> pd.DataFrame:
    root = settings.derived_dir()
    if not root.exists():
        return pd.DataFrame()
    files = sorted(root.rglob("*.parquet"))
    if not files:
        return pd.DataFrame()
    frames = []
    for p in files[-2000:]:
        try:
            frames.append(pd.read_parquet(p))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    if "feature_time" not in df.columns:
        return pd.DataFrame()
    df["feature_time"] = pd.to_datetime(df["feature_time"], utc=True, errors="coerce")
    df = df.dropna(subset=["feature_time"]).sort_values("feature_time")
    df = df.drop_duplicates(subset=["feature_time"], keep="last").reset_index(drop=True)
    # ensure numeric
    for c in df.columns:
        if c in FEATURE_EXCLUDE:
            continue
        if df[c].dtype == object:
            # try numeric
            coerced = pd.to_numeric(df[c], errors="coerce")
            if coerced.notna().sum() > 0:
                df[c] = coerced
    return df


def build_feature_matrix(df: pd.DataFrame, settings: LiquidityIntelligenceSettings) -> pd.DataFrame:
    out = add_rolling_features(df, windows_s=[int(x) for x in settings.features.get("rolling_windows_s", [60,300,900,3600])], feature_interval_s=int(settings.collector.get("feature_interval_s", 60)))
    out = compute_liquidity_score(out, settings.raw)
    # add realized cascade direction as feature? no, target only. Keep raw liq components.
    return out


def build_training_frame(settings: LiquidityIntelligenceSettings) -> pd.DataFrame:
    df = load_derived_features(settings)
    if df.empty:
        return df
    feat = build_feature_matrix(df, settings)
    horizons = [h.bars for h in settings.horizons]
    targets = build_targets(feat, horizons, settings.raw)
    # add regime target from future score
    thresholds = (settings.score or {}).get("regime_thresholds", {})
    for h in horizons:
        sc_col = f"y_liquidity_score_h{h}"
        reg_col = f"y_liquidity_regime_h{h}"
        if sc_col in targets.columns:
            targets[reg_col] = targets[sc_col].apply(lambda v: classify_liquidity_score(v, thresholds))
    out = pd.concat([feat.reset_index(drop=True), targets.reset_index(drop=True)], axis=1)
    # mark rows usable: must be synced and have book data
    if "book_synced" in out.columns:
        out = out[out["book_synced"].astype(bool)].copy()
    return out.reset_index(drop=True)


def _select_feature_cols(df: pd.DataFrame) -> List[str]:
    cols = []
    for c in df.columns:
        if not _is_feature_col(c):
            continue
        if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            cols.append(c)
    # avoid leakage / ids
    banned = {"sequence_gap_count", "resync_count", "applied_updates"}
    return [c for c in cols if c not in banned]


def _origin_rows(n_rows: int, max_h: int, settings: LiquidityIntelligenceSettings) -> List[int]:
    wf = settings.walk_forward
    initial = int(wf.get("initial_train_rows", 2000))
    min_train = int(wf.get("min_train_rows", 500))
    step = max(1, int(wf.get("forecast_every_rows", 15)))
    max_origins = int(wf.get("max_origins", 200))
    # need i >= min_train-1 and i+max_h < n_rows
    last = n_rows - max_h - 1
    if last < min_train - 1:
        return []
    start = max(min_train - 1, initial - 1)
    rows = list(range(start, last + 1, step))
    if len(rows) > max_origins:
        rows = rows[-max_origins:]
    return rows


def _train_slice(i: int, h: int, settings: LiquidityIntelligenceSettings):
    wf = settings.walk_forward
    min_train = int(wf.get("min_train_rows", 500))
    max_train = wf.get("max_train_rows", None)
    embargo = wf.get("embargo_rows", None)
    embargo = int(embargo) if embargo is not None else int(h)
    end = i - embargo
    if end < min_train:
        return None
    start = 0
    if str(wf.get("train_window", "expanding")) == "rolling" and max_train:
        start = max(0, end - int(max_train))
    return start, end


def run_walk_forward(settings: Optional[LiquidityIntelligenceSettings] = None, progress: Optional[callable] = None) -> LIResult:
    settings = settings or settings_from_config()
    settings.ensure_dirs()
    df = build_training_frame(settings)
    if df.empty:
        return LIResult(settings, pd.DataFrame(columns=FORECAST_COLS), pd.DataFrame(columns=OUTCOME_COLS), pd.DataFrame(), pd.DataFrame(), [{"stage":"data","message":"No real derived liquidity features found. Start the collector to gather data."}])

    max_h = max(h.bars for h in settings.horizons)
    origins = _origin_rows(len(df), max_h, settings)
    feature_cols = _select_feature_cols(df)
    if len(feature_cols) < 5:
        return LIResult(settings, pd.DataFrame(columns=FORECAST_COLS), pd.DataFrame(columns=OUTCOME_COLS), pd.DataFrame(), pd.DataFrame(), [{"stage":"features","message":"Insufficient feature columns."}])

    existing_forecasts = load_table(settings.ledger_path(), FORECAST_COLS)
    existing_outcomes = load_table(settings.outcomes_path(), OUTCOME_COLS)
    existing_ids = set(existing_forecasts["forecast_id"].astype(str)) if not existing_forecasts.empty else set()

    forecasts: List[Dict[str, Any]] = []
    outcomes: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    models_avail = available_models()
    model_ids = [m for m in settings.enabled_models if models_avail.get(m, False) or m in ("baseline","rolling")]
    if not model_ids:
        model_ids = ["baseline"]

    for oi, i in enumerate(origins):
        if progress:
            progress(oi + 1, len(origins), df.loc[i, "feature_time"])
        origin_ts = pd.Timestamp(df.loc[i, "feature_time"])
        for h in settings.horizons:
            tr = _train_slice(i, h.bars, settings)
            if tr is None:
                continue
            start, end = tr
            train_df = df.iloc[start:end].copy()
            X_train = train_df[feature_cols]
            X_origin = df.iloc[[i]][feature_cols]
            for task, kind in TASK_KIND.items():
                target_col = TASK_TARGET.get(task)
                if target_col is None:
                    continue
                y_col = f"{target_col}_h{h.bars}" if not target_col.endswith(f"_h{h.bars}") else target_col
                # classification/regression target naming uses helper
                if task == "liquidity_regime":
                    y_col = f"y_liquidity_regime_h{h.bars}"
                elif task == "spread_expansion":
                    y_col = f"y_spread_expansion_h{h.bars}"
                elif task == "liquidity_depletion":
                    y_col = f"y_depletion_h{h.bars}"
                elif task == "large_order_activity":
                    y_col = f"y_large_trade_intensity_h{h.bars}"
                elif task == "large_trade_event":
                    y_col = f"y_large_trade_event_h{h.bars}"
                elif task == "liquidation_cascade":
                    y_col = f"y_liquidation_cascade_h{h.bars}"
                elif task == "liquidity_score":
                    y_col = f"y_liquidity_score_h{h.bars}"
                elif task == "bid_ask_spread_bps":
                    y_col = f"y_spread_bps_h{h.bars}"
                elif task == "order_book_imbalance":
                    y_col = f"y_imbalance_h{h.bars}"
                elif task == "buy_side_pressure":
                    y_col = f"y_buy_pressure_h{h.bars}"
                elif task == "sell_side_pressure":
                    y_col = f"y_sell_pressure_h{h.bars}"
                elif task == "order_book_depth":
                    y_col = f"y_total_depth_qty_h{h.bars}"
                elif task == "market_impact_bps":
                    y_col = f"y_market_impact_bps_h{h.bars}"
                elif task == "slippage_bps":
                    y_col = f"y_slippage_bps_h{h.bars}"

                if y_col not in train_df.columns:
                    continue
                y_train = train_df[y_col]
                if y_train.notna().sum() < int(settings.walk_forward.get("min_train_rows", 500)) // 2:
                    continue
                for model_id in model_ids:
                    try:
                        model = fit_model(model_id, kind, X_train, y_train, settings.models.get(model_id, {}))
                        pred = predict_model(model, kind, X_origin)
                    except Exception as e:
                        failures.append({"stage":"model","task":task,"horizon":h.label,"model":model_id,"error":str(e)})
                        continue
                    payload = {
                        "experiment_id": "live",
                        "config_hash": settings.config_hash(),
                        "model_version": model_id,
                        "symbol": settings.symbol,
                        "exchange": settings.exchange,
                        "timeframe": f"{settings.collector.get('feature_interval_s',60)}s",
                        "timestamp": origin_ts.isoformat(),
                        "origin_index": int(i),
                        "horizon_label": h.label,
                        "horizon_bars": int(h.bars),
                        "task": task,
                        "model": model_id,
                    }
                    fid = forecast_id(payload)
                    if fid in existing_ids:
                        continue
                    forecast_end = origin_ts + pd.Timedelta(seconds=int(settings.collector.get('feature_interval_s',60)) * int(h.bars))
                    rec = {
                        **payload,
                        "forecast_id": fid,
                        "forecast_end": forecast_end.isoformat(),
                        "mid_price": float(df.loc[i, "mid_price"]) if pd.notna(df.loc[i].get("mid_price")) else None,
                        "liquidity_score": float(df.loc[i, "liquidity_score"]) if pd.notna(df.loc[i].get("liquidity_score")) else None,
                        "liquidity_regime": str(df.loc[i, "liquidity_regime"]) if pd.notna(df.loc[i].get("liquidity_regime")) else None,
                        "pred_value": pred.get("pred_value"),
                        "pred_proba": pred.get("pred_proba"),
                        "pred_label": pred.get("pred_label"),
                        "confidence": float(pred.get("pred_proba")) if pred.get("pred_proba") is not None else None,
                        "interval_low": None,
                        "interval_high": None,
                        "feature_set": "liquidity_v1",
                        "train_start": pd.Timestamp(df.loc[start, "feature_time"]).isoformat(),
                        "train_end": pd.Timestamp(df.loc[end-1, "feature_time"]).isoformat(),
                        "n_train": int(y_train.notna().sum()),
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "notes": None,
                    }
                    forecasts.append(rec)
                    existing_ids.add(fid)

                    # outcome if mature
                    outcome_idx = i + h.bars
                    if outcome_idx < len(df):
                        actual = df.loc[outcome_idx, y_col] if y_col in df.columns else np.nan
                        actual_ts = pd.Timestamp(df.loc[outcome_idx, "feature_time"])
                        actual_value = None
                        actual_label = None
                        if kind == "regression":
                            actual_value = float(actual) if pd.notna(actual) else None
                        elif kind == "classification":
                            actual_value = float(actual) if pd.notna(actual) else None
                            actual_label = str(int(actual_value)) if actual_value is not None else None
                        else:
                            actual_label = str(actual) if pd.notna(actual) else None
                        hit = None
                        err = None
                        abs_err = None
                        dir_correct = None
                        if kind == "classification" and actual_value is not None and rec.get("pred_proba") is not None:
                            pred_bin = 1.0 if float(rec["pred_proba"]) >= 0.5 else 0.0
                            hit = float(pred_bin == actual_value)
                        if kind == "regression" and actual_value is not None and rec.get("pred_value") is not None:
                            err = float(rec["pred_value"] - actual_value)
                            abs_err = abs(err)
                            if actual_value != 0:
                                dir_correct = float(np.sign(rec["pred_value"]) == np.sign(actual_value))
                        if kind == "multiclass" and actual_label is not None and rec.get("pred_label") is not None:
                            hit = float(str(rec["pred_label"]) == actual_label)
                        outcomes.append({
                            "forecast_id": fid,
                            "outcome_timestamp": actual_ts.isoformat(),
                            "actual_value": actual_value,
                            "actual_label": actual_label,
                            "matured": True,
                            "censored": False,
                            "hit": hit,
                            "error": err,
                            "abs_error": abs_err,
                            "direction_correct": dir_correct,
                            "created_at": datetime.now(timezone.utc).isoformat(),
                        })

    append_forecasts(settings.ledger_path(), forecasts)
    append_outcomes(settings.outcomes_path(), outcomes)
    all_forecasts = load_table(settings.ledger_path(), FORECAST_COLS)
    all_outcomes = load_table(settings.outcomes_path(), OUTCOME_COLS)
    joined = join_forecasts_outcomes(all_forecasts, all_outcomes)
    metrics = score_frame(joined)
    return LIResult(settings=settings, forecasts=all_forecasts, outcomes=all_outcomes, joined=joined, metrics=metrics, failures=failures)
