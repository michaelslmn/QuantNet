"""Liquidity score and regime.

Transparent, statistically grounded score from rolling empirical quantiles.
No future-data leakage: quantiles are computed from past window only at inference;
for target construction we compute score causally with expanding/rolling past quantiles.
"""
from __future__ import annotations

from typing import Dict, Any, List

import numpy as np
import pandas as pd


DEFAULT_WEIGHTS = {
    "spread_bps": 0.25,
    "total_depth": 0.20,
    "imbalance_abs": 0.10,
    "replenishment": 0.15,
    "deterioration": 0.15,
    "execution_cost_bps": 0.15,
}


def _past_rank_pct(series: pd.Series, min_periods: int = 100) -> pd.Series:
    # Causal percentile rank of current value within past values.
    s = pd.to_numeric(series, errors="coerce")
    out = pd.Series(np.nan, index=s.index, dtype=float)
    vals = s.to_numpy(dtype=float)
    for i in range(len(vals)):
        if i + 1 < min_periods:
            # use available past if small but at least some
            window = vals[: i + 1]
        else:
            window = vals[: i + 1]
        v = vals[i]
        if not np.isfinite(v):
            continue
        w = window[np.isfinite(window)]
        if len(w) == 0:
            continue
        out.iat[i] = float((w <= v).sum() / len(w))
    return out


def _zscore_past(series: pd.Series, window: int = 500, min_periods: int = 50) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    m = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std(ddof=0)
    return (s - m) / sd.replace(0.0, np.nan)


def compute_liquidity_score(df: pd.DataFrame, settings: Dict[str, Any]) -> pd.DataFrame:
    """Add liquidity_score (0-100) and liquidity_regime.
    Uses causal rolling/past ranks only (no centered/future windows).
    """
    out = df.copy()
    weights = dict(DEFAULT_WEIGHTS)
    weights.update(((settings or {}).get("score", {}) or {}).get("weights", {}) or {})
    # normalize weights
    total_w = sum(float(v) for v in weights.values()) or 1.0
    weights = {k: float(v) / total_w for k, v in weights.items()}

    # component metrics
    def _num(col, default=np.nan):
        if col not in out.columns:
            return pd.Series(default, index=out.index, dtype=float)
        return pd.to_numeric(out[col], errors="coerce")

    spread = _num("spread_bps")
    total_depth = _num("total_depth_qty")
    imb = _num("order_flow_imbalance").abs()
    if "imbalance_top20" in out.columns:
        imb = _num("imbalance_top20").abs().fillna(imb)
    replenishment = _num("replenishment_300s")
    if replenishment.isna().all() and "bid_liquidity_added_qty" in out.columns:
        replenishment = _num("bid_liquidity_added_qty").fillna(0) + _num("ask_liquidity_added_qty").fillna(0)
    deterioration = _num("deterioration_300s")
    if deterioration.isna().all() and "bid_liquidity_withdrawn_qty" in out.columns:
        deterioration = _num("bid_liquidity_withdrawn_qty").fillna(0) + _num("ask_liquidity_withdrawn_qty").fillna(0)
    exec_cost = _num("buy_100000usdt_slippage_bps")
    sell_cost = _num("sell_100000usdt_slippage_bps")
    if not sell_cost.isna().all():
        exec_cost = pd.concat([exec_cost, sell_cost], axis=1).mean(axis=1)

    # Causal percentile ranks. For "good" when low: score uses 1-rank.
    min_periods = 30
    spread_rank = _past_rank_pct(spread, min_periods=min_periods)          # high spread = bad
    depth_rank = _past_rank_pct(total_depth, min_periods=min_periods)       # high depth = good
    imb_rank = _past_rank_pct(imb, min_periods=min_periods)                 # high abs imbalance = bad (fragile)
    repl_rank = _past_rank_pct(replenishment.fillna(0), min_periods=min_periods)  # high replenishment = good
    det_rank = _past_rank_pct(deterioration.fillna(0), min_periods=min_periods)   # high deterioration = bad
    cost_rank = _past_rank_pct(exec_cost, min_periods=min_periods)          # high cost = bad

    # component subscores 0-100
    components = pd.DataFrame(index=out.index)
    components["spread_score"] = (1.0 - spread_rank) * 100.0
    components["depth_score"] = depth_rank * 100.0
    components["imbalance_score"] = (1.0 - imb_rank) * 100.0
    components["replenishment_score"] = repl_rank * 100.0
    components["deterioration_score"] = (1.0 - det_rank) * 100.0
    components["execution_cost_score"] = (1.0 - cost_rank) * 100.0
    components = components.clip(lower=0.0, upper=100.0)

    score = (
        weights.get("spread_bps", 0.25) * components["spread_score"]
        + weights.get("total_depth", 0.20) * components["depth_score"]
        + weights.get("imbalance_abs", 0.10) * components["imbalance_score"]
        + weights.get("replenishment", 0.15) * components["replenishment_score"]
        + weights.get("deterioration", 0.15) * components["deterioration_score"]
        + weights.get("execution_cost_bps", 0.15) * components["execution_cost_score"]
    )
    # Where insufficient history, fall back to simple available-component mean
    score = score.where(score.notna(), components.mean(axis=1))
    out["liquidity_score"] = score.clip(lower=0.0, upper=100.0)
    for c in components.columns:
        out[c] = components[c]

    thresholds = ((settings or {}).get("score", {}) or {}).get("regime_thresholds", {}) or {}
    high = float(thresholds.get("high", 75))
    normal = float(thresholds.get("normal", 50))
    low = float(thresholds.get("low", 25))

    def _regime(v: Any) -> str:
        try:
            x = float(v)
        except Exception:
            return "UNKNOWN"
        if not np.isfinite(x):
            return "UNKNOWN"
        if x >= high:
            return "HIGH LIQUIDITY"
        if x >= normal:
            return "NORMAL LIQUIDITY"
        if x >= low:
            return "LOW LIQUIDITY"
        return "CRITICAL LIQUIDITY"

    out["liquidity_regime"] = out["liquidity_score"].apply(_regime)
    return out


def score_contributions(row: pd.Series, settings: Dict[str, Any]) -> List[Dict[str, Any]]:
    weights = dict(DEFAULT_WEIGHTS)
    weights.update(((settings or {}).get("score", {}) or {}).get("weights", {}) or {})
    total_w = sum(float(v) for v in weights.values()) or 1.0
    weights = {k: float(v) / total_w for k, v in weights.items()}
    mapping = [
        ("spread_bps", "Spread", "spread_score"),
        ("total_depth", "Total depth", "depth_score"),
        ("imbalance_abs", "Order-book imbalance", "imbalance_score"),
        ("replenishment", "Liquidity replenishment", "replenishment_score"),
        ("deterioration", "Depth deterioration", "deterioration_score"),
        ("execution_cost_bps", "Execution cost", "execution_cost_score"),
    ]
    out = []
    for key, label, col in mapping:
        score = row.get(col)
        out.append({
            "factor": label,
            "weight": float(weights.get(key, 0.0)),
            "component_score_0_100": None if pd.isna(score) else float(score),
            "weighted_contribution": None if pd.isna(score) else float(weights.get(key, 0.0)) * float(score),
        })
    return out
