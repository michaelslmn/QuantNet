"""Transparent divergence/crowding/panic/euphoria analysis helpers."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


def divergence_analysis(row: pd.Series) -> Dict[str, Any]:
    ret = pd.to_numeric(row.get("ret_4"), errors="coerce")
    news = pd.to_numeric(row.get("news_sentiment"), errors="coerce")
    social = pd.to_numeric(row.get("social_sentiment"), errors="coerce")
    pos = pd.to_numeric(row.get("long_short_ratio"), errors="coerce")
    parts = {
        "price_vs_news": float(ret - news) if pd.notna(ret) and pd.notna(news) else np.nan,
        "price_vs_social": float(ret - social) if pd.notna(ret) and pd.notna(social) else np.nan,
        "price_vs_positioning": float(ret - (pos - 1.0)) if pd.notna(ret) and pd.notna(pos) else np.nan,
    }
    vals = np.array([v for v in parts.values() if np.isfinite(v)])
    score = float(np.mean(vals)) if vals.size else np.nan
    if not np.isfinite(score):
        category = "unavailable"
    elif score > 0.02:
        category = "bullish price / weakening sentiment"
    elif score < -0.02:
        category = "bearish price / improving sentiment"
    else:
        category = "aligned"
    return {"score": score, "category": category, "parts": parts, "strength": float(abs(score)) if np.isfinite(score) else np.nan}


def crowding_analysis(row: pd.Series, settings) -> Dict[str, Any]:
    funding = pd.to_numeric(row.get("funding_rate"), errors="coerce")
    oi = pd.to_numeric(row.get("oi_change_pct"), errors="coerce")
    lsr = pd.to_numeric(row.get("long_short_ratio"), errors="coerce")
    social = pd.to_numeric(row.get("social_sentiment"), errors="coerce")
    fund_z = float(settings.targets.get("crowded_funding_zscore", 1.5))
    oi_th = float(settings.targets.get("crowded_oi_change_pct", 0.03))
    long_prob = float(np.clip((funding / max(fund_z, 1e-9) + (lsr - 1 if pd.notna(lsr) else 0) + (social if pd.notna(social) else 0) + 1) / 4, 0, 1)) if pd.notna(funding) else np.nan
    short_prob = float(np.clip((-funding / max(fund_z, 1e-9) - (lsr - 1 if pd.notna(lsr) else 0) - (social if pd.notna(social) else 0) + 1) / 4, 0, 1)) if pd.notna(funding) else np.nan
    return {
        "crowded_long_probability": long_prob,
        "crowded_short_probability": short_prob,
        "funding_extreme": bool(pd.notna(funding) and abs(funding) >= fund_z * 0.0001),
        "oi_expansion": bool(pd.notna(oi) and abs(oi) >= oi_th),
        "squeeze_risk": float(max(long_prob, short_prob)) if np.isfinite(max(long_prob if pd.notna(long_prob) else 0, short_prob if pd.notna(short_prob) else 0)) else np.nan,
        "note": "Positioning proxies only; not actual individual trader positions.",
    }


def panic_euphoria_factors(row: pd.Series) -> Dict[str, Any]:
    return {
        "panic": {
            "negative_sentiment_acceleration": pd.to_numeric(row.get("social_sentiment_momentum"), errors="coerce"),
            "extreme_fear": pd.to_numeric(row.get("fear_greed"), errors="coerce"),
            "price_decline": pd.to_numeric(row.get("ret_1"), errors="coerce"),
            "volatility_expansion": pd.to_numeric(row.get("rv_24"), errors="coerce"),
            "aggressive_selling": pd.to_numeric(row.get("taker_buy_sell_ratio"), errors="coerce"),
            "negative_news": pd.to_numeric(row.get("news_negative_intensity"), errors="coerce"),
        },
        "euphoria": {
            "positive_sentiment": pd.to_numeric(row.get("combined_sentiment_score"), errors="coerce"),
            "social_activity": pd.to_numeric(row.get("social_count_24h"), errors="coerce"),
            "positive_news": pd.to_numeric(row.get("news_positive_intensity"), errors="coerce"),
            "funding": pd.to_numeric(row.get("funding_rate"), errors="coerce"),
            "oi_change": pd.to_numeric(row.get("oi_change_pct"), errors="coerce"),
            "price_acceleration": pd.to_numeric(row.get("price_accel"), errors="coerce"),
        },
    }
