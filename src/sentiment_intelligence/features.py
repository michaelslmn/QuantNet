"""Causal sentiment behavior features aligned to canonical 15m bars."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .config import SentimentIntelligenceSettings
from .storage import load_parquet_dataset


def _to_index(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce")


def _safe_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _time_weighted(values: pd.Series, times: pd.Series, origin: pd.Timestamp, half_life_hours: float) -> float:
    vals = _safe_num(values).to_numpy()
    ts = _to_index(times)
    if len(vals) == 0 or pd.isna(origin):
        return np.nan
    ages = (origin - ts).dt.total_seconds() / 3600.0
    valid = np.isfinite(vals) & ages.notna().to_numpy() & (ages.to_numpy() >= 0)
    if not valid.any():
        return np.nan
    w = np.power(0.5, ages.to_numpy()[valid] / max(half_life_hours, 1e-6))
    return float(np.sum(vals[valid] * w) / np.sum(w)) if np.sum(w) > 0 else np.nan


def build_sentiment_features(bars: pd.DataFrame, settings: SentimentIntelligenceSettings) -> pd.DataFrame:
    """Build one row per canonical bar using only observations with first_seen_at <= bar time."""
    if bars is None or bars.empty:
        return pd.DataFrame()
    b = bars.copy()
    if not isinstance(b.index, pd.DatetimeIndex):
        b.index = pd.to_datetime(b.get("timestamp", b.index), utc=True, errors="coerce")
    b.index = pd.to_datetime(b.index, utc=True)
    b = b.sort_index()
    close = _safe_num(b.get("close", pd.Series(np.nan, index=b.index)))
    volume = _safe_num(b.get("volume", pd.Series(np.nan, index=b.index)))
    logp = np.log(close.replace(0, np.nan))
    ret = logp.diff()

    news = load_parquet_dataset(settings.news_dir(), columns=["published_at", "first_seen_at", "sentiment_score", "prob_positive", "prob_negative", "source", "dedupe_key", "btc_relevance"])
    social = load_parquet_dataset(settings.social_dir(), columns=["published_at", "first_seen_at", "sentiment_score", "source", "engagement_score", "asset"])
    fng = load_parquet_dataset(settings.fear_greed_dir(), columns=["published_at", "first_seen_at", "value"])
    deriv = load_parquet_dataset(settings.derivatives_dir(), columns=["event_time", "collection_at", "metric", "fundingRate", "openInterest", "longShortRatio", "buySellRatio", "sumOpenInterest", "sumOpenInterestValue"])

    for df in (news, social, fng, deriv):
        if not df.empty:
            for c in df.columns:
                if c in ("published_at", "first_seen_at", "event_time", "collection_at"):
                    df[c] = _to_index(df[c])

    feat = pd.DataFrame(index=b.index)
    # Always create optional source columns so downstream consumers see NaN
    # (explicitly unavailable) rather than a KeyError when a source is absent.
    for col in ("news_sentiment", "news_positive_intensity", "news_negative_intensity",
                "news_count_24h", "social_sentiment", "social_positive_ratio",
                "social_negative_ratio", "social_disagreement", "social_count_24h",
                "fear_greed", "fear_greed_age_h", "funding_rate", "open_interest",
                "long_short_ratio", "taker_buy_sell_ratio"):
        feat[col] = np.nan
    feat["news_count_24h"] = 0.0
    feat["social_count_24h"] = 0.0
    feat["ret_1"] = ret
    feat["ret_4"] = logp.diff(4)
    feat["ret_24"] = logp.diff(24)
    feat["rv_24"] = ret.rolling(24).std()
    feat["rv_96"] = ret.rolling(96).std()
    feat["vol_z_24"] = (volume - volume.rolling(24).mean()) / volume.rolling(24).std().replace(0, np.nan)
    feat["price_accel"] = ret - ret.shift(1)
    feat["drawdown_96"] = close / close.rolling(96).max() - 1.0
    feat["trend_24"] = close / close.shift(24) - 1.0

    half_life = float(settings.features.get("freshness_half_life_hours", 6.0))
    windows = [int(x) for x in settings.features.get("lookback_hours", [1, 6, 24, 72])]
    news_seen = _to_index(news.get("first_seen_at", pd.Series(dtype="datetime64[ns, UTC]"))) if not news.empty else pd.Series(dtype="datetime64[ns, UTC]")
    social_seen = _to_index(social.get("first_seen_at", pd.Series(dtype="datetime64[ns, UTC]"))) if not social.empty else pd.Series(dtype="datetime64[ns, UTC]")

    for t in b.index:
        # leakage guard: only data first seen at or before t
        n = news.loc[news_seen <= t] if not news.empty else news
        s = social.loc[social_seen <= t] if not social.empty else social
        f = fng.loc[_to_index(fng.get("first_seen_at", pd.Series(dtype="datetime64[ns, UTC]"))) <= t] if not fng.empty else fng
        d = deriv.loc[_to_index(deriv.get("collection_at", pd.Series(dtype="datetime64[ns, UTC]"))) <= t] if not deriv.empty else deriv
        if not n.empty:
            pub = _to_index(n["published_at"])
            n = n.loc[pub <= t]
        if not s.empty:
            pub = _to_index(s["published_at"])
            s = s.loc[pub <= t]
        if not f.empty:
            f = f.loc[_to_index(f["published_at"]) <= t]

        n_recent = n.loc[_to_index(n["first_seen_at"]) >= t - pd.Timedelta(hours=max(windows))] if not n.empty else n
        s_recent = s.loc[_to_index(s["first_seen_at"]) >= t - pd.Timedelta(hours=max(windows))] if not s.empty else s
        feat.loc[t, "news_sentiment"] = _time_weighted(n_recent.get("sentiment_score", pd.Series(dtype=float)), n_recent.get("first_seen_at", pd.Series(dtype="datetime64[ns, UTC]")), t, half_life)
        feat.loc[t, "news_positive_intensity"] = _time_weighted(n_recent.get("prob_positive", pd.Series(dtype=float)), n_recent.get("first_seen_at", pd.Series(dtype="datetime64[ns, UTC]")), t, half_life)
        feat.loc[t, "news_negative_intensity"] = _time_weighted(n_recent.get("prob_negative", pd.Series(dtype=float)), n_recent.get("first_seen_at", pd.Series(dtype="datetime64[ns, UTC]")), t, half_life)
        feat.loc[t, "news_count_24h"] = float((_to_index(n_recent.get("first_seen_at", pd.Series(dtype="datetime64[ns, UTC]"))) >= t - pd.Timedelta(hours=24)).sum()) if not n_recent.empty else 0.0
        feat.loc[t, "social_sentiment"] = _time_weighted(s_recent.get("sentiment_score", pd.Series(dtype=float)), s_recent.get("first_seen_at", pd.Series(dtype="datetime64[ns, UTC]")), t, half_life)
        feat.loc[t, "social_positive_ratio"] = float((_safe_num(s_recent.get("sentiment_score", pd.Series(dtype=float))) > 0.05).mean()) if not s_recent.empty else np.nan
        feat.loc[t, "social_negative_ratio"] = float((_safe_num(s_recent.get("sentiment_score", pd.Series(dtype=float))) < -0.05).mean()) if not s_recent.empty else np.nan
        feat.loc[t, "social_disagreement"] = float(_safe_num(s_recent.get("sentiment_score", pd.Series(dtype=float))).std()) if not s_recent.empty else np.nan
        feat.loc[t, "social_count_24h"] = float((_to_index(s_recent.get("first_seen_at", pd.Series(dtype="datetime64[ns, UTC]"))) >= t - pd.Timedelta(hours=24)).sum()) if not s_recent.empty else 0.0
        if not f.empty and "value" in f.columns:
            latest = f.sort_values("published_at").iloc[-1]
            feat.loc[t, "fear_greed"] = float(latest.get("value"))
            feat.loc[t, "fear_greed_age_h"] = float((t - pd.Timestamp(latest.get("published_at"))).total_seconds() / 3600.0)
        else:
            feat.loc[t, "fear_greed"] = np.nan
            feat.loc[t, "fear_greed_age_h"] = np.nan
        if not d.empty:
            latest = d.sort_values("collection_at").iloc[-1]
            feat.loc[t, "funding_rate"] = _safe_num(pd.Series([latest.get("fundingRate")])).iloc[0]
            feat.loc[t, "open_interest"] = _safe_num(pd.Series([latest.get("openInterest") or latest.get("sumOpenInterest")])).iloc[0]
            feat.loc[t, "long_short_ratio"] = _safe_num(pd.Series([latest.get("longShortRatio")])).iloc[0]
            feat.loc[t, "taker_buy_sell_ratio"] = _safe_num(pd.Series([latest.get("buySellRatio")])).iloc[0]

    feat["news_sentiment_momentum"] = feat["news_sentiment"].diff()
    feat["social_sentiment_momentum"] = feat["social_sentiment"].diff()
    feat["fng_change"] = feat["fear_greed"].diff()
    feat["funding_change"] = feat["funding_rate"].diff()
    feat["oi_change_pct"] = feat["open_interest"].pct_change()
    feat["sentiment_divergence_news"] = feat["ret_4"] - feat["news_sentiment"]
    feat["sentiment_divergence_social"] = feat["ret_4"] - feat["social_sentiment"]
    feat["price_positioning_divergence"] = feat["ret_4"] - _safe_num(feat["long_short_ratio"]).fillna(0.0)

    # combined transparent score using configured weights, normalized rolling z-scores
    weights = dict(settings.score.get("weights", {}))
    comp = pd.DataFrame(index=feat.index)
    comp["news"] = feat["news_sentiment"]
    comp["social"] = feat["social_sentiment"]
    comp["fear_greed"] = (feat["fear_greed"] - 50.0) / 50.0
    comp["derivatives"] = feat["long_short_ratio"] - 1.0
    comp["price_action"] = feat["ret_4"]
    total_w = 0.0
    score = pd.Series(0.0, index=feat.index)
    coverage = pd.Series(0.0, index=feat.index)
    for k, w in weights.items():
        if k not in comp.columns:
            continue
        w = float(w)
        present = comp[k].notna()
        z = (comp[k] - comp[k].rolling(500, min_periods=20).mean()) / comp[k].rolling(500, min_periods=20).std().replace(0, np.nan)
        score = score.add((z.clip(-3, 3).fillna(0.0)) * w, fill_value=0.0)
        coverage = coverage.add(present.astype(float) * w, fill_value=0.0)
        total_w += w
    feat["combined_sentiment_score"] = score / max(total_w, 1e-9)
    feat["source_coverage"] = coverage / max(total_w, 1e-9)
    feat["sentiment_regime"] = np.where(feat["combined_sentiment_score"] > 0.5, "bullish", np.where(feat["combined_sentiment_score"] < -0.5, "bearish", "neutral"))
    return feat
