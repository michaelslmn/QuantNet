"""Measurable forward targets for sentiment behavior forecasting."""
from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import pandas as pd

from .config import SentimentIntelligenceSettings


def build_targets(feat: pd.DataFrame, bars: pd.DataFrame, horizons: Iterable[int], settings: SentimentIntelligenceSettings) -> pd.DataFrame:
    if feat is None or feat.empty:
        return pd.DataFrame()
    out = feat.copy()
    idx = out.index
    close = pd.to_numeric(bars.get("close", pd.Series(np.nan, index=idx)), errors="coerce").reindex(idx)
    logp = np.log(close.replace(0, np.nan))
    fwd_ret = {h: logp.shift(-h) - logp for h in horizons}
    rv = out.get("rv_24", pd.Series(np.nan, index=idx))
    rv_z = (rv - rv.rolling(500, min_periods=20).mean()) / rv.rolling(500, min_periods=20).std().replace(0, np.nan)
    funding = out.get("funding_rate", pd.Series(np.nan, index=idx))
    funding_z = (funding - funding.rolling(500, min_periods=20).mean()) / funding.rolling(500, min_periods=20).std().replace(0, np.nan)
    fng = out.get("fear_greed", pd.Series(np.nan, index=idx))
    panic_th = float(settings.targets.get("panic_return_threshold", -0.01))
    euphoria_th = float(settings.targets.get("euphoria_return_threshold", 0.01))
    vol_z_th = float(settings.targets.get("panic_vol_zscore_threshold", 2.0))
    fund_z_th = float(settings.targets.get("euphoria_funding_zscore_threshold", 1.5))
    fear_th = float(settings.targets.get("extreme_fear_threshold", 25))
    greed_th = float(settings.targets.get("extreme_greed_threshold", 75))
    crowd_fund = float(settings.targets.get("crowded_funding_zscore", 1.5))
    crowd_oi = float(settings.targets.get("crowded_oi_change_pct", 0.03))
    oi_chg = out.get("oi_change_pct", pd.Series(np.nan, index=idx))

    for h in horizons:
        fr = fwd_ret[h]
        out[f"fwd_ret_h{h}"] = fr
        # 8 targets per horizon with explicitly measurable definitions
        out[f"y_market_sentiment_h{h}"] = np.select([fr > 0.002, fr < -0.002], [1.0, -1.0], default=0.0)
        out[f"y_fear_greed_h{h}"] = fng.shift(-h)
        out[f"y_news_sentiment_h{h}"] = out.get("news_sentiment", pd.Series(np.nan, index=idx)).shift(-h)
        out[f"y_social_sentiment_h{h}"] = out.get("social_sentiment", pd.Series(np.nan, index=idx)).shift(-h)
        div = out.get("sentiment_divergence_news", pd.Series(np.nan, index=idx)).shift(-h)
        out[f"y_sentiment_divergence_h{h}"] = np.where(np.abs(div) > 0.15, np.sign(div), np.nan)
        out[f"y_crowd_positioning_h{h}"] = np.select(
            [funding_z.shift(-h) > crowd_fund, funding_z.shift(-h) < -crowd_fund],
            [1.0, -1.0], default=0.0,
        )
        out[f"y_panic_h{h}"] = ((fr <= panic_th) & (rv_z.shift(-h) >= vol_z_th)).astype(float)
        out[f"y_euphoria_h{h}"] = ((fr >= euphoria_th) & (funding_z.shift(-h) >= fund_z_th) & (oi_chg.shift(-h) >= crowd_oi)).astype(float)
        out[f"y_extreme_fear_h{h}"] = (fng.shift(-h) <= fear_th).astype(float)
        out[f"y_extreme_greed_h{h}"] = (fng.shift(-h) >= greed_th).astype(float)
    return out
