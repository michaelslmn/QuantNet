"""Target construction for liquidity/order-flow intelligence.

Targets are forward-looking and computed only from future windows.
No target is used as a feature. Horizons are in feature-rows (e.g. 60s bars).
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


def _future_window(df: pd.DataFrame, start: int, bars: int) -> pd.DataFrame:
    a = start + 1
    b = start + 1 + bars
    if a >= len(df) or b > len(df):
        return df.iloc[0:0]
    return df.iloc[a:b]


def build_targets(df: pd.DataFrame, horizons: List[int], settings: Dict | None = None) -> pd.DataFrame:
    settings = settings or {}
    tcfg = settings.get("targets", {})
    spread_thr = float(tcfg.get("spread_expansion_bps_threshold", 1.0))
    liq_det_pct = float(tcfg.get("liquidity_deterioration_pct", 0.20))
    cascade_liq_count = float(tcfg.get("cascade_liq_count_threshold", 5))
    cascade_notional = float(tcfg.get("cascade_notional_usdt_threshold", 1000000.0))
    large_q = float(tcfg.get("large_trade_intensity_quantile", 0.95))

    out = pd.DataFrame(index=df.index)
    n = len(df)
    # ensure numeric columns exist
    for col in ["spread_bps", "total_depth_qty", "bid_depth_qty", "ask_depth_qty", "depth_imbalance", "order_flow_imbalance",
                "aggressive_buy_notional", "aggressive_sell_notional", "net_taker_notional", "buy_pressure_score", "sell_pressure_score",
                "buy_100000usdt_slippage_bps", "sell_100000usdt_slippage_bps", "buy_100000usdt_impact_bps", "sell_100000usdt_impact_bps",
                "liq_event_count", "liq_notional", "large_trade_count", "large_trade_qty", "mid_price"]:
        if col not in df.columns:
            df = df.copy()
            df[col] = np.nan

    # baseline for large activity intensity
    lt_base = pd.to_numeric(df.get("large_trade_count", pd.Series(index=df.index, dtype=float)), errors="coerce")
    lt_thr = float(lt_base.dropna().quantile(large_q)) if lt_base.dropna().size >= 100 else float(lt_base.dropna().median() * 2 + 1 if lt_base.dropna().size else 1.0)

    for h in horizons:
        h = int(h)
        suf = f"_h{h}"
        # defaults
        for name in [
            "y_liquidity_score", "y_liquidity_regime", "y_spread_bps", "y_spread_expansion", "y_imbalance",
            "y_buy_pressure", "y_sell_pressure", "y_total_depth_qty", "y_market_impact_bps", "y_slippage_bps",
            "y_depletion", "y_large_trade_intensity", "y_large_trade_event", "y_liquidation_cascade",
            "y_liq_pressure_notional", "y_cascade_direction",
        ]:
            out[name + suf] = np.nan
        out[f"target_mature{suf}"] = False

        for i in range(n):
            fw = _future_window(df, i, h)
            if len(fw) != h:
                continue
            out.loc[df.index[i], f"target_mature{suf}"] = True
            # 1 Liquidity score target: future mean composite (computed later in pipeline) fallback to inverse spread/depth proxy
            if "liquidity_score" in fw.columns:
                out.loc[df.index[i], f"y_liquidity_score{suf}"] = float(pd.to_numeric(fw["liquidity_score"], errors="coerce").mean())
            else:
                # proxy using spread and depth if score not present
                sp = pd.to_numeric(fw["spread_bps"], errors="coerce")
                td = pd.to_numeric(fw["total_depth_qty"], errors="coerce")
                # simple normalized proxy; real score used when available
                proxy = 50.0 + (-sp.fillna(sp.median())).rank(pct=True).mean() * 25.0 + td.fillna(td.median()).rank(pct=True).mean() * 25.0
                out.loc[df.index[i], f"y_liquidity_score{suf}"] = float(proxy) if pd.notna(proxy) else np.nan
            # regime from score (resolved after score calc; placeholder based on proxy/score value)
            # 2 Spread
            sp = pd.to_numeric(fw["spread_bps"], errors="coerce")
            out.loc[df.index[i], f"y_spread_bps{suf}"] = float(sp.mean())
            cur_spread = float(pd.to_numeric(df.iloc[i].get("spread_bps"), errors="coerce")) if pd.notna(df.iloc[i].get("spread_bps")) else np.nan
            if pd.notna(cur_spread):
                out.loc[df.index[i], f"y_spread_expansion{suf}"] = float((sp.max() - cur_spread) >= spread_thr)
            # 3 imbalance
            out.loc[df.index[i], f"y_imbalance{suf}"] = float(pd.to_numeric(fw["order_flow_imbalance"], errors="coerce").mean())
            # 4/5 buy/sell pressure
            out.loc[df.index[i], f"y_buy_pressure{suf}"] = float(pd.to_numeric(fw["buy_pressure_score"], errors="coerce").mean())
            out.loc[df.index[i], f"y_sell_pressure{suf}"] = float(pd.to_numeric(fw["sell_pressure_score"], errors="coerce").mean())
            # 6 depth
            out.loc[df.index[i], f"y_total_depth_qty{suf}"] = float(pd.to_numeric(fw["total_depth_qty"], errors="coerce").mean())
            # 7 market impact / 8 slippage (use 100k reference size both sides avg)
            bimp = pd.to_numeric(fw.get("buy_100000usdt_impact_bps"), errors="coerce")
            simp = pd.to_numeric(fw.get("sell_100000usdt_impact_bps"), errors="coerce")
            bsl = pd.to_numeric(fw.get("buy_100000usdt_slippage_bps"), errors="coerce")
            ssl = pd.to_numeric(fw.get("sell_100000usdt_slippage_bps"), errors="coerce")
            out.loc[df.index[i], f"y_market_impact_bps{suf}"] = float(np.nanmean([bimp.mean(), simp.mean()]))
            out.loc[df.index[i], f"y_slippage_bps{suf}"] = float(np.nanmean([bsl.mean(), ssl.mean()]))
            # 9 depletion
            cur_depth = float(pd.to_numeric(df.iloc[i].get("total_depth_qty"), errors="coerce")) if pd.notna(df.iloc[i].get("total_depth_qty")) else np.nan
            fut_min_depth = float(pd.to_numeric(fw["total_depth_qty"], errors="coerce").min())
            if pd.notna(cur_depth) and cur_depth > 0:
                depletion = (cur_depth - fut_min_depth) / cur_depth >= liq_det_pct
                out.loc[df.index[i], f"y_depletion{suf}"] = float(bool(depletion))
            # 10 large order activity
            lt = pd.to_numeric(fw["large_trade_count"], errors="coerce")
            out.loc[df.index[i], f"y_large_trade_intensity{suf}"] = float(lt.sum())
            out.loc[df.index[i], f"y_large_trade_event{suf}"] = float((lt.max() >= lt_thr))
            # 11 liquidation cascade
            lc = pd.to_numeric(fw["liq_event_count"], errors="coerce")
            ln = pd.to_numeric(fw["liq_notional"], errors="coerce")
            cascade = (lc.sum() >= cascade_liq_count) or (ln.sum() >= cascade_notional)
            out.loc[df.index[i], f"y_liquidation_cascade{suf}"] = float(bool(cascade))
            out.loc[df.index[i], f"y_liq_pressure_notional{suf}"] = float(ln.sum())
            buy_liq = float(pd.to_numeric(fw.get("liq_buy_notional"), errors="coerce").sum())
            sell_liq = float(pd.to_numeric(fw.get("liq_sell_notional"), errors="coerce").sum())
            if buy_liq + sell_liq > 0:
                out.loc[df.index[i], f"y_cascade_direction{suf}"] = (buy_liq - sell_liq) / (buy_liq + sell_liq)

    # regime label from realized/future score quantile-like fixed thresholds is applied later; keep numeric.
    return out


def classify_liquidity_score(score: float, thresholds: Dict[str, float]) -> str:
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return "UNKNOWN"
    if score >= float(thresholds.get("high", 75)):
        return "HIGH LIQUIDITY"
    if score >= float(thresholds.get("normal", 50)):
        return "NORMAL LIQUIDITY"
    if score >= float(thresholds.get("low", 25)):
        return "LOW LIQUIDITY"
    return "CRITICAL LIQUIDITY"
