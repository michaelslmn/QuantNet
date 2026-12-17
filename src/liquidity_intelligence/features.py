"""Derived microstructure feature construction.

All features are causal: computed from data observed at or before feature_time.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .orderbook import LocalOrderBook


def _safe_div(a: float, b: float) -> Optional[float]:
    if b is None or b == 0:
        return None
    return float(a) / float(b)


def _rolling_z(series: pd.Series, window: int) -> pd.Series:
    m = series.rolling(window, min_periods=max(10, window // 4)).mean()
    s = series.rolling(window, min_periods=max(10, window // 4)).std(ddof=0)
    return (series - m) / s.replace(0.0, np.nan)


def orderbook_snapshot_features(book: LocalOrderBook, *, bps_levels: List[int], impact_sizes: List[float], prev: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    bb = book.best_bid(); ba = book.best_ask()
    mid = book.mid_price()
    spread = book.spread()
    spread_bps = book.spread_bps()
    total = book.total_depth(n_levels=None)
    top20 = book.total_depth(n_levels=20)
    imb_top = book.imbalance(n_levels=20)
    imb_50 = book.imbalance(n_levels=50)
    imb_10 = book.imbalance(n_levels=10)
    bid_qty = total["bid_qty"]; ask_qty = total["ask_qty"]
    total_qty = total["total_qty"]
    total_notional = total["total_notional"]
    depth_imbalance = _safe_div((bid_qty - ask_qty), (bid_qty + ask_qty)) if (bid_qty + ask_qty) > 0 else None
    out: Dict[str, Any] = {
        "best_bid": bb[0] if bb else None,
        "best_bid_qty": bb[1] if bb else None,
        "best_ask": ba[0] if ba else None,
        "best_ask_qty": ba[1] if ba else None,
        "mid_price": mid,
        "spread": spread,
        "spread_bps": spread_bps,
        "bid_depth_qty": bid_qty,
        "ask_depth_qty": ask_qty,
        "total_depth_qty": total_qty,
        "bid_depth_notional": total["bid_notional"],
        "ask_depth_notional": total["ask_notional"],
        "total_depth_notional": total_notional,
        "depth_imbalance": depth_imbalance,
        "top20_bid_qty": top20["bid_qty"],
        "top20_ask_qty": top20["ask_qty"],
        "imbalance_top10": imb_10,
        "imbalance_top20": imb_top,
        "imbalance_top50": imb_50,
        "book_levels_bid": len(book.bids),
        "book_levels_ask": len(book.asks),
    }
    # multi-level depth within basis points
    for bps in bps_levels:
        d = book.depth_within_bps(float(bps))
        out[f"bid_depth_{int(bps)}bps_qty"] = d["bid_qty"]
        out[f"ask_depth_{int(bps)}bps_qty"] = d["ask_qty"]
        out[f"total_depth_{int(bps)}bps_qty"] = d["bid_qty"] + d["ask_qty"]
        out[f"bid_depth_{int(bps)}bps_notional"] = d["bid_notional"]
        out[f"ask_depth_{int(bps)}bps_notional"] = d["ask_notional"]
        denom = d["bid_qty"] + d["ask_qty"]
        out[f"imbalance_{int(bps)}bps"] = ((d["bid_qty"] - d["ask_qty"]) / denom) if denom > 0 else None
    # execution / impact / slippage estimates at configured sizes (instantaneous book sweep)
    for size in impact_sizes:
        for side in ("buy", "sell"):
            est = book.estimate_market_order(side, float(size))
            pfx = f"{side}_{int(size)}usdt"
            out[f"{pfx}_slippage_bps"] = est["expected_slippage_bps"]
            out[f"{pfx}_impact_bps"] = est["expected_market_impact_bps"]
            out[f"{pfx}_vwap"] = est["vwap_price"]
            out[f"{pfx}_filled_notional"] = est["filled_notional_usdt"]
            out[f"{pfx}_unfilled_notional"] = est["unfilled_notional_usdt"]
            out[f"{pfx}_fully_filled"] = bool(est["fully_filled"])
    # asymmetry
    ref_size = impact_sizes[min(2, len(impact_sizes)-1)] if impact_sizes else 100000
    buy = out.get(f"buy_{int(ref_size)}usdt_slippage_bps")
    sell = out.get(f"sell_{int(ref_size)}usdt_slippage_bps")
    if buy is not None and sell is not None:
        out[f"exec_asymmetry_{int(ref_size)}usdt_bps"] = float(buy) - float(sell)
    else:
        out[f"exec_asymmetry_{int(ref_size)}usdt_bps"] = None

    # changes vs previous snapshot (liquidity additions/withdrawals proxy)
    if prev:
        for k in ["bid_depth_qty","ask_depth_qty","total_depth_qty","bid_depth_notional","ask_depth_notional","total_depth_notional","spread_bps","mid_price"]:
            pv = prev.get(k)
            cv = out.get(k)
            if pv is not None and cv is not None:
                out[f"{k}_delta"] = float(cv) - float(pv)
                out[f"{k}_pct_change"] = ((float(cv) - float(pv)) / abs(float(pv))) if float(pv) != 0 else None
            else:
                out[f"{k}_delta"] = None
                out[f"{k}_pct_change"] = None
        # withdrawals / additions
        for side in ["bid", "ask"]:
            d = out.get(f"{side}_depth_qty_delta")
            if d is None:
                out[f"{side}_liquidity_added_qty"] = None
                out[f"{side}_liquidity_withdrawn_qty"] = None
            else:
                out[f"{side}_liquidity_added_qty"] = float(max(d, 0.0))
                out[f"{side}_liquidity_withdrawn_qty"] = float(max(-d, 0.0))
    else:
        for k in ["bid_depth_qty","ask_depth_qty","total_depth_qty","bid_depth_notional","ask_depth_notional","total_depth_notional","spread_bps","mid_price"]:
            out[f"{k}_delta"] = None
            out[f"{k}_pct_change"] = None
        for side in ["bid", "ask"]:
            out[f"{side}_liquidity_added_qty"] = None
            out[f"{side}_liquidity_withdrawn_qty"] = None
    return out


def trade_flow_features(trades: List[Dict[str, Any]], *, large_trade_quantile: float, large_trade_lookback: int) -> Dict[str, Any]:
    """Compute aggressive flow features from a list of normalized trades.
    Each trade: {qty, price, quote_qty, is_buyer_maker, event_time}.
    Binance aggTrade: isBuyerMaker True means seller was aggressor.
    """
    if not trades:
        return {
            "trade_count": 0, "buy_trade_count": 0, "sell_trade_count": 0,
            "aggressive_buy_qty": 0.0, "aggressive_sell_qty": 0.0,
            "aggressive_buy_notional": 0.0, "aggressive_sell_notional": 0.0,
            "net_taker_qty": 0.0, "net_taker_notional": 0.0,
            "buy_sell_qty_ratio": None, "trade_intensity_qty_per_s": None,
            "large_trade_count": 0, "large_buy_count": 0, "large_sell_count": 0,
            "large_trade_qty": 0.0, "large_buy_qty": 0.0, "large_sell_qty": 0.0,
            "large_trade_notional": 0.0,
        }
    df = pd.DataFrame(trades)
    for col in ["qty", "price", "quote_qty"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "quote_qty" not in df.columns or df["quote_qty"].isna().all():
        df["quote_qty"] = df["qty"] * df["price"]
    # aggressor side: buyer initiated when is_buyer_maker == False
    is_buyer_maker = df.get("is_buyer_maker")
    if is_buyer_maker is None:
        # unknown: treat as neutral (cannot infer)
        agg_buy = pd.Series(False, index=df.index)
        agg_sell = pd.Series(False, index=df.index)
    else:
        bm = is_buyer_maker.astype(bool)
        agg_buy = ~bm
        agg_sell = bm
    buy_qty = float(df.loc[agg_buy, "qty"].sum())
    sell_qty = float(df.loc[agg_sell, "qty"].sum())
    buy_notional = float(df.loc[agg_buy, "quote_qty"].sum())
    sell_notional = float(df.loc[agg_sell, "quote_qty"].sum())
    total_qty = float(df["qty"].sum())
    # large trade threshold from recent lookback quantile
    qty_series = pd.to_numeric(df["qty"], errors="coerce").dropna()
    lookback = qty_series.tail(int(large_trade_lookback))
    threshold = float(lookback.quantile(float(large_trade_quantile))) if len(lookback) >= 20 else float(lookback.quantile(0.99) if len(lookback) else np.inf)
    large = df[df["qty"] >= threshold] if np.isfinite(threshold) else df.iloc[0:0]
    large_buy = large.loc[agg_buy.reindex(large.index, fill_value=False)] if not large.empty else large
    large_sell = large.loc[agg_sell.reindex(large.index, fill_value=False)] if not large.empty else large
    # intensity
    ts = pd.to_datetime(df.get("event_time"), utc=True, errors="coerce")
    duration_s = None
    if ts.notna().sum() >= 2:
        duration_s = max((ts.max() - ts.min()).total_seconds(), 1.0)
    return {
        "trade_count": int(len(df)),
        "buy_trade_count": int(agg_buy.sum()),
        "sell_trade_count": int(agg_sell.sum()),
        "aggressive_buy_qty": buy_qty,
        "aggressive_sell_qty": sell_qty,
        "aggressive_buy_notional": buy_notional,
        "aggressive_sell_notional": sell_notional,
        "net_taker_qty": buy_qty - sell_qty,
        "net_taker_notional": buy_notional - sell_notional,
        "buy_sell_qty_ratio": (buy_qty / sell_qty) if sell_qty > 0 else None,
        "trade_intensity_qty_per_s": (total_qty / duration_s) if duration_s else None,
        "trade_arrival_per_s": (len(df) / duration_s) if duration_s else None,
        "large_trade_threshold_qty": threshold if np.isfinite(threshold) else None,
        "large_trade_count": int(len(large)),
        "large_buy_count": int(len(large_buy)),
        "large_sell_count": int(len(large_sell)),
        "large_trade_qty": float(large["qty"].sum()) if not large.empty else 0.0,
        "large_buy_qty": float(large_buy["qty"].sum()) if not large_buy.empty else 0.0,
        "large_sell_qty": float(large_sell["qty"].sum()) if not large_sell.empty else 0.0,
        "large_trade_notional": float(large["quote_qty"].sum()) if not large.empty else 0.0,
    }


def build_feature_row(*, feature_time: pd.Timestamp, symbol: str, exchange: str, book: LocalOrderBook, trades: List[Dict[str, Any]], liquidations: List[Dict[str, Any]], mark_price: Optional[float], funding_rate: Optional[float], open_interest: Optional[float], prev: Optional[Dict[str, Any]], settings: Dict[str, Any]) -> Dict[str, Any]:
    bps_levels = [int(x) for x in settings.get("features", {}).get("depth_bps_levels", [1,5,10,25])]
    impact_sizes = [float(x) for x in settings.get("features", {}).get("impact_order_sizes_usdt", [10000,50000,100000,250000,500000,1000000])]
    row = orderbook_snapshot_features(book, bps_levels=bps_levels, impact_sizes=impact_sizes, prev=prev)
    flow = trade_flow_features(trades, large_trade_quantile=float(settings.get("features",{}).get("large_trade_quantile",0.99)), large_trade_lookback=int(settings.get("features",{}).get("large_trade_lookback",500)))
    row.update(flow)
    # liquidations in window
    liq_df = pd.DataFrame(liquidations) if liquidations else pd.DataFrame()
    if not liq_df.empty:
        for col in ["qty","price"]:
            if col in liq_df.columns:
                liq_df[col] = pd.to_numeric(liq_df[col], errors="coerce")
        liq_df["notional"] = liq_df.get("qty", 0) * liq_df.get("price", 0)
        side = liq_df.get("side", pd.Series(dtype=str)).astype(str).str.upper()
        row["liq_event_count"] = int(len(liq_df))
        row["liq_notional"] = float(liq_df["notional"].sum())
        row["liq_buy_notional"] = float(liq_df.loc[side == "BUY", "notional"].sum()) if "side" in liq_df.columns else None
        row["liq_sell_notional"] = float(liq_df.loc[side == "SELL", "notional"].sum()) if "side" in liq_df.columns else None
    else:
        row["liq_event_count"] = 0
        row["liq_notional"] = 0.0
        row["liq_buy_notional"] = 0.0
        row["liq_sell_notional"] = 0.0
    row["mark_price"] = mark_price
    row["funding_rate"] = funding_rate
    row["open_interest"] = open_interest
    row["feature_time"] = pd.Timestamp(feature_time).tz_convert("UTC").isoformat() if pd.Timestamp(feature_time).tzinfo else pd.Timestamp(feature_time).tz_localize("UTC").isoformat()
    row["symbol"] = symbol
    row["exchange"] = exchange
    row["book_synced"] = bool(book.state.synced)
    row["sequence_gap_count"] = int(book.state.sequence_gap_count)
    row["resync_count"] = int(book.state.resync_count)
    row["applied_updates"] = int(book.state.applied_updates)
    # derived pressure scores (simple transparent)
    buy = row.get("aggressive_buy_notional") or 0.0
    sell = row.get("aggressive_sell_notional") or 0.0
    denom = buy + sell
    row["buy_pressure_score"] = (buy / denom) if denom > 0 else None
    row["sell_pressure_score"] = (sell / denom) if denom > 0 else None
    row["order_flow_imbalance"] = ((buy - sell) / denom) if denom > 0 else None
    return row


def add_rolling_features(df: pd.DataFrame, windows_s: List[int], feature_interval_s: int) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df.copy()
    out["feature_time"] = pd.to_datetime(out["feature_time"], utc=True, errors="coerce")
    out = out.sort_values("feature_time").reset_index(drop=True)
    # basic returns/volatility
    if "mid_price" in out.columns:
        out["mid_return_1"] = out["mid_price"].astype(float).pct_change()
        out["mid_log_return_1"] = np.log(out["mid_price"].astype(float)).diff()
    for w_s in windows_s:
        w = max(2, int(round(w_s / max(1, feature_interval_s))))
        suffix = f"_{w_s}s"
        for col in ["spread_bps", "total_depth_qty", "depth_imbalance", "order_flow_imbalance", "net_taker_notional", "buy_pressure_score", "sell_pressure_score", "liq_notional", "mid_return_1"]:
            if col in out.columns:
                s = pd.to_numeric(out[col], errors="coerce")
                out[f"{col}_mean{suffix}"] = s.rolling(w, min_periods=max(2, w//3)).mean()
                out[f"{col}_std{suffix}"] = s.rolling(w, min_periods=max(2, w//3)).std(ddof=0)
                out[f"{col}_last{suffix}"] = s.shift(1)
                out[f"{col}_delta{suffix}"] = s - s.shift(w)
        # replenishment / persistence proxies
        if "total_depth_qty_delta" in out.columns:
            d = pd.to_numeric(out["total_depth_qty_delta"], errors="coerce")
            out[f"replenishment{suffix}"] = d.clip(lower=0).rolling(w, min_periods=2).mean()
            out[f"deterioration{suffix}"] = (-d.clip(upper=0)).rolling(w, min_periods=2).mean()
            out[f"depth_persistence{suffix}"] = (d > 0).rolling(w, min_periods=2).mean()
        if "spread_bps" in out.columns:
            sp = pd.to_numeric(out["spread_bps"], errors="coerce")
            out[f"spread_expansion_rate{suffix}"] = sp.diff().clip(lower=0).rolling(w, min_periods=2).mean()
            out[f"spread_contraction_rate{suffix}"] = (-sp.diff().clip(upper=0)).rolling(w, min_periods=2).mean()
        if "aggressive_buy_notional" in out.columns and "aggressive_sell_notional" in out.columns:
            b = pd.to_numeric(out["aggressive_buy_notional"], errors="coerce")
            s = pd.to_numeric(out["aggressive_sell_notional"], errors="coerce")
            out[f"buy_accel{suffix}"] = b.diff().rolling(w, min_periods=2).mean()
            out[f"sell_accel{suffix}"] = s.diff().rolling(w, min_periods=2).mean()
            out[f"cvd{suffix}"] = (b - s).rolling(w, min_periods=1).sum()
    # volatility
    if "mid_log_return_1" in out.columns:
        r = pd.to_numeric(out["mid_log_return_1"], errors="coerce")
        out["realized_vol_60s"] = r.rolling(max(2, int(60/max(1,feature_interval_s))), min_periods=2).std(ddof=0)
        out["realized_vol_300s"] = r.rolling(max(2, int(300/max(1,feature_interval_s))), min_periods=5).std(ddof=0)
    return out
