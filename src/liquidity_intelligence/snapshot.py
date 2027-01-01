"""Live REST liquidity snapshot for hourly alerts and trading-bot payloads.

The snapshot is built from public Binance USD-M futures endpoints only:

* REST depth snapshot (order-book liquidity, resting walls / order-block zones)
* recent aggTrade pages (aggressive buy/sell flow and large prints)
* premium index (mark price, funding rate)
* open interest

Liquidations are intentionally left unavailable here: Binance's force-order REST
endpoint requires credentials, and the public ``forceOrder`` stream needs a
continuously running websocket collector.  Nothing is fabricated when a source is
missing; partial failures are recorded in ``errors``.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

from .collector import BinanceFuturesMarketClient, normalize_agg_trade
from .orderbook import LocalOrderBook

DEFAULT_SNAPSHOT_OPTIONS: Dict[str, Any] = {
    "flow_window_minutes": 15,
    "trade_page_limit": 1000,
    "max_trade_pages": 12,
    "large_trade_min_usdt": 100000.0,
    "largest_prints": 5,
    "wall_top_n": 5,
    # 0 keeps each price level as a wall; >0 merges nearby levels into a band.
    "wall_cluster_pct": 0.0,
    "wall_max_distance_pct": 2.0,
    "wall_separation_pct": 0.05,
    "min_wall_notional_usdt": 250000.0,
    "depth_bps": 25,
    "stop_buffer_pct": 0.10,
}


def snapshot_options(raw: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Resolve snapshot options from a raw liquidity config/manifest.

    Accepts either the full config mapping (``{"liquidity_intelligence": ...}``)
    or the liquidity section / ``settings.raw`` mapping directly.
    """
    opts = dict(DEFAULT_SNAPSHOT_OPTIONS)
    source: Optional[Mapping[str, Any]] = raw
    if isinstance(source, Mapping):
        nested = source.get("liquidity_intelligence")
        if isinstance(nested, Mapping):
            source = nested
        section = source.get("snapshot")
        if isinstance(section, Mapping):
            for key, value in section.items():
                if value is not None:
                    opts[str(key)] = value
    return opts


def _finite_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _as_int(value: Any, default: int, *, minimum: int = 1) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(minimum, number)


def _as_float(value: Any, default: float, *, minimum: float = 0.0) -> float:
    number = _finite_float(value)
    if number is None:
        number = default
    return max(minimum, number)


def _utc_timestamp(now: Any = None) -> pd.Timestamp:
    if now is None:
        return pd.Timestamp.now(tz="UTC")
    ts = pd.Timestamp(now)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def fetch_recent_agg_trades(
    client: BinanceFuturesMarketClient,
    *,
    now_ms: int,
    window_minutes: float = 15.0,
    page_limit: int = 1000,
    max_pages: int = 12,
) -> List[Dict[str, Any]]:
    """Page backwards through recent aggTrades until the window is covered.

    Binance returns at most ``limit`` trades per request.  With no time range it
    returns the most recent page; passing ``endTime`` one millisecond before the
    oldest trade of that page walks backwards without gaps or overlaps.
    """
    cutoff_ms = int(now_ms - float(window_minutes) * 60_000)
    end_time: Optional[int] = None
    collected: Dict[Any, Dict[str, Any]] = {}
    for _ in range(max_pages):
        raw = client.agg_trades(limit=int(page_limit), end_time_ms=end_time)
        if not isinstance(raw, list) or not raw:
            break
        page_oldest: Optional[int] = None
        added = 0
        for item in raw:
            try:
                normalized = normalize_agg_trade(item)
            except Exception:
                continue
            trade_ms = _finite_float(normalized.get("trade_time_ms"))
            if trade_ms is None or trade_ms <= 0:
                continue
            trade_ms_i = int(trade_ms)
            if page_oldest is None or trade_ms_i < page_oldest:
                page_oldest = trade_ms_i
            if trade_ms_i < cutoff_ms:
                continue
            key: Any = normalized.get("agg_trade_id")
            if key is None:
                key = (
                    normalized.get("event_time"),
                    normalized.get("price"),
                    normalized.get("qty"),
                    normalized.get("first_trade_id"),
                    normalized.get("last_trade_id"),
                )
            if key in collected:
                continue
            collected[key] = normalized
            added += 1
        if page_oldest is None:
            break
        if page_oldest <= cutoff_ms:
            break
        if end_time is not None and page_oldest - 1 >= end_time:
            break
        if added == 0:
            break
        end_time = page_oldest - 1
    trades = [
        trade
        for trade in collected.values()
        if int(_finite_float(trade.get("trade_time_ms")) or 0) >= cutoff_ms
    ]
    trades.sort(key=lambda trade: int(trade.get("trade_time_ms") or 0))
    return trades


def _zone_members(
    candidates: List[tuple[float, float, float]], *, seed: float, radius: float
) -> List[tuple[float, float, float]]:
    return [row for row in candidates if abs(row[0] - seed) <= radius]


def _wall_zones(
    levels: Mapping[float, float],
    *,
    mid: Optional[float],
    side: str,
    options: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """Cluster large resting price levels into top-N walls on one side.

    A seed is taken from the largest notional level and levels within a narrow
    price band around it are merged into one zone.  Further seeds are taken only
    when they are separated from already chosen seeds so the result is a list of
    distinct walls rather than many near-duplicate levels.
    """
    if mid is None or mid <= 0:
        return []
    top_n = _as_int(options.get("wall_top_n"), 5)
    cluster_pct = _as_float(options.get("wall_cluster_pct"), 0.10)
    max_distance_pct = _as_float(options.get("wall_max_distance_pct"), 2.0)
    separation_pct = _as_float(options.get("wall_separation_pct"), 0.05)
    min_notional = _as_float(options.get("min_wall_notional_usdt"), 250000.0)
    radius = mid * cluster_pct / 100.0 / 2.0
    separation = mid * separation_pct / 100.0
    candidates: List[tuple[float, float, float]] = []
    for price_raw, qty_raw in levels.items():
        price = _finite_float(price_raw)
        qty = _finite_float(qty_raw)
        if price is None or qty is None or price <= 0 or qty <= 0:
            continue
        if side == "ask" and price <= mid:
            continue
        if side == "bid" and price >= mid:
            continue
        distance_pct = abs(price - mid) / mid * 100.0
        if distance_pct > max_distance_pct:
            continue
        candidates.append((price, qty, price * qty))
    candidates.sort(key=lambda row: row[2], reverse=True)
    zones: List[Dict[str, Any]] = []
    seeds: List[float] = []
    for price, _qty, _notional in candidates:
        if len(seeds) >= top_n:
            break
        if any(abs(price - seed) <= separation for seed in seeds):
            continue
        members = _zone_members(candidates, seed=price, radius=radius)
        if not members:
            continue
        total_notional = sum(row[2] for row in members)
        if total_notional < min_notional:
            continue
        total_qty = sum(row[1] for row in members)
        low = min(row[0] for row in members)
        high = max(row[0] for row in members)
        center = (
            sum(row[0] * row[2] for row in members) / total_notional
            if total_notional > 0
            else price
        )
        nearest_edge = low if side == "ask" else high
        zones.append(
            {
                "side": side,
                "low": float(low),
                "high": float(high),
                "center": float(center),
                "notional_usdt": float(total_notional),
                "qty": float(total_qty),
                "distance_pct": float(abs(nearest_edge - mid) / mid * 100.0),
                "levels": int(len(members)),
            }
        )
        seeds.append(price)
    return zones


def _flow_stats(
    trades: List[Dict[str, Any]], *, options: Mapping[str, Any]
) -> Dict[str, Any]:
    threshold = _as_float(options.get("large_trade_min_usdt"), 100000.0)
    print_limit = _as_int(options.get("largest_prints"), 5)
    empty = {
        "trade_count": 0,
        "window_start": None,
        "window_end": None,
        "coverage_seconds": 0.0,
        "buy_notional": 0.0,
        "sell_notional": 0.0,
        "net_taker_notional": 0.0,
        "buy_sell_ratio": None,
        "large_threshold_usdt": threshold,
        "large_trade_count": 0,
        "large_buy_count": 0,
        "large_sell_count": 0,
        "large_buy_notional": 0.0,
        "large_sell_notional": 0.0,
        "large_net_notional": 0.0,
        "largest_prints": [],
    }
    if not trades:
        return empty
    frame = pd.DataFrame(trades)
    for col in ("price", "qty", "quote_qty"):
        if col not in frame.columns:
            frame[col] = 0.0
        frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0.0)
    if "aggressor_side" in frame.columns:
        side = frame["aggressor_side"].astype(str).str.lower()
    elif "is_buyer_maker" in frame.columns:
        side = frame["is_buyer_maker"].astype(bool).map({True: "sell", False: "buy"})
    else:
        side = pd.Series("", index=frame.index)
    is_buy = side == "buy"
    is_sell = side == "sell"
    buy_notional = float(frame.loc[is_buy, "quote_qty"].sum())
    sell_notional = float(frame.loc[is_sell, "quote_qty"].sum())
    timestamps = pd.to_datetime(frame.get("event_time"), utc=True, errors="coerce")
    valid_ts = timestamps.dropna()
    window_start = valid_ts.min().isoformat() if not valid_ts.empty else None
    window_end = valid_ts.max().isoformat() if not valid_ts.empty else None
    coverage_s = (
        float((valid_ts.max() - valid_ts.min()).total_seconds())
        if len(valid_ts) >= 2
        else 0.0
    )
    large = frame.loc[frame["quote_qty"] >= threshold].copy()
    if not large.empty:
        large["_side"] = side.reindex(large.index).fillna("")
        large_buy = large.loc[large["_side"] == "buy"]
        large_sell = large.loc[large["_side"] == "sell"]
        large_buy_notional = float(large_buy["quote_qty"].sum())
        large_sell_notional = float(large_sell["quote_qty"].sum())
        largest = large.sort_values("quote_qty", ascending=False).head(print_limit)
        prints = []
        for _, row in largest.iterrows():
            prints.append(
                {
                    "event_time": str(row.get("event_time") or ""),
                    "price": float(row.get("price") or 0.0),
                    "qty": float(row.get("qty") or 0.0),
                    "notional_usdt": float(row.get("quote_qty") or 0.0),
                    "side": str(row.get("_side") or ""),
                }
            )
    else:
        large_buy = large_sell = large.iloc[0:0]
        large_buy_notional = large_sell_notional = 0.0
        prints = []
    return {
        "trade_count": int(len(frame)),
        "window_start": window_start,
        "window_end": window_end,
        "coverage_seconds": coverage_s,
        "buy_notional": buy_notional,
        "sell_notional": sell_notional,
        "net_taker_notional": buy_notional - sell_notional,
        "buy_sell_ratio": (buy_notional / sell_notional) if sell_notional > 0 else None,
        "large_threshold_usdt": threshold,
        "large_trade_count": int(len(large)),
        "large_buy_count": int(len(large_buy)),
        "large_sell_count": int(len(large_sell)),
        "large_buy_notional": large_buy_notional,
        "large_sell_notional": large_sell_notional,
        "large_net_notional": large_buy_notional - large_sell_notional,
        "largest_prints": prints,
    }


def _error_text(prefix: str, exc: Exception) -> str:
    return f"{prefix}: {type(exc).__name__}: {str(exc)[:240]}"


def collect_live_snapshot(
    settings: Any,
    client: Optional[BinanceFuturesMarketClient] = None,
    *,
    now: Any = None,
) -> Dict[str, Any]:
    """Collect one live REST snapshot without writing any files.

    Every source is isolated: a failure in depth, trades, mark/funding or open
    interest is recorded in ``errors`` and leaves that section empty rather than
    fabricating values or aborting the notification.
    """
    options = snapshot_options(getattr(settings, "raw", None))
    client = client or BinanceFuturesMarketClient(settings)
    now_ts = _utc_timestamp(now)
    now_iso = now_ts.isoformat()
    now_ms = int(now_ts.timestamp() * 1000)
    errors: List[str] = []

    book: Optional[LocalOrderBook] = None
    try:
        depth_raw = client.depth_snapshot(
            limit=int(settings.collector.get("snapshot_limit", 1000))
        )
        max_levels = max(
            int(settings.collector.get("max_book_levels", 200)),
            int(settings.collector.get("snapshot_limit", 1000)),
        )
        book = LocalOrderBook(settings.symbol, max_levels=max_levels)
        book.load_snapshot(depth_raw, event_time=now_iso)
    except Exception as exc:
        errors.append(_error_text("depth", exc))

    trades: List[Dict[str, Any]] = []
    try:
        trades = fetch_recent_agg_trades(
            client,
            now_ms=now_ms,
            window_minutes=_as_float(options.get("flow_window_minutes"), 15.0),
            page_limit=_as_int(options.get("trade_page_limit"), 1000),
            max_pages=_as_int(options.get("max_trade_pages"), 12),
        )
    except Exception as exc:
        errors.append(_error_text("trades", exc))

    mark_price: Optional[float] = None
    funding_rate: Optional[float] = None
    index_price: Optional[float] = None
    try:
        mark_raw = client.mark_price() or {}
        mark_price = _finite_float(mark_raw.get("markPrice"))
        funding_rate = _finite_float(mark_raw.get("lastFundingRate"))
        index_price = _finite_float(mark_raw.get("indexPrice"))
    except Exception as exc:
        errors.append(_error_text("mark_funding", exc))

    open_interest: Optional[float] = None
    open_interest_time: Optional[str] = None
    try:
        oi_raw = client.open_interest() or {}
        open_interest = _finite_float(
            oi_raw.get("openInterest") if isinstance(oi_raw, Mapping) else oi_raw
        )
        oi_ms = _finite_float(oi_raw.get("time")) if isinstance(oi_raw, Mapping) else None
        if oi_ms:
            open_interest_time = pd.to_datetime(
                int(oi_ms), unit="ms", utc=True
            ).isoformat()
    except Exception as exc:
        errors.append(_error_text("open_interest", exc))

    book_info: Optional[Dict[str, Any]] = None
    mid_price: Optional[float] = None
    spread_bps: Optional[float] = None
    ask_walls: List[Dict[str, Any]] = []
    bid_walls: List[Dict[str, Any]] = []
    supply_zones: List[Dict[str, Any]] = []
    demand_zones: List[Dict[str, Any]] = []
    if book is not None:
        try:
            mid_price = _finite_float(book.mid_price())
            spread_bps = _finite_float(book.spread_bps())
            depth_bps = _as_float(options.get("depth_bps"), 25.0)
            d_bps = book.depth_within_bps(depth_bps)
            total = book.total_depth()
            bid_notional = _finite_float(d_bps.get("bid_notional")) or 0.0
            ask_notional = _finite_float(d_bps.get("ask_notional")) or 0.0
            denom = bid_notional + ask_notional
            imbalance = ((bid_notional - ask_notional) / denom) if denom > 0 else None
            book_info = {
                "depth_bps": depth_bps,
                "bid_notional": bid_notional,
                "ask_notional": ask_notional,
                "bid_qty": _finite_float(d_bps.get("bid_qty")) or 0.0,
                "ask_qty": _finite_float(d_bps.get("ask_qty")) or 0.0,
                "imbalance": imbalance,
                "imbalance_top20": _finite_float(book.imbalance(20)),
                "total_bid_notional": _finite_float(total.get("bid_notional")) or 0.0,
                "total_ask_notional": _finite_float(total.get("ask_notional")) or 0.0,
                "bid_levels": int(len(book.bids)),
                "ask_levels": int(len(book.asks)),
                "last_update_id": book.state.last_update_id,
            }
            ask_walls_all = _wall_zones(
                book.asks, mid=mid_price, side="ask", options=options
            )
            bid_walls_all = _wall_zones(
                book.bids, mid=mid_price, side="bid", options=options
            )
            ask_walls = sorted(
                ask_walls_all, key=lambda z: z["notional_usdt"], reverse=True
            )
            bid_walls = sorted(
                bid_walls_all, key=lambda z: z["notional_usdt"], reverse=True
            )
            top_n = _as_int(options.get("wall_top_n"), 5)
            ask_walls = ask_walls[:top_n]
            bid_walls = bid_walls[:top_n]
            # Keep the largest walls, then order those by proximity for stops.
            supply_zones = sorted(ask_walls, key=lambda z: z["distance_pct"])
            demand_zones = sorted(bid_walls, key=lambda z: z["distance_pct"])
        except Exception as exc:
            errors.append(_error_text("book_features", exc))

    flow = _flow_stats(trades, options=options)
    available = bool(
        mid_price is not None
        or flow.get("trade_count", 0) > 0
        or open_interest is not None
        or funding_rate is not None
        or mark_price is not None
    )
    return {
        "captured_at": now_iso,
        "symbol": getattr(settings, "symbol", "BTCUSDT"),
        "exchange": getattr(settings, "exchange", "binance_usd_m_futures"),
        "source": "binance_usd_m_rest",
        "available": available,
        "mid_price": mid_price,
        "mark_price": mark_price,
        "index_price": index_price,
        "spread_bps": spread_bps,
        "book": book_info,
        "walls": {"ask": ask_walls, "bid": bid_walls},
        "order_blocks": {"supply": supply_zones, "demand": demand_zones},
        "flow": flow,
        "derivatives": {
            "open_interest": open_interest,
            "open_interest_time": open_interest_time,
            "funding_rate": funding_rate,
            "mark_price": mark_price,
        },
        "liquidations": None,
        "errors": errors,
        "options": {
            "flow_window_minutes": options.get("flow_window_minutes"),
            "large_trade_min_usdt": options.get("large_trade_min_usdt"),
            "stop_buffer_pct": options.get("stop_buffer_pct"),
        },
    }
