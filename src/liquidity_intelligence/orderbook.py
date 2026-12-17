"""Order book synchronization for Binance USD-M depth streams.

Maintains a local L2 book from snapshot + incremental depthUpdate events.
Never produces features when synchronization is invalid.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd


def _to_float(x: Any) -> float:
    return float(x)


def _to_int(x: Any) -> int:
    return int(x)


@dataclass
class OrderBookSyncState:
    symbol: str
    last_update_id: Optional[int] = None
    last_event_u: Optional[int] = None
    last_event_pu: Optional[int] = None
    synced: bool = False
    last_sync_time: Optional[str] = None
    last_event_time: Optional[str] = None
    sequence_gap_count: int = 0
    resync_count: int = 0
    applied_updates: int = 0
    duplicate_updates: int = 0
    last_error: str = ""


class OrderBookSyncError(RuntimeError):
    pass


class LocalOrderBook:
    """Synchronized local order book (price->qty)."""

    def __init__(self, symbol: str = "BTCUSDT", max_levels: int = 2000):
        self.symbol = symbol.upper()
        self.max_levels = int(max_levels)
        self.bids: Dict[float, float] = {}
        self.asks: Dict[float, float] = {}
        self.state = OrderBookSyncState(symbol=self.symbol)
        self._seen_event_keys: set[Tuple[int, int]] = set()

    def reset(self, reason: str = "") -> None:
        self.bids.clear()
        self.asks.clear()
        self.state.synced = False
        self.state.last_update_id = None
        self.state.last_event_u = None
        self.state.last_event_pu = None
        self.state.last_error = reason
        if reason:
            self.state.resync_count += 1

    def _trim(self) -> None:
        if len(self.bids) > self.max_levels:
            for p in sorted(self.bids.keys())[: len(self.bids) - self.max_levels]:
                self.bids.pop(p, None)
        if len(self.asks) > self.max_levels:
            for p in sorted(self.asks.keys(), reverse=True)[: len(self.asks) - self.max_levels]:
                self.asks.pop(p, None)

    @staticmethod
    def _apply_side(side: Dict[float, float], levels: Iterable[Iterable[Any]]) -> None:
        for price_raw, qty_raw in levels:
            price = _to_float(price_raw)
            qty = _to_float(qty_raw)
            if qty <= 0.0:
                side.pop(price, None)
            else:
                side[price] = qty

    def load_snapshot(self, snapshot: Dict[str, Any], *, event_time: Optional[str] = None) -> None:
        last_update_id = _to_int(snapshot.get("lastUpdateId"))
        bids = snapshot.get("bids") or []
        asks = snapshot.get("asks") or []
        self.bids = {float(p): float(q) for p, q in bids if float(q) > 0}
        self.asks = {float(p): float(q) for p, q in asks if float(q) > 0}
        self._trim()
        self.state.last_update_id = last_update_id
        self.state.last_event_u = None
        self.state.last_event_pu = None
        self.state.synced = True
        self.state.last_sync_time = event_time or pd.Timestamp.utcnow().tz_localize("UTC").isoformat()
        self.state.last_error = ""
        self._seen_event_keys.clear()

    def can_apply_first_event(self, event: Dict[str, Any]) -> bool:
        # Binance futures: first buffered event after snapshot must satisfy U <= lastUpdateId+1 <= u
        if self.state.last_update_id is None:
            return False
        U = _to_int(event.get("U"))
        u = _to_int(event.get("u"))
        target = self.state.last_update_id + 1
        return U <= target <= u

    def apply_depth_event(self, event: Dict[str, Any], *, event_time: Optional[str] = None) -> Dict[str, Any]:
        if not self.state.synced:
            raise OrderBookSyncError("order book not synced; snapshot required")
        U = _to_int(event.get("U"))
        u = _to_int(event.get("u"))
        pu = event.get("pu")
        pu_i = _to_int(pu) if pu is not None else None
        key = (U, u)
        if key in self._seen_event_keys:
            self.state.duplicate_updates += 1
            return {"applied": False, "duplicate": True, "reason": "duplicate_event"}
        # sequence validation
        if self.state.last_event_u is None:
            if not self.can_apply_first_event(event):
                self.state.sequence_gap_count += 1
                self.state.synced = False
                self.state.last_error = "first_depth_event_does_not_bridge_snapshot"
                raise OrderBookSyncError(self.state.last_error)
        else:
            # Binance futures continuity: pu == previous u (or U == prev_u+1 fallback)
            if pu_i is not None:
                if pu_i != self.state.last_event_u:
                    self.state.sequence_gap_count += 1
                    self.state.synced = False
                    self.state.last_error = f"sequence_gap pu={pu_i} expected={self.state.last_event_u}"
                    raise OrderBookSyncError(self.state.last_error)
            else:
                if U != self.state.last_event_u + 1:
                    self.state.sequence_gap_count += 1
                    self.state.synced = False
                    self.state.last_error = f"sequence_gap U={U} expected={self.state.last_event_u + 1}"
                    raise OrderBookSyncError(self.state.last_error)
            if u <= self.state.last_event_u:
                self.state.duplicate_updates += 1
                self._seen_event_keys.add(key)
                return {"applied": False, "duplicate": True, "reason": "old_event"}

        self._apply_side(self.bids, event.get("b") or [])
        self._apply_side(self.asks, event.get("a") or [])
        self._trim()
        self.state.last_event_u = u
        self.state.last_event_pu = pu_i
        self.state.last_update_id = u
        self.state.last_event_time = event_time
        self.state.applied_updates += 1
        self._seen_event_keys.add(key)
        if len(self._seen_event_keys) > 5000:
            # keep bounded
            self._seen_event_keys = set(list(self._seen_event_keys)[-1000:])
        return {"applied": True, "duplicate": False, "U": U, "u": u, "pu": pu_i}

    def best_bid(self) -> Optional[Tuple[float, float]]:
        if not self.bids:
            return None
        p = max(self.bids)
        return p, self.bids[p]

    def best_ask(self) -> Optional[Tuple[float, float]]:
        if not self.asks:
            return None
        p = min(self.asks)
        return p, self.asks[p]

    def mid_price(self) -> Optional[float]:
        bb = self.best_bid()
        ba = self.best_ask()
        if not bb or not ba:
            return None
        return (bb[0] + ba[0]) / 2.0

    def spread(self) -> Optional[float]:
        bb = self.best_bid(); ba = self.best_ask()
        if not bb or not ba:
            return None
        return ba[0] - bb[0]

    def spread_bps(self) -> Optional[float]:
        bb = self.best_bid(); ba = self.best_ask()
        if not bb or not ba:
            return None
        mid = (bb[0] + ba[0]) / 2.0
        if mid <= 0:
            return None
        return (ba[0] - bb[0]) / mid * 10000.0

    def depth_within_bps(self, bps: float) -> Dict[str, float]:
        mid = self.mid_price()
        if mid is None or mid <= 0:
            return {"bid_qty": 0.0, "ask_qty": 0.0, "bid_notional": 0.0, "ask_notional": 0.0}
        band = mid * (bps / 10000.0)
        bid_min = mid - band
        ask_max = mid + band
        bid_qty = sum(q for p, q in self.bids.items() if p >= bid_min)
        ask_qty = sum(q for p, q in self.asks.items() if p <= ask_max)
        bid_notional = sum(p * q for p, q in self.bids.items() if p >= bid_min)
        ask_notional = sum(p * q for p, q in self.asks.items() if p <= ask_max)
        return {"bid_qty": float(bid_qty), "ask_qty": float(ask_qty), "bid_notional": float(bid_notional), "ask_notional": float(ask_notional)}

    def top_n(self, n: int = 20) -> Dict[str, List[List[float]]]:
        bids = sorted(((p, q) for p, q in self.bids.items()), key=lambda x: x[0], reverse=True)[:n]
        asks = sorted(((p, q) for p, q in self.asks.items()), key=lambda x: x[0])[:n]
        return {"bids": [[float(p), float(q)] for p, q in bids], "asks": [[float(p), float(q)] for p, q in asks]}

    def total_depth(self, n_levels: Optional[int] = None) -> Dict[str, float]:
        bids = sorted(self.bids.items(), key=lambda x: x[0], reverse=True)
        asks = sorted(self.asks.items(), key=lambda x: x[0])
        if n_levels is not None:
            bids = bids[:n_levels]
            asks = asks[:n_levels]
        bid_qty = float(sum(q for _, q in bids))
        ask_qty = float(sum(q for _, q in asks))
        return {
            "bid_qty": bid_qty,
            "ask_qty": ask_qty,
            "bid_notional": float(sum(p*q for p,q in bids)),
            "ask_notional": float(sum(p*q for p,q in asks)),
            "total_qty": bid_qty + ask_qty,
            "total_notional": float(sum(p*q for p,q in bids) + sum(p*q for p,q in asks)),
        }

    def imbalance(self, n_levels: int = 20) -> Optional[float]:
        d = self.total_depth(n_levels=n_levels)
        denom = d["bid_qty"] + d["ask_qty"]
        if denom <= 0:
            return None
        return (d["bid_qty"] - d["ask_qty"]) / denom

    def estimate_market_order(self, side: str, notional_usdt: float) -> Dict[str, Any]:
        """Estimate execution against current visible book. No extrapolation beyond visible depth."""
        side = side.lower().strip()
        assert side in {"buy", "sell"}
        remaining = float(notional_usdt)
        levels = sorted(self.asks.items(), key=lambda x: x[0]) if side == "buy" else sorted(self.bids.items(), key=lambda x: x[0], reverse=True)
        filled_notional = 0.0
        filled_qty = 0.0
        worst_price = None
        best_price = levels[0][0] if levels else None
        vwap = None
        for price, qty in levels:
            level_notional = price * qty
            take_notional = min(remaining, level_notional)
            take_qty = take_notional / price if price > 0 else 0.0
            filled_notional += take_notional
            filled_qty += take_qty
            remaining -= take_notional
            worst_price = price
            if remaining <= 1e-9:
                break
        fully_filled = remaining <= 1e-9
        if filled_qty > 0:
            vwap = filled_notional / filled_qty
        mid = self.mid_price()
        impact_bps = None
        slippage_bps = None
        if vwap is not None and best_price:
            # slippage vs best quote; impact vs mid
            if side == "buy":
                slippage_bps = (vwap - best_price) / best_price * 10000.0
                if mid:
                    impact_bps = (vwap - mid) / mid * 10000.0
            else:
                slippage_bps = (best_price - vwap) / best_price * 10000.0
                if mid:
                    impact_bps = (mid - vwap) / mid * 10000.0
        return {
            "side": side,
            "requested_notional_usdt": float(notional_usdt),
            "filled_notional_usdt": float(filled_notional),
            "filled_qty_btc": float(filled_qty),
            "unfilled_notional_usdt": float(max(0.0, remaining)),
            "fully_filled": bool(fully_filled),
            "best_price": float(best_price) if best_price is not None else None,
            "worst_price": float(worst_price) if worst_price is not None else None,
            "vwap_price": float(vwap) if vwap is not None else None,
            "mid_price": float(mid) if mid is not None else None,
            "expected_slippage_bps": float(slippage_bps) if slippage_bps is not None else None,
            "expected_market_impact_bps": float(impact_bps) if impact_bps is not None else None,
            "available_levels_used": int(sum(1 for _ in levels)) if levels else 0,
            "extrapolated": not fully_filled,
        }
