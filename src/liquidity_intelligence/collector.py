"""Binance USD-M market data collection (REST + optional websocket).

This module stores real collected data only. It never fabricates order book history.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

import pandas as pd
import requests

from src.market_data import render_request_url

from .config import LiquidityIntelligenceSettings
from .features import add_rolling_features, build_feature_row
from .orderbook import LocalOrderBook, OrderBookSyncError
from .score import compute_liquidity_score
from .storage import append_jsonl, atomic_write_json, ensure_dir, partition_path, read_json, utc_now_iso, write_dataset_metadata


def utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _iso(ts: Any = None) -> str:
    if ts is None:
        return utc_now_iso()
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return t.isoformat()


class BinanceFuturesMarketClient:
    def __init__(self, settings: LiquidityIntelligenceSettings, session: Optional[requests.Session] = None):
        self.settings = settings
        self.base = str(settings.collector.get("rest_base_url", "https://fapi.binance.com")).rstrip("/")
        self.session = session or requests.Session()
        self.proxy_url_template = (
            os.environ.get("BINANCE_PROXY_URL_TEMPLATE")
            or os.environ.get("BINANCE_PROXY")
            or str(settings.collector.get("proxy_url_template") or settings.collector.get("proxy") or "")
        ).strip() or "https://quantnet-fapi-relay.vercel.app/api/fetch?url={urlencoded}"

    def _request_target(self, path: str, params: Dict[str, Any]) -> tuple[str, Optional[Dict[str, Any]]]:
        params = {k: v for k, v in params.items() if v is not None}
        target_url = f"{self.base}{path}?{urlencode(params)}" if params else f"{self.base}{path}"
        if not self.proxy_url_template:
            return self.base + path, params
        return render_request_url(self.proxy_url_template, target_url), None

    def _get(self, path: str, params: Dict[str, Any]) -> Any:
        url, request_params = self._request_target(path, params)
        kwargs: Dict[str, Any] = {"timeout": 20}
        if request_params is not None:
            kwargs["params"] = request_params
        if self.proxy_url_template:
            kwargs["headers"] = {"Origin": "http://localhost"}
        r = self.session.get(url, **kwargs)
        try:
            r.raise_for_status()
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if self.proxy_url_template and status in (403, 451):
                raise RuntimeError(
                    f"Binance returned HTTP {status} through the configured proxy. "
                    "Check that the relay points to a Binance-fapi-allowed region and the template includes {url} or {urlencoded}."
                ) from exc
            if not self.proxy_url_template and status in (403, 451):
                raise RuntimeError(
                    f"Binance REST request was blocked with HTTP {status} (restricted location). "
                    "Set BINANCE_PROXY_URL_TEMPLATE (or liquidity collector proxy_url_template) to the same relay used by Download Data, "
                    "for example https://quantnet-fapi-relay.vercel.app/api/fetch?url={urlencoded}."
                ) from exc
            raise
        try:
            return r.json()
        except Exception as exc:
            if self.proxy_url_template:
                text = r.text[:300]
                raise RuntimeError(
                    "Proxy returned a non-JSON response for Binance request. "
                    "Ensure the proxy URL template is a raw passthrough and includes {url}/{urlencoded}. "
                    f"Response starts with: {text!r}"
                ) from exc
            raise

    def depth_snapshot(self, symbol: Optional[str] = None, limit: Optional[int] = None) -> Dict[str, Any]:
        return self._get("/fapi/v1/depth", {"symbol": symbol or self.settings.symbol, "limit": int(limit or self.settings.collector.get("snapshot_limit", 1000))})

    def agg_trades(self, symbol: Optional[str] = None, limit: int = 500, start_time_ms: Optional[int] = None, end_time_ms: Optional[int] = None) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {"symbol": symbol or self.settings.symbol, "limit": int(limit)}
        if start_time_ms is not None:
            params["startTime"] = int(start_time_ms)
        if end_time_ms is not None:
            params["endTime"] = int(end_time_ms)
        data = self._get("/fapi/v1/aggTrades", params)
        return list(data) if isinstance(data, list) else []

    def mark_price(self, symbol: Optional[str] = None) -> Dict[str, Any]:
        return self._get("/fapi/v1/premiumIndex", {"symbol": symbol or self.settings.symbol})

    def open_interest(self, symbol: Optional[str] = None) -> Dict[str, Any]:
        return self._get("/fapi/v1/openInterest", {"symbol": symbol or self.settings.symbol})

    def force_orders(self, symbol: Optional[str] = None, limit: int = 100, start_time_ms: Optional[int] = None) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {"symbol": symbol or self.settings.symbol, "limit": int(limit)}
        if start_time_ms is not None:
            params["startTime"] = int(start_time_ms)
        try:
            data = self._get("/fapi/v1/forceOrders", params)
        except Exception:
            return []
        return list(data) if isinstance(data, list) else []


def normalize_agg_trade(raw: Dict[str, Any], *, receive_time: Optional[str] = None) -> Dict[str, Any]:
    # Binance aggTrade fields: a, p, q, f, l, T, m
    event_time = pd.to_datetime(int(raw.get("T") or raw.get("time")), unit="ms", utc=True)
    return {
        "event_time": event_time.isoformat(),
        "receive_time": receive_time or utc_now_iso(),
        "agg_trade_id": raw.get("a"),
        "price": float(raw.get("p")),
        "qty": float(raw.get("q")),
        "quote_qty": float(raw.get("p")) * float(raw.get("q")),
        "first_trade_id": raw.get("f"),
        "last_trade_id": raw.get("l"),
        "trade_time_ms": int(raw.get("T") or raw.get("time")),
        "is_buyer_maker": bool(raw.get("m")),
        # aggressor side: buyer initiated when m == False
        "aggressor_side": "sell" if bool(raw.get("m")) else "buy",
    }


def normalize_force_order(raw: Dict[str, Any], *, receive_time: Optional[str] = None) -> Dict[str, Any]:
    t = raw.get("time") or raw.get("T")
    event_time = pd.to_datetime(int(t), unit="ms", utc=True) if t is not None else utc_now()
    o = raw.get("o", raw)
    side = str(o.get("side") or raw.get("side") or "").upper()
    price = float(o.get("averagePrice") or o.get("price") or raw.get("price") or 0.0)
    qty = float(o.get("executedQty") or o.get("origQty") or raw.get("qty") or 0.0)
    return {
        "event_time": event_time.isoformat(),
        "receive_time": receive_time or utc_now_iso(),
        "symbol": o.get("symbol") or raw.get("symbol"),
        "side": side,
        "price": price,
        "qty": qty,
        "notional": price * qty,
        "status": o.get("status") or raw.get("status"),
        "order_type": o.get("type") or raw.get("type"),
        "time_in_force": o.get("timeInForce") or raw.get("timeInForce"),
        "raw_trade_time_ms": int(t) if t is not None else None,
    }


def normalize_depth_update(raw: Dict[str, Any], *, receive_time: Optional[str] = None) -> Dict[str, Any]:
    # raw from websocket depthUpdate event or REST-like dict
    et = raw.get("E") or raw.get("T") or raw.get("eventTime")
    tt = raw.get("T") or raw.get("transactionTime")
    event_time = pd.to_datetime(int(et), unit="ms", utc=True) if et is not None else utc_now()
    tx_time = pd.to_datetime(int(tt), unit="ms", utc=True) if tt is not None else None
    return {
        "event_time": event_time.isoformat(),
        "transaction_time": tx_time.isoformat() if tx_time is not None else None,
        "receive_time": receive_time or utc_now_iso(),
        "symbol": raw.get("s") or raw.get("symbol"),
        "U": raw.get("U") or raw.get("firstUpdateId"),
        "u": raw.get("u") or raw.get("finalUpdateId"),
        "pu": raw.get("pu") or raw.get("prevFinalUpdateId"),
        "bids": raw.get("b") or raw.get("bids") or [],
        "asks": raw.get("a") or raw.get("asks") or [],
    }


def _book_snapshot_row(book: LocalOrderBook, *, event_time: str, receive_time: str, snapshot_last_update_id: int, source: str) -> Dict[str, Any]:
    return {
        "event_time": event_time,
        "receive_time": receive_time,
        "symbol": book.symbol,
        "source": source,
        "last_update_id": int(snapshot_last_update_id),
        "best_bid": book.best_bid()[0] if book.best_bid() else None,
        "best_ask": book.best_ask()[0] if book.best_ask() else None,
        "mid_price": book.mid_price(),
        "spread_bps": book.spread_bps(),
        "bids_json": json.dumps([[p,q] for p,q in sorted(book.bids.items(), reverse=True)[:200]]),
        "asks_json": json.dumps([[p,q] for p,q in sorted(book.asks.items())[:200]]),
    }


def collect_snapshot_once(settings: LiquidityIntelligenceSettings, client: Optional[BinanceFuturesMarketClient] = None) -> Dict[str, Any]:
    settings.ensure_dirs()
    client = client or BinanceFuturesMarketClient(settings)
    receive_time = utc_now_iso()
    snap = client.depth_snapshot()
    event_time = utc_now_iso()  # REST snapshot has no exchange event timestamp; keep receive time explicit
    book = LocalOrderBook(settings.symbol, max_levels=int(settings.collector.get("max_book_levels", 2000)))
    book.load_snapshot(snap, event_time=event_time)
    row = _book_snapshot_row(book, event_time=event_time, receive_time=receive_time, snapshot_last_update_id=int(snap["lastUpdateId"]), source="rest_snapshot")
    day = pd.Timestamp(event_time)
    out = partition_path(settings.snapshots_dir(), day, "book_snapshot")
    ensure_dir(out.parent)
    pd.DataFrame([row]).to_parquet(out, index=False)

    # also compute and store one derived feature row from snapshot + recent trades/liquidations
    try:
        trades_raw = client.agg_trades(limit=500)
    except Exception:
        trades_raw = []
    trades = [normalize_agg_trade(t, receive_time=receive_time) for t in trades_raw]
    try:
        liqs_raw = client.force_orders(limit=100)
    except Exception:
        liqs_raw = []
    liqs = [normalize_force_order(x, receive_time=receive_time) for x in liqs_raw]
    try:
        mark = client.mark_price()
        mark_price = float(mark.get("markPrice")) if mark.get("markPrice") is not None else None
        funding = float(mark.get("lastFundingRate")) if mark.get("lastFundingRate") is not None else None
    except Exception:
        mark_price = None; funding = None
    try:
        oi = client.open_interest()
        open_interest = float(oi.get("openInterest")) if oi.get("openInterest") is not None else None
    except Exception:
        open_interest = None

    # load last feature row for deltas
    prev = None
    feat_files = sorted(settings.derived_dir().rglob("*.parquet"))
    if feat_files:
        try:
            prev_df = pd.read_parquet(feat_files[-1])
            if not prev_df.empty:
                prev = prev_df.iloc[-1].to_dict()
        except Exception:
            prev = None
    feat = build_feature_row(feature_time=utc_now(), symbol=settings.symbol, exchange=settings.exchange, book=book, trades=trades, liquidations=liqs, mark_price=mark_price, funding_rate=funding, open_interest=open_interest, prev=prev, settings=settings.raw)
    feat["feature_source"] = "rest_snapshot_poll"
    feat_out = partition_path(settings.derived_dir(), pd.Timestamp(feat["feature_time"]), "micro_features")
    ensure_dir(feat_out.parent)
    pd.DataFrame([feat]).to_parquet(feat_out, index=False)

    # raw trades/liquidations storage (normalized)
    if trades:
        tdf = pd.DataFrame(trades)
        out_t = partition_path(settings.trades_dir(), pd.Timestamp(trades[-1]["event_time"]), "agg_trades")
        ensure_dir(out_t.parent)
        tdf.to_parquet(out_t, index=False)
    if liqs:
        ldf = pd.DataFrame(liqs)
        out_l = partition_path(settings.liquidations_dir(), pd.Timestamp(liqs[-1]["event_time"]), "liquidations")
        ensure_dir(out_l.parent)
        ldf.to_parquet(out_l, index=False)

    coverage = write_dataset_metadata(settings, extra={"last_collection": {"mode": "rest_snapshot_poll", "event_time": event_time, "receive_time": receive_time, "rows_written": {"snapshots": 1, "derived": 1, "trades": len(trades), "liquidations": len(liqs)}}})
    return {"snapshot_path": str(out), "feature_path": str(feat_out), "trades": len(trades), "liquidations": len(liqs), "coverage_generated_at": coverage.get("generated_at")}


@dataclass
class CollectorStats:
    started_at: str = field(default_factory=utc_now_iso)
    last_event_time: Optional[str] = None
    last_receive_time: Optional[str] = None
    snapshots: int = 0
    depth_updates: int = 0
    trades: int = 0
    liquidations: int = 0
    derived_rows: int = 0
    reconnects: int = 0
    sequence_gaps: int = 0
    errors: List[str] = field(default_factory=list)


class LiquidityCollector:
    """Websocket collector with REST snapshot sync for Binance USD-M.

    Runs until stopped. Stores raw + derived data as parquet partitions.
    """

    def __init__(self, settings: LiquidityIntelligenceSettings):
        self.settings = settings
        self.client = BinanceFuturesMarketClient(settings)
        self.book = LocalOrderBook(settings.symbol, max_levels=int(settings.collector.get("max_book_levels", 2000)))
        self.stats = CollectorStats()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._recent_trades: List[Dict[str, Any]] = []
        self._recent_liqs: List[Dict[str, Any]] = []
        self._last_mark: Optional[float] = None
        self._last_funding: Optional[float] = None
        self._last_oi: Optional[float] = None
        self._last_feature_ts: float = 0.0
        self._last_snapshot_ts: float = 0.0

    def stop(self) -> None:
        self._stop.set()

    def _log_error(self, msg: str) -> None:
        self.stats.errors = (self.stats.errors + [f"{utc_now_iso()} {msg}"])[:50]

    def _sync_snapshot(self) -> None:
        snap = self.client.depth_snapshot()
        et = utc_now_iso()
        self.book.load_snapshot(snap, event_time=et)
        row = _book_snapshot_row(self.book, event_time=et, receive_time=utc_now_iso(), snapshot_last_update_id=int(snap["lastUpdateId"]), source="rest_snapshot")
        out = partition_path(self.settings.snapshots_dir(), utc_now(), "book_snapshot")
        ensure_dir(out.parent)
        pd.DataFrame([row]).to_parquet(out, index=False)
        self.stats.snapshots += 1
        self._last_snapshot_ts = time.time()

    def _handle_depth(self, raw: Dict[str, Any]) -> None:
        evt = normalize_depth_update(raw, receive_time=utc_now_iso())
        if not self.book.state.synced:
            return
        try:
            res = self.book.apply_depth_event({"U": evt["U"], "u": evt["u"], "pu": evt["pu"], "b": evt["bids"], "a": evt["asks"]}, event_time=evt["event_time"])
            if res.get("applied"):
                self.stats.depth_updates += 1
                # persist compact update row (top changes); full bids/asks stored as json
                row = {k: evt.get(k) for k in ["event_time","transaction_time","receive_time","symbol","U","u","pu"]}
                row["bids_json"] = json.dumps(evt.get("bids", [])[:100])
                row["asks_json"] = json.dumps(evt.get("asks", [])[:100])
                out = partition_path(self.settings.depth_updates_dir(), pd.Timestamp(evt["event_time"]), "depth_update")
                ensure_dir(out.parent)
                pd.DataFrame([row]).to_parquet(out, index=False)
        except OrderBookSyncError as e:
            self.stats.sequence_gaps = self.book.state.sequence_gap_count
            self._log_error(f"depth_sync_error:{e}")
            try:
                self._sync_snapshot()
            except Exception as e2:
                self._log_error(f"snapshot_resync_failed:{e2}")

    def _handle_trade(self, raw: Dict[str, Any]) -> None:
        t = normalize_agg_trade(raw, receive_time=utc_now_iso())
        with self._lock:
            self._recent_trades.append(t)
            if len(self._recent_trades) > 5000:
                self._recent_trades = self._recent_trades[-2000:]
        self.stats.trades += 1
        out = partition_path(self.settings.trades_dir(), pd.Timestamp(t["event_time"]), "agg_trade")
        ensure_dir(out.parent)
        pd.DataFrame([t]).to_parquet(out, index=False)

    def _handle_mark(self, raw: Dict[str, Any]) -> None:
        p = raw.get("p") or raw.get("markPrice")
        r = raw.get("r") or raw.get("lastFundingRate")
        if p is not None:
            self._last_mark = float(p)
        if r is not None:
            self._last_funding = float(r)

    def _handle_liquidation(self, raw: Dict[str, Any]) -> None:
        o = raw.get("o", raw)
        evt = normalize_force_order(o, receive_time=utc_now_iso())
        with self._lock:
            self._recent_liqs.append(evt)
            if len(self._recent_liqs) > 1000:
                self._recent_liqs = self._recent_liqs[-500:]
        self.stats.liquidations += 1
        out = partition_path(self.settings.liquidations_dir(), pd.Timestamp(evt["event_time"]), "liquidation")
        ensure_dir(out.parent)
        pd.DataFrame([evt]).to_parquet(out, index=False)

    def _maybe_emit_features(self) -> None:
        now = time.time()
        interval = float(self.settings.collector.get("feature_interval_s", 60))
        if now - self._last_feature_ts < interval:
            return
        if not self.book.state.synced or self.book.mid_price() is None:
            return
        with self._lock:
            trades = list(self._recent_trades)
            liqs = list(self._recent_liqs)
            self._recent_trades = []
            self._recent_liqs = []
        prev = None
        feat_files = sorted(self.settings.derived_dir().rglob("*.parquet"))
        if feat_files:
            try:
                prev_df = pd.read_parquet(feat_files[-1])
                if not prev_df.empty:
                    prev = prev_df.iloc[-1].to_dict()
            except Exception:
                prev = None
        row = build_feature_row(feature_time=utc_now(), symbol=self.settings.symbol, exchange=self.settings.exchange, book=self.book, trades=trades, liquidations=liqs, mark_price=self._last_mark, funding_rate=self._last_funding, open_interest=self._last_oi, prev=prev, settings=self.settings.raw)
        row["feature_source"] = "ws_live"
        out = partition_path(self.settings.derived_dir(), utc_now(), "micro_features")
        ensure_dir(out.parent)
        pd.DataFrame([row]).to_parquet(out, index=False)
        self.stats.derived_rows += 1
        self._last_feature_ts = now

    def _poll_open_interest(self) -> None:
        try:
            oi = self.client.open_interest()
            if oi.get("openInterest") is not None:
                self._last_oi = float(oi["openInterest"])
        except Exception:
            pass

    def run_ws(self, duration_s: Optional[int] = None) -> CollectorStats:
        """Run websocket collection loop. Requires websocket-client package."""
        try:
            import websocket  # type: ignore
        except Exception as e:
            raise RuntimeError("websocket-client package is required for live websocket collection") from e

        self.settings.ensure_dirs()
        end = time.time() + duration_s if duration_s else None
        backoff = float(self.settings.collector.get("reconnect_delay_s", 5))
        max_backoff = float(self.settings.collector.get("max_reconnect_delay_s", 60))
        streams = "/".join([
            self.settings.collector.get("depth_stream", f"{self.settings.symbol.lower()}@depth@100ms"),
            self.settings.collector.get("trade_stream", f"{self.settings.symbol.lower()}@aggTrade"),
            self.settings.collector.get("mark_stream", f"{self.settings.symbol.lower()}@markPrice@1s"),
            self.settings.collector.get("liquidation_stream", f"{self.settings.symbol.lower()}@forceOrder"),
        ])
        url = str(self.settings.collector.get("ws_base_url", "wss://fstream.binance.com/stream")).rstrip("/") + "?streams=" + streams

        while not self._stop.is_set():
            if end is not None and time.time() >= end:
                break
            try:
                self._sync_snapshot()
                self._poll_open_interest()
            except Exception as e:
                self._log_error(f"initial_snapshot_failed:{e}")
                time.sleep(backoff)
                backoff = min(max_backoff, backoff * 2)
                continue

            ws = None
            try:
                ws = websocket.create_connection(url, timeout=30)
                backoff = float(self.settings.collector.get("reconnect_delay_s", 5))
                last_oi_poll = time.time()
                while not self._stop.is_set():
                    if end is not None and time.time() >= end:
                        self.stop(); break
                    ws.settimeout(1.0)
                    try:
                        msg = ws.recv()
                    except websocket.WebSocketTimeoutException:
                        msg = None
                    if msg:
                        self.stats.last_receive_time = utc_now_iso()
                        try:
                            payload = json.loads(msg)
                            data = payload.get("data", payload)
                            stream = payload.get("stream", "")
                            evt = data.get("e")
                            if evt == "depthUpdate" or "depth" in stream:
                                self._handle_depth(data)
                            elif evt == "aggTrade" or "aggTrade" in stream:
                                self._handle_trade(data)
                            elif evt == "markPriceUpdate" or "markPrice" in stream:
                                self._handle_mark(data)
                            elif evt == "forceOrder" or "forceOrder" in stream:
                                self._handle_liquidation(data)
                        except Exception as e:
                            self._log_error(f"msg_parse:{e}")
                    # periodic actions
                    if time.time() - self._last_snapshot_ts > float(self.settings.collector.get("snapshot_interval_s", 60)):
                        try:
                            self._sync_snapshot()
                        except Exception as e:
                            self._log_error(f"snapshot_refresh_failed:{e}")
                    if time.time() - last_oi_poll > float(self.settings.collector.get("open_interest_poll_s", 60)):
                        self._poll_open_interest(); last_oi_poll = time.time()
                    self._maybe_emit_features()
            except Exception as e:
                self.stats.reconnects += 1
                self._log_error(f"ws_error:{e}")
            finally:
                try:
                    if ws is not None:
                        ws.close()
                except Exception:
                    pass
            if not self._stop.is_set():
                time.sleep(backoff)
                backoff = min(max_backoff, backoff * 2)

        write_dataset_metadata(self.settings, extra={"collector_stats": self.stats.__dict__})
        return self.stats
