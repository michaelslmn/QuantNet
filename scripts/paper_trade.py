#!/usr/bin/env python3
"""Binance USD-M futures TESTNET executor for QuantNet hourly signals.

Reads the latest structured ``last_trade_setup`` written by
``scripts/hourly_signals.py`` to ``outputs/signals/state.json`` and trades it on
Binance Futures Testnet with fake funds (never real-money endpoints).

Trading rules enforced here:

* one position at a time;
* take profit at ``entry +/- entry * forecast_volatility`` (1.0x the 6h forecast);
* stop loss beyond the nearest opposite-side order-block zone + 0.10% buffer;
* optional holding-time limit via ``max_hold_hours`` (disabled by default, so
  positions remain open until TP/SL or manual close);
* enter only when the live mark is within ``max_order_block_distance_pct``
  (default 1.0%) of the relevant order block (supply for shorts, demand for
  longs); a mark inside the zone counts as distance 0;
* skip when there is no liquidity zone or risk/reward < 1.0;
* default 25% of current account equity as initial margin at 25x isolated
  leverage, recalculated before every new trade.

Credentials are read only from environment variables:
``BINANCE_TESTNET_API_KEY`` and ``BINANCE_TESTNET_API_SECRET``.  Use
``--dry-run`` to preview the latest signal against public testnet market data
without credentials, orders or state writes.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_DOWN, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlencode

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.telegram_notify import send_telegram  # noqa: E402

DEFAULT_PAPER_CONFIG: Dict[str, Any] = {
    "base_url": "https://testnet.binancefuture.com",
    "symbol": "BTCUSDT",
    "leverage": 25,
    "margin_pct": 25.0,
    "margin_usdt": None,
    "margin_type": "ISOLATED",
    "max_hold_hours": None,
    "min_risk_reward": 1.0,
    "max_order_block_distance_pct": 1.0,
    "max_signal_age_minutes": 90.0,
    "take_profit_vol_multiple": 1.0,
    "required_horizon": "6h",
    "working_type": "MARK_PRICE",
    "poll_seconds": 60,
    "recv_window_ms": 5000,
    "request_timeout_s": 15.0,
    "state_dir": "outputs/paper_trading",
}

DEFAULT_STOP_BUFFER_PCT = 0.10
TESTNET_BASE_URL = "https://testnet.binancefuture.com"


class TradingError(RuntimeError):
    """Recoverable trading/configuration error."""


class BinanceAPIError(TradingError):
    """Binance REST error with HTTP status / Binance code."""

    def __init__(
        self,
        message: str,
        *,
        status: Optional[int] = None,
        code: Optional[int] = None,
        endpoint: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.endpoint = endpoint


def _current_ms() -> int:
    return int(time.time() * 1000)


def _parse_timestamp_ms(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
        return int(number if abs(number) >= 1e11 else number * 1000.0)
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        try:
            parsed = datetime.fromisoformat(text.replace(" ", "T"))
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1000)


def _iso_from_ms(value_ms: Any) -> Optional[str]:
    parsed = _parse_timestamp_ms(value_ms)
    if parsed is None:
        return None
    return datetime.fromtimestamp(parsed / 1000.0, tz=timezone.utc).isoformat()


def _finite_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _to_decimal(value: Any, default: Optional[Decimal] = None) -> Optional[Decimal]:
    if value is None or isinstance(value, bool):
        return default
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return default
    return number if number.is_finite() else default


def _floor_step(value: Decimal, step: Decimal) -> Decimal:
    if step <= 0:
        return value
    return (value / step).to_integral_value(rounding=ROUND_DOWN) * step


def _ceil_step(value: Decimal, step: Decimal) -> Decimal:
    if step <= 0:
        return value
    return (value / step).to_integral_value(rounding=ROUND_CEILING) * step


def _format_decimal_step(value: Any, step: Decimal) -> str:
    number = _to_decimal(value)
    if number is None:
        return "0"
    if step > 0:
        norm = step.normalize()
        number = (number / norm).to_integral_value(rounding=ROUND_HALF_UP) * norm
        number = number.quantize(norm)
    return format(number, "f")


def _resolve_path(value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else ROOT / path


def _cfg_get(cfg: Any, dotted: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if hasattr(cfg, "get") and hasattr(cfg, "section"):
        try:
            return cfg.get(dotted, default)
        except Exception:
            pass
    cursor = cfg
    for part in dotted.split("."):
        if isinstance(cursor, Mapping) and part in cursor:
            cursor = cursor[part]
        elif hasattr(cursor, "get") and hasattr(cursor, "section"):
            try:
                cursor = cursor.get(part, default)
            except Exception:
                return default
        else:
            return default
    return cursor


def _paper_config(
    cfg: Any,
    *,
    margin_usdt: Optional[float] = None,
    margin_pct: Optional[float] = None,
    leverage: Optional[int] = None,
    state_dir: Optional[str] = None,
) -> Dict[str, Any]:
    if margin_usdt is not None and margin_pct is not None:
        raise ValueError("pass only one of margin_usdt or margin_pct")
    raw = _cfg_get(cfg, "paper_trading", {})
    raw_map: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
    merged = dict(DEFAULT_PAPER_CONFIG)
    merged.update({str(key): value for key, value in raw_map.items() if value is not None})
    if "required_horizon" not in raw_map:
        configured_horizon = _cfg_get(cfg, "volatility_forecast.primary_horizon", None)
        if configured_horizon:
            merged["required_horizon"] = str(configured_horizon)
    # Backward compatibility: a config with only margin_usdt keeps fixed sizing.
    if (
        "margin_pct" not in raw_map
        and "margin_usdt" in raw_map
        and margin_usdt is None
        and margin_pct is None
    ):
        merged["margin_pct"] = None
    if margin_usdt is not None:
        merged["margin_usdt"] = float(margin_usdt)
        merged["margin_pct"] = None
    if margin_pct is not None:
        merged["margin_pct"] = float(margin_pct)
        merged["margin_usdt"] = None
    if leverage is not None:
        merged["leverage"] = int(leverage)
    if state_dir is not None:
        merged["state_dir"] = str(state_dir)

    out: Dict[str, Any] = {}
    out["base_url"] = str(merged["base_url"]).strip().rstrip("/")
    out["symbol"] = str(merged["symbol"]).strip().upper()
    if not out["symbol"]:
        raise ValueError("paper_trading.symbol is empty")
    try:
       lev = int(float(merged["leverage"]))
    except (TypeError, ValueError):
        raise ValueError("paper_trading.leverage must be an integer") from None
    if lev < 1 or lev > 125:
        raise ValueError("paper_trading.leverage must be between 1 and 125")
    out["leverage"] = lev
    fixed_margin = (
        _finite_float(merged.get("margin_usdt"))
        if merged.get("margin_usdt") is not None
        else None
    )
    margin_pct_value = (
        _finite_float(merged.get("margin_pct"))
        if merged.get("margin_pct") is not None
        else None
    )
    if fixed_margin is not None and margin_pct_value is not None:
        raise ValueError(
            "paper_trading.margin_pct and paper_trading.margin_usdt are "
            "mutually exclusive; configure only one"
        )
    if fixed_margin is not None:
        if fixed_margin <= 0:
            raise ValueError("paper_trading.margin_usdt must be positive")
        out["margin_usdt"] = fixed_margin
        out["margin_pct"] = None
    elif margin_pct_value is not None:
        if margin_pct_value <= 0 or margin_pct_value > 100:
            raise ValueError("paper_trading.margin_pct must be between 0 and 100")
        out["margin_usdt"] = None
        out["margin_pct"] = margin_pct_value
    else:
        raise ValueError(
            "configure paper_trading.margin_pct (percentage of account equity) "
            "or paper_trading.margin_usdt (fixed margin)"
        )
    margin_type = str(merged["margin_type"]).strip().upper()
    if margin_type not in ("ISOLATED", "CROSSED"):
        raise ValueError("paper_trading.margin_type must be ISOLATED or CROSSED")
    out["margin_type"] = margin_type
    max_hold_raw = merged.get("max_hold_hours")
    if max_hold_raw is None:
        out["max_hold_hours"] = None
    else:
        max_hold = _finite_float(max_hold_raw)
        if max_hold is None or max_hold <= 0:
            raise ValueError(
                "paper_trading.max_hold_hours must be positive or null to disable"
            )
        out["max_hold_hours"] = max_hold
    min_rr = _finite_float(merged["min_risk_reward"])
    if min_rr is None or min_rr < 0:
        raise ValueError("paper_trading.min_risk_reward must be non-negative")
    out["min_risk_reward"] = min_rr
    max_ob_distance = _finite_float(merged.get("max_order_block_distance_pct", 1.0))
    if max_ob_distance is None or max_ob_distance <= 0:
        raise ValueError(
            "paper_trading.max_order_block_distance_pct must be positive"
        )
    out["max_order_block_distance_pct"] = max_ob_distance
    max_age = _finite_float(merged["max_signal_age_minutes"])
    if max_age is None or max_age <= 0:
        raise ValueError("paper_trading.max_signal_age_minutes must be positive")
    out["max_signal_age_minutes"] = max_age
    vol_mult = _finite_float(merged["take_profit_vol_multiple"])
    if vol_mult is None or vol_mult <= 0:
        raise ValueError("paper_trading.take_profit_vol_multiple must be positive")
    out["take_profit_vol_multiple"] = vol_mult
    out["required_horizon"] = str(merged["required_horizon"]).strip() or "6h"
    working_type = str(merged["working_type"]).strip().upper()
    if working_type not in ("MARK_PRICE", "CONTRACT_PRICE"):
        raise ValueError("paper_trading.working_type must be MARK_PRICE or CONTRACT_PRICE")
    out["working_type"] = working_type
    poll = int(float(merged["poll_seconds"]))
    if poll < 1:
        raise ValueError("paper_trading.poll_seconds must be at least 1")
    out["poll_seconds"] = poll
    recv = int(float(merged["recv_window_ms"]))
    if recv < 1000:
        raise ValueError("paper_trading.recv_window_ms must be at least 1000")
    out["recv_window_ms"] = recv
    timeout = _finite_float(merged["request_timeout_s"])
    if timeout is None or timeout <= 0:
        raise ValueError("paper_trading.request_timeout_s must be positive")
    out["request_timeout_s"] = timeout
    out["state_dir"] = str(merged["state_dir"])
    return out


@dataclass(frozen=True)
class SymbolFilters:
    symbol: str
    tick_size: Decimal
    step_size: Decimal
    min_qty: Decimal
    max_qty: Optional[Decimal]
    min_notional: Decimal
    price_precision: int = 2
    quantity_precision: int = 4


def parse_symbol_filters(exchange_info: Any, symbol: str) -> SymbolFilters:
    if not isinstance(exchange_info, Mapping):
        raise TradingError("exchangeInfo response is not an object")
    symbols = exchange_info.get("symbols")
    if not isinstance(symbols, list):
        raise TradingError("exchangeInfo response is missing symbols")
    row = next(
        (
            item
            for item in symbols
            if isinstance(item, Mapping) and str(item.get("symbol") or "") == symbol
        ),
        None,
    )
    if row is None:
        raise TradingError(f"Symbol {symbol} not found in exchangeInfo")
    status = str(row.get("status") or "TRADING").upper()
    if status != "TRADING":
        raise TradingError(f"Symbol {symbol} is not TRADING (status={status})")
    filters = {
        str(item.get("filterType") or ""): item
        for item in (row.get("filters") or [])
        if isinstance(item, Mapping)
    }
    price_filter = filters.get("PRICE_FILTER") or {}
    lot_filter = filters.get("LOT_SIZE") or {}
    market_lot = filters.get("MARKET_LOT_SIZE") or {}
    notional_filter = filters.get("MIN_NOTIONAL") or {}
    tick_size = _to_decimal(price_filter.get("tickSize"), Decimal("0.01"))
    step_size = _to_decimal(
        market_lot.get("stepSize") or lot_filter.get("stepSize"), Decimal("0.001")
    )
    min_qty = _to_decimal(
        market_lot.get("minQty") or lot_filter.get("minQty"), Decimal("0")
    )
    max_qty_raw = market_lot.get("maxQty") or lot_filter.get("maxQty")
    max_qty = _to_decimal(max_qty_raw) if max_qty_raw is not None else None
    min_notional = _to_decimal(
        notional_filter.get("notional")
        if notional_filter.get("notional") is not None
        else notional_filter.get("minNotional"),
        Decimal("0"),
    )
    if tick_size is None or tick_size <= 0:
        raise TradingError(f"Invalid tick size for {symbol}")
    if step_size is None or step_size <= 0:
        raise TradingError(f"Invalid step size for {symbol}")
    if min_qty is None or min_qty < 0:
        min_qty = Decimal("0")
    if min_notional is None or min_notional < 0:
        min_notional = Decimal("0")
    return SymbolFilters(
        symbol=symbol,
        tick_size=tick_size,
        step_size=step_size,
        min_qty=min_qty,
        max_qty=max_qty,
        min_notional=min_notional,
        price_precision=int(row.get("pricePrecision") or 0),
        quantity_precision=int(row.get("quantityPrecision") or 0),
    )


@dataclass(frozen=True)
class Bracket:
    take_profit: Decimal
    stop_loss: Decimal
    risk_reward: float
    tp_distance: Decimal
    risk_distance: Decimal


def compute_bracket(
    direction: str,
    reference_price: Any,
    forecast_volatility: Any,
    zone_low: Any,
    zone_high: Any,
    buffer_pct: Any,
    vol_multiple: Any,
    filters: SymbolFilters,
) -> Tuple[Optional[Bracket], Optional[str]]:
    reference = _to_decimal(reference_price)
    vol = _to_decimal(forecast_volatility)
    low = _to_decimal(zone_low)
    high = _to_decimal(zone_high)
    buffer_value = _to_decimal(buffer_pct)
    multiple = _to_decimal(vol_multiple)
    if direction not in ("BULL", "BEAR"):
        return None, "direction_mismatch"
    if reference is None or reference <= 0:
        return None, "invalid_reference_price"
    if vol is None or vol <= 0:
        return None, "missing_forecast_volatility"
    if low is None or high is None or low <= 0 or high <= 0 or high < low:
        return None, "no_liquidity_zone"
    if buffer_value is None or buffer_value < 0:
        return None, "invalid_stop_buffer"
    if multiple is None or multiple <= 0:
        return None, "invalid_vol_multiple"
    target_vol = vol * multiple
    buffer = buffer_value / Decimal(100)
    if direction == "BULL":
        # A demand zone used as a long stop must actually sit below the entry.
        if low >= reference:
            return None, "invalid_bracket"
        tp_raw = reference * (Decimal(1) + target_vol)
        sl_raw = low * (Decimal(1) - buffer)
        take_profit = _floor_step(tp_raw, filters.tick_size)
        stop_loss = _floor_step(sl_raw, filters.tick_size)
        if stop_loss <= 0 or not (stop_loss < reference < take_profit):
            return None, "invalid_bracket"
        risk = reference - stop_loss
        reward = take_profit - reference
    else:
        # A supply zone used as a short stop must actually sit above the entry.
        if high <= reference:
            return None, "invalid_bracket"
        tp_raw = reference * (Decimal(1) - target_vol)
        sl_raw = high * (Decimal(1) + buffer)
        take_profit = _ceil_step(tp_raw, filters.tick_size)
        stop_loss = _ceil_step(sl_raw, filters.tick_size)
        if take_profit <= 0 or not (take_profit < reference < stop_loss):
            return None, "invalid_bracket"
        risk = stop_loss - reference
        reward = reference - take_profit
    if risk <= 0:
        return None, "invalid_bracket"
    return (
        Bracket(
            take_profit=take_profit,
            stop_loss=stop_loss,
            risk_reward=float(reward / risk),
            tp_distance=abs(take_profit - reference),
            risk_distance=risk,
        ),
        None,
    )


@dataclass(frozen=True)
class Signal:
    signal_id: Optional[str]
    checked_at_ms: Optional[int]
    checked_at: Optional[str]
    action: str
    direction: Optional[str]
    as_of: Optional[str]
    setup: Mapping[str, Any]
    all_agree: Optional[bool] = None
    last_checked_ms: Optional[int] = None


def load_signal(path: Any) -> Optional[Signal]:
    signal_path = Path(path)
    if not signal_path.exists():
        return None
    try:
        payload = json.loads(signal_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(payload, Mapping):
        return None
    setup = payload.get("last_trade_setup")
    if not isinstance(setup, Mapping):
        return None
    notified = payload.get("last_notified")
    notified = notified if isinstance(notified, Mapping) else {}
    agreement = payload.get("last_agreement")
    agreement = agreement if isinstance(agreement, Mapping) else {}
    checked_at = notified.get("checked_at")
    checked_at_text = str(checked_at) if checked_at else None
    checked_at_ms = _parse_timestamp_ms(checked_at)
    direction = setup.get("direction") or notified.get("direction")
    action = str(setup.get("action") or "")
    as_of = notified.get("as_of") or agreement.get("as_of")
    all_agree_raw = agreement.get("all_agree")
    all_agree = (
        bool(all_agree_raw)
        if isinstance(all_agree_raw, bool)
        else (None if all_agree_raw is None else bool(all_agree_raw))
    )
    last_checked_ms = _parse_timestamp_ms(payload.get("last_checked"))
    signal_id = checked_at_text
    if signal_id is None:
        fallback = f"{as_of or ''}|{direction or ''}|{action}"
        signal_id = fallback if any((as_of, direction, action)) else None
    return Signal(
        signal_id=signal_id,
        checked_at_ms=checked_at_ms,
        checked_at=checked_at_text,
        action=action,
        direction=str(direction) if direction is not None else None,
        as_of=str(as_of) if as_of is not None else None,
        setup=setup,
        all_agree=all_agree,
        last_checked_ms=last_checked_ms,
    )


@dataclass(frozen=True)
class SignalPlan:
    action: str
    direction: str
    side: str
    exit_side: str
    forecast_volatility: float
    horizon: str
    buffer_pct: float
    zone_low: float
    zone_high: float
    zone: Dict[str, Any]
    reference_price: float
    bracket: Bracket
    order_block_distance_pct: float = 0.0


def _order_block_distance_pct(mark: float, zone_low: float, zone_high: float) -> float:
    """Distance from ``mark`` to the nearest edge of a price zone, in percent.

    A mark inside the zone has zero distance.
    """
    if zone_low <= mark <= zone_high:
        return 0.0
    nearest_edge = zone_low if mark < zone_low else zone_high
    return abs(mark - nearest_edge) / mark * 100.0


def evaluate_signal(
    signal: Signal,
    *,
    mark_price: Any,
    now_ms: int,
    filters: SymbolFilters,
    max_age_minutes: float,
    min_risk_reward: float,
    vol_multiple: float,
    required_horizon: str = "6h",
    max_order_block_distance_pct: float = 1.0,
) -> Tuple[Optional[SignalPlan], Optional[str]]:
    if signal.all_agree is not True:
        return None, "no_agreement"
    action = str(signal.action or "").upper()
    if action == "ENTER_LONG":
        expected_direction = "BULL"
        side, exit_side = "BUY", "SELL"
    elif action == "ENTER_SHORT":
        expected_direction = "BEAR"
        side, exit_side = "SELL", "BUY"
    else:
        return None, "action_not_trade"
    direction = str(signal.direction or "").upper()
    if direction != expected_direction:
        return None, "direction_mismatch"
    if signal.checked_at_ms is None:
        return None, "missing_signal_timestamp"
    if (
        signal.last_checked_ms is not None
        and abs(int(signal.last_checked_ms) - int(signal.checked_at_ms)) > 1000
    ):
        return None, "superseded_signal"
    age_ms = int(now_ms) - int(signal.checked_at_ms)
    if age_ms > float(max_age_minutes) * 60_000.0:
        return None, "stale_signal"
    if age_ms < -5.0 * 60_000.0:
        return None, "future_signal_timestamp"
    setup = signal.setup
    horizon = str(setup.get("horizon") or "").strip()
    if required_horizon and horizon != str(required_horizon):
        return None, "unsupported_horizon"
    forecast_vol = _finite_float(setup.get("forecast_volatility"))
    if forecast_vol is None or forecast_vol <= 0:
        return None, "missing_forecast_volatility"
    stop = setup.get("stop_loss")
    if not isinstance(stop, Mapping):
        return None, "no_liquidity_zone"
    zone = stop.get("zone")
    if not isinstance(zone, Mapping):
        return None, "no_liquidity_zone"
    zone_low = _finite_float(zone.get("low"))
    zone_high = _finite_float(zone.get("high"))
    if (
        zone_low is None
        or zone_high is None
        or zone_low <= 0
        or zone_high <= 0
        or zone_high < zone_low
    ):
        return None, "no_liquidity_zone"
    buffer_pct = _finite_float(stop.get("buffer_pct"))
    if buffer_pct is None:
        buffer_pct = DEFAULT_STOP_BUFFER_PCT
    if buffer_pct < 0:
        return None, "invalid_stop_buffer"
    mark = _finite_float(mark_price)
    if mark is None or mark <= 0:
        return None, "invalid_mark_price"
    bracket, reason = compute_bracket(
        direction,
        mark,
        forecast_vol,
        zone_low,
        zone_high,
        buffer_pct,
        vol_multiple,
        filters,
    )
    if bracket is None:
        return None, reason
    ob_distance = _order_block_distance_pct(float(mark), float(zone_low), float(zone_high))
    max_ob_distance = _finite_float(max_order_block_distance_pct)
    if max_ob_distance is not None and ob_distance > max_ob_distance + 1e-9:
        return None, "order_block_too_far"
    if bracket.risk_reward < float(min_risk_reward) - 1e-9:
        return None, "rr_below_min"
    return (
        SignalPlan(
            action=action,
            direction=direction,
            side=side,
            exit_side=exit_side,
            forecast_volatility=float(forecast_vol),
            horizon=horizon,
            buffer_pct=float(buffer_pct),
            zone_low=float(zone_low),
            zone_high=float(zone_high),
            zone=dict(zone),
            reference_price=float(mark),
            bracket=bracket,
            order_block_distance_pct=ob_distance,
        ),
        None,
    )


def size_position(
    mark_price: Any,
    filters: SymbolFilters,
    margin_usdt: Any,
    leverage: Any,
) -> Tuple[Optional[Dict[str, Decimal]], Optional[str]]:
    mark = _to_decimal(mark_price)
    margin = _to_decimal(margin_usdt)
    lev = _to_decimal(leverage)
    if mark is None or mark <= 0 or margin is None or margin <= 0 or lev is None or lev <= 0:
        return None, "invalid_sizing_inputs"
    notional = margin * lev
    quantity = _floor_step(notional / mark, filters.step_size)
    if filters.max_qty is not None and quantity > filters.max_qty:
        quantity = _floor_step(filters.max_qty, filters.step_size)
    if quantity <= 0 or quantity < filters.min_qty:
        return None, "qty_below_min"
    actual_notional = quantity * mark
    if filters.min_notional > 0 and actual_notional < filters.min_notional:
        return None, "below_min_notional"
    return {
        "quantity": quantity,
        "notional": actual_notional,
        "margin": margin,
        "leverage": lev,
    }, None


def resolve_margin(
    *,
    margin_pct: Any,
    margin_usdt: Any,
    available_balance: Any,
    total_wallet_balance: Any = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Resolve the initial margin for the next trade.

    Percentage mode (default) uses ``margin_pct`` of account equity:
    ``total_wallet_balance`` when available, otherwise ``available_balance``.
    Fixed mode uses ``margin_usdt``.  The returned margin must be covered by
    ``available_balance``; otherwise the reason is ``insufficient_balance`` and
    the signal is not consumed.
    """
    available = _finite_float(available_balance)
    if available is None or available <= 0:
        return None, "invalid_balance"
    fixed = _finite_float(margin_usdt)
    pct = _finite_float(margin_pct)
    if fixed is not None and fixed > 0:
        margin = fixed
        capital = available
        used_pct = margin / capital * 100.0 if capital > 0 else None
        capital_source = "available_balance"
    elif pct is not None and pct > 0:
        total = _finite_float(total_wallet_balance)
        if total is not None and total > 0:
            capital = total
            capital_source = "total_wallet_balance"
        else:
            capital = available
            capital_source = "available_balance"
        margin = capital * pct / 100.0
        used_pct = pct
    else:
        return None, "invalid_margin_config"
    if margin <= 0:
        return None, "invalid_margin"
    info: Dict[str, Any] = {
        "margin_usdt": float(margin),
        "capital_usdt": float(capital),
        "margin_pct": float(used_pct) if used_pct is not None else None,
        "capital_source": capital_source,
        "method": "percent" if pct is not None and fixed is None else "fixed",
    }
    if available + 1e-9 < margin:
        return info, "insufficient_balance"
    return info, None


def parse_position_row(row: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(row, Mapping):
        return None
    amount = _finite_float(row.get("positionAmt"))
    if amount is None or abs(amount) < 1e-12:
        return None
    return {
        "side": "LONG" if amount > 0 else "SHORT",
        "quantity": abs(amount),
        "signed_quantity": amount,
        "entry_price": _finite_float(row.get("entryPrice")),
        "mark_price": _finite_float(row.get("markPrice")),
        "unrealized_pnl": _finite_float(row.get("unRealizedProfit")),
        "leverage": _finite_float(row.get("leverage")),
    }


def _coerce_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_response(response: Any, endpoint: str) -> Any:
    status = _coerce_int(getattr(response, "status_code", 0)) or 0
    text = getattr(response, "text", "") or ""
    content = getattr(response, "content", b"")
    payload: Any = None
    if text or content:
        try:
            payload = response.json()
        except Exception:
            payload = None
    if status >= 400 or status == 0:
        code = _coerce_int(payload.get("code")) if isinstance(payload, Mapping) else None
        if isinstance(payload, Mapping) and payload.get("msg") is not None:
            message = str(payload.get("msg"))
        else:
            message = (text[:240] or "request failed")
        raise BinanceAPIError(
            f"HTTP {status} {endpoint}: code={code} msg={message}",
            status=status,
            code=code,
            endpoint=endpoint,
        )
    if isinstance(payload, Mapping):
        code = _coerce_int(payload.get("code"))
        if code is not None and code < 0 and "msg" in payload:
            raise BinanceAPIError(
                f"API error {endpoint}: code={code} msg={payload.get('msg')}",
                status=status,
                code=code,
                endpoint=endpoint,
            )
    return payload


class BinanceFuturesClient:
    """Minimal signed/unsigned USD-M futures REST client (testnet friendly)."""

    def __init__(
        self,
        base_url: str = TESTNET_BASE_URL,
        api_key: str = "",
        api_secret: str = "",
        timeout: float = 15.0,
        recv_window_ms: int = 5000,
        session: Any = None,
    ) -> None:
        self.base_url = str(base_url).rstrip("/")
        self.api_key = str(api_key or "").strip()
        self.api_secret = str(api_secret or "").strip()
        self.timeout = float(timeout)
        self.recv_window_ms = int(recv_window_ms)
        self._session = session if session is not None else requests.Session()
        self._time_offset_ms = 0
        self._time_synced_wall_ms = 0
        self._filters_cache: Dict[str, SymbolFilters] = {}

    def _request(
        self,
        method: str,
        path: str,
        params: Optional[Mapping[str, Any]] = None,
        *,
        signed: bool = False,
    ) -> Any:
        clean = [
            (str(key), str(value))
            for key, value in (params or {}).items()
            if value is not None
        ]
        if signed:
            if not self.api_key or not self.api_secret:
                raise BinanceAPIError(
                    "Binance testnet API credentials are missing; set "
                    "BINANCE_TESTNET_API_KEY and BINANCE_TESTNET_API_SECRET.",
                    endpoint=path,
                )
            self._ensure_time_sync()
            clean = [
                pair
                for pair in clean
                if pair[0] not in ("timestamp", "signature", "recvWindow")
            ]
            clean.append(("recvWindow", str(self.recv_window_ms)))
            for attempt in range(2):
                timestamp = str(_current_ms() + self._time_offset_ms)
                query = urlencode(clean + [("timestamp", timestamp)])
                signature = hmac.new(
                    self.api_secret.encode("utf-8"),
                    query.encode("utf-8"),
                    hashlib.sha256,
                ).hexdigest()
                url = f"{self.base_url}{path}?{query}&signature={signature}"
                try:
                    response = self._session.request(
                        method,
                        url,
                        headers={"X-MBX-APIKEY": self.api_key},
                        timeout=self.timeout,
                    )
                except requests.RequestException as exc:
                    raise BinanceAPIError(
                        f"Network error calling {path}: {type(exc).__name__}: {exc}",
                        endpoint=path,
                    ) from exc
                try:
                    return _parse_response(response, path)
                except BinanceAPIError as exc:
                    if exc.code == -1021 and attempt == 0:
                        self.sync_time()
                        continue
                    raise
            raise BinanceAPIError(
                f"Signed request failed after timestamp retry: {path}",
                endpoint=path,
            )
        query = urlencode(clean)
        url = f"{self.base_url}{path}" + (f"?{query}" if query else "")
        try:
            response = self._session.request(method, url, timeout=self.timeout)
        except requests.RequestException as exc:
            raise BinanceAPIError(
                f"Network error calling {path}: {type(exc).__name__}: {exc}",
                endpoint=path,
            ) from exc
        return _parse_response(response, path)

    def sync_time(self) -> int:
        payload = self._request("GET", "/fapi/v1/time")
        if not isinstance(payload, Mapping) or payload.get("serverTime") is None:
            raise BinanceAPIError(
                "Invalid /fapi/v1/time response", endpoint="/fapi/v1/time"
            )
        server_ms = int(payload["serverTime"])
        local_ms = _current_ms()
        self._time_offset_ms = server_ms - local_ms
        self._time_synced_wall_ms = local_ms
        return server_ms

    def _ensure_time_sync(self) -> None:
        now = _current_ms()
        if (
            not self._time_synced_wall_ms
            or now - self._time_synced_wall_ms > 300_000
            or self._time_synced_wall_ms > now
        ):
            self.sync_time()

    def server_time_ms(self) -> int:
        self._ensure_time_sync()
        return int(_current_ms() + self._time_offset_ms)

    def symbol_filters(self, symbol: str) -> SymbolFilters:
        key = str(symbol)
        if key not in self._filters_cache:
            info = self._request("GET", "/fapi/v1/exchangeInfo")
            self._filters_cache[key] = parse_symbol_filters(info, key)
        return self._filters_cache[key]

    def premium_index(self, symbol: str) -> Dict[str, Any]:
        payload = self._request("GET", "/fapi/v1/premiumIndex", {"symbol": symbol})
        if isinstance(payload, Mapping):
            return dict(payload)
        if isinstance(payload, list):
            row = next(
                (
                    item
                    for item in payload
                    if isinstance(item, Mapping)
                    and str(item.get("symbol") or "") == str(symbol)
                ),
                None,
            )
            if row is not None:
                return dict(row)
        raise BinanceAPIError(
            f"Unexpected premiumIndex response for {symbol}",
            endpoint="/fapi/v1/premiumIndex",
        )

    def set_leverage(self, symbol: str, leverage: int) -> Any:
        return self._request(
            "POST",
            "/fapi/v1/leverage",
            {"symbol": symbol, "leverage": int(leverage)},
            signed=True,
        )

    def set_margin_type(self, symbol: str, margin_type: str) -> Any:
        try:
            return self._request(
                "POST",
                "/fapi/v1/marginType",
                {"symbol": symbol, "marginType": str(margin_type).upper()},
                signed=True,
            )
        except BinanceAPIError as exc:
            if exc.code == -4046:
                return {"code": -4046, "msg": "No need to change margin type."}
            raise

    def dual_side_position(self) -> bool:
        payload = self._request("GET", "/fapi/v1/positionSide/dual", signed=True)
        value: Any = payload
        if isinstance(payload, Mapping):
            value = payload.get("dualSidePosition")
        if isinstance(value, str):
            return value.strip().lower() == "true"
        return bool(value)

    def position_risk(self, symbol: str) -> Dict[str, Any]:
        payload = self._request(
            "GET", "/fapi/v2/positionRisk", {"symbol": symbol}, signed=True
        )
        rows = payload if isinstance(payload, list) else [payload]
        for row in rows:
            if isinstance(row, Mapping) and str(row.get("symbol") or "") == str(symbol):
                return dict(row)
        return {
            "symbol": symbol,
            "positionAmt": "0",
            "entryPrice": "0",
            "markPrice": "0",
            "unRealizedProfit": "0",
        }

    def account_balance(self) -> Dict[str, Optional[float]]:
        payload = self._request("GET", "/fapi/v2/account", signed=True)
        if not isinstance(payload, Mapping):
            raise BinanceAPIError(
                "Invalid /fapi/v2/account response", endpoint="/fapi/v2/account"
            )
        return {
            "available_balance": _finite_float(payload.get("availableBalance")),
            "total_wallet_balance": _finite_float(payload.get("totalWalletBalance")),
        }

    def place_order(
        self,
        symbol: str,
        side: str,
        order_type: str,
        *,
        quantity: Optional[str] = None,
        stop_price: Optional[str] = None,
        close_position: bool = False,
        reduce_only: bool = False,
        working_type: Optional[str] = None,
        new_order_resp_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        normalized_type = str(order_type).upper()
        if normalized_type in ("STOP_MARKET", "TAKE_PROFIT_MARKET"):
            # Binance moved conditional FUTURES orders to the Algo Order API.
            # The endpoint uses lowercase "triggerprice" rather than stopPrice.
            algo_params: Dict[str, Any] = {
                "algoType": "CONDITIONAL",
                "symbol": symbol,
                "side": side,
                "type": order_type,
            }
            if stop_price is not None:
                algo_params["triggerprice"] = str(stop_price)
            if quantity is not None:
                algo_params["quantity"] = str(quantity)
            if close_position:
                algo_params["closePosition"] = "true"
            if reduce_only:
                algo_params["reduceOnly"] = "true"
            if working_type is not None:
                algo_params["workingType"] = working_type
            payload = self._request(
                "POST", "/fapi/v1/algoOrder", algo_params, signed=True
            )
            if isinstance(payload, Mapping):
                return dict(payload)
            raise BinanceAPIError(
                "Invalid algo order response", endpoint="/fapi/v1/algoOrder"
            )
        params: Dict[str, Any] = {
            "symbol": symbol,
            "side": side,
            "type": order_type,
        }
        if quantity is not None:
            params["quantity"] = quantity
        if stop_price is not None:
            params["stopPrice"] = stop_price
        if close_position:
            params["closePosition"] = "true"
        if reduce_only:
            params["reduceOnly"] = "true"
        if working_type is not None:
            params["workingType"] = working_type
        if new_order_resp_type is not None:
            params["newOrderRespType"] = new_order_resp_type
        payload = self._request("POST", "/fapi/v1/order", params, signed=True)
        if isinstance(payload, Mapping):
            return dict(payload)
        raise BinanceAPIError("Invalid order response", endpoint="/fapi/v1/order")

    def open_algo_orders(self, symbol: str) -> List[Dict[str, Any]]:
        payload = self._request(
            "GET", "/fapi/v1/openAlgoOrders", {"symbol": symbol}, signed=True
        )
        if isinstance(payload, list):
            return [dict(item) for item in payload if isinstance(item, Mapping)]
        return []

    def get_algo_order(self, symbol: str, algo_id: Any) -> Dict[str, Any]:
        payload = self._request(
            "GET", "/fapi/v1/algoOrder", {"algoid": str(algo_id)}, signed=True
        )
        if isinstance(payload, Mapping):
            return dict(payload)
        raise BinanceAPIError(
            "Invalid algo order query response", endpoint="/fapi/v1/algoOrder"
        )

    def cancel_algo_order(
        self,
        symbol: str,
        *,
        algo_id: Any = None,
        client_algo_id: Any = None,
    ) -> Any:
        if algo_id not in (None, ""):
            params: Dict[str, Any] = {"algoid": str(algo_id)}
        elif client_algo_id not in (None, ""):
            params = {"clientalgoid": str(client_algo_id)}
        else:
            raise BinanceAPIError(
                "An algoId or clientAlgoId is required to cancel an algo order.",
                endpoint="/fapi/v1/algoOrder",
            )
        return self._request("DELETE", "/fapi/v1/algoOrder", params, signed=True)

    def cancel_all_open_orders(self, symbol: str) -> Any:
        errors: List[str] = []
        result: Any = {"code": 200, "msg": "success"}
        try:
            regular = self._request(
                "DELETE", "/fapi/v1/allOpenOrders", {"symbol": symbol}, signed=True
            )
            if regular is not None:
                result = regular
        except Exception as exc:
            errors.append(f"regular: {type(exc).__name__}: {exc}")
        try:
            for order in self.open_algo_orders(symbol):
                algo_id = order.get("algoId")
                client_algo_id = order.get("clientAlgoId")
                if algo_id in (None, "") and client_algo_id in (None, ""):
                    continue
                try:
                    self.cancel_algo_order(
                        symbol,
                        algo_id=algo_id,
                        client_algo_id=client_algo_id if algo_id in (None, "") else None,
                    )
                except Exception as exc:
                    errors.append(
                        f"algo {algo_id or client_algo_id}: "
                        f"{type(exc).__name__}: {exc}"
                    )
        except Exception as exc:
            errors.append(f"openAlgoOrders: {type(exc).__name__}: {exc}")
        if errors:
            raise BinanceAPIError(
                "Cancel all open orders incomplete: " + "; ".join(errors),
                endpoint="/fapi/v1/allOpenOrders",
            )
        return result

    def get_order(self, symbol: str, order_id: Any) -> Dict[str, Any]:
        payload = self._request(
            "GET",
            "/fapi/v1/order",
            {"symbol": symbol, "orderId": order_id},
            signed=True,
        )
        if isinstance(payload, Mapping):
            return dict(payload)
        raise BinanceAPIError("Invalid order query response", endpoint="/fapi/v1/order")

    def user_trades(self, symbol: str, limit: int = 50) -> List[Dict[str, Any]]:
        payload = self._request(
            "GET",
            "/fapi/v1/userTrades",
            {"symbol": symbol, "limit": int(limit)},
            signed=True,
        )
        if isinstance(payload, list):
            return [dict(item) for item in payload if isinstance(item, Mapping)]
        return []


def _log_line(message: str, log: Callable[[str], None] = print) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    log(f"[{stamp}] {message}")


def _entry_notification_message(entry: Mapping[str, Any]) -> str:
    """Format the Telegram message posted immediately after a testnet entry."""
    side = str(entry.get("side") or "?").upper()
    symbol = str(entry.get("symbol") or "BTCUSDT")
    lines = [f"QuantNet TESTNET trade ENTERED: {side} {symbol}"]

    direction = str(entry.get("direction") or "").upper()
    signal_parts = []
    if direction:
        signal_parts.append(f"{direction} agreement")
    if entry.get("signal_as_of"):
        signal_parts.append(f"as of {entry.get('signal_as_of')}")
    if signal_parts:
        lines.append("Signal: " + " | ".join(signal_parts))

    entry_price = _finite_float(entry.get("entry_price"))
    quantity = _finite_float(entry.get("quantity"))
    if entry_price is not None and quantity is not None:
        lines.append(f"Entry: {entry_price:,.2f} | Qty: {quantity:g} {symbol}")
    elif entry_price is not None:
        lines.append(f"Entry: {entry_price:,.2f}")

    notional = _finite_float(entry.get("notional_usdt"))
    if notional is not None:
        lines.append(f"Notional: ${notional:,.2f}")

    margin = _finite_float(entry.get("margin_usdt"))
    leverage = _finite_float(entry.get("leverage"))
    if margin is not None:
        margin_line = f"Margin: ${margin:,.2f}"
        margin_pct = _finite_float(entry.get("margin_pct"))
        capital = _finite_float(entry.get("capital_usdt"))
        if margin_pct is not None and capital is not None:
            margin_line += f" ({margin_pct:g}% of ${capital:,.2f} equity)"
        if leverage is not None:
            margin_type = entry.get("margin_type") or "ISOLATED"
            margin_line += f" @ {leverage:g}x {margin_type}"
        lines.append(margin_line)

    take_profit = _finite_float(entry.get("take_profit"))
    if take_profit is not None:
        tp_line = f"Take profit: {take_profit:,.2f}"
        volatility = _finite_float(entry.get("forecast_volatility"))
        if volatility is not None:
            horizon = entry.get("horizon") or "6h"
            tp_line += f" ({horizon} vol {volatility * 100:.3f}%)"
        lines.append(tp_line)

    stop_loss = _finite_float(entry.get("stop_loss"))
    if stop_loss is not None:
        lines.append(f"Stop loss: {stop_loss:,.2f}")

    zone = entry.get("stop_zone")
    if isinstance(zone, Mapping):
        zone_low = _finite_float(zone.get("low"))
        zone_high = _finite_float(zone.get("high"))
        if zone_low is not None and zone_high is not None:
            zone_side = "demand" if side == "LONG" else "supply"
            zone_line = f"Stop zone: {zone_side} {zone_low:,.2f}-{zone_high:,.2f}"
            buffer_pct = _finite_float(entry.get("buffer_pct"))
            if buffer_pct is not None:
                zone_line += f" + {buffer_pct:g}% buffer"
            lines.append(zone_line)

    risk_reward = _finite_float(entry.get("risk_reward_ratio"))
    if risk_reward is not None:
        lines.append(f"Risk/reward: {risk_reward:.2f}")

    if entry.get("opened_at"):
        lines.append(f"Opened: {entry.get('opened_at')}")
    if entry.get("signal_id"):
        lines.append(f"Signal ID: {entry.get('signal_id')}")
    lines.append("Binance Futures Testnet (fake funds).")
    return "\n".join(lines)


def _notify_entry(
    entry: Mapping[str, Any], log: Callable[[str], None] = print
) -> Dict[str, Any]:
    try:
        sent, detail = send_telegram(_entry_notification_message(entry))
    except Exception as exc:
        sent = False
        detail = f"telegram failed: {type(exc).__name__}: {exc}"
    _log_line(f"Entry Telegram notification: {detail}", log)
    return {"sent": bool(sent), "detail": detail}


def _read_state(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_state(path: Path, state: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(state, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temp, path)


def _append_trade(path: Path, event: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True, default=str) + "\n")


def _order_id(order: Any) -> Optional[Any]:
    if isinstance(order, Mapping):
        for key in ("algoId", "orderId"):
            if order.get(key) is not None:
                return order.get(key)
    return None


def _order_avg_price(order: Any) -> Optional[float]:
    if not isinstance(order, Mapping):
        return None
    average = _finite_float(order.get("avgPrice"))
    if average is not None and average > 0:
        return average
    quantity = _finite_float(order.get("executedQty"))
    cumulative = _finite_float(order.get("cumQuote"))
    if quantity and quantity > 0 and cumulative and cumulative > 0:
        return cumulative / quantity
    return None


def _order_fill(order: Any) -> Tuple[float, Optional[float], Optional[Any]]:
    if not isinstance(order, Mapping):
        return 0.0, None, None
    quantity = _finite_float(order.get("executedQty")) or 0.0
    if quantity < 0:
        quantity = 0.0
    return quantity, _order_avg_price(order), _order_id(order)


def _mark_processed(
    state: Dict[str, Any],
    signal_id: Optional[str],
    reason: str,
    now_ms: int,
    **extra: Any,
) -> None:
    state["last_processed_signal_id"] = signal_id
    decision: Dict[str, Any] = {
        "signal_id": signal_id,
        "reason": reason,
        "at_ms": int(now_ms),
        "at": _iso_from_ms(now_ms),
    }
    decision.update(extra)
    state["last_decision"] = decision


def _pnl_from_user_trades(
    client: Any, symbol: str, entry_time_ms: Any
) -> Tuple[Optional[float], Optional[float]]:
    try:
        trades = client.user_trades(symbol=symbol, limit=50)
    except Exception:
        return None, None
    if not isinstance(trades, list):
        return None, None
    cutoff = _parse_timestamp_ms(entry_time_ms) or 0
    selected: List[Mapping[str, Any]] = []
    for trade in trades:
        if not isinstance(trade, Mapping):
            continue
        trade_ms = _parse_timestamp_ms(trade.get("time"))
        if trade_ms is not None and trade_ms >= cutoff - 1000:
            selected.append(trade)
    if not selected:
        return None, None
    gross = 0.0
    fees = 0.0
    for trade in selected:
        gross += _finite_float(trade.get("realizedPnl")) or 0.0
        fees += _finite_float(trade.get("commission")) or 0.0
    return gross - fees, fees


def _cancel_all_safe(
    client: Any, symbol: str, log: Callable[[str], None] = print
) -> Optional[str]:
    try:
        client.cancel_all_open_orders(symbol)
        return None
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        _log_line(f"Cancel open orders failed: {message}", log)
        return message


def _flatten_position(
    client: Any,
    symbol: str,
    side: str,
    quantity: Any,
    filters: SymbolFilters,
) -> Tuple[Dict[str, Any], str]:
    exit_side = "SELL" if side == "LONG" else "BUY"
    quantity_dec = _to_decimal(quantity)
    if quantity_dec is None or quantity_dec <= 0:
        raise TradingError("Cannot flatten a non-positive position quantity")
    stepped = _floor_step(quantity_dec, filters.step_size)
    if stepped <= 0 or stepped < filters.min_qty:
        stepped = quantity_dec
    quantity_str = _format_decimal_step(stepped, filters.step_size)
    order = client.place_order(
        symbol=symbol,
        side=exit_side,
        order_type="MARKET",
        quantity=quantity_str,
        reduce_only=True,
        new_order_resp_type="RESULT",
    )
    return order, quantity_str


def _build_exit_event(
    client: Any,
    symbol: str,
    local: Mapping[str, Any],
    exit_price: Any,
    exit_reason: str,
    now_ms: int,
    order_statuses: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    entry_price = _finite_float(local.get("entry_price"))
    quantity = _finite_float(local.get("quantity"))
    exit_value = _finite_float(exit_price)
    side = str(local.get("side") or "")
    price_pnl: Optional[float] = None
    if entry_price is not None and quantity is not None and exit_value is not None:
        if side == "LONG":
            price_pnl = (exit_value - entry_price) * quantity
        elif side == "SHORT":
            price_pnl = (entry_price - exit_value) * quantity
    entry_time_ms = _parse_timestamp_ms(local.get("entry_time_ms"))
    realized: Optional[float] = None
    fees: Optional[float] = None
    if entry_time_ms is not None:
        pnl_result = _pnl_from_user_trades(client, symbol, entry_time_ms)
        if pnl_result is not None:
            realized, fees = pnl_result
    return {
        "event": "exit",
        "mode": "testnet",
        "symbol": symbol,
        "signal_id": local.get("signal_id"),
        "side": side,
        "direction": local.get("direction"),
        "quantity": quantity,
        "entry_price": entry_price,
        "exit_price": exit_value,
        "exit_reason": exit_reason,
        "take_profit": local.get("take_profit"),
        "stop_loss": local.get("stop_loss"),
        "opened_at": local.get("opened_at"),
        "closed_at": _iso_from_ms(now_ms),
        "entry_time_ms": local.get("entry_time_ms"),
        "closed_time_ms": int(now_ms),
        "price_pnl_usdt": price_pnl,
        "realized_pnl_usdt": realized,
        "fees_usdt": fees,
        "order_statuses": dict(order_statuses or {}),
        "order_ids": {
            "entry": local.get("entry_order_id"),
            "tp": local.get("tp_order_id"),
            "sl": local.get("sl_order_id"),
        },
    }


def _closed_summary(event: Mapping[str, Any]) -> Dict[str, Any]:
    keys = (
        "signal_id",
        "side",
        "direction",
        "quantity",
        "entry_price",
        "exit_price",
        "exit_reason",
        "opened_at",
        "closed_at",
        "price_pnl_usdt",
        "realized_pnl_usdt",
        "fees_usdt",
    )
    return {key: event.get(key) for key in keys}


def _protection_order_fill(
    client: Any,
    symbol: str,
    order_id: Any,
) -> Tuple[Optional[str], bool, Optional[float]]:
    """Return ``(status, filled, fill_price)`` for a regular or algo order.

    Conditional TP/SL orders live on the Algo Order API.  When triggered, the
    algo record carries ``actualOrderId`` / ``actualQty`` / ``actualPrice``; the
    child regular order is queried as well for the authoritative fill price.
    Older/fake clients may only implement ``get_order``.
    """
    order: Optional[Mapping[str, Any]] = None
    if hasattr(client, "get_algo_order"):
        try:
            candidate = client.get_algo_order(symbol, order_id)
            if isinstance(candidate, Mapping):
                order = candidate
        except Exception:
            order = None
    if order is None:
        try:
            candidate = client.get_order(symbol=symbol, order_id=order_id)
            if isinstance(candidate, Mapping):
                order = candidate
        except Exception:
            return None, False, None
    if not isinstance(order, Mapping):
        return None, False, None
    status = str(order.get("status") or order.get("algoStatus") or "").upper()
    actual_order_id = order.get("actualOrderId")
    actual_qty = _finite_float(order.get("actualQty"))
    actual_price = _finite_float(order.get("actualPrice"))
    if actual_order_id not in (None, "", 0, "0", "0.0"):
        try:
            child = client.get_order(symbol=symbol, order_id=actual_order_id)
        except Exception:
            child = None
        if isinstance(child, Mapping):
            child_status = str(child.get("status") or "").upper()
            child_qty = _finite_float(child.get("executedQty")) or 0.0
            child_price = _order_avg_price(child)
            if child_status:
                status = child_status or status
            if child_status == "FILLED" or child_qty > 0:
                return status or "FILLED", True, child_price or actual_price
    if status == "FILLED":
        return status, True, _order_avg_price(order) or actual_price
    if actual_qty is not None and actual_qty > 0:
        return status or "FILLED", True, actual_price
    if status in {"FINISHED", "TRIGGERED"} and actual_price is not None and actual_price > 0:
        return status, True, actual_price
    return status or None, False, None


def _reconcile_closed_position(
    client: Any,
    local: Mapping[str, Any],
    symbol: str,
    now_ms: int,
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    _cancel_all_safe(client, symbol, log)
    exit_reason = "closed_external"
    exit_price: Optional[float] = None
    statuses: Dict[str, Any] = {}
    for label, key in (("stop_loss", "sl_order_id"), ("take_profit", "tp_order_id")):
        order_id = local.get(key)
        if order_id is None:
            continue
        status, filled, price = _protection_order_fill(client, symbol, order_id)
        if status:
            statuses[label] = status
        if filled:
            if exit_reason == "closed_external":
                exit_reason = label
            if (exit_price is None or exit_price <= 0) and price is not None and price > 0:
                exit_price = price
    if exit_price is None or exit_price <= 0:
        try:
            mark_row = client.premium_index(symbol)
            mark = _finite_float(mark_row.get("markPrice")) if isinstance(mark_row, Mapping) else None
        except Exception:
            mark = None
        exit_price = mark if mark is not None and mark > 0 else _finite_float(local.get("entry_price"))
    return _build_exit_event(
        client, symbol, local, exit_price, exit_reason, now_ms, statuses
    )


def _manage_open_position(
    *,
    pcfg: Mapping[str, Any],
    client: Any,
    symbol: str,
    filters: SymbolFilters,
    exchange_position: Mapping[str, Any],
    state: Dict[str, Any],
    state_path: Path,
    trades_path: Path,
    signal: Optional[Signal],
    now_ms: int,
    log: Callable[[str], None],
) -> Dict[str, Any]:
    local = state.get("open_position")
    if not isinstance(local, Mapping) or local.get("side") != exchange_position["side"]:
        local = {
            "symbol": symbol,
            "side": exchange_position["side"],
            "direction": "BULL" if exchange_position["side"] == "LONG" else "BEAR",
            "quantity": exchange_position["quantity"],
            "quantity_str": _format_decimal_step(
                _to_decimal(exchange_position["quantity"]), filters.step_size
            ),
            "entry_price": exchange_position.get("entry_price")
            or exchange_position.get("mark_price"),
            "entry_time_ms": int(now_ms),
            "opened_at": _iso_from_ms(now_ms),
            "take_profit": None,
            "stop_loss": None,
            "signal_id": None,
            "tp_order_id": None,
            "sl_order_id": None,
            "entry_order_id": None,
            "mode": "testnet",
            "adopted": True,
        }
        state["open_position"] = local
        _log_line(
            f"Adopted existing {local['side']} position qty={local['quantity']} "
            f"entry={local.get('entry_price')} (no local metadata)",
            log,
        )
    else:
        local = dict(local)
        local["quantity"] = exchange_position["quantity"]
        local["quantity_str"] = _format_decimal_step(
            _to_decimal(exchange_position["quantity"]), filters.step_size
        )
        if not _finite_float(local.get("entry_price")):
            local["entry_price"] = exchange_position.get(
                "entry_price"
            ) or exchange_position.get("mark_price")
        state["open_position"] = local
    if (
        signal is not None
        and signal.signal_id
        and signal.signal_id != state.get("last_processed_signal_id")
    ):
        _mark_processed(state, signal.signal_id, "position_open", now_ms)
        _log_line(f"Signal {signal.signal_id} skipped: position already open", log)
    entry_time_ms = _parse_timestamp_ms(local.get("entry_time_ms"))
    if entry_time_ms is None:
        entry_time_ms = _parse_timestamp_ms(local.get("opened_at"))
    if entry_time_ms is None:
        entry_time_ms = int(now_ms)
    local["entry_time_ms"] = int(entry_time_ms)
    max_hold_hours = _finite_float(pcfg.get("max_hold_hours"))
    max_hold_ms = (
        int(max_hold_hours * 3600.0 * 1000.0)
        if max_hold_hours is not None and max_hold_hours > 0
        else None
    )
    age_ms = int(now_ms) - int(entry_time_ms)
    if max_hold_ms is not None and age_ms >= max_hold_ms:
        _log_line(
            f"Time stop reached for {local['side']} qty={local['quantity']} "
            f"(age {age_ms / 3600000.0:.2f}h); closing at market",
            log,
        )
        _cancel_all_safe(client, symbol, log)
        try:
            order, _ = _flatten_position(
                client, symbol, str(local["side"]), local["quantity"], filters
            )
        except Exception as exc:
            message = f"time_stop_close_failed: {type(exc).__name__}: {exc}"
            state["last_error"] = message
            _write_state(state_path, state)
            _log_line(message, log)
            return {
                "status": "error",
                "action": "time_stop_close_failed",
                "error": message,
                "state_path": str(state_path),
            }
        exit_price = (
            _order_avg_price(order)
            or exchange_position.get("mark_price")
            or local.get("entry_price")
        )
        remaining = None
        try:
            remaining = parse_position_row(client.position_risk(symbol))
        except Exception:
            remaining = None
        if remaining is not None:
            local["quantity"] = remaining["quantity"]
            state["open_position"] = local
            message = f"time_stop_partial_close: remaining {remaining['quantity']}"
            state["last_error"] = message
            _write_state(state_path, state)
            _log_line(message, log)
            return {
                "status": "error",
                "action": "time_stop_partial_close",
                "error": message,
                "state_path": str(state_path),
            }
        exit_event = _build_exit_event(client, symbol, local, exit_price, "time_stop", now_ms)
        _append_trade(trades_path, exit_event)
        state["last_closed"] = _closed_summary(exit_event)
        state["open_position"] = None
        state["last_error"] = None
        _write_state(state_path, state)
        _log_line(
            f"Time stop closed {local['side']} qty={local['quantity']} "
            f"exit={exit_event.get('exit_price')} pnl={exit_event.get('realized_pnl_usdt')}",
            log,
        )
        return {
            "status": "ok",
            "action": "time_stop_closed",
            "exit": exit_event,
            "state_path": str(state_path),
        }
    state["last_error"] = None
    _write_state(state_path, state)
    age_text = f"{age_ms / 3600000.0:.2f}h"
    if max_hold_hours is not None:
        age_text += f" / {max_hold_hours:g}h"
    _log_line(
        f"Position open {local['side']} qty={local['quantity']} "
        f"entry={local.get('entry_price')} TP={local.get('take_profit')} "
        f"SL={local.get('stop_loss')} (age {age_text})",
        log,
    )
    return {
        "status": "ok",
        "action": "position_open",
        "position": local,
        "state_path": str(state_path),
    }


def _enter_from_signal(
    *,
    pcfg: Mapping[str, Any],
    client: Any,
    symbol: str,
    filters: SymbolFilters,
    state: Dict[str, Any],
    state_path: Path,
    trades_path: Path,
    signal: Optional[Signal],
    now_ms: int,
    log: Callable[[str], None],
) -> Dict[str, Any]:
    if signal is None:
        state["last_error"] = None
        _write_state(state_path, state)
        _log_line("No trade_setup in signal state; waiting.", log)
        return {"status": "ok", "action": "no_signal", "state_path": str(state_path)}
    if signal.signal_id is not None and signal.signal_id == state.get(
        "last_processed_signal_id"
    ):
        state["last_error"] = None
        _write_state(state_path, state)
        _log_line(f"Latest signal {signal.signal_id} already processed; waiting.", log)
        return {
            "status": "ok",
            "action": "already_processed",
            "signal_id": signal.signal_id,
            "state_path": str(state_path),
        }
    mark_row = client.premium_index(symbol)
    mark_price = _finite_float(mark_row.get("markPrice")) if isinstance(mark_row, Mapping) else None
    if mark_price is None or mark_price <= 0:
        raise TradingError(f"Invalid mark price for {symbol}")
    plan, reason = evaluate_signal(
        signal,
        mark_price=mark_price,
        now_ms=now_ms,
        filters=filters,
        max_age_minutes=pcfg["max_signal_age_minutes"],
        min_risk_reward=pcfg["min_risk_reward"],
        vol_multiple=pcfg["take_profit_vol_multiple"],
        required_horizon=pcfg["required_horizon"],
        max_order_block_distance_pct=pcfg["max_order_block_distance_pct"],
    )
    if plan is None:
        if signal.signal_id is not None:
            _mark_processed(state, signal.signal_id, str(reason), now_ms)
        else:
            state["last_decision"] = {
                "signal_id": None,
                "reason": str(reason),
                "at_ms": int(now_ms),
                "at": _iso_from_ms(now_ms),
            }
        state["last_error"] = None
        _write_state(state_path, state)
        _log_line(f"Signal {signal.signal_id} skipped: {reason}", log)
        return {
            "status": "ok",
            "action": "skipped",
            "reason": reason,
            "signal_id": signal.signal_id,
            "state_path": str(state_path),
        }
    if client.dual_side_position():
        message = (
            "Hedge mode is enabled on the testnet account; switch to one-way mode "
            "(dualSidePosition=false) before trading."
        )
        state["last_error"] = message
        _write_state(state_path, state)
        _log_line(message, log)
        return {
            "status": "error",
            "action": "blocked",
            "reason": "hedge_mode_enabled",
            "error": message,
            "state_path": str(state_path),
        }
    balance_info = client.account_balance()
    available = (
        _finite_float(balance_info.get("available_balance"))
        if isinstance(balance_info, Mapping)
        else None
    )
    if available is None:
        raise TradingError("Could not read available testnet balance.")
    total_wallet = (
        _finite_float(balance_info.get("total_wallet_balance"))
        if isinstance(balance_info, Mapping)
        else None
    )
    margin_info, margin_error = resolve_margin(
        margin_pct=pcfg["margin_pct"],
        margin_usdt=pcfg["margin_usdt"],
        available_balance=available,
        total_wallet_balance=total_wallet,
    )
    if margin_info is None:
        raise TradingError(
            f"Could not determine testnet margin size: {margin_error or 'unknown error'}"
        )
    if margin_error == "insufficient_balance":
        message = (
            f"Insufficient testnet balance: available {available:.2f} USDT < "
            f"margin {margin_info['margin_usdt']:.2f} USDT"
        )
        if pcfg["margin_pct"] is not None:
            message += (
                f" ({float(pcfg['margin_pct']):g}% of "
                f"{margin_info['capital_usdt']:.2f} USDT capital)"
            )
        message += "."
        state["last_error"] = message
        _write_state(state_path, state)
        _log_line(message, log)
        return {
            "status": "skipped",
            "action": "skipped",
            "reason": "insufficient_balance",
            "signal_id": signal.signal_id,
            "state_path": str(state_path),
        }
    sizing, size_reason = size_position(
        mark_price, filters, margin_info["margin_usdt"], pcfg["leverage"]
    )
    if sizing is None:
        if signal.signal_id is not None:
            _mark_processed(state, signal.signal_id, str(size_reason), now_ms)
        state["last_error"] = None
        _write_state(state_path, state)
        _log_line(f"Signal {signal.signal_id} skipped: {size_reason}", log)
        return {
            "status": "ok",
            "action": "skipped",
            "reason": size_reason,
            "signal_id": signal.signal_id,
            "state_path": str(state_path),
        }
    client.set_margin_type(symbol, pcfg["margin_type"])
    client.set_leverage(symbol, pcfg["leverage"])
    cancel_error = _cancel_all_safe(client, symbol, log)
    if cancel_error is not None:
        message = f"cancel_stale_orders_failed: {cancel_error}"
        state["last_error"] = message
        _write_state(state_path, state)
        return {
            "status": "error",
            "action": "entry_failed",
            "error": message,
            "signal_id": signal.signal_id,
            "state_path": str(state_path),
        }
    quantity_str = _format_decimal_step(sizing["quantity"], filters.step_size)
    entry_order = None
    entry_exc: Optional[Exception] = None
    try:
        entry_order = client.place_order(
            symbol=symbol,
            side=plan.side,
            order_type="MARKET",
            quantity=quantity_str,
            new_order_resp_type="RESULT",
        )
    except Exception as exc:
        entry_exc = exc
        _log_line(
            f"Entry order request failed ({type(exc).__name__}: {exc}); "
            "checking for an existing testnet position",
            log,
        )
    filled_qty, fill_price, entry_order_id = _order_fill(entry_order)
    expected_side = "LONG" if plan.side == "BUY" else "SHORT"
    if (filled_qty <= 0 or fill_price is None) and entry_exc is not None:
        try:
            maybe = parse_position_row(client.position_risk(symbol))
        except Exception:
            maybe = None
        if maybe is not None and maybe["side"] == expected_side:
            filled_qty = maybe["quantity"]
            fill_price = maybe.get("entry_price") or mark_price
            _log_line(
                "Found filled position after entry error; continuing with protection.",
                log,
            )
    if filled_qty <= 0:
        message = (
            f"entry_order_failed: {type(entry_exc).__name__}: {entry_exc}"
            if entry_exc is not None
            else "entry_order_failed: no fill returned"
        )
        state["last_error"] = message
        _write_state(state_path, state)
        _log_line(message, log)
        return {
            "status": "error",
            "action": "entry_failed",
            "error": message,
            "signal_id": signal.signal_id,
            "state_path": str(state_path),
        }
    if fill_price is None or fill_price <= 0:
        if entry_order_id is not None:
            try:
                queried = client.get_order(symbol=symbol, order_id=entry_order_id)
                _, queried_price, _ = _order_fill(queried)
                if queried_price is not None and queried_price > 0:
                    fill_price = queried_price
            except Exception:
                pass
        if fill_price is None or fill_price <= 0:
            fill_price = mark_price
    _log_line(
        f"Entry filled: {plan.side} {filled_qty} {symbol} @ {fill_price:.2f} "
        f"(signal {signal.signal_id}; OB distance {plan.order_block_distance_pct:.3f}%)",
        log,
    )
    side_name = "LONG" if plan.side == "BUY" else "SHORT"
    bracket, bracket_reason = compute_bracket(
        plan.direction,
        fill_price,
        plan.forecast_volatility,
        plan.zone_low,
        plan.zone_high,
        plan.buffer_pct,
        pcfg["take_profit_vol_multiple"],
        filters,
    )
    local: Dict[str, Any] = {
        "symbol": symbol,
        "side": side_name,
        "direction": plan.direction,
        "quantity": float(filled_qty),
        "quantity_str": _format_decimal_step(
            _to_decimal(filled_qty), filters.step_size
        ),
        "entry_price": float(fill_price),
        "entry_time_ms": int(now_ms),
        "opened_at": _iso_from_ms(now_ms),
        "take_profit": None,
        "stop_loss": None,
        "take_profit_str": None,
        "stop_loss_str": None,
        "risk_reward_ratio": None,
        "forecast_volatility": plan.forecast_volatility,
        "horizon": plan.horizon,
        "buffer_pct": plan.buffer_pct,
        "zone": dict(plan.zone),
        "leverage": pcfg["leverage"],
        "margin_usdt": float(margin_info["margin_usdt"]),
        "margin_pct": margin_info["margin_pct"],
        "capital_usdt": margin_info["capital_usdt"],
        "capital_source": margin_info["capital_source"],
        "margin_method": margin_info["method"],
        "notional_usdt": float(filled_qty * fill_price),
        "signal_id": signal.signal_id,
        "signal_checked_at": signal.checked_at,
        "signal_as_of": signal.as_of,
        "entry_order_id": entry_order_id,
        "tp_order_id": None,
        "sl_order_id": None,
        "mode": "testnet",
        "adopted": False,
    }
    if bracket is None or bracket.risk_reward < float(pcfg["min_risk_reward"]) - 1e-9:
        rejection = bracket_reason if bracket is None else "rr_below_min_after_fill"
        _log_line(
            f"Post-fill validation failed ({rejection}); flattening position.", log
        )
        _cancel_all_safe(client, symbol, log)
        flatten_error = None
        flatten_order = None
        try:
            flatten_order, _ = _flatten_position(
                client, symbol, side_name, filled_qty, filters
            )
        except Exception as exc:
            flatten_error = f"{type(exc).__name__}: {exc}"
        if flatten_error is not None:
            local["note"] = (
                f"post_fill_rejected: {rejection}; flatten_failed: {flatten_error}"
            )
            state["open_position"] = local
            state["last_error"] = local["note"]
            if signal.signal_id is not None:
                _mark_processed(
                    state, signal.signal_id, str(rejection), now_ms, error=local["note"]
                )
            _write_state(state_path, state)
            _log_line(
                "CRITICAL: failed to flatten post-fill rejected position: "
                f"{flatten_error}",
                log,
            )
            return {
                "status": "error",
                "action": "post_fill_abort_close_failed",
                "error": local["note"],
                "signal_id": signal.signal_id,
                "state_path": str(state_path),
            }
        exit_price = _order_avg_price(flatten_order) or fill_price
        aborted = _build_exit_event(
            client, symbol, local, exit_price, str(rejection), now_ms
        )
        aborted["event"] = "aborted_entry"
        aborted["reason"] = rejection
        _append_trade(trades_path, aborted)
        state["open_position"] = None
        state["last_error"] = None
        if signal.signal_id is not None:
            _mark_processed(state, signal.signal_id, str(rejection), now_ms)
        _write_state(state_path, state)
        _log_line(f"Entry flattened after rejection: {rejection}", log)
        return {
            "status": "ok",
            "action": "skipped",
            "reason": rejection,
            "signal_id": signal.signal_id,
            "state_path": str(state_path),
        }
    local.update(
        {
            "take_profit": float(bracket.take_profit),
            "stop_loss": float(bracket.stop_loss),
            "take_profit_str": _format_decimal_step(
                bracket.take_profit, filters.tick_size
            ),
            "stop_loss_str": _format_decimal_step(bracket.stop_loss, filters.tick_size),
            "risk_reward_ratio": bracket.risk_reward,
        }
    )
    protection_error: Optional[str] = None
    tp_order = None
    sl_order = None
    try:
        tp_order = client.place_order(
            symbol=symbol,
            side=plan.exit_side,
            order_type="TAKE_PROFIT_MARKET",
            stop_price=local["take_profit_str"],
            close_position=True,
            working_type=pcfg["working_type"],
        )
    except Exception as exc:
        protection_error = f"take_profit: {type(exc).__name__}: {exc}"
    if tp_order is not None:
        local["tp_order_id"] = _order_id(tp_order)
    if protection_error is None:
        try:
            sl_order = client.place_order(
                symbol=symbol,
                side=plan.exit_side,
                order_type="STOP_MARKET",
                stop_price=local["stop_loss_str"],
                close_position=True,
                working_type=pcfg["working_type"],
            )
        except Exception as exc:
            protection_error = f"stop_loss: {type(exc).__name__}: {exc}"
    if sl_order is not None:
        local["sl_order_id"] = _order_id(sl_order)
    if protection_error is not None:
        _log_line(
            f"Protection order failed: {protection_error}; cancelling and flattening.",
            log,
        )
        _cancel_all_safe(client, symbol, log)
        flatten_error = None
        flatten_order = None
        try:
            flatten_order, _ = _flatten_position(
                client, symbol, side_name, filled_qty, filters
            )
        except Exception as exc:
            flatten_error = f"{type(exc).__name__}: {exc}"
        if flatten_error is not None:
            local["note"] = (
                f"protection_failed: {protection_error}; "
                f"flatten_failed: {flatten_error}"
            )
            state["open_position"] = local
            state["last_error"] = local["note"]
            if signal.signal_id is not None:
                _mark_processed(
                    state,
                    signal.signal_id,
                    "protection_failed",
                    now_ms,
                    error=local["note"],
                )
            _write_state(state_path, state)
            _log_line(
                "CRITICAL: protection failed and flatten failed; position left "
                f"open at testnet: {flatten_error}",
                log,
            )
            return {
                "status": "error",
                "action": "protection_failed",
                "error": local["note"],
                "signal_id": signal.signal_id,
                "state_path": str(state_path),
            }
        exit_price = _order_avg_price(flatten_order) or mark_price
        aborted = _build_exit_event(
            client, symbol, local, exit_price, "protection_failed", now_ms
        )
        aborted["event"] = "aborted_entry"
        aborted["reason"] = protection_error
        _append_trade(trades_path, aborted)
        state["open_position"] = None
        state["last_error"] = f"protection_failed: {protection_error}"
        if signal.signal_id is not None:
            _mark_processed(
                state,
                signal.signal_id,
                "protection_failed",
                now_ms,
                error=protection_error,
            )
        _write_state(state_path, state)
        _log_line(f"Entry aborted and flattened: {protection_error}", log)
        return {
            "status": "error",
            "action": "protection_failed",
            "error": protection_error,
            "signal_id": signal.signal_id,
            "state_path": str(state_path),
        }
    state["open_position"] = local
    state["last_error"] = None
    if signal.signal_id is not None:
        _mark_processed(
            state,
            signal.signal_id,
            "entered",
            now_ms,
            side=side_name,
            quantity=float(filled_qty),
            take_profit=float(bracket.take_profit),
            stop_loss=float(bracket.stop_loss),
        )
    _write_state(state_path, state)
    entry_event = {
        "event": "entry",
        "mode": "testnet",
        "symbol": symbol,
        "signal_id": signal.signal_id,
        "signal_checked_at": signal.checked_at,
        "signal_as_of": signal.as_of,
        "side": side_name,
        "direction": plan.direction,
        "action": plan.action,
        "quantity": float(filled_qty),
        "entry_price": float(fill_price),
        "notional_usdt": float(filled_qty * fill_price),
        "leverage": pcfg["leverage"],
        "margin_usdt": float(margin_info["margin_usdt"]),
        "margin_pct": margin_info["margin_pct"],
        "capital_usdt": margin_info["capital_usdt"],
        "capital_source": margin_info["capital_source"],
        "margin_method": margin_info["method"],
        "margin_type": pcfg["margin_type"],
        "take_profit": float(bracket.take_profit),
        "stop_loss": float(bracket.stop_loss),
        "risk_reward_ratio": bracket.risk_reward,
        "forecast_volatility": plan.forecast_volatility,
        "horizon": plan.horizon,
        "stop_zone": dict(plan.zone),
        "buffer_pct": plan.buffer_pct,
        "opened_at": local["opened_at"],
        "entry_time_ms": int(now_ms),
        "order_ids": {
            "entry": entry_order_id,
            "tp": local["tp_order_id"],
            "sl": local["sl_order_id"],
        },
    }
    _append_trade(trades_path, entry_event)
    _log_line(
        f"Opened {side_name} {filled_qty} {symbol} @ {fill_price:.2f} | "
        f"TP {bracket.take_profit} | SL {bracket.stop_loss} | "
        f"R:R {bracket.risk_reward:.2f} | margin ${float(margin_info['margin_usdt']):.2f} "
        f"@ {pcfg['leverage']}x | signal {signal.signal_id}",
        log,
    )
    entry_notification = _notify_entry(entry_event, log)
    return {
        "status": "ok",
        "action": "entered",
        "entry": entry_event,
        "entry_notification": entry_notification,
        "state_path": str(state_path),
    }


def run_cycle(
    cfg: Any,
    client: Any,
    *,
    signal_state_path: Any = None,
    state_dir: Any = None,
    now_ms: Optional[int] = None,
    margin_usdt: Optional[float] = None,
    margin_pct: Optional[float] = None,
    leverage: Optional[int] = None,
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    try:
        pcfg = _paper_config(
            cfg,
            margin_usdt=margin_usdt,
            margin_pct=margin_pct,
            leverage=leverage,
            state_dir=str(state_dir) if state_dir is not None else None,
        )
    except Exception as exc:
        message = f"configuration error: {type(exc).__name__}: {exc}"
        _log_line(message, log)
        return {"status": "error", "action": "config_error", "error": message}
    symbol = pcfg["symbol"]
    state_dir_path = _resolve_path(pcfg["state_dir"])
    state_path = state_dir_path / "state.json"
    trades_path = state_dir_path / "trades.jsonl"
    signal_path = _resolve_path(
        signal_state_path
        if signal_state_path is not None
        else ROOT / "outputs" / "signals" / "state.json"
    )
    state = _read_state(state_path)
    state["version"] = int(state.get("version") or 1)
    state["mode"] = "testnet"
    state.setdefault("last_processed_signal_id", None)
    state.setdefault("last_decision", None)
    state.setdefault("last_closed", None)
    if not isinstance(state.get("open_position"), Mapping):
        state["open_position"] = None
    signal = load_signal(signal_path)
    now = int(now_ms) if now_ms is not None else int(_current_ms())
    if now_ms is None:
        try:
            now = int(client.server_time_ms())
        except Exception:
            now = int(_current_ms())
    state["last_check"] = _iso_from_ms(now)
    state["last_check_ms"] = int(now)
    try:
        filters = client.symbol_filters(symbol)
        exchange_position = parse_position_row(client.position_risk(symbol))
        if exchange_position is not None:
            return _manage_open_position(
                pcfg=pcfg,
                client=client,
                symbol=symbol,
                filters=filters,
                exchange_position=exchange_position,
                state=state,
                state_path=state_path,
                trades_path=trades_path,
                signal=signal,
                now_ms=now,
                log=log,
            )
        local_open = state.get("open_position")
        if isinstance(local_open, Mapping) and local_open.get("side") in (
            "LONG",
            "SHORT",
        ):
            exit_event = _reconcile_closed_position(
                client, local_open, symbol, now, log
            )
            _append_trade(trades_path, exit_event)
            state["last_closed"] = _closed_summary(exit_event)
            state["open_position"] = None
            _write_state(state_path, state)
            _log_line(
                f"Position closed: {local_open.get('side')} "
                f"exit_reason={exit_event.get('exit_reason')} "
                f"exit={exit_event.get('exit_price')} "
                f"pnl={exit_event.get('realized_pnl_usdt')}",
                log,
            )
        return _enter_from_signal(
            pcfg=pcfg,
            client=client,
            symbol=symbol,
            filters=filters,
            state=state,
            state_path=state_path,
            trades_path=trades_path,
            signal=signal,
            now_ms=now,
            log=log,
        )
    except BinanceAPIError as exc:
        message = f"{type(exc).__name__}: {exc}"
        state["last_error"] = message
        _write_state(state_path, state)
        _log_line(f"API error: {message}", log)
        return {
            "status": "error",
            "action": "api_error",
            "error": message,
            "state_path": str(state_path),
        }
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        state["last_error"] = message
        _write_state(state_path, state)
        _log_line(f"Cycle error: {message}", log)
        return {
            "status": "error",
            "action": "error",
            "error": message,
            "state_path": str(state_path),
        }


def preview_signal(
    cfg: Any,
    client: Any,
    *,
    signal_state_path: Any = None,
    now_ms: Optional[int] = None,
    margin_usdt: Optional[float] = None,
    margin_pct: Optional[float] = None,
    leverage: Optional[int] = None,
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    try:
        pcfg = _paper_config(
            cfg,
            margin_usdt=margin_usdt,
            margin_pct=margin_pct,
            leverage=leverage,
        )
    except Exception as exc:
        message = f"configuration error: {type(exc).__name__}: {exc}"
        _log_line(message, log)
        return {"status": "error", "action": "config_error", "error": message}
    symbol = pcfg["symbol"]
    signal_path = _resolve_path(
        signal_state_path
        if signal_state_path is not None
        else ROOT / "outputs" / "signals" / "state.json"
    )
    signal = load_signal(signal_path)
    if signal is None:
        _log_line("Dry-run: no trade_setup found in signal state; nothing to preview.", log)
        return {"status": "ok", "action": "no_signal"}
    now = int(now_ms) if now_ms is not None else int(_current_ms())
    if now_ms is None:
        try:
            now = int(client.server_time_ms())
        except Exception:
            now = int(_current_ms())
    try:
        filters = client.symbol_filters(symbol)
        mark_row = client.premium_index(symbol)
        mark_price = (
            _finite_float(mark_row.get("markPrice"))
            if isinstance(mark_row, Mapping)
            else None
        )
        if mark_price is None or mark_price <= 0:
            raise TradingError(f"Invalid mark price for {symbol}")
    except Exception as exc:
        message = f"Dry-run failed to fetch public testnet market data: {type(exc).__name__}: {exc}"
        _log_line(message, log)
        return {"status": "error", "action": "error", "error": message}
    plan, reason = evaluate_signal(
        signal,
        mark_price=mark_price,
        now_ms=now,
        filters=filters,
        max_age_minutes=pcfg["max_signal_age_minutes"],
        min_risk_reward=pcfg["min_risk_reward"],
        vol_multiple=pcfg["take_profit_vol_multiple"],
        required_horizon=pcfg["required_horizon"],
        max_order_block_distance_pct=pcfg["max_order_block_distance_pct"],
    )
    _log_line(
        f"Dry-run signal {signal.signal_id}: action={signal.action} "
        f"direction={signal.direction} mark={mark_price:.2f} "
        f"checked_at={signal.checked_at}",
        log,
    )
    if plan is None:
        _log_line(f"Dry-run would SKIP: {reason}", log)
        return {
            "status": "ok",
            "action": "skipped",
            "reason": reason,
            "signal_id": signal.signal_id,
        }
    if pcfg["margin_usdt"] is None:
        sizing, size_reason = None, "percent_sizing_requires_live_balance"
        preview_margin = None
    else:
        sizing, size_reason = size_position(
            mark_price, filters, pcfg["margin_usdt"], pcfg["leverage"]
        )
        preview_margin = pcfg["margin_usdt"]
    _log_line(
        f"Dry-run plan: {plan.side} entry~{mark_price:.2f} "
        f"TP {plan.bracket.take_profit} SL {plan.bracket.stop_loss} "
        f"R:R {plan.bracket.risk_reward:.2f} "
        f"vol {plan.forecast_volatility * 100:.3f}% ({plan.horizon}) "
        f"zone {plan.zone_low:.2f}-{plan.zone_high:.2f} "
        f"OB distance {plan.order_block_distance_pct:.3f}%",
        log,
    )
    if sizing is None:
        _log_line(f"Dry-run sizing would SKIP: {size_reason}", log)
    else:
        _log_line(
            f"Dry-run sizing: qty "
            f"{_format_decimal_step(sizing['quantity'], filters.step_size)} {symbol} "
            f"notional ${float(sizing['notional']):.2f} "
            f"margin ${float(preview_margin):.2f} @ {pcfg['leverage']}x",
            log,
        )
    _log_line(
        "Dry-run: no orders sent; private checks (existing position, balance, "
        "margin mode, leverage) skipped.",
        log,
    )
    return {
        "status": "ok",
        "action": "preview",
        "signal_id": signal.signal_id,
        "plan": {
            "side": plan.side,
            "entry_reference": mark_price,
            "take_profit": str(plan.bracket.take_profit),
            "stop_loss": str(plan.bracket.stop_loss),
            "risk_reward_ratio": plan.bracket.risk_reward,
            "forecast_volatility": plan.forecast_volatility,
            "horizon": plan.horizon,
            "zone_low": plan.zone_low,
            "zone_high": plan.zone_high,
        },
        "sizing": None
        if sizing is None
        else {
            "quantity": _format_decimal_step(sizing["quantity"], filters.step_size),
            "notional": float(sizing["notional"]),
        },
        "size_reason": size_reason,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Optional config YAML path.")
    parser.add_argument(
        "--signal-state",
        default=str(ROOT / "outputs" / "signals" / "state.json"),
        help="Path to hourly signals state.json containing last_trade_setup.",
    )
    parser.add_argument(
        "--state-dir",
        default=None,
        help="Override paper_trading.state_dir (default outputs/paper_trading).",
    )
    parser.add_argument(
        "--margin-pct",
        type=float,
        default=None,
        help=(
            "Override paper_trading.margin_pct (percent of account equity used "
            "as margin per trade; default 25)."
        ),
    )
    parser.add_argument(
        "--margin-usdt",
        type=float,
        default=None,
        help=(
            "Override sizing with a fixed initial margin per trade "
            "(disables margin_pct)."
        ),
    )
    parser.add_argument(
        "--leverage",
        type=int,
        default=None,
        help="Override paper_trading.leverage (default 25).",
    )
    parser.add_argument(
        "--base-url",
        default="",
        help="Override testnet REST base URL (default config or BINANCE_TESTNET_BASE_URL).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview latest signal with public testnet data; no orders/state writes.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run one management/signal cycle and exit (default: loop).",
    )
    return parser


def main(argv: Optional[Any] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        pcfg = _paper_config(
            cfg,
            margin_usdt=args.margin_usdt,
            margin_pct=args.margin_pct,
            leverage=args.leverage,
            state_dir=args.state_dir,
        )
    except Exception as exc:
        print(f"Configuration error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    base_url = (
        args.base_url.strip()
        or os.getenv("BINANCE_TESTNET_BASE_URL", "").strip()
        or pcfg["base_url"]
    ).rstrip("/")
    signal_path = _resolve_path(args.signal_state)
    if args.dry_run:
        client = BinanceFuturesClient(
            base_url=base_url,
            timeout=pcfg["request_timeout_s"],
            recv_window_ms=pcfg["recv_window_ms"],
        )
        summary = preview_signal(
            cfg,
            client,
            signal_state_path=signal_path,
            margin_usdt=args.margin_usdt,
            margin_pct=args.margin_pct,
            leverage=args.leverage,
            log=print,
        )
        return 0 if summary.get("status") != "error" else 1
    api_key = os.getenv("BINANCE_TESTNET_API_KEY", "").strip()
    api_secret = os.getenv("BINANCE_TESTNET_API_SECRET", "").strip()
    if not api_key or not api_secret:
        print(
            "BINANCE_TESTNET_API_KEY and BINANCE_TESTNET_API_SECRET are required; "
            "create API keys on Binance Futures Testnet (or use --dry-run first).",
            file=sys.stderr,
        )
        return 2
    client = BinanceFuturesClient(
        base_url=base_url,
        api_key=api_key,
        api_secret=api_secret,
        timeout=pcfg["request_timeout_s"],
        recv_window_ms=pcfg["recv_window_ms"],
    )
    state_dir = _resolve_path(
        args.state_dir if args.state_dir is not None else pcfg["state_dir"]
    )

    def run_cycle_once() -> Dict[str, Any]:
        return run_cycle(
            cfg,
            client,
            signal_state_path=signal_path,
            state_dir=state_dir,
            margin_usdt=args.margin_usdt,
            margin_pct=args.margin_pct,
            leverage=args.leverage,
            log=print,
        )

    if args.once:
        summary = run_cycle_once()
        return 0 if summary.get("status") in ("ok", "skipped") else 1
    if pcfg["margin_pct"] is not None:
        sizing_desc = f"{float(pcfg['margin_pct']):g}% of equity as margin"
    else:
        sizing_desc = f"margin=${float(pcfg['margin_usdt']):.2f}"
    print(
        f"QuantNet testnet trader started: {base_url} {pcfg['symbol']} "
        f"{pcfg['leverage']}x {sizing_desc} "
        f"poll={pcfg['poll_seconds']}s; press Ctrl+C to stop."
    )
    try:
        while True:
            run_cycle_once()
            time.sleep(int(pcfg["poll_seconds"]))
    except KeyboardInterrupt:
        print("Stopped.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())






