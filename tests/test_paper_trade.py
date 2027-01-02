"""Offline tests for the Binance Futures Testnet executor.

No network, API keys or real orders are used: a fake REST client exercises the
signal rules, precision, order placement, protection, exits and time stop.
"""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "paper_trade.py"

NOW_ISO = "2027-01-01T06:00:00+00:00"
VOL = 0.014693457649923816


@pytest.fixture(scope="module")
def paper():
    spec = importlib.util.spec_from_file_location("paper_trade_under_test", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _now_ms(paper):
    return paper._parse_timestamp_ms(NOW_ISO)


@pytest.fixture
def filters(paper):
    return paper.SymbolFilters(
        symbol="BTCUSDT",
        tick_size=Decimal("0.10"),
        step_size=Decimal("0.0001"),
        min_qty=Decimal("0.0001"),
        max_qty=Decimal("120"),
        min_notional=Decimal("50"),
        price_precision=2,
        quantity_precision=4,
    )


def _make_signal_state(
    tmp_path,
    *,
    action="ENTER_LONG",
    direction="BULL",
    checked_at=NOW_ISO,
    forecast_vol=VOL,
    horizon="6h",
    zone_low=49_500.0,
    zone_high=49_700.0,
    buffer_pct=0.10,
    setup_rr=1.5,
    include_stop=True,
    include_zone=True,
    include_vol=True,
    all_agree=None,
    last_checked=None,
):
    if all_agree is None:
        all_agree = action in ("ENTER_LONG", "ENTER_SHORT")
    setup = {
        "action": action,
        "direction": direction,
        "entry_reference": 49_900.0,
        "take_profit": 50_634.0 if direction == "BULL" else 49_100.0,
        "stop_loss": None,
        "candidate_stop_losses": [],
        "risk_reward_ratio": setup_rr,
    }
    if include_vol:
        setup["forecast_volatility"] = forecast_vol
    if horizon is not None:
        setup["horizon"] = horizon
    if include_stop:
        stop = {
            "price": zone_low * (1 - buffer_pct / 100.0)
            if direction == "BULL"
            else zone_high * (1 + buffer_pct / 100.0),
            "side": "below_demand" if direction == "BULL" else "above_supply",
            "buffer_pct": buffer_pct,
        }
        if include_zone:
            stop["zone"] = {
                "side": "bid" if direction == "BULL" else "ask",
                "low": zone_low,
                "high": zone_high,
                "notional_usdt": 1_000_000.0,
            }
        setup["stop_loss"] = stop
    payload = {
        "last_checked": last_checked if last_checked is not None else checked_at,
        "last_agreement": {
            "all_agree": all_agree,
            "direction": direction,
            "as_of": "2027-01-01T05:45:00+00:00",
        },
        "last_notified": {
            "checked_at": checked_at,
            "direction": direction,
            "as_of": "2027-01-01T05:45:00+00:00",
        },
        "last_trade_setup": setup,
    }
    payload.setdefault("last_checked", checked_at)
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "signals_state.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _cfg(**overrides):
    paper_cfg = {
        "base_url": "https://testnet.binancefuture.com",
        "symbol": "BTCUSDT",
        "leverage": 25,
        "margin_usdt": 100.0,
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
    paper_cfg.update(overrides)
    return {
        "paper_trading": paper_cfg,
        "volatility_forecast": {"primary_horizon": "6h"},
    }


class FakeClient:
    def __init__(
        self,
        paper,
        filters,
        *,
        now_ms,
        mark_price=50_000.0,
        fill_price=None,
        position_amt=0.0,
        entry_price=0.0,
        dual=False,
        balance=1000.0,
        total_balance=None,
        fail_types=None,
        fail_reduce_only=False,
    ):
        self.paper = paper
        self.filters = filters
        self.now_ms = int(now_ms)
        self.mark_price = float(mark_price)
        self.fill_price = float(fill_price if fill_price is not None else mark_price)
        self.position_row = {
            "symbol": "BTCUSDT",
            "positionAmt": f"{position_amt:.4f}",
            "entryPrice": f"{entry_price:.2f}" if entry_price else "0",
            "markPrice": f"{self.mark_price:.2f}",
            "unRealizedProfit": "0",
            "leverage": "25",
        }
        self.dual = dual
        self.balance = balance
        self.total_balance = balance if total_balance is None else total_balance
        self.fail_types = set(fail_types or [])
        self.fail_reduce_only = bool(fail_reduce_only)
        self.calls = []
        self.orders = {}
        self.order_seq = 0
        self.user_trades_list = []

    def server_time_ms(self):
        return self.now_ms

    def symbol_filters(self, symbol):
        self.calls.append(("symbol_filters", symbol))
        return self.filters

    def premium_index(self, symbol):
        self.calls.append(("premium_index", symbol))
        return {
            "symbol": symbol,
            "markPrice": str(self.mark_price),
            "lastFundingRate": "0.0001",
        }

    def dual_side_position(self):
        self.calls.append(("dual_side_position",))
        return self.dual

    def position_risk(self, symbol):
        self.calls.append(("position_risk", symbol))
        return dict(self.position_row)

    def account_balance(self):
        self.calls.append(("account_balance",))
        return {
            "available_balance": self.balance,
            "total_wallet_balance": self.total_balance,
        }

    def set_margin_type(self, symbol, margin_type):
        self.calls.append(("set_margin_type", symbol, margin_type))
        return {"code": 200}

    def set_leverage(self, symbol, leverage):
        self.calls.append(("set_leverage", symbol, leverage))
        return {"leverage": leverage}

    def cancel_all_open_orders(self, symbol):
        self.calls.append(("cancel_all_open_orders", symbol))
        return {"code": 200}

    def place_order(
        self,
        symbol,
        side,
        order_type,
        *,
        quantity=None,
        stop_price=None,
        close_position=False,
        reduce_only=False,
        working_type=None,
        new_order_resp_type=None,
    ):
        params = {
            "quantity": quantity,
            "stop_price": stop_price,
            "close_position": close_position,
            "reduce_only": reduce_only,
            "working_type": working_type,
            "new_order_resp_type": new_order_resp_type,
        }
        self.calls.append(("place_order", side, order_type, params))
        self.order_seq += 1
        order_id = self.order_seq
        if order_type in self.fail_types or (
            order_type == "MARKET" and reduce_only and self.fail_reduce_only
        ):
            raise self.paper.BinanceAPIError(
                f"simulated failure for {order_type}", endpoint="/fapi/v1/order"
            )
        if order_type == "MARKET":
            qty = float(quantity)
            if reduce_only:
                order = {
                    "orderId": order_id,
                    "status": "FILLED",
                    "avgPrice": str(self.mark_price),
                    "executedQty": str(qty),
                    "side": side,
                    "type": order_type,
                    "reduceOnly": True,
                }
                self.position_row.update({"positionAmt": "0", "entryPrice": "0"})
            else:
                signed = qty if side == "BUY" else -qty
                self.position_row.update(
                    {
                        "positionAmt": f"{signed:.4f}",
                        "entryPrice": f"{self.fill_price:.2f}",
                        "markPrice": f"{self.mark_price:.2f}",
                    }
                )
                order = {
                    "orderId": order_id,
                    "status": "FILLED",
                    "avgPrice": str(self.fill_price),
                    "executedQty": str(qty),
                    "cumQuote": str(qty * self.fill_price),
                    "side": side,
                    "type": order_type,
                }
            self.orders[order_id] = order
            return order
        order = {
            "orderId": order_id,
            "status": "NEW",
            "side": side,
            "type": order_type,
            "stopPrice": stop_price,
            "closePosition": close_position,
            "workingType": working_type,
        }
        self.orders[order_id] = order
        return order

    def get_order(self, symbol, order_id):
        self.calls.append(("get_order", order_id))
        return dict(self.orders.get(order_id, {"orderId": order_id, "status": "CANCELED"}))

    def user_trades(self, symbol, limit=50):
        self.calls.append(("user_trades", limit))
        return list(self.user_trades_list)


def _run(paper, tmp_path, client, signal_path, cfg=None, now_ms=None):
    logs = []
    summary = paper.run_cycle(
        cfg or _cfg(),
        client,
        signal_state_path=signal_path,
        state_dir=tmp_path / "paper",
        now_ms=_now_ms(paper) if now_ms is None else now_ms,
        log=logs.append,
    )
    state = paper._read_state(tmp_path / "paper" / "state.json")
    trades_path = tmp_path / "paper" / "trades.jsonl"
    trades = []
    if trades_path.exists():
        trades = [
            json.loads(line)
            for line in trades_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    return summary, state, trades, logs


def test_parse_symbol_filters_btcusdt(paper):
    exchange_info = {
        "symbols": [
            {
                "symbol": "BTCUSDT",
                "status": "TRADING",
                "pricePrecision": 2,
                "quantityPrecision": 4,
                "filters": [
                    {"filterType": "PRICE_FILTER", "tickSize": "0.10"},
                    {"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001"},
                    {
                        "filterType": "MARKET_LOT_SIZE",
                        "stepSize": "0.0001",
                        "minQty": "0.0001",
                        "maxQty": "120",
                    },
                    {"filterType": "MIN_NOTIONAL", "notional": "50"},
                ],
            }
        ]
    }
    parsed = paper.parse_symbol_filters(exchange_info, "BTCUSDT")
    assert parsed.tick_size == Decimal("0.10")
    assert parsed.step_size == Decimal("0.0001")
    assert parsed.min_qty == Decimal("0.0001")
    assert parsed.max_qty == Decimal("120")
    assert parsed.min_notional == Decimal("50")
    assert parsed.price_precision == 2
    assert parsed.quantity_precision == 4


def test_parse_symbol_filters_rejects_unknown_or_inactive(paper):
    with pytest.raises(paper.TradingError):
        paper.parse_symbol_filters({"symbols": []}, "BTCUSDT")
    with pytest.raises(paper.TradingError):
        paper.parse_symbol_filters(
            {"symbols": [{"symbol": "BTCUSDT", "status": "SETTLING", "filters": []}]},
            "BTCUSDT",
        )


def test_compute_bracket_long_and_short_rounding(paper, filters):
    long_bracket, reason = paper.compute_bracket(
        "BULL", 50_000.0, VOL, 49_500.0, 49_700.0, 0.10, 1.0, filters
    )
    assert reason is None and long_bracket is not None
    assert long_bracket.take_profit == Decimal("50734.6")
    assert long_bracket.stop_loss == Decimal("49450.5")
    assert float(long_bracket.take_profit) == pytest.approx(
        50000 * (1 + VOL), abs=0.1
    )
    assert float(long_bracket.stop_loss) == pytest.approx(
        49500 * (1 - 0.001), abs=0.1
    )
    assert long_bracket.risk_reward == pytest.approx(
        float((long_bracket.take_profit - Decimal("50000")) / (Decimal("50000") - long_bracket.stop_loss))
    )

    short_bracket, reason = paper.compute_bracket(
        "BEAR", 50_000.0, VOL, 50_300.0, 50_500.0, 0.10, 1.0, filters
    )
    assert reason is None and short_bracket is not None
    assert short_bracket.take_profit == Decimal("49265.4")
    assert short_bracket.stop_loss == Decimal("50550.5")
    assert short_bracket.risk_reward > 1.0


@pytest.mark.parametrize(
    "direction,zone_low,zone_high,vol,reason",
    [
        ("SIDEWAYS", 49_500, 49_700, VOL, "direction_mismatch"),
        ("BULL", 49_500, 49_700, 0.0, "missing_forecast_volatility"),
        ("BULL", 0.0, 49_700, VOL, "no_liquidity_zone"),
        ("BULL", 49_700, 49_500, VOL, "no_liquidity_zone"),
        ("BULL", 49_500, 49_700, -0.01, "missing_forecast_volatility"),
    ],
)
def test_compute_bracket_rejections(paper, filters, direction, zone_low, zone_high, vol, reason):
    bracket, got = paper.compute_bracket(
        direction, 50_000.0, vol, zone_low, zone_high, 0.10, 1.0, filters
    )
    assert bracket is None
    assert got == reason


def test_compute_bracket_invalid_after_rounding(paper, filters):
    # A stop above/at the reference for a long and a TP above reference for a short
    # cannot form a valid bracket.
    long_bracket, reason = paper.compute_bracket(
        "BULL", 50_000.0, VOL, 50_001.0, 50_100.0, 0.10, 1.0, filters
    )
    assert long_bracket is None and reason == "invalid_bracket"
    short_bracket, reason = paper.compute_bracket(
        "BEAR", 50_000.0, VOL, 49_900.0, 49_999.0, 0.10, 1.0, filters
    )
    assert short_bracket is None and reason == "invalid_bracket"


def test_size_position_default_100_margin_25x(paper, filters):
    sizing, reason = paper.size_position(50_000.0, filters, 100.0, 25)
    assert reason is None and sizing is not None
    assert sizing["quantity"] == Decimal("0.0500")
    assert sizing["notional"] == Decimal("2500.000000")
    assert sizing["margin"] == Decimal("100.0")
    assert sizing["leverage"] == Decimal("25")


def test_default_config_uses_25_percent_equity_and_25x(paper):
    cfg = paper.load_config(ROOT / "config" / "default.yaml")
    pcfg = paper._paper_config(cfg)
    assert pcfg["margin_pct"] == pytest.approx(25.0)
    assert pcfg["margin_usdt"] is None
    assert pcfg["leverage"] == 25
    assert pcfg["max_order_block_distance_pct"] == pytest.approx(1.0)


def test_paper_config_percent_and_fixed_overrides(paper):
    percent_cfg = _cfg(margin_pct=25.0)
    del percent_cfg["paper_trading"]["margin_usdt"]
    pcfg = paper._paper_config(percent_cfg)
    assert pcfg["margin_pct"] == pytest.approx(25.0)
    assert pcfg["margin_usdt"] is None
    pcfg = paper._paper_config(_cfg(), margin_pct=25.0)
    assert pcfg["margin_pct"] == pytest.approx(25.0)
    assert pcfg["margin_usdt"] is None
    fixed = paper._paper_config(_cfg(), margin_usdt=100.0)
    assert fixed["margin_usdt"] == pytest.approx(100.0)
    assert fixed["margin_pct"] is None
    with pytest.raises(ValueError):
        paper._paper_config(_cfg(), margin_usdt=100.0, margin_pct=25.0)


def test_resolve_margin_uses_total_wallet_equity(paper):
    info, reason = paper.resolve_margin(
        margin_pct=25.0,
        margin_usdt=None,
        available_balance=4000.0,
        total_wallet_balance=4000.0,
    )
    assert reason is None and info is not None
    assert info["margin_usdt"] == pytest.approx(1000.0)
    assert info["capital_usdt"] == pytest.approx(4000.0)
    assert info["margin_pct"] == pytest.approx(25.0)
    assert info["method"] == "percent"
    assert info["capital_source"] == "total_wallet_balance"

    # Falls back to available balance when wallet equity is missing.
    info, reason = paper.resolve_margin(
        margin_pct=25.0,
        margin_usdt=None,
        available_balance=800.0,
        total_wallet_balance=None,
    )
    assert reason is None and info is not None
    assert info["margin_usdt"] == pytest.approx(200.0)
    assert info["capital_source"] == "available_balance"

    # 25% of total equity must be covered by available balance.
    info, reason = paper.resolve_margin(
        margin_pct=25.0,
        margin_usdt=None,
        available_balance=1000.0,
        total_wallet_balance=5000.0,
    )
    assert reason == "insufficient_balance"
    assert info is not None and info["margin_usdt"] == pytest.approx(1250.0)


def test_size_position_respects_min_notional_and_min_qty(paper, filters):
    sizing, reason = paper.size_position(50_000.0, filters, 1.0, 10)
    assert sizing is None and reason == "below_min_notional"
    high_px_filters = paper.SymbolFilters(
        symbol="BTCUSDT",
        tick_size=Decimal("0.10"),
        step_size=Decimal("0.0001"),
        min_qty=Decimal("0.01"),
        max_qty=Decimal("120"),
        min_notional=Decimal("0"),
    )
    sizing, reason = paper.size_position(50_000.0, high_px_filters, 10.0, 1)
    assert sizing is None and reason == "qty_below_min"


def test_size_position_caps_at_max_qty_and_formats(paper, filters):
    tiny_filters = paper.SymbolFilters(
        symbol="BTCUSDT",
        tick_size=Decimal("0.10"),
        step_size=Decimal("0.0001"),
        min_qty=Decimal("0.0001"),
        max_qty=Decimal("1"),
        min_notional=Decimal("0"),
    )
    sizing, reason = paper.size_position(50_000.0, tiny_filters, 4000.0, 25)
    assert reason is None and sizing is not None
    assert sizing["quantity"] == Decimal("1")
    assert paper._format_decimal_step(Decimal("0.0500"), Decimal("0.0001")) == "0.0500"
    assert paper._format_decimal_step(Decimal("50734.6"), Decimal("0.10")) == "50734.6"


def test_evaluate_signal_valid_long_and_short(paper, filters, tmp_path):
    now_ms = _now_ms(paper)
    long_path = _make_signal_state(tmp_path)
    signal = paper.load_signal(long_path)
    assert signal is not None
    assert signal.all_agree is True
    plan, reason = paper.evaluate_signal(
        signal,
        mark_price=50_000.0,
        now_ms=now_ms,
        filters=filters,
        max_age_minutes=90.0,
        min_risk_reward=1.0,
        vol_multiple=1.0,
    )
    assert reason is None and plan is not None
    assert plan.side == "BUY" and plan.exit_side == "SELL"
    assert plan.bracket.take_profit > Decimal("50000")
    assert plan.bracket.stop_loss < Decimal("50000")

    short_dir = tmp_path / "short"
    short_dir.mkdir()
    short_path = _make_signal_state(
        short_dir, action="ENTER_SHORT", direction="BEAR", zone_low=50_300.0, zone_high=50_500.0
    )
    short_signal = paper.load_signal(short_path)
    plan, reason = paper.evaluate_signal(
        short_signal,
        mark_price=50_000.0,
        now_ms=now_ms,
        filters=filters,
        max_age_minutes=90.0,
        min_risk_reward=1.0,
        vol_multiple=1.0,
    )
    assert reason is None and plan is not None
    assert plan.side == "SELL" and plan.exit_side == "BUY"
    assert plan.bracket.take_profit < Decimal("50000")
    assert plan.bracket.stop_loss > Decimal("50000")


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        ({"action": "WAIT", "all_agree": True}, "action_not_trade"),
        ({"action": "ENTER_LONG", "direction": "BEAR", "all_agree": True}, "direction_mismatch"),
        ({"all_agree": False}, "no_agreement"),
        ({"horizon": "1h"}, "unsupported_horizon"),
        ({"include_vol": False}, "missing_forecast_volatility"),
        ({"include_stop": False}, "no_liquidity_zone"),
        ({"include_zone": False}, "no_liquidity_zone"),
    ],
)
def test_evaluate_signal_filters(paper, filters, tmp_path, kwargs, reason):
    signal_path = _make_signal_state(tmp_path, **kwargs)
    signal = paper.load_signal(signal_path)
    plan, got = paper.evaluate_signal(
        signal,
        mark_price=50_000.0,
        now_ms=_now_ms(paper),
        filters=filters,
        max_age_minutes=90.0,
        min_risk_reward=1.0,
        vol_multiple=1.0,
    )
    assert plan is None and got == reason


def test_evaluate_signal_ignores_stale_setup_rr_and_uses_live_mark(paper, filters, tmp_path):
    # Setup R:R was computed at the signal reference and can be stale by entry;
    # the executor must rely on the bracket recomputed at the live mark.
    signal_path = _make_signal_state(tmp_path, setup_rr=0.5)
    signal = paper.load_signal(signal_path)
    plan, reason = paper.evaluate_signal(
        signal,
        mark_price=50_000.0,
        now_ms=_now_ms(paper),
        filters=filters,
        max_age_minutes=90.0,
        min_risk_reward=1.0,
        vol_multiple=1.0,
    )
    assert reason is None
    assert plan is not None
    assert plan.bracket.risk_reward >= 1.0
    assert signal.setup["risk_reward_ratio"] == 0.5


def test_evaluate_signal_recomputes_rr_at_mark(paper, filters, tmp_path):
    # Signal was valid near its reference, but a low forecast volatility makes
    # the reward smaller than the risk even while the mark is close to the zone.
    signal_path = _make_signal_state(tmp_path, forecast_vol=0.005, setup_rr=None)
    signal = paper.load_signal(signal_path)
    plan, reason = paper.evaluate_signal(
        signal,
        mark_price=50_000.0,
        now_ms=_now_ms(paper),
        filters=filters,
        max_age_minutes=90.0,
        min_risk_reward=1.0,
        vol_multiple=1.0,
    )
    assert plan is None and reason == "rr_below_min"


def test_evaluate_signal_requires_price_close_to_order_block(paper, filters, tmp_path):
    now_ms = _now_ms(paper)
    # Long demand block 49,500-49,700; mark 50,000 is 0.6% above it -> allowed.
    signal = paper.load_signal(_make_signal_state(tmp_path / "long_ok"))
    plan, reason = paper.evaluate_signal(
        signal,
        mark_price=50_000.0,
        now_ms=now_ms,
        filters=filters,
        max_age_minutes=90.0,
        min_risk_reward=1.0,
        vol_multiple=1.0,
    )
    assert reason is None and plan is not None
    assert plan.order_block_distance_pct == pytest.approx(0.6)

    # Same demand block, mark 50,500 is 1.58% above it -> blocked.
    plan, reason = paper.evaluate_signal(
        signal,
        mark_price=50_500.0,
        now_ms=now_ms,
        filters=filters,
        max_age_minutes=90.0,
        min_risk_reward=1.0,
        vol_multiple=1.0,
    )
    assert plan is None and reason == "order_block_too_far"

    # A mark inside the zone counts as zero distance.
    plan, reason = paper.evaluate_signal(
        signal,
        mark_price=49_600.0,
        now_ms=now_ms,
        filters=filters,
        max_age_minutes=90.0,
        min_risk_reward=1.0,
        vol_multiple=1.0,
    )
    assert reason is None and plan is not None
    assert plan.order_block_distance_pct == pytest.approx(0.0)

    # Custom tighter threshold blocks the 0.6% distance.
    plan, reason = paper.evaluate_signal(
        signal,
        mark_price=50_000.0,
        now_ms=now_ms,
        filters=filters,
        max_age_minutes=90.0,
        min_risk_reward=1.0,
        vol_multiple=1.0,
        max_order_block_distance_pct=0.5,
    )
    assert plan is None and reason == "order_block_too_far"

    # Bearish supply block 50,300-50,500; mark 50,000 is 0.6% below it -> allowed;
    # mark 49,400 is 1.80% below it -> blocked.
    short_dir = tmp_path / "short"
    short_dir.mkdir()
    short_signal = paper.load_signal(
        _make_signal_state(
            short_dir,
            action="ENTER_SHORT",
            direction="BEAR",
            zone_low=50_300.0,
            zone_high=50_500.0,
        )
    )
    plan, reason = paper.evaluate_signal(
        short_signal,
        mark_price=50_000.0,
        now_ms=now_ms,
        filters=filters,
        max_age_minutes=90.0,
        min_risk_reward=1.0,
        vol_multiple=1.0,
    )
    assert reason is None and plan is not None
    assert plan.order_block_distance_pct == pytest.approx(0.6)

    plan, reason = paper.evaluate_signal(
        short_signal,
        mark_price=49_400.0,
        now_ms=now_ms,
        filters=filters,
        max_age_minutes=90.0,
        min_risk_reward=1.0,
        vol_multiple=1.0,
    )
    assert plan is None and reason == "order_block_too_far"


def test_evaluate_signal_stale_superseded_and_missing_timestamp(paper, filters, tmp_path):
    now_ms = _now_ms(paper)
    signal = paper.load_signal(_make_signal_state(tmp_path))
    plan, reason = paper.evaluate_signal(
        signal,
        mark_price=50_000.0,
        now_ms=now_ms + 91 * 60_000,
        filters=filters,
        max_age_minutes=90.0,
        min_risk_reward=1.0,
        vol_multiple=1.0,
    )
    assert plan is None and reason == "stale_signal"

    later_dir = tmp_path / "superseded"
    later_dir.mkdir()
    signal = paper.load_signal(
        _make_signal_state(
            later_dir,
            checked_at=NOW_ISO,
            last_checked="2027-01-01T07:00:00+00:00",
        )
    )
    assert signal.last_checked_ms == paper._parse_timestamp_ms("2027-01-01T07:00:00+00:00")
    plan, reason = paper.evaluate_signal(
        signal,
        mark_price=50_000.0,
        now_ms=paper._parse_timestamp_ms("2027-01-01T07:01:00+00:00"),
        filters=filters,
        max_age_minutes=90.0,
        min_risk_reward=1.0,
        vol_multiple=1.0,
    )
    assert plan is None and reason == "superseded_signal"

    missing_dir = tmp_path / "missing"
    missing_dir.mkdir()
    signal = paper.load_signal(_make_signal_state(missing_dir, checked_at=None))
    assert signal.checked_at_ms is None
    plan, reason = paper.evaluate_signal(
        signal,
        mark_price=50_000.0,
        now_ms=now_ms,
        filters=filters,
        max_age_minutes=90.0,
        min_risk_reward=1.0,
        vol_multiple=1.0,
    )
    assert plan is None and reason == "missing_signal_timestamp"


def test_load_signal_missing_or_without_setup(paper, tmp_path):
    assert paper.load_signal(tmp_path / "missing.json") is None
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"last_trade_setup": None}), encoding="utf-8")
    assert paper.load_signal(path) is None
    path.write_text("not json", encoding="utf-8")
    assert paper.load_signal(path) is None


def test_parse_position_row(paper):
    assert paper.parse_position_row({"positionAmt": "0", "entryPrice": "0"}) is None
    row = paper.parse_position_row(
        {
            "positionAmt": "-0.050",
            "entryPrice": "50000.5",
            "markPrice": "49900",
            "unRealizedProfit": "-5.0",
            "leverage": "25",
        }
    )
    assert row["side"] == "SHORT"
    assert row["quantity"] == pytest.approx(0.05)
    assert row["signed_quantity"] == pytest.approx(-0.05)
    assert row["entry_price"] == pytest.approx(50000.5)


def test_cycle_enters_long_with_bracket_and_logs(paper, filters, tmp_path):
    signal_path = _make_signal_state(tmp_path / "signal")
    client = FakeClient(paper, filters, now_ms=_now_ms(paper), mark_price=50_000.0)
    summary, state, trades, logs = _run(paper, tmp_path, client, signal_path)
    assert summary["status"] == "ok"
    assert summary["action"] == "entered"
    assert state["last_processed_signal_id"] == NOW_ISO
    assert state["last_decision"]["reason"] == "entered"
    assert any("Opened LONG" in line for line in logs)

    position = state["open_position"]
    assert position["side"] == "LONG"
    assert position["quantity"] == pytest.approx(0.05)
    assert position["entry_price"] == pytest.approx(50_000.0)
    assert position["take_profit"] == pytest.approx(50_734.6)
    assert position["stop_loss"] == pytest.approx(49_450.5)
    assert position["risk_reward_ratio"] == pytest.approx(734.6 / 549.5)
    assert position["leverage"] == 25
    assert position["margin_usdt"] == pytest.approx(100.0)
    assert position["notional_usdt"] == pytest.approx(2_500.0)
    assert position["signal_id"] == NOW_ISO

    order_calls = [call for call in client.calls if call[0] == "place_order"]
    assert [call[2] for call in order_calls] == [
        "MARKET",
        "TAKE_PROFIT_MARKET",
        "STOP_MARKET",
    ]
    entry_call, tp_call, sl_call = order_calls
    assert entry_call[1] == "BUY"
    assert entry_call[3]["quantity"] == "0.0500"
    assert tp_call[1] == "SELL"
    assert tp_call[3]["stop_price"] == "50734.6"
    assert tp_call[3]["close_position"] is True
    assert tp_call[3]["working_type"] == "MARK_PRICE"
    assert sl_call[1] == "SELL"
    assert sl_call[3]["stop_price"] == "49450.5"
    assert sl_call[3]["close_position"] is True
    assert ("set_margin_type", "BTCUSDT", "ISOLATED") in client.calls
    assert ("set_leverage", "BTCUSDT", 25) in client.calls
    assert ("cancel_all_open_orders", "BTCUSDT") in client.calls
    assert client.calls.index(("set_margin_type", "BTCUSDT", "ISOLATED")) < client.calls.index(
        ("set_leverage", "BTCUSDT", 25)
    )

    assert len(trades) == 1
    event = trades[0]
    assert event["event"] == "entry"
    assert event["side"] == "LONG"
    assert event["quantity"] == pytest.approx(0.05)
    assert event["entry_price"] == pytest.approx(50_000.0)
    assert event["take_profit"] == pytest.approx(50_734.6)
    assert event["stop_loss"] == pytest.approx(49_450.5)
    assert event["order_ids"]["entry"] == 1
    assert event["order_ids"]["tp"] == 2
    assert event["order_ids"]["sl"] == 3

    # A second cycle while the position is open neither re-enters nor duplicates orders.
    summary2, _, trades2, _ = _run(paper, tmp_path, client, signal_path)
    assert summary2["action"] == "position_open"
    assert len([c for c in client.calls if c[0] == "place_order"]) == 3
    assert len(trades2) == 1


def test_cycle_sends_telegram_entry_notification_once(
    paper, filters, tmp_path, monkeypatch
):
    sent = []

    def fake_send(message):
        sent.append(message)
        return True, "telegram sent"

    monkeypatch.setattr(paper, "send_telegram", fake_send)
    signal_path = _make_signal_state(tmp_path / "signal")
    client = FakeClient(paper, filters, now_ms=_now_ms(paper), mark_price=50_000.0)
    summary, state, trades, logs = _run(paper, tmp_path, client, signal_path)

    assert summary["action"] == "entered"
    assert summary["entry_notification"] == {
        "sent": True,
        "detail": "telegram sent",
    }
    assert len(sent) == 1
    message = sent[0]
    lines = message.splitlines()
    assert lines[0] == "QuantNet TESTNET trade ENTERED: LONG BTCUSDT"
    assert "Signal: BULL agreement | as of 2027-01-01T05:45:00+00:00" in lines
    assert "Entry: 50,000.00 | Qty: 0.05 BTCUSDT" in lines
    assert "Notional: $2,500.00" in lines
    assert "Margin: $100.00 (10% of $1,000.00 equity) @ 25x ISOLATED" in lines
    assert "Take profit: 50,734.60 (6h vol 1.469%)" in lines
    assert "Stop loss: 49,450.50" in lines
    assert "Stop zone: demand 49,500.00-49,700.00 + 0.1% buffer" in lines
    assert "Risk/reward: 1.34" in lines
    assert any(line.startswith("Opened: ") for line in lines)
    assert f"Signal ID: {NOW_ISO}" in lines
    assert lines[-1] == "Binance Futures Testnet (fake funds)."
    assert any("Entry Telegram notification: telegram sent" in line for line in logs)

    # A second cycle must not send the entry notification again.
    _run(paper, tmp_path, client, signal_path)
    assert len(sent) == 1


def test_telegram_entry_notification_failure_does_not_rollback_entry(
    paper, filters, tmp_path, monkeypatch
):
    def failing_send(message):
        raise RuntimeError("telegram down")

    monkeypatch.setattr(paper, "send_telegram", failing_send)
    signal_path = _make_signal_state(tmp_path / "signal")
    client = FakeClient(paper, filters, now_ms=_now_ms(paper), mark_price=50_000.0)
    summary, state, trades, logs = _run(paper, tmp_path, client, signal_path)

    assert summary["action"] == "entered"
    assert summary["entry_notification"]["sent"] is False
    assert "RuntimeError: telegram down" in summary["entry_notification"]["detail"]
    assert state["open_position"]["side"] == "LONG"
    assert len(trades) == 1
    assert any("Entry Telegram notification:" in line for line in logs)


def test_skipped_signal_does_not_send_telegram_entry_notification(
    paper, filters, tmp_path, monkeypatch
):
    sent = []
    monkeypatch.setattr(
        paper,
        "send_telegram",
        lambda message: (sent.append(message), (True, "telegram sent"))[1],
    )
    signal_path = _make_signal_state(tmp_path / "signal", all_agree=False)
    client = FakeClient(paper, filters, now_ms=_now_ms(paper), mark_price=50_000.0)
    summary, _, trades, _ = _run(paper, tmp_path, client, signal_path)
    assert summary["action"] == "skipped"
    assert trades == []
    assert sent == []


def test_cycle_enters_with_25_percent_of_equity_at_25x(paper, filters, tmp_path):
    signal_path = _make_signal_state(tmp_path / "signal")
    client = FakeClient(paper, filters, now_ms=_now_ms(paper), balance=4000.0)
    cfg = _cfg(margin_pct=25.0)
    del cfg["paper_trading"]["margin_usdt"]
    summary, state, trades, logs = _run(paper, tmp_path, client, signal_path, cfg=cfg)
    assert summary["action"] == "entered"
    position = state["open_position"]
    # 25% of 4000 = 1000 margin, x25 leverage = 25,000 notional / 50,000 = 0.5 BTC.
    assert position["quantity"] == pytest.approx(0.5)
    assert position["margin_usdt"] == pytest.approx(1000.0)
    assert position["margin_pct"] == pytest.approx(25.0)
    assert position["capital_usdt"] == pytest.approx(4000.0)
    assert position["capital_source"] == "total_wallet_balance"
    assert position["margin_method"] == "percent"
    assert position["notional_usdt"] == pytest.approx(25_000.0)
    event = trades[0]
    assert event["margin_usdt"] == pytest.approx(1000.0)
    assert event["margin_pct"] == pytest.approx(25.0)
    assert event["capital_usdt"] == pytest.approx(4000.0)
    assert event["quantity"] == pytest.approx(0.5)
    assert any("margin $1000.00 @ 25x" in line for line in logs)


def test_cycle_skips_when_percent_margin_exceeds_available(paper, filters, tmp_path):
    signal_path = _make_signal_state(tmp_path / "signal")
    client = FakeClient(
        paper,
        filters,
        now_ms=_now_ms(paper),
        balance=100.0,
        total_balance=1000.0,
    )
    cfg = _cfg(margin_pct=25.0)
    del cfg["paper_trading"]["margin_usdt"]
    summary, state, trades, logs = _run(paper, tmp_path, client, signal_path, cfg=cfg)
    assert summary["action"] == "skipped"
    assert summary["reason"] == "insufficient_balance"
    assert "250.00 USDT" in state["last_error"]
    assert "25% of 1000.00 USDT capital" in state["last_error"]
    assert state["last_processed_signal_id"] is None
    assert trades == []
    assert not [c for c in client.calls if c[0] == "place_order"]


def test_cycle_enters_short(paper, filters, tmp_path):
    signal_path = _make_signal_state(
        tmp_path / "signal",
        action="ENTER_SHORT",
        direction="BEAR",
        zone_low=50_300.0,
        zone_high=50_500.0,
    )
    client = FakeClient(paper, filters, now_ms=_now_ms(paper), mark_price=50_000.0)
    summary, state, trades, _ = _run(paper, tmp_path, client, signal_path)
    assert summary["action"] == "entered"
    position = state["open_position"]
    assert position["side"] == "SHORT"
    assert position["quantity"] == pytest.approx(0.05)
    assert position["take_profit"] == pytest.approx(49_265.4)
    assert position["stop_loss"] == pytest.approx(50_550.5)
    order_calls = [call for call in client.calls if call[0] == "place_order"]
    assert [call[1] for call in order_calls] == ["SELL", "BUY", "BUY"]
    assert [call[2] for call in order_calls] == [
        "MARKET",
        "TAKE_PROFIT_MARKET",
        "STOP_MARKET",
    ]
    assert trades[0]["side"] == "SHORT"


@pytest.mark.parametrize(
    "kwargs,reason,status",
    [
        ({"all_agree": False}, "no_agreement", "ok"),
        ({"action": "WAIT", "all_agree": True}, "action_not_trade", "ok"),
        ({"horizon": "1h"}, "unsupported_horizon", "ok"),
        ({"include_vol": False}, "missing_forecast_volatility", "ok"),
        ({"include_stop": False}, "no_liquidity_zone", "ok"),
        (
            {"zone_low": 48_000.0, "zone_high": 48_200.0, "setup_rr": None},
            "order_block_too_far",
            "ok",
        ),
        ({"forecast_vol": 0.005, "setup_rr": None}, "rr_below_min", "ok"),
        ({"checked_at": "2027-01-01T03:00:00+00:00"}, "stale_signal", "ok"),
        (
            {"checked_at": NOW_ISO, "last_checked": "2027-01-01T07:00:00+00:00"},
            "superseded_signal",
            "ok",
        ),
    ],
)
def test_cycle_skips_unusable_signals(paper, filters, tmp_path, kwargs, reason, status):
    signal_path = _make_signal_state(tmp_path / "signal", **kwargs)
    client = FakeClient(paper, filters, now_ms=_now_ms(paper), mark_price=50_000.0)
    summary, state, trades, logs = _run(paper, tmp_path, client, signal_path)
    assert summary["status"] == status
    assert summary["action"] == "skipped"
    assert summary["reason"] == reason
    expected_signal_id = kwargs.get("checked_at", NOW_ISO)
    assert state["last_processed_signal_id"] == expected_signal_id
    assert state["last_decision"]["reason"] == reason
    assert not [c for c in client.calls if c[0] == "place_order"]
    assert trades == []
    assert any(reason in line for line in logs)


def test_cycle_no_setup_waits_without_orders(paper, filters, tmp_path):
    signal_path = _make_signal_state(tmp_path / "signal")
    payload = json.loads(signal_path.read_text(encoding="utf-8"))
    payload["last_trade_setup"] = None
    signal_path.write_text(json.dumps(payload), encoding="utf-8")
    client = FakeClient(paper, filters, now_ms=_now_ms(paper))
    summary, state, trades, logs = _run(paper, tmp_path, client, signal_path)
    assert summary["action"] == "no_signal"
    assert state["last_processed_signal_id"] is None
    assert not [c for c in client.calls if c[0] == "place_order"]
    assert trades == []
    assert any("No trade_setup" in line for line in logs)


def test_cycle_blocks_hedge_mode_without_consuming_signal(paper, filters, tmp_path):
    signal_path = _make_signal_state(tmp_path / "signal")
    client = FakeClient(
        paper, filters, now_ms=_now_ms(paper), mark_price=50_000.0, dual=True
    )
    summary, state, trades, logs = _run(paper, tmp_path, client, signal_path)
    assert summary["status"] == "error"
    assert summary["action"] == "blocked"
    assert summary["reason"] == "hedge_mode_enabled"
    assert "one-way" in state["last_error"]
    assert state["last_processed_signal_id"] is None
    assert not [c for c in client.calls if c[0] == "place_order"]
    assert trades == []
    assert any("Hedge mode" in line for line in logs)


def test_cycle_skips_insufficient_balance_without_consuming_signal(paper, filters, tmp_path):
    signal_path = _make_signal_state(tmp_path / "signal")
    client = FakeClient(
        paper, filters, now_ms=_now_ms(paper), mark_price=50_000.0, balance=10.0
    )
    summary, state, trades, _ = _run(paper, tmp_path, client, signal_path)
    assert summary["status"] == "skipped"
    assert summary["action"] == "skipped"
    assert summary["reason"] == "insufficient_balance"
    assert "Insufficient testnet balance" in state["last_error"]
    assert state["last_processed_signal_id"] is None
    assert not [c for c in client.calls if c[0] == "place_order"]
    assert ("set_margin_type", "BTCUSDT", "ISOLATED") not in client.calls
    assert trades == []


def test_protection_failure_cancels_and_flattens(paper, filters, tmp_path):
    signal_path = _make_signal_state(tmp_path / "signal")
    client = FakeClient(
        paper,
        filters,
        now_ms=_now_ms(paper),
        mark_price=50_000.0,
        fail_types={"STOP_MARKET"},
    )
    summary, state, trades, logs = _run(paper, tmp_path, client, signal_path)
    assert summary["status"] == "error"
    assert summary["action"] == "protection_failed"
    assert "stop_loss" in summary["error"]
    assert state["open_position"] is None
    assert "protection_failed" in state["last_error"]
    assert state["last_decision"]["reason"] == "protection_failed"
    assert state["last_processed_signal_id"] == NOW_ISO
    assert float(client.position_row["positionAmt"]) == 0.0

    order_calls = [call for call in client.calls if call[0] == "place_order"]
    assert [call[2] for call in order_calls] == [
        "MARKET",
        "TAKE_PROFIT_MARKET",
        "STOP_MARKET",
        "MARKET",
    ]
    flatten = order_calls[-1]
    assert flatten[1] == "SELL"
    assert flatten[3]["reduce_only"] is True
    assert flatten[3]["quantity"] == "0.0500"
    assert len([c for c in client.calls if c[0] == "cancel_all_open_orders"]) == 2
    assert trades[-1]["event"] == "aborted_entry"
    assert trades[-1]["exit_reason"] == "protection_failed"
    assert any("Entry aborted and flattened" in line for line in logs)


def test_protection_failure_keeps_metadata_when_flatten_also_fails(paper, filters, tmp_path):
    signal_path = _make_signal_state(tmp_path / "signal")
    client = FakeClient(
        paper,
        filters,
        now_ms=_now_ms(paper),
        mark_price=50_000.0,
        fail_types={"STOP_MARKET"},
        fail_reduce_only=True,
    )
    summary, state, trades, logs = _run(paper, tmp_path, client, signal_path)
    assert summary["status"] == "error"
    assert summary["action"] == "protection_failed"
    assert "flatten_failed" in state["last_error"]
    position = state["open_position"]
    assert position is not None and position["side"] == "LONG"
    assert "flatten_failed" in position["note"]
    assert state["last_decision"]["reason"] == "protection_failed"
    assert state["last_processed_signal_id"] == NOW_ISO
    assert trades == []
    assert any("CRITICAL" in line for line in logs)


@pytest.mark.parametrize(
    "order_key,exit_reason,exit_price",
    [
        ("tp_order_id", "take_profit", "50734.6"),
        ("sl_order_id", "stop_loss", "49450.5"),
    ],
)
def test_cycle_reconciles_protective_exit(
    paper, filters, tmp_path, order_key, exit_reason, exit_price
):
    signal_path = _make_signal_state(tmp_path / "signal")
    start_ms = _now_ms(paper)
    client = FakeClient(paper, filters, now_ms=start_ms, mark_price=50_000.0)
    _, state, _, _ = _run(paper, tmp_path, client, signal_path)
    local = state["open_position"]
    order_id = local[order_key]
    client.orders[order_id].update(
        {
            "status": "FILLED",
            "avgPrice": exit_price,
            "executedQty": "0.05",
            "cumQuote": str(float(exit_price) * 0.05),
        }
    )
    client.position_row.update({"positionAmt": "0", "entryPrice": "0"})
    client.user_trades_list = [
        {
            "time": start_ms + 1_000,
            "realizedPnl": "36.73" if exit_reason == "take_profit" else "-27.48",
            "commission": "0.02",
        }
    ]
    later_ms = start_ms + 30 * 60_000
    summary, state, trades, logs = _run(
        paper, tmp_path, client, signal_path, now_ms=later_ms
    )
    assert summary["action"] == "already_processed"
    assert state["open_position"] is None
    assert state["last_closed"]["exit_reason"] == exit_reason
    assert state["last_closed"]["exit_price"] == pytest.approx(float(exit_price))
    assert state["last_closed"]["opened_at"] == local["opened_at"]
    assert len(trades) == 2
    exit_event = trades[-1]
    assert exit_event["event"] == "exit"
    assert exit_event["exit_reason"] == exit_reason
    assert exit_event["exit_price"] == pytest.approx(float(exit_price))
    expected_price_pnl = (
        (float(exit_price) - 50_000.0) * 0.05
        if exit_reason == "take_profit"
        else (50_000.0 - 50_000.0) * 0.05
    )
    if exit_reason == "take_profit":
        assert exit_event["price_pnl_usdt"] == pytest.approx(expected_price_pnl)
        assert exit_event["realized_pnl_usdt"] == pytest.approx(36.71)
        assert exit_event["fees_usdt"] == pytest.approx(0.02)
    assert any(f"exit_reason={exit_reason}" in line for line in logs)
    assert client.orders[order_id]["status"] == "FILLED"


def test_cycle_time_stop_closes_at_market_when_explicitly_enabled(paper, filters, tmp_path):
    signal_path = _make_signal_state(tmp_path / "signal")
    start_ms = _now_ms(paper)
    cfg = _cfg(max_hold_hours=6.0)
    client = FakeClient(
        paper, filters, now_ms=start_ms, mark_price=50_000.0, fill_price=50_100.0
    )
    _, state, _, _ = _run(paper, tmp_path, client, signal_path, cfg=cfg)
    assert state["open_position"]["side"] == "LONG"
    later_ms = start_ms + int(6.0 * 3600_000) + 60_000
    summary, state, trades, logs = _run(
        paper, tmp_path, client, signal_path, cfg=cfg, now_ms=later_ms
    )
    assert summary["status"] == "ok"
    assert summary["action"] == "time_stop_closed"
    assert summary["exit"]["exit_reason"] == "time_stop"
    assert state["open_position"] is None
    assert state["last_closed"]["exit_reason"] == "time_stop"
    assert float(client.position_row["positionAmt"]) == 0.0
    order_calls = [call for call in client.calls if call[0] == "place_order"]
    assert order_calls[-1][1] == "SELL"
    assert order_calls[-1][2] == "MARKET"
    assert order_calls[-1][3]["reduce_only"] is True
    assert any("Time stop reached" in line for line in logs)
    assert trades[-1]["event"] == "exit"
    assert trades[-1]["exit_reason"] == "time_stop"
    assert trades[-1]["exit_price"] == pytest.approx(50_000.0)


def test_cycle_keeps_position_open_past_6h_when_time_stop_disabled(paper, filters, tmp_path):
    signal_path = _make_signal_state(tmp_path / "signal")
    start_ms = _now_ms(paper)
    client = FakeClient(paper, filters, now_ms=start_ms, mark_price=50_000.0)
    _, state, _, _ = _run(paper, tmp_path, client, signal_path)
    assert state["open_position"]["side"] == "LONG"
    later_ms = start_ms + int(12.0 * 3600_000)
    summary, state, trades, logs = _run(
        paper, tmp_path, client, signal_path, now_ms=later_ms
    )
    assert summary["status"] == "ok"
    assert summary["action"] == "position_open"
    assert state["open_position"] is not None
    assert state.get("last_closed") is None
    assert len(trades) == 1
    assert any("(age 12.00h)" in line for line in logs)
    assert not any("Time stop reached" in line for line in logs)
    assert float(client.position_row["positionAmt"]) != 0.0


def test_paper_config_disables_time_stop_by_default(paper):
    pcfg = paper._paper_config(_cfg())
    assert pcfg["max_hold_hours"] is None


def test_paper_config_rejects_invalid_order_block_distance(paper):
    with pytest.raises(ValueError):
        paper._paper_config(_cfg(max_order_block_distance_pct=0.0))
    with pytest.raises(ValueError):
        paper._paper_config(_cfg(max_order_block_distance_pct=-1.0))


def test_cycle_ignores_new_signal_while_position_open(paper, filters, tmp_path):
    start_ms = _now_ms(paper)
    signal_path = _make_signal_state(tmp_path / "signal")
    client = FakeClient(paper, filters, now_ms=start_ms, mark_price=50_000.0)
    _, state, _, _ = _run(paper, tmp_path, client, signal_path)
    entered_id = state["last_processed_signal_id"]
    later_iso = "2027-01-01T06:30:00+00:00"
    _make_signal_state(tmp_path / "signal", checked_at=later_iso)
    later_ms = paper._parse_timestamp_ms(later_iso)
    summary, state, trades, logs = _run(
        paper, tmp_path, client, signal_path, now_ms=later_ms
    )
    assert summary["action"] == "position_open"
    assert state["last_processed_signal_id"] == later_iso
    assert state["last_processed_signal_id"] != entered_id
    assert state["last_decision"]["reason"] == "position_open"
    assert len([c for c in client.calls if c[0] == "place_order"]) == 3
    assert len(trades) == 1
    assert any("position already open" in line for line in logs)


def test_cycle_adopts_existing_exchange_position_without_local_state(paper, filters, tmp_path):
    signal_path = _make_signal_state(tmp_path / "signal")
    payload = json.loads(signal_path.read_text(encoding="utf-8"))
    payload["last_trade_setup"] = None
    signal_path.write_text(json.dumps(payload), encoding="utf-8")
    client = FakeClient(
        paper,
        filters,
        now_ms=_now_ms(paper),
        mark_price=49_900.0,
        position_amt=0.05,
        entry_price=50_000.0,
    )
    summary, state, trades, logs = _run(paper, tmp_path, client, signal_path)
    assert summary["action"] == "position_open"
    position = state["open_position"]
    assert position["side"] == "LONG"
    assert position["adopted"] is True
    assert position["quantity"] == pytest.approx(0.05)
    assert position["entry_price"] == pytest.approx(50_000.0)
    assert not [c for c in client.calls if c[0] == "place_order"]
    assert trades == []
    assert any("Adopted existing LONG" in line for line in logs)


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status
        self.text = json.dumps(payload)
        self.content = self.text.encode("utf-8")

    def json(self):
        return self._payload


class RecordingSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def request(self, method, url, headers=None, timeout=None):
        self.calls.append(
            {"method": method, "url": url, "headers": dict(headers or {}), "timeout": timeout}
        )
        return self.responses.pop(0)


def test_binance_client_signs_requests_and_syncs_time(paper, monkeypatch):
    monkeypatch.setattr(paper, "_current_ms", lambda: 1_700_000_000_000)
    session = RecordingSession(
        [
            FakeResponse({"serverTime": 1_700_000_000_123}),
            FakeResponse({"dualSidePosition": "false"}),
        ]
    )
    client = paper.BinanceFuturesClient(
        base_url="https://testnet.binancefuture.com/",
        api_key="test-key",
        api_secret="test-secret",
        timeout=5.0,
        recv_window_ms=4000,
        session=session,
    )
    assert client.dual_side_position() is False
    assert len(session.calls) == 2
    assert session.calls[0]["url"] == "https://testnet.binancefuture.com/fapi/v1/time"
    assert session.calls[0]["method"] == "GET"
    signed_call = session.calls[1]
    assert signed_call["method"] == "GET"
    assert signed_call["headers"] == {"X-MBX-APIKEY": "test-key"}
    assert signed_call["timeout"] == 5.0
    url = signed_call["url"]
    assert url.startswith("https://testnet.binancefuture.com/fapi/v1/positionSide/dual?")
    query, signature = url.split("?", 1)[1].rsplit("&signature=", 1)
    expected = hmac.new(
        b"test-secret", query.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    assert signature == expected
    assert "recvWindow=4000" in query
    assert "timestamp=1700000000123" in query


def test_binance_client_errors(paper):
    client = paper.BinanceFuturesClient(
        base_url="https://testnet.binancefuture.com",
        api_key="",
        api_secret="",
        session=RecordingSession([]),
    )
    with pytest.raises(paper.BinanceAPIError, match="BINANCE_TESTNET_API_KEY"):
        client.dual_side_position()

    error_session = RecordingSession(
        [FakeResponse({"code": -2015, "msg": "Invalid API-key"}, status=401)]
    )
    error_client = paper.BinanceFuturesClient(session=error_session)
    with pytest.raises(paper.BinanceAPIError) as exc_info:
        error_client.premium_index("BTCUSDT")
    assert exc_info.value.status == 401
    assert exc_info.value.code == -2015
    assert exc_info.value.endpoint == "/fapi/v1/premiumIndex"

    api_session = RecordingSession(
        [FakeResponse({"code": -1021, "msg": "Timestamp outside recvWindow"})]
    )
    api_client = paper.BinanceFuturesClient(session=api_session)
    with pytest.raises(paper.BinanceAPIError) as exc_info:
        api_client.premium_index("BTCUSDT")
    assert exc_info.value.code == -1021


def test_binance_client_ignores_no_need_margin_type_change(paper, monkeypatch):
    client = paper.BinanceFuturesClient(api_key="k", api_secret="s")
    monkeypatch.setattr(
        client,
        "_request",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            paper.BinanceAPIError("no need", code=-4046)
        ),
    )
    result = client.set_margin_type("BTCUSDT", "ISOLATED")
    assert result["code"] == -4046


def test_preview_signal_reports_plan_and_skips_without_side_effects(paper, filters, tmp_path):
    signal_path = _make_signal_state(tmp_path / "signal")
    client = FakeClient(paper, filters, now_ms=_now_ms(paper), mark_price=50_000.0)
    logs = []
    summary = paper.preview_signal(
        _cfg(), client, signal_state_path=signal_path, now_ms=_now_ms(paper), log=logs.append
    )
    assert summary["status"] == "ok"
    assert summary["action"] == "preview"
    assert summary["plan"]["side"] == "BUY"
    assert summary["plan"]["risk_reward_ratio"] > 1.0
    assert summary["sizing"]["quantity"] == "0.0500"
    assert summary["sizing"]["notional"] == pytest.approx(2500.0)
    assert not [c for c in client.calls if c[0] == "place_order"]
    assert any("no orders sent" in line for line in logs)

    stale_path = _make_signal_state(
        tmp_path / "stale", checked_at="2027-01-01T03:00:00+00:00"
    )
    summary = paper.preview_signal(
        _cfg(),
        client,
        signal_state_path=stale_path,
        now_ms=_now_ms(paper),
        log=lambda _line: None,
    )
    assert summary["action"] == "skipped"
    assert summary["reason"] == "stale_signal"


def test_preview_signal_percent_mode_reports_plan_without_private_balance(paper, filters, tmp_path):
    signal_path = _make_signal_state(tmp_path / "signal")
    client = FakeClient(paper, filters, now_ms=_now_ms(paper))
    cfg = _cfg(margin_pct=25.0)
    del cfg["paper_trading"]["margin_usdt"]
    logs = []
    summary = paper.preview_signal(
        cfg,
        client,
        signal_state_path=signal_path,
        now_ms=_now_ms(paper),
        log=logs.append,
    )
    assert summary["status"] == "ok"
    assert summary["action"] == "preview"
    assert summary["sizing"] is None
    assert summary["size_reason"] == "percent_sizing_requires_live_balance"
    assert any("percent_sizing_requires_live_balance" in line for line in logs)
    assert not [c for c in client.calls if c[0] == "place_order"]


def test_order_id_supports_algo_id(paper):
    assert paper._order_id({"algoId": 123456789}) == 123456789
    assert paper._order_id({"orderId": 987}) == 987
    assert paper._order_id({}) is None


def test_binance_client_routes_conditional_orders_to_algo_api(paper, monkeypatch):
    client = paper.BinanceFuturesClient(api_key="k", api_secret="s")
    captured = []

    def fake_request(method, path, params=None, *, signed=False):
        captured.append((method, path, dict(params or {}), signed))
        if path == "/fapi/v1/algoOrder":
            return {"algoId": 777, "algoStatus": "NEW", "orderType": "STOP_MARKET"}
        if path == "/fapi/v1/order":
            return {"orderId": 888, "status": "FILLED"}
        raise AssertionError(path)

    monkeypatch.setattr(client, "_request", fake_request)

    tp = client.place_order(
        "BTCUSDT",
        "SELL",
        "TAKE_PROFIT_MARKET",
        stop_price="50734.6",
        close_position=True,
        working_type="MARK_PRICE",
    )
    assert tp["algoId"] == 777
    method, path, params, signed = captured[-1]
    assert (method, path, signed) == ("POST", "/fapi/v1/algoOrder", True)
    assert params == {
        "algoType": "CONDITIONAL",
        "symbol": "BTCUSDT",
        "side": "SELL",
        "type": "TAKE_PROFIT_MARKET",
        "triggerprice": "50734.6",
        "closePosition": "true",
        "workingType": "MARK_PRICE",
    }
    assert "stopPrice" not in params

    sl = client.place_order(
        "BTCUSDT",
        "SELL",
        "STOP_MARKET",
        stop_price="49450.5",
        close_position=True,
        working_type="MARK_PRICE",
    )
    assert sl["algoId"] == 777
    method, path, params, signed = captured[-1]
    assert (method, path, signed) == ("POST", "/fapi/v1/algoOrder", True)
    assert params["type"] == "STOP_MARKET"
    assert params["triggerprice"] == "49450.5"

    entry = client.place_order(
        "BTCUSDT",
        "BUY",
        "MARKET",
        quantity="0.0505",
        new_order_resp_type="RESULT",
    )
    assert entry["orderId"] == 888
    method, path, params, signed = captured[-1]
    assert (method, path, signed) == ("POST", "/fapi/v1/order", True)
    assert params["quantity"] == "0.0505"
    assert params["newOrderRespType"] == "RESULT"


def test_binance_client_cancel_all_cancels_algo_orders(paper, monkeypatch):
    client = paper.BinanceFuturesClient(api_key="k", api_secret="s")
    calls = []

    def fake_request(method, path, params=None, *, signed=False):
        calls.append((method, path, dict(params or {})))
        if path == "/fapi/v1/allOpenOrders":
            return {"code": 200, "msg": "done"}
        if path == "/fapi/v1/openAlgoOrders":
            return [
                {"algoId": 111},
                {"clientAlgoId": "client-222"},
                {"unexpected": "skip"},
            ]
        if path == "/fapi/v1/algoOrder":
            return {"code": "200", "msg": "success"}
        raise AssertionError(path)

    monkeypatch.setattr(client, "_request", fake_request)
    result = client.cancel_all_open_orders("BTCUSDT")
    assert result["code"] == 200
    assert ("DELETE", "/fapi/v1/allOpenOrders", {"symbol": "BTCUSDT"}) in calls
    algo_deletes = [
        params
        for method, path, params in calls
        if method == "DELETE" and path == "/fapi/v1/algoOrder"
    ]
    assert algo_deletes == [{"algoid": "111"}, {"clientalgoid": "client-222"}]


def test_binance_client_cancel_all_attempts_both_and_reports_errors(paper, monkeypatch):
    client = paper.BinanceFuturesClient(api_key="k", api_secret="s")
    calls = []

    def fake_request(method, path, params=None, *, signed=False):
        calls.append((method, path, dict(params or {})))
        if path == "/fapi/v1/allOpenOrders":
            raise paper.BinanceAPIError("regular cancel failed", endpoint=path)
        if path == "/fapi/v1/openAlgoOrders":
            return [{"algoId": 111}, {"algoId": 222}]
        if path == "/fapi/v1/algoOrder":
            if str((params or {}).get("algoid")) == "222":
                raise paper.BinanceAPIError("algo cancel failed", endpoint=path)
            return {"code": "200"}
        raise AssertionError(path)

    monkeypatch.setattr(client, "_request", fake_request)
    with pytest.raises(paper.BinanceAPIError) as exc_info:
        client.cancel_all_open_orders("BTCUSDT")
    assert "regular cancel failed" in str(exc_info.value)
    assert "algo 222" in str(exc_info.value)
    assert [p for m, path, p in calls if path == "/fapi/v1/algoOrder"] == [
        {"algoid": "111"},
        {"algoid": "222"},
    ]


class AlgoStatusClient:
    def __init__(self, paper, start_ms):
        self.paper = paper
        self.start_ms = start_ms
        self.calls = []

    def get_algo_order(self, symbol, algo_id):
        self.calls.append(("get_algo_order", symbol, algo_id))
        if str(algo_id) == "111":
            return {
                "algoId": 111,
                "algoStatus": "FINISHED",
                "actualOrderId": "999",
                "actualPrice": "50734.6",
                "actualQty": "0.05",
            }
        if str(algo_id) == "222":
            return {
                "algoId": 222,
                "algoStatus": "NEW",
                "actualOrderId": "",
                "actualPrice": "0.000000",
                "actualQty": "0",
            }
        if str(algo_id) == "333":
            return {
                "algoId": 333,
                "algoStatus": "FINISHED",
                "actualOrderId": "",
                "actualPrice": "49450.5",
                "actualQty": "0.05",
            }
        return {"algoStatus": "CANCELED"}

    def get_order(self, symbol, order_id):
        self.calls.append(("get_order", symbol, order_id))
        if str(order_id) == "999":
            return {
                "orderId": 999,
                "status": "FILLED",
                "avgPrice": "50734.7",
                "executedQty": "0.05",
                "cumQuote": "2536.735",
            }
        return {"status": "NEW"}

    def cancel_all_open_orders(self, symbol):
        self.calls.append(("cancel_all_open_orders", symbol))
        return {"code": 200}

    def premium_index(self, symbol):
        return {"symbol": symbol, "markPrice": "50000.0"}

    def user_trades(self, symbol, limit=50):
        return [
            {
                "time": self.start_ms + 1000,
                "realizedPnl": "36.735",
                "commission": "0.02",
            }
        ]


def test_protection_order_fill_handles_algo_trigger_and_child(paper):
    start_ms = _now_ms(paper)
    client = AlgoStatusClient(paper, start_ms)
    assert paper._protection_order_fill(client, "BTCUSDT", 111) == (
        "FILLED",
        True,
        50734.7,
    )
    assert paper._protection_order_fill(client, "BTCUSDT", 222) == (
        "NEW",
        False,
        None,
    )
    assert paper._protection_order_fill(client, "BTCUSDT", 333) == (
        "FINISHED",
        True,
        49450.5,
    )
    assert paper._protection_order_fill(client, "BTCUSDT", 444) == (
        "CANCELED",
        False,
        None,
    )
    assert ("get_order", "BTCUSDT", "999") in client.calls
    assert ("get_order", "BTCUSDT", 333) not in client.calls


def test_reconcile_closed_position_with_algo_protection_exit(paper):
    start_ms = _now_ms(paper)
    client = AlgoStatusClient(paper, start_ms)
    local = {
        "symbol": "BTCUSDT",
        "side": "LONG",
        "direction": "BULL",
        "quantity": 0.05,
        "entry_price": 50000.0,
        "entry_time_ms": start_ms,
        "opened_at": NOW_ISO,
        "take_profit": 50734.6,
        "stop_loss": 49450.5,
        "signal_id": NOW_ISO,
        "entry_order_id": 1,
        "tp_order_id": 111,
        "sl_order_id": 222,
    }
    event = paper._reconcile_closed_position(
        client, local, "BTCUSDT", start_ms + 1_800_000, log=lambda _line: None
    )
    assert event["exit_reason"] == "take_profit"
    assert event["exit_price"] == pytest.approx(50734.7)
    assert event["price_pnl_usdt"] == pytest.approx((50734.7 - 50000.0) * 0.05)
    assert event["realized_pnl_usdt"] == pytest.approx(36.715)
    assert event["order_statuses"] == {
        "stop_loss": "NEW",
        "take_profit": "FILLED",
    }
    assert ("cancel_all_open_orders", "BTCUSDT") in client.calls
