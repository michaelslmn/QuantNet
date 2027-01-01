#!/usr/bin/env python3
"""Hourly futures BTCUSDT 15m direction-consensus snapshot.

By default this process runs forever and re-evaluates once an hour.  CI calls it
with ``--once`` from a cron schedule.  Each run:

1. incrementally updates ``data/sincestart.parquet`` from Binance futures;
2. computes HMM / HSMM / Trend agreement via :mod:`src.signals`;
3. on agreement, attaches the latest 6h volatility forecast and a live REST
   liquidity snapshot (order-book depth, walls, aggressive flow, large prints,
   open interest, funding) plus a non-executing TP/SL trade setup;
4. appends a compact row to ``outputs/signals/history.jsonl``;
5. records dedupe state in ``outputs/signals/state.json``.

Telegram delivery is opt-in. It fires only when ``TELEGRAM_BOT_TOKEN`` and at
least one chat id (``TELEGRAM_CHAT_ID`` and/or comma-separated
``TELEGRAM_CHAT_IDS``; group ids are negative) are available, and whenever
HMM + HSMM + Trend Intelligence agree (including when the same agreement
continues, since the check time changes). Credentials can be provided via
environment variables or a local gitignored ``.env`` /
``config/telegram.local.json`` file.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Config, load_config  # noqa: E402
from src.data_loader import load_ohlcv  # noqa: E402
from src.market_data import (  # noqa: E402
    BinanceKlinesClient,
    BinanceVisionClient,
    GeoBlockedError,
    update_local_file,
)
from src.signals import DIRECTIONS, compute_signals  # noqa: E402

DEFAULT_DATA_FILE = "data/sincestart.parquet"
SYMBOL = "BTCUSDT"
INTERVAL = "15m"
MARKET = "futures"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--once",
        action="store_true",
        help="Evaluate one snapshot and exit (default: loop every 60 minutes).",
    )
    parser.add_argument(
        "--interval-minutes",
        type=int,
        default=60,
        help="Loop delay when --once is not given (default: 60).",
    )
    parser.add_argument("--config", default=None, help="Optional config YAML path.")
    parser.add_argument("--data", default=None, help="OHLCV parquet path.")
    parser.add_argument("--model", default=None, help="HMM bundle path.")
    parser.add_argument(
        "--url-template",
        default=(
            os.getenv("BINANCE_URL_TEMPLATE", "").strip()
            or os.getenv("BINANCE_PROXY_URL_TEMPLATE", "").strip()
        ),
        help="Relay template with {url} or {urlencoded}; defaults to provenance meta.",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("BINANCE_FUTURES_BASE_URL", "").strip(),
        help="Optional Binance futures base URL override.",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=2,
        help="Overlap re-fetched to repair a previously forming candle.",
    )
    parser.add_argument(
        "--hsmm-bars", type=int, default=3000, help="Trailing candles used per snapshot."
    )
    parser.add_argument(
        "--state-dir",
        default=str(ROOT / "outputs" / "signals"),
        help="Directory for state.json and history.jsonl.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Evaluate the existing file only (useful offline or for tests).",
    )
    parser.add_argument(
        "--no-liquidity",
        action="store_true",
        help="Skip the live REST liquidity snapshot attached to agreement alerts.",
    )
    parser.add_argument(
        "--test-telegram",
        action="store_true",
        help="Send a test Telegram message and exit (requires credentials).",
    )
    parser.add_argument(
        "--list-telegram-chats",
        action="store_true",
        help="Print Telegram chat/group ids visible to the bot via getUpdates.",
    )
    return parser


def _resolve_path(value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else ROOT / path


def _cfg_get(cfg: Any, dotted: str, default: Any = None) -> Any:
    if hasattr(cfg, "get") and hasattr(cfg, "section"):
        return cfg.get(dotted, default)
    cursor = cfg
    for part in dotted.split("."):
        if isinstance(cursor, Mapping) and part in cursor:
            cursor = cursor[part]
        else:
            return default
    return cursor


def _read_meta(data_path: Path) -> Dict[str, Any]:
    meta_path = data_path.with_suffix(data_path.suffix + ".meta.json")
    if not meta_path.exists():
        return {}
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def url_template_from_provenance(data_path: Path) -> Optional[str]:
    """Recover a relay template from the dataset's provenance sidecar.

    ``sincestart.parquet.meta.json`` records the fully rendered relay URL.  Replacing
    its encoded klines target with ``{urlencoded}`` gives the same template the
    Download page uses, so an hourly runner in a blocked region keeps working.
    """
    source = str(_read_meta(data_path).get("source") or "").strip()
    if not source:
        return None
    parsed = urlsplit(source)
    pairs = parse_qsl(parsed.query, keep_blank_values=True)
    changed = False
    rebuilt = []
    for key, value in pairs:
        if key.lower() in {"url", "target", "dst"} and "/klines" in unquote(value):
            rebuilt.append((key, "{urlencoded}"))
            changed = True
        else:
            rebuilt.append((key, value))
    if not changed:
        return None
    query = urlencode(rebuilt, safe="{}")
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, query, parsed.fragment))


def resolve_data_path(cfg: Any, explicit: Optional[str] = None) -> Path:
    """Prefer the futures-provenanced bundled file over a stale config default."""
    values = []
    if explicit:
        values = [explicit]
    else:
        values = [
            str(_cfg_get(cfg, "data.path", "data/btcusdt_15m.csv")),
            DEFAULT_DATA_FILE,
            "data/BTCUSDT_binance-futures_15m.parquet",
        ]
    candidates = []
    for value in values:
        path = _resolve_path(value)
        if path.exists() and path not in candidates:
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError(
            f"No OHLCV file found; tried: {', '.join(str(_resolve_path(v)) for v in values)}"
        )
    for path in candidates:
        meta = _read_meta(path)
        if meta and str(meta.get("market", "")).strip().lower() != MARKET:
            continue
        return path
    # An explicitly supplied path without provenance is still usable; update_local_file
    # performs its own futures/spot mismatch check against any sidecar that does exist.
    return candidates[-1]


def resolve_model_path(cfg: Any, explicit: Optional[str] = None) -> Path:
    if explicit:
        return _resolve_path(explicit)
    configured = str(_cfg_get(cfg, "outputs.model_path", "models/hmm_model.pkl"))
    candidates = [configured, "models/hmm_model.pkl", "models/hmm_regime.pkl"]
    for value in candidates:
        path = _resolve_path(value)
        if path.exists():
            return path
    return _resolve_path(configured)


def download_update(
    args: argparse.Namespace, cfg: Any, data_path: Path
) -> Tuple[Optional[Any], str, Optional[str]]:
    """Update only the missing tail, falling back to the Vision archive if blocked."""
    if args.no_download:
        return None, "skipped (--no-download)", None

    template = args.url_template.strip() or url_template_from_provenance(data_path)
    if template and "{url" not in template:
        raise SystemExit(
            "URL template must contain {url} or {urlencoded}; got: " + template
        )
    base_url = args.base_url.strip() or None
    client = BinanceKlinesClient(
        symbol=SYMBOL,
        interval=INTERVAL,
        market=MARKET,
        base_url=base_url,
        url_template=template,
        min_interval_s=0.25,
    )
    kwargs = dict(
        lookback_days=int(args.lookback_days),
        limit=1000,
        drop_incomplete=True,
        cfg=cfg,
    )
    try:
        result = update_local_file(client, data_path, **kwargs)
        source = "Binance REST API"
    except GeoBlockedError as exc:
        print(f"Binance REST API geo-blocked: {exc}", file=sys.stderr)
        print("Falling back to Binance Vision futures archive.", file=sys.stderr)
        vision = BinanceVisionClient(
            symbol=SYMBOL, interval=INTERVAL, market=MARKET, min_interval_s=0.25
        )
        result = update_local_file(vision, data_path, **kwargs)
        source = "Binance Vision archive"
    print(f"Data source used: {source}")
    print(f"Relay template: {template or 'direct Binance URL'}")
    print(f"Download summary: {result.summary()}")
    return result, source, template


def notification_signature(agreement: Mapping[str, Any]) -> Optional[str]:
    """Signature for a currently agreeing direction."""
    if not bool(agreement.get("all_agree")):
        return None
    direction = agreement.get("direction")
    return str(direction) if direction in DIRECTIONS else None


def notification_due(
    previous_state: Mapping[str, Any], agreement: Mapping[str, Any]
) -> bool:
    """Notify whenever all three models agree.

    The hourly job runs at a new timestamp each time, so an ongoing agreement
    should still produce a notification.
    """
    signature = notification_signature(agreement)
    return signature is not None


TELEGRAM_CONFIG_PATH = ROOT / "config" / "telegram.local.json"


def _read_telegram_config() -> Dict[str, Any]:
    path = Path(os.getenv("TELEGRAM_CONFIG_PATH", str(TELEGRAM_CONFIG_PATH)))
    if not path.exists() or not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    config: Dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, (list, tuple)):
            items = [str(item).strip() for item in value if str(item).strip()]
            if items:
                config[str(key)] = items
        else:
            text = str(value).strip()
            if text:
                config[str(key)] = text
    return config


def _parse_chat_ids(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        items = [str(item).strip() for item in value]
    else:
        items = [item.strip() for item in re.split(r"[\s,;]+", str(value))]
    return list(dict.fromkeys(item for item in items if item))


def _telegram_credentials() -> Tuple[str, List[str]]:
    cfg = _read_telegram_config()
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip() or str(
        cfg.get("TELEGRAM_BOT_TOKEN", "")
    ).strip()
    env_chats = _parse_chat_ids(os.getenv("TELEGRAM_CHAT_IDS")) + _parse_chat_ids(
        os.getenv("TELEGRAM_CHAT_ID")
    )
    if env_chats:
        chat_ids = list(dict.fromkeys(env_chats))
    else:
        config_chats = _parse_chat_ids(cfg.get("TELEGRAM_CHAT_IDS")) + _parse_chat_ids(
            cfg.get("TELEGRAM_CHAT_ID")
        )
        chat_ids = list(dict.fromkeys(config_chats))
    return token, chat_ids


def send_telegram(message: str) -> Tuple[bool, str]:
    """The single optional network egress for this job.

    Sends only when credentials are configured via env vars or the local telegram
    config file. Local/CI runs without credentials remain offline.
    """
    token, chat_ids = _telegram_credentials()
    if not token or not chat_ids:
        return False, "telegram disabled (credentials not configured)"
    try:
        import requests
    except Exception as exc:
        return False, f"telegram failed: {type(exc).__name__}: {exc}"

    sent: List[str] = []
    failures: List[str] = []
    for chat_id in chat_ids:
        try:
            response = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                data={"chat_id": chat_id, "text": message},
                timeout=10,
            )
        except Exception as exc:
            failures.append(f"{chat_id}: {type(exc).__name__}: {exc}")
            continue
        if response.ok:
            sent.append(chat_id)
        else:
            failures.append(f"{chat_id}: HTTP {response.status_code}")
    if failures:
        detail = "telegram failed for " + "; ".join(failures)
        if sent:
            detail += f" (sent to {len(sent)}/{len(chat_ids)})"
        return False, detail
    if len(sent) == 1:
        return True, "telegram sent"
    return True, f"telegram sent ({len(sent)} chats)"


def list_telegram_chats() -> int:
    """Print chats/groups the bot has seen via getUpdates (for discovering group ids)."""
    token, _ = _telegram_credentials()
    if not token:
        print("TELEGRAM_BOT_TOKEN is not configured.", file=sys.stderr)
        return 1
    try:
        import requests

        response = requests.get(
            f"https://api.telegram.org/bot{token}/getUpdates",
            params={
                "timeout": 0,
                "allowed_updates": json.dumps(
                    ["message", "edited_message", "channel_post", "my_chat_member", "chat_member"]
                ),
            },
            timeout=15,
        )
        payload = response.json()
    except Exception as exc:
        print(f"Telegram getUpdates failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if not response.ok or not payload.get("ok"):
        print(f"Telegram getUpdates failed: HTTP {response.status_code}", file=sys.stderr)
        return 1
    chats: Dict[str, Dict[str, Any]] = {}
    for update in payload.get("result", []) or []:
        if not isinstance(update, dict):
            continue
        for key in (
            "message",
            "edited_message",
            "channel_post",
            "my_chat_member",
            "chat_member",
            "channel_chat_member",
        ):
            container = update.get(key)
            if not isinstance(container, dict):
                continue
            chat = container.get("chat")
            if not isinstance(chat, dict) or chat.get("id") is None:
                continue
            chats[str(chat["id"])] = {
                "id": chat.get("id"),
                "type": chat.get("type") or "-",
                "title": chat.get("title") or chat.get("username") or "-",
            }
    if not chats:
        print(
            "No Telegram chats found yet. Add the bot to the group, send a message "
            "there, then run this again."
        )
        return 0
    for info in chats.values():
        print(f"chat_id={info['id']} type={info['type']} title={info['title']}")
    return 0


def _finite_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _close_at_origin(ohlcv: Optional[pd.DataFrame], origin: Any) -> Optional[float]:
    """Close of the latest candle at or before a forecast origin (UTC)."""
    if ohlcv is None or ohlcv.empty or "close" not in ohlcv.columns:
        return None
    try:
        origin_ts = pd.Timestamp(origin)
        if pd.isna(origin_ts):
            return None
        origin_ts = (
            origin_ts.tz_localize("UTC")
            if origin_ts.tzinfo is None
            else origin_ts.tz_convert("UTC")
        )
        idx = pd.DatetimeIndex(pd.to_datetime(ohlcv.index, utc=True))
        close = pd.Series(
            pd.to_numeric(ohlcv["close"], errors="coerce").to_numpy(), index=idx
        )
        if not close.index.is_monotonic_increasing:
            close = close.sort_index()
        pos = int(close.index.searchsorted(origin_ts, side="right")) - 1
    except Exception:
        return None
    if pos < 0 or pos >= len(close):
        return None
    return _finite_float(close.iloc[pos])


def notification_volatility(
    cfg: Any,
    ohlcv: Optional[pd.DataFrame],
    as_of: Any = None,
) -> Optional[Dict[str, Any]]:
    """Latest persisted primary-horizon volatility forecast for the alert.

    Reads the same ledger the Volatility Forecast page shows.  The headline row
    is GARCH (the first model in the overview table); if GARCH is absent at the
    latest origin, the first available model at that origin is used.  The dollar
    move is the one-sigma expected move at that origin's close.
    """
    try:
        from src.volatility.config import settings_from_config
        from src.volatility.ledger import load_forecasts

        settings = settings_from_config(cfg)
        path = settings.ledger_path()
        if not path.exists():
            return None
        frame = load_forecasts(path)
    except Exception:
        return None
    if frame is None or frame.empty:
        return None
    frame = frame.copy()
    frame["origin_timestamp"] = pd.to_datetime(
        frame["origin_timestamp"], utc=True, errors="coerce"
    )
    frame = frame.dropna(subset=["origin_timestamp"])
    if as_of is not None:
        try:
            cutoff = pd.Timestamp(as_of)
            cutoff = (
                cutoff.tz_localize("UTC")
                if cutoff.tzinfo is None
                else cutoff.tz_convert("UTC")
            )
            frame = frame.loc[frame["origin_timestamp"] <= cutoff]
        except Exception:
            pass
    horizon_label = str(getattr(settings, "primary_horizon", "6h") or "6h")
    frame = frame.loc[frame["horizon_label"] == horizon_label]
    frame = frame.loc[
        pd.to_numeric(frame["forecast_volatility"], errors="coerce").notna()
    ]
    if frame.empty:
        return None
    latest_origin = frame["origin_timestamp"].max()
    at_latest = frame.loc[frame["origin_timestamp"] == latest_origin]
    garch = at_latest.loc[at_latest["model_id"] == "garch"]
    row = garch.iloc[-1] if not garch.empty else at_latest.iloc[0]
    forecast_vol = _finite_float(row.get("forecast_volatility"))
    if forecast_vol is None or forecast_vol <= 0:
        return None
    model_id = str(row.get("model_id") or "")
    model_label = str(row.get("model_label") or model_id or "model")
    origin_close = _close_at_origin(ohlcv, latest_origin)
    return {
        "horizon": horizon_label,
        "model_id": model_id,
        "model_label": model_label,
        "origin": latest_origin.isoformat(),
        "forecast_volatility": forecast_vol,
        "origin_close": origin_close,
        "expected_move": None if origin_close is None else forecast_vol * origin_close,
    }


def _volatility_line(volatility: Optional[Mapping[str, Any]]) -> str:
    if not volatility:
        return "Volatility: N/A"
    horizon = str(volatility.get("horizon") or "6h")
    model_label = str(
        volatility.get("model_label") or volatility.get("model_id") or "model"
    )
    forecast_vol = _finite_float(volatility.get("forecast_volatility"))
    if forecast_vol is None:
        return f"Volatility ({horizon}): N/A"
    line = f"Volatility ({horizon}, {model_label}): {forecast_vol * 100:.3f}%"
    move = _finite_float(volatility.get("expected_move"))
    if move is None:
        origin_close = _finite_float(volatility.get("origin_close"))
        if origin_close is not None:
            move = forecast_vol * origin_close
    if move is not None:
        line += f" | 1-sigma move: ${move:,.2f}"
    return line


def notification_liquidity(
    cfg: Any,
    *,
    enabled: bool = True,
) -> Optional[Dict[str, Any]]:
    """Fetch one live REST liquidity snapshot for an agreement notification.

    Never raises: network/relay failures leave the signal alert intact and the
    message prints ``Liquidity: N/A`` while the structured record keeps errors.
    """
    if not enabled:
        return None
    try:
        from src.liquidity_intelligence.config import settings_from_config
        from src.liquidity_intelligence.snapshot import collect_live_snapshot

        settings = settings_from_config(cfg)
        if not bool(getattr(settings, "enabled", True)):
            return None
        return collect_live_snapshot(settings)
    except Exception as exc:
        print(
            f"Liquidity snapshot failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return None


def _fmt_price(value: Any) -> str:
    number = _finite_float(value)
    if number is None:
        return "N/A"
    if abs(number) >= 1000:
        text = f"{number:,.1f}"
        return text[:-2] if text.endswith(".0") else text
    text = f"{number:,.2f}"
    return text.rstrip("0").rstrip(".")


def _fmt_usd_compact(value: Any) -> str:
    number = _finite_float(value)
    if number is None:
        return "N/A"
    sign = "-" if number < 0 else ""
    amount = abs(number)
    if amount >= 1_000_000_000:
        return f"{sign}${amount / 1_000_000_000:.2f}B"
    if amount >= 1_000_000:
        return f"{sign}${amount / 1_000_000:.2f}M"
    if amount >= 1_000:
        return f"{sign}${amount / 1_000:.1f}k"
    return f"{sign}${amount:.0f}"


def _fmt_qty_compact(value: Any) -> str:
    number = _finite_float(value)
    if number is None:
        return "N/A"
    amount = abs(number)
    if amount >= 1_000_000:
        return f"{number / 1_000_000:.2f}M"
    if amount >= 1_000:
        return f"{number / 1_000:.1f}k"
    return f"{number:,.2f}"


def _fmt_zone(zone: Optional[Mapping[str, Any]]) -> str:
    if not zone:
        return "N/A"
    low_value = _finite_float(zone.get("low"))
    high_value = _finite_float(zone.get("high"))
    if (
        low_value is not None
        and high_value is not None
        and abs(high_value - low_value) <= max(1e-9, abs(low_value) * 1e-9)
    ):
        price = _fmt_price(low_value)
    else:
        price = f"{_fmt_price(low_value)}-{_fmt_price(high_value)}"
    notional = _finite_float(zone.get("notional_usdt"))
    if notional is None:
        return price
    return f"{price} ({_fmt_usd_compact(notional)})"


def _liquidity_lines(liquidity: Optional[Mapping[str, Any]]) -> List[str]:
    if not liquidity or not bool(liquidity.get("available", True)):
        return ["Liquidity: N/A"]
    lines: List[str] = []
    captured = liquidity.get("captured_at")
    stamp = ""
    if captured:
        try:
            ts = pd.Timestamp(captured)
            ts = ts.tz_convert("UTC") if ts.tzinfo is not None else ts.tz_localize("UTC")
            stamp = " @ " + ts.strftime("%Y-%m-%d %H:%M UTC")
        except Exception:
            stamp = f" @ {captured}"
    lines.append(f"Liquidity snapshot{stamp}:")

    book = liquidity.get("book") or {}
    if book:
        depth_bps = book.get("depth_bps", 25)
        try:
            depth_bps = int(round(float(depth_bps)))
        except (TypeError, ValueError):
            depth_bps = 25
        parts = [
            f"Book ({depth_bps}bps): bid {_fmt_usd_compact(book.get('bid_notional'))} / "
            f"ask {_fmt_usd_compact(book.get('ask_notional'))}"
        ]
        imbalance = _finite_float(book.get("imbalance"))
        if imbalance is not None:
            if imbalance > 0.05:
                bias = "bid-heavy"
            elif imbalance < -0.05:
                bias = "ask-heavy"
            else:
                bias = "balanced"
            parts.append(f"imbalance {imbalance * 100:+.1f}% ({bias})")
        spread = _finite_float(liquidity.get("spread_bps"))
        if spread is not None:
            parts.append(f"spread {spread:.2f} bps")
        lines.append(" | ".join(parts))

    walls = liquidity.get("walls") or {}
    ask_walls = [w for w in (walls.get("ask") or []) if isinstance(w, Mapping)]
    bid_walls = [w for w in (walls.get("bid") or []) if isinstance(w, Mapping)]
    if ask_walls or bid_walls:
        parts = []
        if ask_walls:
            parts.append(
                "ask "
                + ", ".join(
                    f"{_fmt_price(w.get('center'))} ({_fmt_usd_compact(w.get('notional_usdt'))})"
                    for w in ask_walls[:2]
                )
            )
        if bid_walls:
            parts.append(
                "bid "
                + ", ".join(
                    f"{_fmt_price(w.get('center'))} ({_fmt_usd_compact(w.get('notional_usdt'))})"
                    for w in bid_walls[:2]
                )
            )
        lines.append("Walls: " + " | ".join(parts))

    flow = liquidity.get("flow") or {}
    if flow and int(flow.get("trade_count") or 0) > 0:
        options = liquidity.get("options") or {}
        window_min = _finite_float(options.get("flow_window_minutes")) or 15.0
        coverage = _finite_float(flow.get("coverage_seconds")) or 0.0
        if coverage > 0 and coverage < window_min * 60.0 * 0.8:
            window_label = f"{max(1, int(round(coverage / 60.0)))}m"
        else:
            window_label = f"{int(round(window_min))}m"
        lines.append(
            f"Flow ({window_label}): buy {_fmt_usd_compact(flow.get('buy_notional'))} / "
            f"sell {_fmt_usd_compact(flow.get('sell_notional'))} | "
            f"net {_fmt_usd_compact(flow.get('net_taker_notional'))}"
        )
        threshold = _fmt_usd_compact(flow.get("large_threshold_usdt"))
        lines.append(
            f"Large prints ({window_label}, >= {threshold}): "
            f"{int(flow.get('large_buy_count') or 0)} buys "
            f"{_fmt_usd_compact(flow.get('large_buy_notional'))} / "
            f"{int(flow.get('large_sell_count') or 0)} sells "
            f"{_fmt_usd_compact(flow.get('large_sell_notional'))}"
        )
        prints = [p for p in (flow.get("largest_prints") or []) if isinstance(p, Mapping)]
        if prints:
            lines.append(
                "Largest prints: "
                + " | ".join(
                    f"{str(p.get('side') or '').upper()} "
                    f"{_fmt_usd_compact(p.get('notional_usdt'))} @ {_fmt_price(p.get('price'))}"
                    for p in prints[:3]
                )
            )

    derivatives = liquidity.get("derivatives") or {}
    oi = _finite_float(derivatives.get("open_interest"))
    funding = _finite_float(derivatives.get("funding_rate"))
    mark = _finite_float(derivatives.get("mark_price"))
    derivative_parts = []
    if oi is not None:
        derivative_parts.append(f"OI {_fmt_qty_compact(oi)} BTC")
    if funding is not None:
        derivative_parts.append(f"Funding {funding * 100:.4f}%")
    if mark is not None:
        derivative_parts.append(f"Mark {_fmt_price(mark)}")
    if derivative_parts:
        lines.append(" | ".join(derivative_parts))

    blocks = liquidity.get("order_blocks") or {}
    supply = next(
        (z for z in (blocks.get("supply") or []) if isinstance(z, Mapping)), None
    )
    demand = next(
        (z for z in (blocks.get("demand") or []) if isinstance(z, Mapping)), None
    )
    if supply or demand:
        lines.append(f"Zones: supply {_fmt_zone(supply)} | demand {_fmt_zone(demand)}")
    candle_blocks = liquidity.get("candle_order_blocks") or {}
    if isinstance(candle_blocks, Mapping):
        candle_supply = next(
            (z for z in (candle_blocks.get("supply") or []) if isinstance(z, Mapping)),
            None,
        )
        candle_demand = next(
            (z for z in (candle_blocks.get("demand") or []) if isinstance(z, Mapping)),
            None,
        )
        if candle_supply or candle_demand:
            lines.append(
                "Candle OB: "
                f"supply {_fmt_zone(candle_supply)} | demand {_fmt_zone(candle_demand)}"
            )
    return lines


def _flow_confirmation(
    direction: Any, liquidity: Optional[Mapping[str, Any]]
) -> Dict[str, Any]:
    """Check that 15m net taker flow agrees with the model direction.

    BULL trades require positive net taker flow (buy notional > sell notional)
    and BEAR trades require negative net taker flow. Missing, neutral or
    conflicting flow blocks the entry.
    """
    flow = (liquidity or {}).get("flow") or {}
    flow = flow if isinstance(flow, Mapping) else {}
    net = _finite_float(flow.get("net_taker_notional"))
    direction = str(direction or "").upper()
    if net is None:
        passed = False
        reason = "missing_flow"
    elif net == 0:
        passed = False
        reason = "flow_neutral"
    elif direction == "BULL":
        passed = net > 0
        reason = "ok" if passed else "flow_conflict"
    elif direction == "BEAR":
        passed = net < 0
        reason = "ok" if passed else "flow_conflict"
    else:
        passed = False
        reason = "no_direction"
    return {
        "passed": bool(passed),
        "reason": reason,
        "required_sign": (
            "positive" if direction == "BULL" else "negative" if direction == "BEAR" else None
        ),
        "net_taker_notional": net,
        "buy_notional": _finite_float(flow.get("buy_notional")),
        "sell_notional": _finite_float(flow.get("sell_notional")),
        "coverage_seconds": _finite_float(flow.get("coverage_seconds")),
        "buy_sell_ratio": _finite_float(flow.get("buy_sell_ratio")),
    }


def _trade_setup(
    agreement: Mapping[str, Any],
    price: Any,
    volatility: Optional[Mapping[str, Any]],
    liquidity: Optional[Mapping[str, Any]],
    *,
    stop_buffer_pct: float = 0.10,
) -> Optional[Dict[str, Any]]:
    """Structured, non-executing TP/SL plan derived from signal + liquidity.

    TP uses the primary-horizon forecast volatility applied to the entry
    reference.  SL candidates sit beyond the nearest opposite-side order block:
    below demand for a long, above supply for a short, with a small buffer.
    Entry also requires net 15m taker flow to agree with the model direction.
    """
    if not bool(agreement.get("all_agree")):
        return None
    direction = agreement.get("direction")
    entry = _finite_float(price)
    if entry is None and liquidity:
        entry = _finite_float(liquidity.get("mid_price"))
    action = (
        "ENTER_LONG"
        if direction == "BULL"
        else "ENTER_SHORT"
        if direction == "BEAR"
        else "NO_TRADE"
    )
    setup: Dict[str, Any] = {
        "action": action,
        "direction": direction,
        "entry_reference": entry,
        "take_profit": None,
        "stop_loss": None,
        "candidate_stop_losses": [],
        "risk_reward_ratio": None,
    }
    if direction not in ("BULL", "BEAR"):
        return setup
    flow_confirmation = _flow_confirmation(direction, liquidity)
    setup["flow_confirmation"] = flow_confirmation
    if not flow_confirmation["passed"]:
        setup["action"] = "NO_TRADE"
        setup["skip_reason"] = flow_confirmation["reason"]
        return setup
    forecast_vol = _finite_float((volatility or {}).get("forecast_volatility"))
    horizon = (volatility or {}).get("horizon")
    if entry is not None and forecast_vol is not None and forecast_vol > 0:
        tp_distance = entry * forecast_vol
        setup["take_profit_distance"] = tp_distance
        setup["take_profit"] = (
            entry + tp_distance if direction == "BULL" else entry - tp_distance
        )
        setup["forecast_volatility"] = forecast_vol
        setup["horizon"] = horizon
    candle_blocks = (liquidity or {}).get("candle_order_blocks") or {}
    use_candle_blocks = bool(
        isinstance(candle_blocks, Mapping) and candle_blocks.get("available")
    )
    if use_candle_blocks:
        blocks = candle_blocks
        zone_source = "candle_order_block"
    else:
        blocks = (liquidity or {}).get("order_blocks") or {}
        zone_source = "liquidity_wall"
    raw_zones = (
        blocks.get("demand") if direction == "BULL" else blocks.get("supply")
    ) or []
    candidates: List[Dict[str, Any]] = []
    try:
        buffer_pct = max(0.0, float(stop_buffer_pct))
    except (TypeError, ValueError):
        buffer_pct = 0.10
    for zone in raw_zones:
        if not isinstance(zone, Mapping):
            continue
        low = _finite_float(zone.get("low"))
        high = _finite_float(zone.get("high"))
        if low is None or high is None or low <= 0 or high <= 0:
            continue
        if direction == "BULL":
            if entry is not None and not (low < entry):
                continue
            stop_price = low * (1.0 - buffer_pct / 100.0)
        else:
            if entry is not None and not (high > entry):
                continue
            stop_price = high * (1.0 + buffer_pct / 100.0)
        candidates.append(
            {
                "zone": dict(zone),
                "stop_price": float(stop_price),
                "side": "below_demand" if direction == "BULL" else "above_supply",
                "source": zone_source,
            }
        )
    if entry is not None:
        candidates.sort(key=lambda row: abs(entry - row["stop_price"]))
    setup["candidate_stop_losses"] = candidates[:3]
    if candidates:
        chosen = candidates[0]
        setup["stop_loss"] = {
            "price": chosen["stop_price"],
            "buffer_pct": buffer_pct,
            "side": chosen["side"],
            "source": chosen["source"],
            "zone": chosen["zone"],
        }
        take_profit = _finite_float(setup.get("take_profit"))
        if entry is not None and take_profit is not None:
            risk = abs(entry - chosen["stop_price"])
            reward = abs(take_profit - entry)
            if risk > 0:
                setup["risk_reward_ratio"] = reward / risk
    return setup


def _candle_order_blocks(cfg: Any, ohlcv: Any) -> Optional[Dict[str, Any]]:
    """Compute Pine-style structural order blocks from the signal OHLCV."""
    try:
        from src.liquidity_intelligence.order_blocks import candle_order_blocks

        raw = _cfg_get(cfg, "liquidity_intelligence", {})
        return candle_order_blocks(ohlcv, raw if isinstance(raw, Mapping) else None)
    except Exception as exc:
        print(
            f"Candle order blocks failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return None


def _attach_candle_order_blocks(
    liquidity: Optional[Mapping[str, Any]], cfg: Any, ohlcv: Any
) -> Optional[Dict[str, Any]]:
    if liquidity is None:
        return None
    result = _candle_order_blocks(cfg, ohlcv)
    if result is None:
        return dict(liquidity)
    enriched = dict(liquidity)
    enriched["candle_order_blocks"] = result
    return enriched


def _snapshot_stop_buffer_pct(cfg: Any) -> float:
    try:
        from src.liquidity_intelligence.snapshot import snapshot_options

        raw = _cfg_get(cfg, "liquidity_intelligence", {})
        options = snapshot_options(raw if isinstance(raw, Mapping) else None)
        value = _finite_float(options.get("stop_buffer_pct"))
        return value if value is not None and value >= 0 else 0.10
    except Exception:
        return 0.10


def _notification_message(
    agreement: Mapping[str, Any],
    as_of: Any,
    volatility: Optional[Mapping[str, Any]] = None,
    liquidity: Optional[Mapping[str, Any]] = None,
) -> str:
    directions = agreement.get("directions") or {}
    lines = [
        f"QuantNet signals AGREE: {agreement.get('direction')}",
        f"As of: {as_of}",
        f"HMM={directions.get('hmm')} | HSMM={directions.get('hsmm')} | "
        f"Trend={directions.get('trend')}",
        _volatility_line(volatility),
        *_liquidity_lines(liquidity),
        "Consensus display only; not financial advice.",
    ]
    return "\n".join(lines)


def _notify(
    agreement: Mapping[str, Any],
    as_of: Any,
    due: bool,
    volatility: Optional[Mapping[str, Any]] = None,
    liquidity: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {"due": due, "sent": False, "status": "not_due"}
    if not due:
        return result
    token, chat_ids = _telegram_credentials()
    result["enabled"] = bool(token and chat_ids)
    message = _notification_message(
        agreement, as_of, volatility=volatility, liquidity=liquidity
    )
    result["message"] = message
    if not result["enabled"]:
        result["status"] = "disabled"
        result["detail"] = (
            "Agreement detected; Telegram disabled "
            "(set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID/TELEGRAM_CHAT_IDS "
            "or create config/telegram.local.json)."
        )
        return result
    sent, detail = send_telegram(message)
    result["sent"] = bool(sent)
    result["status"] = "sent" if sent else "failed"
    result["detail"] = detail
    return result


def _state_paths(state_dir: Any) -> Tuple[Path, Path]:
    directory = _resolve_path(state_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return directory / "state.json", directory / "history.jsonl"


def _read_state(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temp, path)


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, default=str) + "\n")


def _compact_record(
    payload: Mapping[str, Any],
    *,
    checked_at: str,
    data_path: Path,
    model_path: Path,
    source: str,
    rows_written: int,
    telegram: Mapping[str, Any],
    liquidity: Optional[Mapping[str, Any]] = None,
    trade_setup: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    agreement = payload.get("agreement") or {}
    return {
        "checked_at": checked_at,
        "as_of": payload.get("as_of"),
        "price": payload.get("price"),
        "agreement": agreement,
        "components": agreement.get("readings") or {},
        "provenance": payload.get("provenance") or {},
        "data_path": str(data_path),
        "model_path": str(model_path),
        "last_candle": str(payload.get("as_of") or ""),
        "rows_written": int(rows_written),
        "source": source,
        "errors": payload.get("errors") or [],
        "telegram": telegram,
        "liquidity": liquidity,
        "trade_setup": trade_setup,
    }


def run_once(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    data_path = resolve_data_path(cfg, args.data)
    model_path = resolve_model_path(cfg, args.model)
    result, source, _template = download_update(args, cfg, data_path)

    ohlcv, _report = load_ohlcv(data_path, cfg)
    payload = compute_signals(
        ohlcv, cfg, str(model_path), hsmm_bars=int(args.hsmm_bars)
    )
    agreement = payload.get("agreement") or {}
    checked_at = pd.Timestamp.now(tz="UTC").isoformat()
    signature = notification_signature(agreement)

    state_path, history_path = _state_paths(args.state_dir)
    previous = _read_state(state_path)
    due = notification_due(previous, agreement)
    volatility = (
        notification_volatility(cfg, ohlcv, payload.get("as_of")) if due else None
    )
    liquidity = (
        notification_liquidity(
            cfg, enabled=not bool(getattr(args, "no_liquidity", False))
        )
        if due
        else None
    )
    if due:
        liquidity = _attach_candle_order_blocks(liquidity, cfg, ohlcv)
    trade_setup = (
        _trade_setup(
            agreement,
            payload.get("price"),
            volatility,
            liquidity,
            stop_buffer_pct=_snapshot_stop_buffer_pct(cfg),
        )
        if due
        else None
    )
    telegram = _notify(
        agreement,
        payload.get("as_of"),
        due,
        volatility=volatility,
        liquidity=liquidity,
    )

    record = _compact_record(
        payload,
        checked_at=checked_at,
        data_path=data_path,
        model_path=model_path,
        source=source,
        rows_written=int(getattr(result, "rows_written", 0) or 0),
        telegram=telegram,
        liquidity=liquidity,
        trade_setup=trade_setup,
    )
    _append_jsonl(history_path, record)

    state = dict(previous)
    state.update(
        {
            "version": 1,
            "last_checked": checked_at,
            "last_agreement": {
                "all_agree": bool(agreement.get("all_agree")),
                "direction": agreement.get("direction"),
                "as_of": payload.get("as_of"),
                "signature": signature,
            },
            "last_data": {
                "path": str(data_path),
                "rows_written": record["rows_written"],
                "source": source,
            },
            "telegram": {"enabled": bool(telegram.get("enabled")), "last_status": telegram["status"]},
        }
    )
    if due:
        state["last_notified"] = {
            "signature": signature,
            "direction": agreement.get("direction"),
            "as_of": payload.get("as_of"),
            "checked_at": checked_at,
            "channel": "telegram",
            "status": telegram["status"],
            "sent": bool(telegram.get("sent")),
        }
        state["last_liquidity"] = liquidity
        state["last_trade_setup"] = trade_setup
    _write_json(state_path, state)

    print(
        f"Signals {agreement.get('status')} "
        f"(direction={agreement.get('direction') or '-'}) as of {payload.get('as_of')}"
    )
    print(f"HMM={agreement.get('directions', {}).get('hmm')} | "
          f"HSMM={agreement.get('directions', {}).get('hsmm')} | "
          f"Trend={agreement.get('directions', {}).get('trend')}")
    if due:
        print(_volatility_line(volatility))
        for line in _liquidity_lines(liquidity):
            print(line)
        if trade_setup:
            stop = trade_setup.get("stop_loss") or {}
            stop_price = stop.get("price") if isinstance(stop, Mapping) else None
            rr = _finite_float(trade_setup.get("risk_reward_ratio"))
            setup_line = (
                f"Trade setup: {trade_setup.get('action')} | "
                f"entry {_fmt_price(trade_setup.get('entry_reference'))} | "
                f"TP {_fmt_price(trade_setup.get('take_profit'))} | "
                f"SL {_fmt_price(stop_price)}"
            )
            if rr is not None:
                setup_line += f" | R:R {rr:.2f}"
            if trade_setup.get("skip_reason"):
                setup_line += f" | blocked: {trade_setup.get('skip_reason')}"
            print(setup_line)
    if due:
        print(telegram.get("detail") or f"Telegram status: {telegram['status']}")
    else:
        print("No agreement; notification skipped.")
    print(f"State: {state_path} | History: {history_path}")
    return 0


def main(argv: Optional[Any] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.interval_minutes < 1:
        raise SystemExit("--interval-minutes must be at least 1")
    if args.list_telegram_chats:
        return list_telegram_chats()
    if args.test_telegram:
        ok, detail = send_telegram(
            "QuantNet test notification: hourly Signals agreement alerts are configured."
        )
        print(detail)
        return 0 if ok else 1
    if args.once:
        return run_once(args)

    print(f"Hourly signals loop started (every {args.interval_minutes} min).")
    while True:
        try:
            run_once(args)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            print(f"Signal evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        time.sleep(args.interval_minutes * 60)


if __name__ == "__main__":
    raise SystemExit(main())
