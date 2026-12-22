#!/usr/bin/env python3
"""Hourly futures BTCUSDT 15m direction-consensus snapshot.

By default this process runs forever and re-evaluates once an hour.  CI calls it
with ``--once`` from a cron schedule.  Each run:

1. incrementally updates ``data/sincestart.parquet`` from Binance futures;
2. computes HMM / HSMM / Trend agreement via :mod:`src.signals`;
3. appends a compact row to ``outputs/signals/history.jsonl``;
4. records dedupe state in ``outputs/signals/state.json``.

Telegram delivery is opt-in. It fires only when both ``TELEGRAM_BOT_TOKEN`` and
``TELEGRAM_CHAT_ID`` are available, and only when a new agreement appears or its
agreed direction changes. Credentials can be provided via environment variables or
a local gitignored ``.env`` / ``config/telegram.local.json`` file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple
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
        "--test-telegram",
        action="store_true",
        help="Send a test Telegram message and exit (requires credentials).",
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
    """One signature per *direction*, not per hourly timestamp.

    Otherwise every hourly run of a standing BULL agreement would look "new".
    """
    if not bool(agreement.get("all_agree")):
        return None
    direction = agreement.get("direction")
    return str(direction) if direction in DIRECTIONS else None


def notification_due(
    previous_state: Mapping[str, Any], agreement: Mapping[str, Any]
) -> bool:
    """Notify only on entry into agreement or a change of agreed direction."""
    signature = notification_signature(agreement)
    if signature is None:
        return False
    last_agreement = previous_state.get("last_agreement") or {}
    last_notified = previous_state.get("last_notified") or {}
    if not isinstance(last_agreement, Mapping) or not isinstance(last_notified, Mapping):
        return True
    if not bool(last_agreement.get("all_agree")):
        return True
    if str(last_agreement.get("direction")) != signature:
        return True
    # Dedupe guard for state files written by an older version of this job.
    # If a previous run recorded a due notification but could not send it
    # (e.g. credentials not configured yet), retry when the same agreement holds.
    if not bool(last_notified.get("sent")):
        return True
    return str(last_notified.get("signature") or "") != signature


TELEGRAM_CONFIG_PATH = ROOT / "config" / "telegram.local.json"


def _read_telegram_config() -> Dict[str, str]:
    path = Path(os.getenv("TELEGRAM_CONFIG_PATH", str(TELEGRAM_CONFIG_PATH)))
    if not path.exists() or not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    return {str(k): str(v).strip() for k, v in payload.items() if str(v).strip()}


def _telegram_credentials() -> Tuple[str, str]:
    cfg = _read_telegram_config()
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip() or cfg.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip() or cfg.get("TELEGRAM_CHAT_ID", "")
    return token, chat_id


def send_telegram(message: str) -> Tuple[bool, str]:
    """The single optional network egress for this job.

    Sends only when credentials are configured via env vars or the local telegram
    config file. Local/CI runs without credentials remain offline.
    """
    token, chat_id = _telegram_credentials()
    if not token or not chat_id:
        return False, "telegram disabled (credentials not configured)"
    try:
        import requests

        response = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": message},
            timeout=10,
        )
    except Exception as exc:
        return False, f"telegram failed: {type(exc).__name__}: {exc}"
    if not response.ok:
        return False, f"telegram failed: HTTP {response.status_code}"
    return True, "telegram sent"


def _notification_message(agreement: Mapping[str, Any], as_of: Any) -> str:
    directions = agreement.get("directions") or {}
    return (
        f"QuantNet signals AGREE: {agreement.get('direction')}\n"
        f"As of: {as_of}\n"
        f"HMM={directions.get('hmm')} | HSMM={directions.get('hsmm')} | "
        f"Trend={directions.get('trend')}\n"
        "Consensus display only; not financial advice."
    )


def _notify(
    agreement: Mapping[str, Any], as_of: Any, due: bool
) -> Dict[str, Any]:
    result: Dict[str, Any] = {"due": due, "sent": False, "status": "not_due"}
    if not due:
        return result
    token, chat_id = _telegram_credentials()
    result["enabled"] = bool(token and chat_id)
    message = _notification_message(agreement, as_of)
    if not result["enabled"]:
        result["status"] = "disabled"
        result["detail"] = (
            "New agreement detected; Telegram disabled "
            "(set TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID or create config/telegram.local.json)."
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
    telegram = _notify(agreement, payload.get("as_of"), due)

    record = _compact_record(
        payload,
        checked_at=checked_at,
        data_path=data_path,
        model_path=model_path,
        source=source,
        rows_written=int(getattr(result, "rows_written", 0) or 0),
        telegram=telegram,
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
    _write_json(state_path, state)

    print(
        f"Signals {agreement.get('status')} "
        f"(direction={agreement.get('direction') or '-'}) as of {payload.get('as_of')}"
    )
    print(f"HMM={agreement.get('directions', {}).get('hmm')} | "
          f"HSMM={agreement.get('directions', {}).get('hsmm')} | "
          f"Trend={agreement.get('directions', {}).get('trend')}")
    if due:
        print(telegram.get("detail") or f"Telegram status: {telegram['status']}")
    else:
        print("No new agreement; notification skipped.")
    print(f"State: {state_path} | History: {history_path}")
    return 0


def main(argv: Optional[Any] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.interval_minutes < 1:
        raise SystemExit("--interval-minutes must be at least 1")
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
