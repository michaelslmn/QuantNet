"""Shared Telegram notification helpers.

Credentials are opt-in and can be supplied through environment variables or a
local gitignored ``config/telegram.local.json`` file.  When no credentials are
configured, callers remain offline and ``send_telegram`` reports that Telegram
is disabled instead of raising.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
TELEGRAM_CONFIG_PATH = ROOT / "config" / "telegram.local.json"


def read_telegram_config() -> Dict[str, Any]:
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


def parse_chat_ids(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        items = [str(item).strip() for item in value]
    else:
        items = [item.strip() for item in re.split(r"[\s,;]+", str(value))]
    return list(dict.fromkeys(item for item in items if item))


def telegram_credentials() -> Tuple[str, List[str]]:
    cfg = read_telegram_config()
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip() or str(
        cfg.get("TELEGRAM_BOT_TOKEN", "")
    ).strip()
    env_chats = parse_chat_ids(os.getenv("TELEGRAM_CHAT_IDS")) + parse_chat_ids(
        os.getenv("TELEGRAM_CHAT_ID")
    )
    if env_chats:
        chat_ids = list(dict.fromkeys(env_chats))
    else:
        config_chats = parse_chat_ids(cfg.get("TELEGRAM_CHAT_IDS")) + parse_chat_ids(
            cfg.get("TELEGRAM_CHAT_ID")
        )
        chat_ids = list(dict.fromkeys(config_chats))
    return token, chat_ids


def send_telegram(message: str) -> Tuple[bool, str]:
    """Send ``message`` to every configured Telegram chat.

    Returns ``(sent, detail)``.  Delivery failures are reported through the
    return value rather than raised so callers can continue their main job.
    """
    token, chat_ids = telegram_credentials()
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
