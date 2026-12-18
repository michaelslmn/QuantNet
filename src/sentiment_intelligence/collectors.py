"""Permitted public data collectors for sentiment intelligence.

All network calls are best-effort. Failures are recorded as source status; no
synthetic observations are created.
"""
from __future__ import annotations

import html
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlencode

import pandas as pd
import requests

from src.market_data import render_request_url

from .config import SentimentIntelligenceSettings
from .nlp import score_texts
from .storage import append_parquet_rows, utc_now_iso, write_dataset_metadata


def _http_get(url: str, *, timeout: int = 20, headers: Optional[Dict[str, str]] = None) -> requests.Response:
    r = requests.get(url, timeout=timeout, headers=headers or {"User-Agent": "QuantNet-Sentiment/1.0"})
    r.raise_for_status()
    return r


def _norm_ts(value: Any) -> str:
    if value is None:
        return utc_now_iso()
    try:
        if isinstance(value, (int, float)):
            ts = pd.to_datetime(int(value), unit="s" if int(value) < 1e11 else "ms", utc=True)
        else:
            ts = pd.to_datetime(str(value), utc=True, errors="coerce")
            if pd.isna(ts):
                ts = pd.to_datetime(str(value), errors="coerce")
                if pd.notna(ts) and ts.tzinfo is None:
                    ts = ts.tz_localize("UTC")
        if pd.isna(ts):
            return utc_now_iso()
        return ts.tz_convert("UTC").isoformat() if ts.tzinfo else ts.tz_localize("UTC").isoformat()
    except Exception:
        return utc_now_iso()


def _strip(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    return html.unescape(text).strip()


def _dedupe_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(title or "").lower()).strip()


def collect_news(settings: SentimentIntelligenceSettings) -> Dict[str, Any]:
    settings.ensure_dirs()
    cfg = settings.collectors.get("news", {})
    status: Dict[str, Any] = {}
    rows: List[Dict[str, Any]] = []
    seen: set[str] = set()
    first_seen = utc_now_iso()
    collected = first_seen
    for name, src in (cfg.get("sources") or {}).items():
        if not isinstance(src, dict) or not src.get("enabled", True):
            status[name] = {"status": "disabled"}
            continue
        try:
            items: List[Dict[str, Any]] = []
            kind = str(src.get("kind", "")).lower()
            if name == "cryptopanic":
                token = os.environ.get(str(src.get("auth_token_env", "CRYPTOPANIC_API_TOKEN")), "")
                if not token:
                    status[name] = {"status": "unavailable", "reason": "missing API token"}
                    continue
                params = {"auth_token": token, "public": "true", "currencies": "BTC"}
                data = _http_get(str(src.get("base_url", "https://cryptopanic.com/api/v1/posts/")) + "?" + urlencode(params)).json()
                for it in data.get("results", []) or []:
                    items.append({"title": it.get("title"), "summary": it.get("description") or it.get("title"), "published": it.get("published_at"), "url": it.get("url"), "source": it.get("source", {}).get("title", "cryptopanic") if isinstance(it.get("source"), dict) else "cryptopanic"})
            else:
                url = str(src.get("url", ""))
                if not url:
                    status[name] = {"status": "unavailable", "reason": "missing RSS URL"}
                    continue
                xml = _http_get(url).content
                root = ET.fromstring(xml)
                for item in root.findall(".//item"):
                    title = _strip(item.findtext("title") or "")
                    desc = _strip(item.findtext("description") or "")
                    items.append({"title": title, "summary": desc or title, "published": item.findtext("pubDate"), "url": item.findtext("link"), "source": name})
            texts = [f"{it.get('title','')}. {it.get('summary','')}" for it in items]
            nlp = score_texts(texts, model_name=str(settings.nlp.get("news_model", "ProsusAI/finbert")), use_transformers=bool(settings.nlp.get("use_transformers", True)), batch_size=int(settings.nlp.get("batch_size", 16)), max_chars=int(settings.nlp.get("max_text_chars", 512)))
            n_added = 0
            for it, score in zip(items, nlp.to_dict("records")):
                key = _dedupe_key(it.get("title"))
                if not key or key in seen:
                    continue
                seen.add(key)
                pub = _norm_ts(it.get("published"))
                rows.append({
                    "published_at": pub,
                    "first_seen_at": first_seen,
                    "collection_at": collected,
                    "processing_at": utc_now_iso(),
                    "source": name,
                    "external_source": it.get("source", name),
                    "title": it.get("title"),
                    "summary": it.get("summary"),
                    "url": it.get("url"),
                    "asset": settings.symbol,
                    "related_assets": json.dumps(["BTC", settings.symbol]),
                    "dedupe_key": key,
                    "sentiment_label": ("positive" if float(score.get("sentiment_score", 0.0)) > 0.05 else "negative" if float(score.get("sentiment_score", 0.0)) < -0.05 else "neutral"),
                    "sentiment_score": float(score.get("sentiment_score", 0.0)),
                    "prob_negative": float(score.get("negative", 0.0)),
                    "prob_neutral": float(score.get("neutral", 0.0)),
                    "prob_positive": float(score.get("positive", 0.0)),
                    "confidence": float(score.get("confidence", 0.0)),
                    "nlp_model": score.get("model"),
                    "event_category": "general",
                    "btc_relevance": 1.0 if re.search(r"bitcoin|btc", f"{it.get('title')} {it.get('summary')}", re.I) else 0.5,
                    "data_version": "sentiment-news-v1",
                })
                n_added += 1
            status[name] = {"status": "ok", "items": len(items), "added": n_added}
        except Exception as e:
            status[name] = {"status": "error", "reason": f"{type(e).__name__}: {e}"}
    written = append_parquet_rows(settings.news_dir() / "observations.parquet", rows)
    write_dataset_metadata(settings, source_status={"news": status})
    return {"status": status, "rows_written": written}


def collect_social(settings: SentimentIntelligenceSettings) -> Dict[str, Any]:
    settings.ensure_dirs()
    cfg = settings.collectors.get("social", {})
    status: Dict[str, Any] = {}
    rows: List[Dict[str, Any]] = []
    first_seen = utc_now_iso()
    for name, src in (cfg.get("sources") or {}).items():
        if not isinstance(src, dict) or not src.get("enabled", True):
            status[name] = {"status": "disabled"}
            continue
        try:
            if name == "x":
                token = os.environ.get(str(src.get("bearer_token_env", "X_BEARER_TOKEN")), "")
                if not token:
                    status[name] = {"status": "unavailable", "reason": "missing X_BEARER_TOKEN"}
                    continue
                status[name] = {"status": "unavailable", "reason": "X API connector requires configured bearer token search endpoint"}
                continue
            if name == "reddit":
                texts: List[Dict[str, Any]] = []
                for sub in (src.get("subs") or ["Bitcoin"])[:3]:
                    url = f"{str(src.get('base_url','https://www.reddit.com')).rstrip('/')}/r/{sub}/new.json?limit=25"
                    data = _http_get(url).json()
                    for child in (data.get("data", {}).get("children") or []):
                        d = child.get("data", {}) if isinstance(child, dict) else {}
                        text = f"{d.get('title','')}. {d.get('selftext','')}"[:1000]
                        if not text.strip():
                            continue
                        texts.append({"text": text, "created": d.get("created_utc"), "id": d.get("id"), "sub": sub, "score": d.get("score", 0), "num_comments": d.get("num_comments", 0)})
                nlp = score_texts([t["text"] for t in texts], model_name=str(settings.nlp.get("social_model", "cardiffnlp/twitter-roberta-base-sentiment-latest")), use_transformers=bool(settings.nlp.get("use_transformers", True)), batch_size=int(settings.nlp.get("batch_size", 16)), max_chars=int(settings.nlp.get("max_text_chars", 512)))
                for t, score in zip(texts, nlp.to_dict("records")):
                    rows.append({
                        "published_at": _norm_ts(t["created"]),
                        "first_seen_at": first_seen,
                        "collection_at": utc_now_iso(),
                        "processing_at": utc_now_iso(),
                        "source": "reddit",
                        "platform": "reddit",
                        "post_id": t.get("id"),
                        "subreddit": t.get("sub"),
                        "text": t.get("text"),
                        "asset": settings.symbol,
                        "engagement_score": float(t.get("score") or 0),
                        "engagement_comments": float(t.get("num_comments") or 0),
                        "sentiment_label": ("positive" if float(score.get("sentiment_score",0)) > 0.05 else "negative" if float(score.get("sentiment_score",0)) < -0.05 else "neutral"),
                        "sentiment_score": float(score.get("sentiment_score",0)),
                        "prob_negative": float(score.get("negative",0)),
                        "prob_neutral": float(score.get("neutral",0)),
                        "prob_positive": float(score.get("positive",0)),
                        "confidence": float(score.get("confidence",0)),
                        "nlp_model": score.get("model"),
                        "data_version": "sentiment-social-v1",
                    })
                status[name] = {"status": "ok", "items": len(texts)}
            else:
                status[name] = {"status": "unavailable", "reason": "no configured connector"}
        except Exception as e:
            status[name] = {"status": "error", "reason": f"{type(e).__name__}: {e}"}
    written = append_parquet_rows(settings.social_dir() / "observations.parquet", rows)
    write_dataset_metadata(settings, source_status={"social": status})
    return {"status": status, "rows_written": written}


def collect_fear_greed(settings: SentimentIntelligenceSettings) -> Dict[str, Any]:
    settings.ensure_dirs()
    cfg = settings.collectors.get("fear_greed", {})
    status: Dict[str, Any] = {}
    rows: List[Dict[str, Any]] = []
    try:
        url = str(cfg.get("base_url", "https://api.alternative.me/fng/")) + "?" + urlencode({"limit": int(cfg.get("limit", 0)), "format": "json"})
        data = _http_get(url).json()
        first_seen = utc_now_iso()
        for it in data.get("data", []) or []:
            val = int(it.get("value"))
            rows.append({
                "published_at": _norm_ts(int(it.get("timestamp"))),
                "first_seen_at": first_seen,
                "collection_at": utc_now_iso(),
                "processing_at": utc_now_iso(),
                "source": "alternative_me_fng",
                "value": float(val),
                "classification": str(it.get("value_classification", "")),
                "asset": settings.symbol,
                "data_version": "sentiment-fng-v1",
            })
        status["alternative_me_fng"] = {"status": "ok", "items": len(rows)}
    except Exception as e:
        status["alternative_me_fng"] = {"status": "error", "reason": f"{type(e).__name__}: {e}"}
    written = append_parquet_rows(settings.fear_greed_dir() / "observations.parquet", rows)
    write_dataset_metadata(settings, source_status={"fear_greed": status})
    return {"status": status, "rows_written": written}


def _binance_get(settings: SentimentIntelligenceSettings, path: str, params: Dict[str, Any]) -> Any:
    cfg = settings.collectors.get("derivatives", {})
    base = str(cfg.get("rest_base_url", "https://fapi.binance.com")).rstrip("/")
    target = f"{base}{path}?{urlencode({k:v for k,v in params.items() if v is not None})}"
    template = os.environ.get("BINANCE_PROXY_URL_TEMPLATE") or str(cfg.get("proxy_url_template") or "").strip()
    if template:
        url = render_request_url(template, target)
        return _http_get(url, headers={"Origin": "http://localhost"}).json()
    return _http_get(target).json()


def collect_derivatives(settings: SentimentIntelligenceSettings) -> Dict[str, Any]:
    settings.ensure_dirs()
    status: Dict[str, Any] = {}
    rows: List[Dict[str, Any]] = []
    sym = settings.symbol
    now = utc_now_iso()
    for name, path, params in [
        ("premium_index", "/fapi/v1/premiumIndex", {"symbol": sym}),
        ("open_interest", "/fapi/v1/openInterest", {"symbol": sym}),
        ("taker_long_short", "/futures/data/takerlongshortRatio", {"symbol": sym, "period": "5m", "limit": 100}),
        ("global_long_short", "/futures/data/globalLongShortAccountRatio", {"symbol": sym, "period": "5m", "limit": 100}),
        ("top_long_short", "/futures/data/topLongShortAccountRatio", {"symbol": sym, "period": "5m", "limit": 100}),
    ]:
        try:
            data = _binance_get(settings, path, params)
            items = data if isinstance(data, list) else [data]
            for it in items:
                row = dict(it)
                row.update({"event_time": _norm_ts(it.get("timestamp") or it.get("time") or now), "collection_at": now, "processing_at": utc_now_iso(), "source": name, "metric": name, "asset": sym, "data_version": "sentiment-derivatives-v1"})
                rows.append(row)
            status[name] = {"status": "ok", "items": len(items)}
        except Exception as e:
            status[name] = {"status": "error", "reason": f"{type(e).__name__}: {e}"}
    written = append_parquet_rows(settings.derivatives_dir() / "observations.parquet", rows)
    write_dataset_metadata(settings, source_status={"derivatives": status})
    return {"status": status, "rows_written": written}


def collect_all(settings: SentimentIntelligenceSettings) -> Dict[str, Any]:
    return {
        "news": collect_news(settings),
        "social": collect_social(settings),
        "fear_greed": collect_fear_greed(settings),
        "derivatives": collect_derivatives(settings),
    }
