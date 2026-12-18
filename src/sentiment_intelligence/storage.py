"""Storage helpers for sentiment intelligence. Real collected data only."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from .config import SentimentIntelligenceSettings


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _atomic_write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, default=str, sort_keys=False))


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def append_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    ensure_dir(path.parent)
    n = 0
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, default=str, separators=(",", ":")) + "\n")
            n += 1
    return n


def append_parquet_rows(path: Path, rows: List[Dict[str, Any]]) -> int:
    if not rows:
        return 0
    ensure_dir(path.parent)
    df = pd.DataFrame(rows)
    if path.exists() and path.is_dir():
        target = path / f"part_{int(datetime.now(timezone.utc).timestamp()*1000)}_{os.getpid()}.parquet"
    else:
        target = path
    if target.exists() and target.is_file():
        target = target.with_name(target.stem + f"_{int(datetime.now(timezone.utc).timestamp()*1000)}" + target.suffix)
    df.to_parquet(target, index=False)
    return len(df)


def load_parquet_dataset(path: Path, columns: Optional[List[str]] = None) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=columns or [])
    try:
        if path.is_dir():
            files = sorted(path.rglob("*.parquet"))
            if not files:
                return pd.DataFrame(columns=columns or [])
            frames = [pd.read_parquet(f, columns=columns) for f in files[-500:]]
            out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns or [])
        else:
            out = pd.read_parquet(path, columns=columns)
        if columns:
            for c in columns:
                if c not in out.columns:
                    out[c] = pd.NA
            out = out[columns]
        return out
    except Exception:
        return pd.DataFrame(columns=columns or [])


def dataset_coverage(path: Path, ts_col: str) -> Dict[str, Any]:
    df = load_parquet_dataset(path, columns=[ts_col]) if path.exists() else pd.DataFrame()
    info: Dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
        "rows": int(len(df)),
        "first_timestamp": None,
        "last_timestamp": None,
    }
    if not df.empty and ts_col in df.columns:
        ts = pd.to_datetime(df[ts_col], utc=True, errors="coerce").dropna()
        if not ts.empty:
            info["first_timestamp"] = ts.min().isoformat()
            info["last_timestamp"] = ts.max().isoformat()
            info["rows"] = int(len(ts))
    return info


def write_dataset_metadata(settings: SentimentIntelligenceSettings, *, source_status: Optional[Dict[str, Any]] = None, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    settings.ensure_dirs()
    datasets = {}
    for name, path, ts_col in [
        ("news_observations", settings.news_dir(), "published_at"),
        ("social_observations", settings.social_dir(), "published_at"),
        ("fear_greed_observations", settings.fear_greed_dir(), "published_at"),
        ("derivatives_positioning", settings.derivatives_dir(), "event_time"),
        ("aggregated_sentiment_features", settings.features_dir(), "feature_time"),
    ]:
        cov = dataset_coverage(path, ts_col=ts_col)
        listing = []
        if path.exists():
            for p in sorted(path.rglob("*.parquet"))[-200:]:
                try:
                    st = p.stat()
                    listing.append(f"{p.relative_to(path)}:{st.st_size}:{st.st_mtime_ns}")
                except Exception:
                    continue
        cov["sha256"] = hashlib.sha256("\n".join(listing).encode("utf-8")).hexdigest()
        cov["dataset_name"] = name
        datasets[name] = cov

    payload = {
        "generated_at": utc_now_iso(),
        "symbol": settings.symbol,
        "timeframe": settings.timeframe,
        "storage_root": str(settings.storage_root()),
        "datasets": datasets,
        "source_status": source_status or {},
        "notes": [
            "Real collected/permitted data only. No synthetic/fabricated observations.",
            "Historical replay uses publication/first_seen timestamps, not collection time.",
            "Missing sources remain unavailable; missing data is not imputed as neutral sentiment.",
        ],
    }
    if extra:
        payload.update(extra)
    # Merge collector status rather than replacing it: each collector writes its
    # own section, and the UI must keep seeing the full source-coverage picture.
    previous = read_json(settings.coverage_path(), default={}) or {}
    merged_status = dict(previous.get("source_status", {}) or {})
    for section, detail in (source_status or {}).items():
        merged_status[section] = detail
    payload["source_status"] = merged_status
    atomic_write_json(settings.metadata_path(), payload)
    atomic_write_json(settings.coverage_path(), {
        "generated_at": payload["generated_at"],
        "datasets": datasets,
        "source_status": merged_status,
    })
    return payload
