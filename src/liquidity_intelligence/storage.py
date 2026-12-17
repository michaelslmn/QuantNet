"""Storage/layout helpers for liquidity intelligence datasets.

High-frequency market data is stored separately from the canonical OHLCV parquet.
No historical order-book data is fabricated.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from .config import LiquidityIntelligenceSettings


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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def append_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    ensure_dir(path.parent)
    n = 0
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, default=str, separators=(",", ":")) + "\n")
            n += 1
    return n


def read_jsonl(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
            if limit is not None and len(out) >= limit:
                break
    return out


def partition_path(root: Path, ts: pd.Timestamp, prefix: str, ext: str = ".parquet") -> Path:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return root / f"date={t.strftime('%Y-%m-%d')}" / f"{prefix}_{t.strftime('%Y%m%dT%H%M%S')}_{os.getpid()}{ext}"


def append_parquet_rows(path: Path, rows: List[Dict[str, Any]]) -> int:
    if not rows:
        return 0
    ensure_dir(path.parent)
    df = pd.DataFrame(rows)
    # Write as a new partition file for append-only/high-frequency safety.
    if path.suffix.lower() == ".parquet" and path.exists() and path.is_dir():
        target = path / f"part_{int(datetime.now(timezone.utc).timestamp()*1000)}_{os.getpid()}.parquet"
    else:
        target = path
    if target.exists() and target.is_file():
        # Never mutate an existing partition; create a sibling.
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


def dataset_coverage(path: Path, ts_col: str = "event_time") -> Dict[str, Any]:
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


def write_dataset_metadata(settings: LiquidityIntelligenceSettings, *, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    settings.ensure_dirs()
    datasets = {}
    for name, path, ts_col in [
        ("order_book_snapshots", settings.snapshots_dir(), "event_time"),
        ("order_book_updates", settings.depth_updates_dir(), "event_time"),
        ("aggregate_trades", settings.trades_dir(), "event_time"),
        ("liquidation_events", settings.liquidations_dir(), "event_time"),
        ("derived_microstructure_features", settings.derived_dir(), "feature_time"),
    ]:
        cov = dataset_coverage(path, ts_col=ts_col)
        # checksum over latest file listing metadata (cheap, stable enough for metadata manifest)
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
        cov["instrument"] = settings.symbol
        cov["exchange"] = settings.exchange
        cov["data_type"] = name
        datasets[name] = cov

    payload = {
        "generated_at": utc_now_iso(),
        "symbol": settings.symbol,
        "exchange": settings.exchange,
        "collection_version": 1,
        "storage_root": str(settings.storage_root()),
        "datasets": datasets,
        "notes": [
            "High-frequency data is stored separately from data/sincestart.parquet.",
            "No historical order-book data is fabricated from OHLCV candles.",
            "Historical depth coverage exists only for periods actually collected by this module.",
        ],
    }
    if extra:
        payload.update(extra)
    atomic_write_json(settings.metadata_path(), payload)
    atomic_write_json(settings.coverage_path(), {"generated_at": payload["generated_at"], "datasets": datasets})
    return payload
