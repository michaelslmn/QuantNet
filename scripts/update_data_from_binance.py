#!/usr/bin/env python3
"""Update the bundled BTCUSDT 15m futures file from the Binance REST API.

This is used by GitHub Actions (and can also be run by hand). GitHub-hosted runners
are outside the region that blocks Binance for Streamlit Cloud, so no proxy is needed
by default. Optional proxy secrets are still honoured if a runner is ever relocated.

Only the tail is re-fetched: ``QUANTNET_LOOKBACK_DAYS`` (default 2) controls the
overlap. Any bar that was saved while still forming is therefore corrected on the
next run, and the still-forming bar itself is never written.

The downloader writes to a temporary copy. The candidate is validated *before* it is
allowed to replace the committed Parquet file, so a failed download or a corrupt file
can never destroy the last known good dataset. Once validated, the file is promoted
atomically and a dataset manifest describing the exact final bytes is generated.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dataset_manifest import (  # noqa: E402
    DEFAULT_DATA_FILE,
    MANIFEST_PATH,
    PENDING_VERSION,
    DatasetValidationError,
    build_manifest,
    manifest_is_current,
    read_manifest,
    sha256_file,
    validate_dataset,
    write_manifest,
)
from src.market_data import (  # noqa: E402
    BinanceKlinesClient,
    BinanceVisionClient,
    GeoBlockedError,
    update_local_file,
)


def _row_count(path: Path) -> int:
    """Read only Parquet metadata, so a corrupt data page cannot break the count."""
    if not path.exists():
        return 0
    try:
        return int(pq.read_metadata(path).num_rows)
    except Exception:  # pragma: no cover - defensive against a damaged prior file
        return 0


def _provenance_sidebar(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".meta.json")


def main() -> None:
    symbol = os.getenv("BINANCE_SYMBOL", "BTCUSDT").strip().upper()
    interval = os.getenv("BINANCE_INTERVAL", "15m").strip()
    target = ROOT / os.getenv("QUANTNET_DATA_FILE", DEFAULT_DATA_FILE)
    lookback_days = int(os.getenv("QUANTNET_LOOKBACK_DAYS", "2"))

    base_url = os.getenv("BINANCE_FUTURES_BASE_URL", "").strip() or None
    url_template = os.getenv("BINANCE_PROXY_URL_TEMPLATE", "").strip() or None
    if url_template and "{url" not in url_template:
        raise SystemExit(
            "BINANCE_PROXY_URL_TEMPLATE must contain {url} or {urlencoded}"
        )
    if url_template:
        relay_host = urlsplit(url_template.split("{", 1)[0]).netloc or "configured relay"
        print(f"Proxy relay configured: {relay_host}")
    else:
        print("Proxy relay configured: no")

    client = BinanceKlinesClient(
        symbol=symbol,
        interval=interval,
        market="futures",
        base_url=base_url,
        url_template=url_template,
        min_interval_s=0.25,
    )

    manifest_path = ROOT / MANIFEST_PATH
    target_meta = _provenance_sidebar(target)
    candidate = target.with_name(f".{target.stem}.update.tmp{target.suffix}")
    candidate_meta = _provenance_sidebar(candidate)
    backup = target.with_name(f".{target.stem}.update.backup{target.suffix}")
    backup_meta = _provenance_sidebar(backup)

    for temporary in (candidate, candidate_meta, backup, backup_meta):
        temporary.unlink(missing_ok=True)

    previous_rows = _row_count(target)
    if target.exists():
        shutil.copy2(target, candidate)
        if target_meta.exists():
            shutil.copy2(target_meta, candidate_meta)

    def prepare_candidate() -> None:
        """Start each download attempt from the last known good bytes."""
        candidate.unlink(missing_ok=True)
        candidate_meta.unlink(missing_ok=True)
        if target.exists():
            shutil.copy2(target, candidate)
            if target_meta.exists():
                shutil.copy2(target_meta, candidate_meta)

    promoted = False
    try:
        try:
            result = update_local_file(
                client,
                candidate,
                lookback_days=lookback_days,
                limit=1000,
                drop_incomplete=True,
            )
            source_used = "Binance REST API"
        except GeoBlockedError as exc:
            # GitHub-hosted runners can themselves be geo-blocked. The project's
            # existing Vision archive fallback is served from CloudFront and works
            # without a proxy; it publishes a UTC day only after that day closes.
            print(f"Binance REST API geo-blocked: {exc}", file=sys.stderr)
            print(
                "Falling back to Binance Vision archive (latest published complete day).",
                file=sys.stderr,
            )
            prepare_candidate()
            vision = BinanceVisionClient(
                symbol=symbol,
                interval=interval,
                market="futures",
                min_interval_s=0.25,
            )
            result = update_local_file(
                vision,
                candidate,
                lookback_days=lookback_days,
                limit=1000,
                drop_incomplete=True,
            )
            source_used = "Binance Vision archive"
        print(f"Data source used: {source_used}")
        print(result.summary())
        downloaded = int(result.rows_written) + int(getattr(result, "duplicates_removed", 0))
        print(f"Downloaded candle count: {downloaded:,}")
        print(f"Duplicate count removed: {int(getattr(result, 'duplicates_removed', 0)):,}")
        if result.last is not None:
            print(f"Latest complete candle: {result.last:%Y-%m-%d %H:%M:%S} UTC")

        # Validate the candidate *before* the committed file is touched.
        candidate_stats = validate_dataset(candidate, interval)
        print(
            f"Parquet validation result: passed "
            f"({candidate_stats['rows']:,} rows, {len(candidate_stats['columns'])} columns, "
            f"magic bytes PAR1/PAR1, PyArrow readable)"
        )
        if previous_rows > 0 and candidate_stats["rows"] < previous_rows:
            raise DatasetValidationError(
                f"Candidate dataset shrank unexpectedly ({candidate_stats['rows']:,} < {previous_rows:,}); "
                "refusing to replace the previous valid dataset."
            )
        if candidate_stats["rows"] <= 0:
            raise DatasetValidationError("Candidate dataset is empty.")

        if result.rows_written > 0:
            if target.exists():
                shutil.copy2(target, backup)
                if target_meta.exists():
                    shutil.copy2(target_meta, backup_meta)
            os.replace(candidate, target)
            if candidate_meta.exists():
                os.replace(candidate_meta, target_meta)
            promoted = True
            print("Validated candidate promoted to data/sincestart.parquet atomically.")
        else:
            print("No new complete candles; previous dataset preserved.")

        # Describe the final on-disk bytes, not the in-memory frame.
        final_stats = validate_dataset(target, interval)
        checksum = sha256_file(target)
        gaps = final_stats["gap_count"]
        gap_note = (
            f"largest {final_stats['largest_gap']}, first at {final_stats['first_gap_at']}"
            if gaps
            else "none"
        )
        print(f"Previous dataset row count: {previous_rows:,}")
        print(f"Updated dataset row count: {final_stats['rows']:,}")
        print(f"Latest complete candle timestamp: {final_stats['last']}")
        print(f"Missing candle/gap count: {gaps:,} ({gap_note})")
        print(f"SHA256 checksum: {checksum}")

        manifest = build_manifest(target, final_stats, symbol=symbol, timeframe=interval)
        current = manifest_is_current(read_manifest(manifest_path), manifest)
        if promoted or not current:
            write_manifest(manifest, manifest_path)
            print(f"Dataset manifest written to {MANIFEST_PATH}.")
        else:
            print("Dataset manifest already current; nothing to write.")
        if not result.rows_written:
            print("No new complete candles; nothing to commit.")
    except Exception as exc:
        if promoted:
            # The final read-back failed: restore the exact previous bytes.
            if backup.exists():
                os.replace(backup, target)
            if backup_meta.exists():
                os.replace(backup_meta, target_meta)
        print(f"Update failed: {exc}", file=sys.stderr)
        print(
            "Last known good dataset preserved; no manifest generated or changed.",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    finally:
        for temporary in (candidate, candidate_meta, backup, backup_meta):
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
