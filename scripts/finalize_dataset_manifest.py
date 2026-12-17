#!/usr/bin/env python3
"""Verify that the committed manifest matches the final Parquet bytes.

This is a final workflow gate. The manifest version is deterministic and derived from
the dataset itself, so there is no commit-SHA circular dependency and no amend step.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.dataset_manifest import (  # noqa: E402
    read_manifest,
    sha256_file,
)


def main() -> None:
    manifest = read_manifest()
    if manifest is None:
        raise SystemExit("data/dataset_manifest.json is missing or unreadable")

    parquet = PROJECT_ROOT / manifest["file"]
    if not parquet.exists():
        raise SystemExit(f"Dataset file named by manifest is missing: {parquet}")

    actual = sha256_file(parquet)
    expected = manifest.get("sha256")
    if expected != actual:
        raise SystemExit(
            f"Manifest checksum does not match {parquet}: expected {expected}, got {actual}"
        )

    rows = int(manifest.get("rows", 0))
    if rows <= 0:
        raise SystemExit("Manifest row count is missing or zero")
    if not manifest.get("latest_candle"):
        raise SystemExit("Manifest latest_candle is missing")

    print(f"Manifest verified: {manifest['file']}")
    print(f"  version: {manifest.get('version')}")
    print(f"  sha256:  {actual}")
    print(f"  rows:    {rows}")
    print(f"  latest:  {manifest.get('latest_candle')}")


if __name__ == "__main__":
    main()
