#!/usr/bin/env python3
"""Fill the manifest's ``version`` with the dataset commit SHA.

The workflow first commits the validated Parquet file and a placeholder manifest, reads
the resulting commit SHA, writes it here, then amends that same commit. The final commit
therefore contains both files together, and ``version`` identifies the dataset commit
that produced them.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.dataset_manifest import (  # noqa: E402
    ROOT,
    is_commit_sha,
    read_manifest,
    sha256_file,
    write_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True, help="Dataset commit SHA (40 hex chars)")
    args = parser.parse_args()
    version = args.version.strip().lower()
    if not is_commit_sha(version):
        raise SystemExit(f"--version must be a 40-character Git commit SHA, got {args.version!r}")

    manifest = read_manifest()
    if manifest is None:
        raise SystemExit("data/dataset_manifest.json is missing or unreadable")
    parquet = ROOT / manifest["file"]
    actual = sha256_file(parquet)
    if manifest.get("sha256") != actual:
        raise SystemExit(
            f"Manifest checksum does not match {parquet}: expected {manifest.get('sha256')}, got {actual}"
        )

    manifest["version"] = version
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    write_manifest(manifest)
    print(f"Manifest version set to dataset commit {version}")
    print(f"Manifest SHA256 verified against {manifest['file']}: {actual}")


if __name__ == "__main__":
    main()
