#!/usr/bin/env python3
"""Append a latest-candle volatility forecast to the durable ledger.

The Streamlit page is read-only and fast: it renders whatever is in
``outputs/volatility_forecast/ledger.parquet``.  Streamlit Cloud's container
filesystem is ephemeral and resets on every hourly redeploy, so the hourly
GitHub Actions workflow runs this script and commits the ledger back to the
repository.  That keeps the cloud page populated without fitting models while
the page opens.

The script is idempotent for an hour: if the ledger already has a forecast at
the newest closed candle it does nothing unless ``--force`` is passed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data_loader import load_ohlcv  # noqa: E402
from src.volatility.config import settings_from_config  # noqa: E402
from src.volatility.ledger import load_forecasts  # noqa: E402
from src.volatility.registry import available_models  # noqa: E402
from src.volatility.walk_forward import forecast_latest  # noqa: E402


def _latest_origin(path: Path):
    if not path.exists():
        return None
    try:
        frame = load_forecasts(path)
    except Exception:
        return None
    if frame is None or frame.empty or "origin_timestamp" not in frame.columns:
        return None
    origins = frame["origin_timestamp"].dropna()
    return origins.max() if not origins.empty else None


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/sincestart.parquet", help="OHLCV parquet/CSV path")
    parser.add_argument("--config", default=None, help="Config YAML path (default config/default.yaml)")
    parser.add_argument(
        "--window-bars",
        type=int,
        default=None,
        help="Trailing bars used for the fit (default runtime.auto_refresh_window_bars)",
    )
    parser.add_argument("--models", nargs="*", default=None, help="Optional model id subset")
    parser.add_argument("--force", action="store_true", help="Append even if the latest origin is already stored")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    settings = settings_from_config(cfg)
    frame, _report = load_ohlcv(args.data, cfg)
    if frame is None or frame.empty:
        raise SystemExit("no OHLCV rows available")

    data_end = frame.index[-1]
    existing_latest = _latest_origin(settings.ledger_path())
    if (
        not args.force
        and existing_latest is not None
        and existing_latest >= data_end
    ):
        print(
            json.dumps(
                {
                    "status": "skipped",
                    "reason": "latest_origin_already_forecast",
                    "data_end": str(data_end),
                    "latest_origin": str(existing_latest),
                },
                default=str,
            )
        )
        return 0

    window = int(args.window_bars or getattr(settings, "auto_refresh_window_bars", 15000) or 0)
    fit_frame = frame.tail(window) if window > 0 and len(frame) > window else frame
    models = list(args.models) if args.models else list(available_models(settings))
    result = forecast_latest(
        fit_frame,
        settings=settings,
        cfg=cfg,
        model_ids=models,
        write_ledger=True,
    )
    print(
        json.dumps(
            {
                "status": "written",
                "data_end": str(data_end),
                "window_bars": int(len(fit_frame)),
                "n_forecasts": int(len(result.forecasts)),
                "n_failures": int(len(result.failures)) if result.failures is not None else 0,
                "experiment_id": result.metadata.get("experiment_id"),
                "ledger_write": result.metadata.get("ledger_write"),
            },
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
