#!/usr/bin/env python
"""
make_sample_data.py - generate a SYNTHETIC BTC/USDT 15m OHLCV dataset.

IMPORTANT: this data is **simulated**, not real BTC/USDT history. It exists so the
pipeline, the tests and the dashboard can be exercised without network access and
without shipping proprietary data. Any regime discovered in it is a property of this
generator, not a statement about the real market.

The generator uses an explicit latent regime-switching process, so we do have ground
truth to score the detector against (see ``--with-truth``).

Usage
-----
    python scripts/make_sample_data.py --n 60000 --out data/btcusdt_15m.csv
    python scripts/make_sample_data.py --n 120000 --out data/btcusdt_15m.csv --start 2024-01-01
    python scripts/make_sample_data.py --format parquet --out data/btcusdt_15m.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

TRUE_REGIMES: Dict[str, Dict[str, float]] = {
    # name          drift/bar   vol/bar   vol multiplier  mean vol log-units
    "bull_trend": {"drift": 0.00022, "vol": 0.00135, "vmul": 1.15},
    "bear_trend": {"drift": -0.00026, "vol": 0.00175, "vmul": 1.35},
    "range": {"drift": 0.00000, "vol": 0.00075, "vmul": 0.80},
    "high_vol": {"drift": 0.00005, "vol": 0.00420, "vmul": 2.10},
}

# Transition matrix of the latent process (rows sum to 1).
TRANSITION = np.array([
    [0.9960, 0.0012, 0.0016, 0.0012],   # bull
    [0.0010, 0.9955, 0.0022, 0.0013],   # bear
    [0.0022, 0.0020, 0.9943, 0.0015],   # range
    [0.0030, 0.0030, 0.0040, 0.9900],   # high vol
])


def simulate_regimes(n: int, seed: int = 42) -> np.ndarray:
    """Markov chain over the four latent regimes."""
    rng = np.random.default_rng(seed)
    states = np.zeros(n, dtype="int64")
    current = 2  # start in the range regime
    cumulative = TRANSITION.cumsum(axis=1)
    for t in range(n):
        states[t] = current
        current = int(np.searchsorted(cumulative[current], rng.random()))
    return states


def simulate_prices(
    n: int,
    states: np.ndarray,
    start_price: float = 42000.0,
    seed: int = 42,
) -> Tuple[np.Series, np.ndarray]:
    rng = np.random.default_rng(seed + 1)
    sub_steps = 4  # intra-bar simulation resolution
    drift = np.array([TRUE_REGIMES[k]["drift"] for k in TRUE_REGIMES])
    vol = np.array([TRUE_REGIMES[k]["vol"] for k in TRUE_REGIMES])

    bar_drift = drift[states]
    bar_vol = vol[states]
    # Volatility clustering: an AR(1) multiplier on top of the regime vol.
    cluster = np.ones(n)
    shocks = rng.standard_normal(n)
    for t in range(1, n):
        cluster[t] = 0.985 * cluster[t - 1] + 0.015 * shocks[t]
    cluster = np.clip(cluster, 0.55, 2.6)
    bar_vol = bar_vol * cluster

    log_prices = np.log(start_price)
    opens = np.empty(n)
    highs = np.empty(n)
    lows = np.empty(n)
    closes = np.empty(n)

    for t in range(n):
        opens[t] = log_prices
        step_vol = bar_vol[t] / np.sqrt(sub_steps)
        path = log_prices + bar_drift[t] / sub_steps + step_vol * rng.standard_normal(sub_steps).cumsum()
        closes[t] = path[-1]
        highs[t] = max(log_prices, path.max()) + abs(rng.standard_normal()) * step_vol * 0.35
        lows[t] = min(log_prices, path.min()) - abs(rng.standard_normal()) * step_vol * 0.35
        log_prices = closes[t]

    return (
        pd.Series(np.exp(closes), name="close"),
        np.vstack([np.exp(opens), np.exp(highs), np.exp(lows), np.exp(closes)]),
    )


def simulate_volume(n: int, states: np.ndarray, bar_vol: np.ndarray, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed + 2)
    vmul = np.array([TRUE_REGIMES[k]["vmul"] for k in TRUE_REGIMES])
    base = 320.0 * vmul[states] * (bar_vol / 0.0013) ** 0.6
    noise = rng.lognormal(mean=0.0, sigma=0.42, size=n)
    return np.clip(base * noise, 0.5, None)


def main() -> int:
    p = argparse.ArgumentParser(description="Generate a synthetic BTC/USDT 15m dataset.")
    p.add_argument("--n", type=int, default=60000, help="number of candles")
    p.add_argument("--out", default="data/btcusdt_15m.csv", help="output path (.csv or .parquet)")
    p.add_argument("--format", default=None, choices=["csv", "parquet"])
    p.add_argument("--start", default="2024-01-01", help="first timestamp (ISO)")
    p.add_argument("--price", type=float, default=42000.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tz", default="UTC")
    p.add_argument("--drop", type=float, default=0.0004,
                   help="fraction of candles removed to create realistic gaps")
    p.add_argument("--duplicate", action="store_true", help="inject one duplicated timestamp")
    p.add_argument("--with-truth", action="store_true",
                   help="also write data/btcusdt_15m_truth.csv with the latent states")
    p.add_argument("--naive-timestamps", action="store_true",
                   help="write naive timestamps (no timezone) to exercise the loader")
    args = p.parse_args()

    states = simulate_regimes(args.n, args.seed)
    close, ohlc = simulate_prices(args.n, states, args.price, args.seed)
    bar_vol = np.array([TRUE_REGIMES[k]["vol"] for k in TRUE_REGIMES])[states]
    volume = simulate_volume(args.n, states, bar_vol, args.seed)

    index = pd.date_range(args.start, periods=args.n, freq="15min", tz=args.tz)
    frame = pd.DataFrame(
        {"open": ohlc[0], "high": ohlc[1], "low": ohlc[2], "close": ohlc[3], "volume": volume},
        index=index,
    )
    frame.index.name = "timestamp"
    # Guarantee strict OHLC consistency after rounding.
    frame = frame.round(2)
    frame["high"] = frame[["open", "high", "close"]].max(axis=1)
    frame["low"] = frame[["open", "low", "close"]].min(axis=1)
    frame["high"] = frame["high"].clip(lower=frame["low"])

    truth = pd.DataFrame(
        {"timestamp": index, "true_regime": [list(TRUE_REGIMES)[s] for s in states]},
    )

    if args.drop > 0:
        rng = np.random.default_rng(args.seed + 7)
        mask = rng.random(len(frame)) > args.drop
        frame = frame.loc[mask]
        truth = truth.loc[np.asarray(mask)]

    if args.duplicate and len(frame) > 10:
        frame = pd.concat([frame, frame.iloc[[len(frame) // 2]]]).sort_index()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    export = frame.copy()
    if args.naive_timestamps:
        export.index = export.index.tz_localize(None)
    fmt = args.format or out.suffix.lstrip(".").lower()
    if fmt == "parquet":
        export.to_parquet(out, index=True)
    else:
        export.to_csv(out, index=True)
    if args.with_truth:
        truth.to_csv(out.with_name(out.stem + "_truth.csv"), index=False)

    print(f"wrote {out}  rows={len(export):,}  "
          f"range={export.index[0]} -> {export.index[-1]}")
    print(f"price range: {export['close'].min():,.2f} - {export['close'].max():,.2f}")
    print("NOTE: SYNTHETIC DATA - not real BTC/USDT history.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
