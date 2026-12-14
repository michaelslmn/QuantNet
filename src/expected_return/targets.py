"""Forward-return targets for the expected-return engine.

A target at origin ``t`` for horizon ``h`` is ``ln(C[t+h] / C[t])``.  It exists
only when bar ``t+h`` has closed, so rows without a fully matured future are
``NaN`` and never enter training or scoring.  Nothing in this module is used as
a feature; ``features.py`` reads trailing windows only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import pandas as pd

from .config import ExpectedReturnSettings

DIRECTION_CLASSES: tuple[str, ...] = ("DOWN", "NEUTRAL", "UP")


def forward_log_return(close: pd.Series, horizon: int) -> pd.Series:
    """``ln(C[t+h] / C[t])``, NaN when the future bar does not exist."""
    horizon = int(horizon)
    log_close = np.log(close.astype("float64").where(close > 0))
    out = log_close.shift(-horizon) - log_close
    out.name = f"target_log_return_{horizon}"
    return out.replace([np.inf, -np.inf], np.nan)


def log_to_simple(values: pd.Series | np.ndarray) -> Any:
    """Convert log returns to simple returns: ``exp(x) - 1``."""
    return np.exp(values) - 1.0


def direction_labels(
    log_returns: pd.Series, neutral_band: float = 0.0
) -> pd.Series:
    """``UP`` / ``DOWN`` / ``NEUTRAL`` from a forward log return."""
    band = float(neutral_band)
    out = pd.Series(pd.NA, index=log_returns.index, dtype="object")
    out.loc[log_returns > band] = "UP"
    out.loc[log_returns < -band] = "DOWN"
    out.loc[log_returns.abs() <= band] = "NEUTRAL"
    out.loc[log_returns.isna()] = pd.NA
    return out


@dataclass
class TargetFrame:
    horizon: int
    frame: pd.DataFrame

    @property
    def columns(self) -> list[str]:
        return list(self.frame.columns)


def build_target_frame(close: pd.Series, settings: ExpectedReturnSettings) -> Dict[int, TargetFrame]:
    """One target frame per horizon, aligned to the candle index.

    Columns
    -------
    ``target_log_return``
        Forward log return.
    ``target_simple_return``
        ``exp(target_log_return) - 1``.
    ``target_direction``
        UP / DOWN / NEUTRAL using ``targets.direction_neutral_bps``.
    ``target_end_index``
        Positional index of ``t + h``, or -1 when the future does not exist.
    ``mature``
        True only when ``t + h`` exists.
    """
    close = close.astype("float64")
    n = len(close)
    band = float(settings.targets.get("direction_neutral_bps", 5.0)) / 10_000.0
    out: Dict[int, TargetFrame] = {}
    for horizon in settings.horizons:
        h = int(horizon.bars)
        log_ret = forward_log_return(close, h)
        simple = log_to_simple(log_ret)
        direction = direction_labels(log_ret, band)
        end_index = np.arange(n, dtype="int64") + h
        mature = end_index < n
        end_index = np.where(mature, end_index, -1)
        frame = pd.DataFrame(
            {
                "target_log_return": log_ret.to_numpy(dtype="float64"),
                "target_simple_return": np.asarray(simple, dtype="float64"),
                "target_direction": direction.astype("object").to_numpy(),
                "target_end_index": end_index,
                "mature": mature,
            },
            index=close.index,
        )
        out[h] = TargetFrame(horizon=h, frame=frame)
    return out
