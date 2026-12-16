"""Reporting helpers for market structure intelligence (read-only)."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .evaluation import calibration_table, score_by_group, score_frame, score_with_ci


def overview_table(joined: pd.DataFrame) -> pd.DataFrame:
    if joined is None or joined.empty:
        return pd.DataFrame()
    j = joined.copy()
    j['timestamp'] = pd.to_datetime(j['timestamp'], utc=True, errors='coerce')
    latest = j['timestamp'].max()
    cur = j[j['timestamp'] == latest].copy()
    return cur


def task_summary(joined: pd.DataFrame, n_boot: int = 120) -> pd.DataFrame:
    return score_with_ci(joined, n_boot=n_boot, block=10)


def regime_breakdown(joined: pd.DataFrame) -> pd.DataFrame:
    return score_by_group(joined, 'regime_state')


def volatility_breakdown(joined: pd.DataFrame) -> pd.DataFrame:
    # bucket by trailing rv rank from confidence/notes is not stored; use structure_state as fallback proxy if absent
    col = 'volatility_bucket' if 'volatility_bucket' in joined.columns else 'structure_state'
    out = score_by_group(joined, col)
    if not out.empty:
        out = out.rename(columns={col: 'volatility_bucket'})
    return out


def calibration(joined: pd.DataFrame) -> pd.DataFrame:
    return calibration_table(joined, n_bins=10)


ABLATION_SETS = [
    'price_volume',
    'structure_only',
    'volatility',
    'regime',
    'momentum_trend',
    'full_no_hmm',
    'full_no_ict',
    'full',
]
