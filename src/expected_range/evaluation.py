"""Out-of-sample validation metrics for expected high-low intervals.

Coverage is reported for the upper extreme, the lower extreme, and the joint
range.  The joint rate is the one that must be compared with the configured
confidence level; the two one-sided rates are diagnostics, not substitutes.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from .config import ExpectedRangeSettings


def _as_bool(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return frame[column].fillna(False).astype(bool)


def _mean(frame: pd.DataFrame, column: str) -> float:
    if column not in frame.columns:
        return float("nan")
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    return float(values.mean()) if len(values) else float("nan")


def validation_metrics(
    joined: pd.DataFrame,
    settings: ExpectedRangeSettings,
    *,
    coverage: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute PICP, MPIW, coverage deviation and interval score."""
    target = float(settings.target_coverage if coverage is None else coverage)
    frame = joined.copy()
    # An immature forecast is not a miss.  It has no realised high/low yet and must
    # never be counted as a coverage failure in any validation metric.
    if "joint_hit" in frame.columns:
        frame = frame.loc[frame["joint_hit"].notna()].copy()
    if frame.empty:
        return {
            "n": 0,
            "status": "insufficient",
            "target_coverage": target,
            "picp_joint": float("nan"),
            "picp_upper": float("nan"),
            "picp_lower": float("nan"),
            "mpiw_log": float("nan"),
            "mpiw_pct": float("nan"),
            "coverage_deviation": float("nan"),
            "mean_interval_score": float("nan"),
        }
    joint = _as_bool(frame, "joint_hit")
    upper = _as_bool(frame, "upper_hit")
    lower = _as_bool(frame, "lower_hit")
    picp_joint = float(joint.mean())
    width_log = pd.to_numeric(frame.get("upper_log"), errors="coerce") - pd.to_numeric(
        frame.get("lower_log"), errors="coerce"
    )
    width_pct = pd.to_numeric(frame.get("range_width_pct"), errors="coerce")
    out = {
        "n": int(len(frame)),
        "status": (
            "validated"
            if len(frame) >= int(settings.evaluation["min_samples"])
            else "insufficient"
        ),
        "target_coverage": target,
        "picp_joint": picp_joint,
        "picp_upper": float(upper.mean()),
        "picp_lower": float(lower.mean()),
        "mpiw_log": float(width_log.replace([np.inf, -np.inf], np.nan).mean()),
        "mpiw_pct": float(width_pct.replace([np.inf, -np.inf], np.nan).mean()),
        "coverage_deviation": picp_joint - target,
        "mean_interval_score": _mean(frame, "interval_score"),
        "n_calibrated": int(_as_bool(frame, "calibrated").sum()),
    }
    calibrated = frame.loc[_as_bool(frame, "calibrated")]
    if not calibrated.empty:
        out["picp_joint_calibrated"] = float(_as_bool(calibrated, "joint_hit").mean())
        out["n_calibrated"] = int(len(calibrated))
    else:
        out["picp_joint_calibrated"] = float("nan")
    return out


def _group_table(
    joined: pd.DataFrame, column: str, settings: ExpectedRangeSettings
) -> pd.DataFrame:
    if joined.empty or column not in joined.columns:
        return pd.DataFrame()
    frame = joined.copy()
    frame[column] = frame[column].fillna("UNKNOWN").astype(str)
    rows = []
    for value, group in frame.groupby(column, sort=True):
        metrics = validation_metrics(group, settings)
        metrics[column] = value
        rows.append(metrics)
    columns = [column, "n", "status", "picp_joint", "picp_upper", "picp_lower", "mpiw_pct", "coverage_deviation", "mean_interval_score"]
    return pd.DataFrame(rows).loc[:, [c for c in columns if c in pd.DataFrame(rows).columns]]


def coverage_by_regime(joined: pd.DataFrame, settings: ExpectedRangeSettings) -> pd.DataFrame:
    return _group_table(joined, "market_regime", settings)


def coverage_by_volatility_regime(
    joined: pd.DataFrame, settings: ExpectedRangeSettings
) -> pd.DataFrame:
    return _group_table(joined, "vol_regime", settings)


def coverage_by_horizon(joined: pd.DataFrame, settings: ExpectedRangeSettings) -> pd.DataFrame:
    return _group_table(joined, "horizon_label", settings)


def candidate_comparison(
    joined: pd.DataFrame, settings: ExpectedRangeSettings
) -> pd.DataFrame:
    if joined.empty or "selected_method" not in joined.columns:
        return pd.DataFrame()
    frame = joined.copy()
    rows = []
    for method, group in frame.groupby("selected_method", dropna=False):
        metrics = validation_metrics(group, settings)
        metrics["selected_method"] = str(method)
        rows.append(metrics)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).loc[
        :,
        [
            "selected_method",
            "n",
            "picp_joint",
            "coverage_deviation",
            "mpiw_pct",
            "mean_interval_score",
        ],
    ]


def build_validation_bundle(
    joined: pd.DataFrame, settings: ExpectedRangeSettings
) -> Dict[str, Any]:
    return {
        "summary": validation_metrics(joined, settings),
        "by_regime": coverage_by_regime(joined, settings),
        "by_vol_regime": coverage_by_volatility_regime(joined, settings),
        "by_horizon": coverage_by_horizon(joined, settings),
        "by_method": candidate_comparison(joined, settings),
    }
