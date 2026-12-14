"""Evaluation for forward-return forecasts.

Every metric is computed on joined prediction/outcome rows, so a forecast is
scored only against the return that actually occurred after it.  Unmatured rows
carry no outcome and are excluded rather than imputed.

Definitions
-----------
``mae`` / ``rmse``
    Error in log-return units.  Multiply by 100 for percentage points.
``mae_skill`` / ``rmse_skill``
    ``1 - model_loss / zero_baseline_loss``.  Positive means the model beats the
    zero-return baseline on the paired rows.
``hit_rate``
    Share of forecasts whose predicted and realised directions agree, using the
    configured neutral band.
``coverage``
    Share of realised returns inside the forecast interval.
``pinball``
    Mean quantile (pinball) loss over the provided quantile heads.
``economic``
    A research-only long/short simulation that charges the configured fee and
    slippage on every position change.  It is never a live-trading signal.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..volatility.evaluation import circular_block_bootstrap
from .config import ExpectedReturnSettings

EPS = 1e-12


def _clean_pair(actual: Any, predicted: Any) -> Tuple[np.ndarray, np.ndarray]:
    y = pd.to_numeric(pd.Series(actual), errors="coerce").to_numpy(dtype="float64")
    f = pd.to_numeric(pd.Series(predicted), errors="coerce").to_numpy(dtype="float64")
    mask = np.isfinite(y) & np.isfinite(f)
    return y[mask], f[mask]


def _pearson(y: np.ndarray, f: np.ndarray) -> float:
    if y.size < 3 or np.std(y) <= EPS or np.std(f) <= EPS:
        return float("nan")
    return float(np.corrcoef(y, f)[0, 1])


def _spearman(y: np.ndarray, f: np.ndarray) -> float:
    if y.size < 3:
        return float("nan")
    ry = pd.Series(y).rank().to_numpy(dtype="float64")
    rf = pd.Series(f).rank().to_numpy(dtype="float64")
    return _pearson(ry, rf)


def regression_metrics(
    actual: Any,
    predicted: Any,
    *,
    neutral_band: float = 0.0,
    baseline: Optional[Any] = None,
) -> Dict[str, Any]:
    """Regression and directional metrics with explicit sample counts."""
    y, f = _clean_pair(actual, predicted)
    out: Dict[str, Any] = {
        "n": int(y.size),
        "mae": float("nan"),
        "rmse": float("nan"),
        "r2": float("nan"),
        "bias": float("nan"),
        "pearson": float("nan"),
        "spearman": float("nan"),
        "hit_rate": float("nan"),
        "mae_zero": float("nan"),
        "rmse_zero": float("nan"),
        "mae_skill": float("nan"),
        "rmse_skill": float("nan"),
    }
    if y.size == 0:
        return out
    err = f - y
    out["mae"] = float(np.mean(np.abs(err)))
    out["rmse"] = float(np.sqrt(np.mean(err**2)))
    out["bias"] = float(np.mean(err))
    denom = float(np.sum((y - y.mean()) ** 2))
    out["r2"] = float(1.0 - np.sum(err**2) / denom) if denom > EPS else float("nan")
    out["pearson"] = _pearson(y, f)
    out["spearman"] = _spearman(y, f)

    band = abs(float(neutral_band))
    pred_dir = np.where(f > band, 1, np.where(f < -band, -1, 0))
    real_dir = np.where(y > band, 1, np.where(y < -band, -1, 0))
    out["hit_rate"] = float(np.mean(pred_dir == real_dir)) if y.size else float("nan")

    if baseline is not None:
        _, b = _clean_pair(actual, baseline)
        if b.size:
            out["mae_zero"] = float(np.mean(np.abs(b - y)))
            out["rmse_zero"] = float(np.sqrt(np.mean((b - y) ** 2)))
            if out["mae_zero"] > EPS:
                out["mae_skill"] = float(1.0 - out["mae"] / out["mae_zero"])
            if out["rmse_zero"] > EPS:
                out["rmse_skill"] = float(1.0 - out["rmse"] / out["rmse_zero"])
    else:
        out["mae_zero"] = float(np.mean(np.abs(y)))
        out["rmse_zero"] = float(np.sqrt(np.mean(y**2)))
        if out["mae_zero"] > EPS:
            out["mae_skill"] = float(1.0 - out["mae"] / out["mae_zero"])
        if out["rmse_zero"] > EPS:
            out["rmse_skill"] = float(1.0 - out["rmse"] / out["rmse_zero"])
    return out


def interval_coverage(actual: Any, low: Any, high: Any) -> Dict[str, Any]:
    y, lo = _clean_pair(actual, low)
    _, hi = _clean_pair(actual, high)
    n = min(y.size, lo.size, hi.size)
    if n == 0:
        return {"n": 0, "coverage": float("nan"), "mean_width": float("nan")}
    y, lo, hi = y[:n], lo[:n], hi[:n]
    inside = (y >= lo) & (y <= hi)
    return {
        "n": int(n),
        "coverage": float(np.mean(inside)),
        "mean_width": float(np.mean(hi - lo)),
    }


def pinball_loss(actual: Any, quantiles: Mapping[float, Any]) -> Dict[str, Any]:
    """Mean pinball loss across quantile heads."""
    y = pd.to_numeric(pd.Series(actual), errors="coerce").to_numpy(dtype="float64")
    losses: List[np.ndarray] = []
    labels: List[float] = []
    for q, values in quantiles.items():
        pred = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype="float64")
        mask = np.isfinite(y) & np.isfinite(pred)
        if not mask.any():
            continue
        residual = y[mask] - pred[mask]
        q = float(q)
        loss = np.where(residual >= 0, q * residual, (q - 1.0) * residual)
        losses.append(loss)
        labels.append(q)
    if not losses:
        return {"n": 0, "pinball": float("nan")}
    stacked = np.vstack(losses)
    return {
        "n": int(stacked.shape[1]),
        "pinball": float(np.mean(stacked)),
        "n_quantiles": len(labels),
    }


def metric_table(
    joined: pd.DataFrame,
    settings: ExpectedReturnSettings,
    *,
    group_by: Sequence[str] = ("model", "horizon_label"),
) -> pd.DataFrame:
    """One row per group with regression, direction and interval metrics."""
    if joined is None or joined.empty:
        return pd.DataFrame()
    group_by = [c for c in group_by if c in joined.columns]
    if not group_by:
        group_by = ["model"] if "model" in joined.columns else []
    band = float(settings.evaluation.get("neutral_band_bps", 5.0)) / 10_000.0
    rows: List[Dict[str, Any]] = []
    groups = joined.groupby(group_by, dropna=False, sort=False) if group_by else [((), joined)]
    for keys, group in groups:
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: Dict[str, Any] = dict(zip(group_by, keys))
        actual = group.get("actual_log_return")
        predicted = group.get("predicted_log_return")
        if actual is None or predicted is None:
            continue
        base = group.get("predicted_zero")
        metrics = regression_metrics(
            actual,
            predicted,
            neutral_band=band,
            baseline=base if base is not None else None,
        )
        row.update(metrics)
        coverage = interval_coverage(
            actual, group.get("interval_low"), group.get("interval_high")
        )
        row.update({f"interval_{k}": v for k, v in coverage.items()})
        if {"pred_q10", "pred_q50", "pred_q90"}.issubset(group.columns):
            pinball = pinball_loss(
                actual,
                {
                    0.1: group["pred_q10"],
                    0.5: group["pred_q50"],
                    0.9: group["pred_q90"],
                },
            )
            row["pinball"] = pinball.get("pinball")
        else:
            row["pinball"] = float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def period_breakdown(
    joined: pd.DataFrame,
    settings: ExpectedReturnSettings,
    *,
    bins: Optional[int] = None,
) -> pd.DataFrame:
    """MAE by equal-count chronological period, per model and horizon."""
    if joined is None or joined.empty:
        return pd.DataFrame()
    if "outcome_timestamp" not in joined.columns:
        return pd.DataFrame()
    bins = int(bins or settings.evaluation.get("period_bins", 3))
    frame = joined.copy()
    frame["outcome_timestamp"] = pd.to_datetime(
        frame["outcome_timestamp"], utc=True, errors="coerce"
    )
    frame = frame.dropna(subset=["outcome_timestamp"]).sort_values("outcome_timestamp")
    if frame.empty:
        return pd.DataFrame()
    frame["period"] = pd.qcut(
        frame["outcome_timestamp"].rank(method="first"), q=bins, labels=False
    ) + 1
    rows: List[Dict[str, Any]] = []
    for keys, group in frame.groupby(
        ["model", "horizon_label", "period"], dropna=False, sort=True
    ):
        model, horizon, period = keys
        metrics = regression_metrics(
            group["actual_log_return"], group["predicted_log_return"]
        )
        rows.append(
            {
                "model": model,
                "horizon_label": horizon,
                "period": int(period),
                "start": group["outcome_timestamp"].min(),
                "end": group["outcome_timestamp"].max(),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def regime_breakdown(joined: pd.DataFrame, settings: ExpectedReturnSettings) -> pd.DataFrame:
    """MAE by the causal market-regime label stored with the forecast."""
    if joined is None or joined.empty or "market_regime" not in joined.columns:
        return pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    for keys, group in joined.groupby(
        ["model", "horizon_label", "market_regime"], dropna=False, sort=True
    ):
        model, horizon, regime = keys
        metrics = regression_metrics(
            group["actual_log_return"], group["predicted_log_return"]
        )
        rows.append(
            {
                "model": model,
                "horizon_label": horizon,
                "market_regime": regime,
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def paired_bootstrap(
    joined: pd.DataFrame,
    settings: ExpectedReturnSettings,
    *,
    baseline: str = "zero",
    loss: str = "absolute",
) -> pd.DataFrame:
    """Paired loss difference against a baseline, with a block-bootstrap CI.

    Only origins where both models produced a matured forecast are used, which
    keeps the comparison genuinely paired.
    """
    if joined is None or joined.empty:
        return pd.DataFrame()
    required = {"prediction_id", "origin_timestamp", "horizon_label", "model"}
    if not required.issubset(joined.columns):
        return pd.DataFrame()
    actual = "actual_log_return"
    predicted = "predicted_log_return"
    frame = joined.dropna(subset=[actual, predicted]).copy()
    if frame.empty:
        return pd.DataFrame()
    if loss == "squared":
        frame["_loss"] = (frame[predicted] - frame[actual]) ** 2
    else:
        frame["_loss"] = (frame[predicted] - frame[actual]).abs()
    base = frame.loc[frame["model"] == baseline]
    if base.empty:
        return pd.DataFrame()
    per_origin = base.groupby(["horizon_label", "origin_timestamp"])["_loss"].mean()
    rows: List[Dict[str, Any]] = []
    for (horizon, model), group in frame.groupby(
        ["horizon_label", "model"], sort=True
    ):
        if model == baseline:
            continue
        own = group.groupby("origin_timestamp")["_loss"].mean()
        aligned = pd.concat(
            [own.rename("model"), per_origin.loc[horizon].rename("baseline")], axis=1
        ).dropna()
        if aligned.empty:
            continue
        diff = (aligned["model"] - aligned["baseline"]).to_numpy(dtype="float64")
        stats = circular_block_bootstrap(
            diff,
            block=int(settings.evaluation.get("bootstrap_block_bars", 24)),
            reps=int(settings.evaluation.get("bootstrap_reps", 200)),
            seed=int(settings.evaluation.get("seed", 42)),
        )
        rows.append(
            {
                "horizon_label": horizon,
                "model": model,
                "baseline": baseline,
                "loss": loss,
                "n_paired": int(aligned.shape[0]),
                "mean_difference": stats.get("mean"),
                "ci_low": stats.get("ci_low"),
                "ci_high": stats.get("ci_high"),
                "beats_baseline": (
                    bool(stats.get("ci_high") < 0)
                    if stats.get("ci_high") is not None
                    else None
                ),
            }
        )
    return pd.DataFrame(rows)


def economic_simulation(
    joined: pd.DataFrame,
    settings: ExpectedReturnSettings,
    *,
    model: Optional[str] = None,
    horizon_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Research-only long/short simulation on matured forecasts.

    A position is taken at the origin close and held for the horizon.  Fees and
    slippage are charged on entry and exit.  Overlapping positions are allowed
    by construction (forecasts may be issued more often than the horizon), so
    the annualised-looking figures are *not* independent-sample estimates.
    """
    empty = {
        "n_trades": 0,
        "hit_rate": float("nan"),
        "mean_return_bps": float("nan"),
        "median_return_bps": float("nan"),
        "cumulative_log_return": float("nan"),
        "max_drawdown": float("nan"),
        "sharpe_per_trade": float("nan"),
        "total_cost_bps": float("nan"),
        "note": "research-only simulation; no live trading",
    }
    if joined is None or joined.empty:
        return empty
    frame = joined.copy()
    if model is not None:
        frame = frame.loc[frame["model"] == model]
    if horizon_label is not None:
        frame = frame.loc[frame["horizon_label"] == horizon_label]
    frame = frame.dropna(subset=["actual_log_return", "predicted_log_return"])
    if frame.empty:
        return empty
    fee = float(settings.evaluation.get("fee_bps", 5.0)) / 10_000.0
    slip = float(settings.evaluation.get("slippage_bps", 1.0)) / 10_000.0
    band = float(settings.evaluation.get("neutral_band_bps", 5.0)) / 10_000.0
    position = np.where(
        frame["predicted_log_return"] > band,
        1.0,
        np.where(frame["predicted_log_return"] < -band, -1.0, 0.0),
    )
    traded = position != 0
    if not traded.any():
        return empty
    gross = position * frame["actual_log_return"].to_numpy(dtype="float64")
    cost = np.abs(position) * 2.0 * (fee + slip)
    net = gross - cost
    net_traded = net[traded]
    equity = np.cumsum(net_traded)
    peak = np.maximum.accumulate(equity)
    drawdown = equity - peak
    std = float(np.std(net_traded, ddof=0))
    return {
        "n_trades": int(traded.sum()),
        "hit_rate": float(np.mean(np.sign(gross[traded]) > 0)),
        "mean_return_bps": float(np.mean(net_traded) * 10_000.0),
        "median_return_bps": float(np.median(net_traded) * 10_000.0),
        "cumulative_log_return": float(equity[-1]),
        "max_drawdown": float(drawdown.min()),
        "sharpe_per_trade": float(np.mean(net_traded) / std) if std > EPS else float("nan"),
        "total_cost_bps": float(np.sum(cost[traded]) * 10_000.0),
        "note": (
            "research-only simulation; overlapping positions; no live trading; "
            "cumulative log return is the sum of per-trade net log returns"
        ),
    }


def build_evaluation_bundle(
    joined: pd.DataFrame, settings: ExpectedReturnSettings
) -> Dict[str, Any]:
    """All evaluation tables plus the research-only economic summary."""
    metrics = metric_table(joined, settings)
    by_horizon = metric_table(joined, settings, group_by=("horizon_label", "model"))
    periods = period_breakdown(joined, settings)
    regimes = regime_breakdown(joined, settings)
    paired = paired_bootstrap(joined, settings, baseline="zero")
    economic_rows: List[Dict[str, Any]] = []
    if joined is not None and not joined.empty:
        for (model, horizon), group in joined.groupby(
            ["model", "horizon_label"], sort=True
        ):
            sim = economic_simulation(
                group, settings, model=model, horizon_label=horizon
            )
            economic_rows.append(
                {"model": model, "horizon_label": horizon, **sim}
            )
    return {
        "metrics": metrics,
        "metrics_by_horizon": by_horizon,
        "periods": periods,
        "regimes": regimes,
        "paired": paired,
        "economic": pd.DataFrame(economic_rows),
    }
