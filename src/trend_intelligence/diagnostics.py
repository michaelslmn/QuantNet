"""Conditional trading diagnostics -- research only.

This module asks a deliberately narrow question: *if* a trader acted on the
predicted direction when the forecast said "strong trend", what would the
realised return distribution have looked like after costs?  It is a diagnostic of
information content, not a trading strategy:

* there is no position sizing, no stop loss, no risk limit and no portfolio;
* trades overlap (a new one every forecast step), so the annualisation below is
  illustrative and the intervals are not independent;
* costs and slippage are charged on both legs, explicitly;
* the results never modify an existing QuantNet signal or risk setting.

A model that predicts strength accurately can still produce a negative net
expectancy.  Reporting both is the point.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .config import TrendSettings
from .ledger import matured_mask

BARS_PER_YEAR = 365.0 * 24.0 * 4.0

DIAGNOSTIC_COLUMNS: tuple[str, ...] = (
    "horizon_label",
    "horizon_bars",
    "condition",
    "n_trades",
    "win_rate",
    "gross_expectancy",
    "net_expectancy",
    "profit_factor",
    "sortino",
    "max_drawdown",
    "total_net_return",
    "avg_holding_bars",
)


def _max_drawdown(returns: np.ndarray) -> float:
    if returns.size == 0:
        return float("nan")
    equity = np.cumsum(returns)
    peak = np.maximum.accumulate(equity)
    drawdown = equity - peak
    return float(drawdown.min())


def _profit_factor(returns: np.ndarray) -> float:
    gains = returns[returns > 0].sum()
    losses = -returns[returns < 0].sum()
    if losses <= 0:
        return float("inf") if gains > 0 else float("nan")
    return float(gains / losses)


def _sortino(returns: np.ndarray, bars: int) -> float:
    if returns.size < 2:
        return float("nan")
    downside = returns[returns < 0]
    if downside.size == 0:
        return float("inf")
    deviation = float(np.sqrt(np.mean(downside ** 2)))
    if deviation <= 0:
        return float("nan")
    periods_per_year = BARS_PER_YEAR / max(1, int(bars))
    return float(returns.mean() / deviation * math.sqrt(periods_per_year))


def _summarise(
    frame: pd.DataFrame,
    condition: str,
    horizon_label: str,
    horizon_bars: int,
    cost_rate: float,
) -> Dict[str, Any]:
    direction = np.where(frame["predicted_direction"] == "BULL", 1.0, -1.0)
    gross = direction * pd.to_numeric(frame["actual_return"], errors="coerce").to_numpy(dtype="float64")
    finite = np.isfinite(gross)
    gross = gross[finite]
    net = gross - cost_rate
    return {
        "horizon_label": horizon_label,
        "horizon_bars": int(horizon_bars),
        "condition": condition,
        "n_trades": int(net.size),
        "win_rate": float(np.mean(net > 0)) if net.size else float("nan"),
        "gross_expectancy": float(gross.mean()) if gross.size else float("nan"),
        "net_expectancy": float(net.mean()) if net.size else float("nan"),
        "profit_factor": _profit_factor(net),
        "sortino": _sortino(net, horizon_bars),
        "max_drawdown": _max_drawdown(net),
        "total_net_return": float(net.sum()) if net.size else float("nan"),
        "avg_holding_bars": float(horizon_bars),
    }


def conditional_diagnostics(
    joined: pd.DataFrame, settings: TrendSettings
) -> pd.DataFrame:
    """Trade-style diagnostics by forecast condition and horizon."""
    if joined.empty:
        return pd.DataFrame(columns=list(DIAGNOSTIC_COLUMNS))
    data = joined.loc[matured_mask(joined)].copy()
    data = data.loc[data["predicted_direction"].isin(["BULL", "BEAR"])]
    if data.empty:
        return pd.DataFrame(columns=list(DIAGNOSTIC_COLUMNS))
    cost_rate = 2.0 * (
        float(settings.evaluation.get("cost_bps", 0.0))
        + float(settings.evaluation.get("slippage_bps", 0.0))
    ) / 10_000.0
    strong = set(settings.classification["strong_categories"])
    weak = set(settings.categories) - strong
    continuation_cut = float(settings.evaluation.get("strong_probability", 0.5))

    rows: List[Dict[str, Any]] = []
    for (label, bars), group in data.groupby(["horizon_label", "horizon_bars"], sort=False):
        group = group.copy()
        group["prob_continuation"] = pd.to_numeric(
            group.get("prob_continuation"), errors="coerce"
        )
        group["prob_strengthening"] = pd.to_numeric(
            group.get("prob_strengthening"), errors="coerce"
        )
        group["prob_weakening"] = pd.to_numeric(
            group.get("prob_weakening"), errors="coerce"
        )
        conditions: Dict[str, pd.DataFrame] = {
            "all directional forecasts": group,
            "predicted strong": group.loc[group["predicted_category"].isin(strong)],
            "predicted weak": group.loc[group["predicted_category"].isin(weak)],
            "predicted bull": group.loc[group["predicted_direction"] == "BULL"],
            "predicted bear": group.loc[group["predicted_direction"] == "BEAR"],
            "p(continuation) above cut": group.loc[
                group["prob_continuation"] >= continuation_cut
            ],
            "p(continuation) below cut": group.loc[
                group["prob_continuation"] < continuation_cut
            ],
            "expected strengthening": group.loc[
                group["prob_strengthening"] > group["prob_weakening"]
            ],
            "expected weakening": group.loc[
                group["prob_strengthening"] <= group["prob_weakening"]
            ],
        }
        for condition, subset in conditions.items():
            if subset.empty:
                continue
            rows.append(_summarise(subset, condition, str(label), int(bars), cost_rate))
    return pd.DataFrame(rows, columns=list(DIAGNOSTIC_COLUMNS))


def cost_sensitivity(
    joined: pd.DataFrame, settings: TrendSettings
) -> pd.DataFrame:
    """Net expectancy of all directional forecasts as costs rise."""
    if joined.empty:
        return pd.DataFrame(columns=["horizon_label", "horizon_bars", "condition", "n_trades", "gross_expectancy", "net_expectancy", "profit_factor", "sortino", "max_drawdown", "total_net_return", "avg_holding_bars"])
    data = joined.loc[matured_mask(joined)].copy()
    data = data.loc[data["predicted_direction"].isin(["BULL", "BEAR"])]
    if data.empty:
        return pd.DataFrame(columns=list(DIAGNOSTIC_COLUMNS))
    rows: List[Dict[str, Any]] = []
    for (label, bars), group in data.groupby(["horizon_label", "horizon_bars"], sort=False):
        for cost_bps in (0.0, 5.0, 10.0, 20.0, 50.0):
            rows.append(
                _summarise(group, f"round-trip {cost_bps:g} bps", str(label), int(bars), 2.0 * cost_bps / 10_000.0)
            )
    return pd.DataFrame(rows, columns=list(DIAGNOSTIC_COLUMNS))


def diagnostics_caveats() -> str:
    return (
        "Research diagnostics only. Trades are hypothetical, overlap, and ignore position "
        "sizing, stops, funding and market impact beyond the stated cost. They do not "
        "modify any existing signal or risk setting, and no profitability claim is made."
    )
