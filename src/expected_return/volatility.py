"""Horizon-aligned volatility used as forecast uncertainty.

A 6h return forecast must be paired with the uncertainty of a **6h** return, not
with a per-bar or annualised number.  Three estimators are provided, in order of
preference:

``garch``
    GARCH(1,1) / GJR-GARCH fitted on log returns up to the origin.  The h-step
    variance is the sum of the next ``h`` one-step forecasts, so
    ``sigma_h = sqrt(sum_k var_k)``.
``har``
    HAR-RV projection: an OLS regression of the next bar's squared return on
    trailing realised variance at 1/4/24/96 bars, fitted only on data up to the
    origin.  The projected per-bar variance is held flat over the horizon:
    ``sigma_h = sqrt(var_bar * h)``.
``trailing``
    Last-resort fallback: trailing per-bar variance times ``h``.

Units
-----
Returns are natural-log returns.  ``sigma_h`` is therefore in log-return units
for the full horizon; ``sigma_h * 100`` is a percentage.  The annualised column
is ``sigma_h * sqrt(bars_per_year / h)`` and is reported for context only.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

MIN_SIGMA = 1e-8


@dataclass
class HorizonVolatility:
    horizon_bars: int
    sigma: float
    method: str
    per_bar_sigma: float
    annualized: Optional[float] = None
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "horizon_bars": int(self.horizon_bars),
            "sigma": float(self.sigma),
            "method": self.method,
            "per_bar_sigma": float(self.per_bar_sigma),
            "annualized": self.annualized,
            "diagnostics": dict(self.diagnostics),
        }


@dataclass
class VolatilityCurve:
    method: str
    by_horizon: Dict[int, HorizonVolatility]
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def get(self, bars: int) -> HorizonVolatility:
        return self.by_horizon[int(bars)]

    def to_frame(self) -> pd.DataFrame:
        rows = [v.to_dict() for _, v in sorted(self.by_horizon.items())]
        return pd.DataFrame(rows)


def _clean_returns(returns: pd.Series) -> pd.Series:
    out = pd.to_numeric(returns, errors="coerce").astype("float64")
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def annualize_horizon(
    sigma_h: float, horizon_bars: int, bar_minutes: int
) -> Optional[float]:
    """``sigma_h`` scaled to a one-year horizon (context only)."""
    if not np.isfinite(sigma_h) or horizon_bars <= 0 or bar_minutes <= 0:
        return None
    bars_per_year = 365.25 * 24.0 * 60.0 / float(bar_minutes)
    return float(sigma_h) * float(np.sqrt(bars_per_year / float(horizon_bars)))


def trailing_curve(
    returns: pd.Series,
    horizons: Sequence[int],
    *,
    window: int = 96,
    bar_minutes: int = 15,
) -> VolatilityCurve:
    """Fallback: trailing per-bar variance, scaled by ``sqrt(h)``."""
    clean = _clean_returns(returns)
    if clean.empty:
        raise ValueError("trailing_curve requires at least one finite return")
    tail = clean.iloc[-int(window) :]
    per_bar = float(tail.std(ddof=0))
    if not np.isfinite(per_bar) or per_bar <= 0:
        per_bar = float(clean.abs().mean())
    per_bar = max(per_bar, MIN_SIGMA)
    out: Dict[int, HorizonVolatility] = {}
    for h in horizons:
        h = int(h)
        sigma = per_bar * float(np.sqrt(h))
        out[h] = HorizonVolatility(
            horizon_bars=h,
            sigma=sigma,
            method="trailing",
            per_bar_sigma=per_bar,
            annualized=annualize_horizon(sigma, h, bar_minutes),
            diagnostics={"window": int(window), "n_obs": int(len(tail))},
        )
    return VolatilityCurve(method="trailing", by_horizon=out)


def _ols_predict(x: np.ndarray, y: np.ndarray, x_last: np.ndarray) -> Tuple[float, np.ndarray]:
    design = np.column_stack([np.ones(len(x)), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    last = np.concatenate([[1.0], x_last])
    return float(last @ coef), coef


def har_curve(
    returns: pd.Series,
    horizons: Sequence[int],
    *,
    windows: Sequence[int] = (1, 4, 24, 96),
    min_obs: int = 250,
    bar_minutes: int = 15,
) -> VolatilityCurve:
    """HAR-RV projection fitted causally on data up to the last return."""
    clean = _clean_returns(returns).reset_index(drop=True)
    if len(clean) < min_obs:
        return trailing_curve(
            clean, horizons, window=max(24, len(clean)), bar_minutes=bar_minutes
        )
    sq = clean.pow(2)
    components: List[pd.Series] = []
    for w in windows:
        w = int(w)
        components.append(
            sq.rolling(w, min_periods=w).mean().rename(f"rv_{w}")
        )
    x_frame = pd.concat(components, axis=1)
    # Target: next bar's per-bar variance.  Observed for every row except the last.
    y = sq.shift(-1)
    valid = x_frame.notna().all(axis=1) & y.notna()
    if int(valid.sum()) < min_obs:
        return trailing_curve(
            clean, horizons, window=max(24, len(clean)), bar_minutes=bar_minutes
        )
    x = x_frame.loc[valid].to_numpy(dtype="float64")
    yv = y.loc[valid].to_numpy(dtype="float64")
    x_last = x_frame.iloc[-1].to_numpy(dtype="float64")
    if not np.isfinite(x_last).all():
        return trailing_curve(
            clean, horizons, window=max(24, len(clean)), bar_minutes=bar_minutes
        )
    try:
        pred, coef = _ols_predict(x, yv, x_last)
    except np.linalg.LinAlgError:
        return trailing_curve(
            clean, horizons, window=max(24, len(clean)), bar_minutes=bar_minutes
        )
    per_bar_var = float(max(pred, MIN_SIGMA**2))
    per_bar = float(np.sqrt(per_bar_var))
    out: Dict[int, HorizonVolatility] = {}
    for h in horizons:
        h = int(h)
        sigma = per_bar * float(np.sqrt(h))
        out[h] = HorizonVolatility(
            horizon_bars=h,
            sigma=sigma,
            method="har",
            per_bar_sigma=per_bar,
            annualized=annualize_horizon(sigma, h, bar_minutes),
            diagnostics={
                "n_obs": int(len(yv)),
                "coefficients": [float(c) for c in coef],
                "windows": [int(w) for w in windows],
                "projected_per_bar_variance": per_bar_var,
            },
        )
    return VolatilityCurve(
        method="har",
        by_horizon=out,
        diagnostics={"n_obs": int(len(yv)), "windows": [int(w) for w in windows]},
    )


def garch_curve(
    returns: pd.Series,
    horizons: Sequence[int],
    *,
    window: int = 4000,
    gjr: bool = False,
    bar_minutes: int = 15,
    dist: str = "normal",
) -> VolatilityCurve:
    """GARCH(1,1) / GJR-GARCH cumulative-variance forecast, fitted causally."""
    from arch import arch_model

    clean = _clean_returns(returns)
    if clean.empty:
        raise ValueError("garch_curve requires at least one finite return")
    tail = clean.iloc[-int(window) :]
    scaled = (tail * 100.0).to_numpy(dtype="float64")
    model = arch_model(
        scaled,
        mean="Zero",
        vol="GARCH",
        p=1,
        o=1 if gjr else 0,
        q=1,
        dist=dist,
        rescale=False,
    )
    fitted = model.fit(disp="off", show_warning=False)
    max_h = int(max(horizons))
    forecast = fitted.forecast(horizon=max_h, reindex=False)
    variance = np.asarray(forecast.variance, dtype="float64")
    if variance.ndim == 2:
        variance = variance[-1]
    if not np.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError("GARCH forecast produced non-finite variance")
    # Variance is in percent^2; /10000 converts to log-return^2.
    cumulative = np.cumsum(variance) / 10_000.0
    out: Dict[int, HorizonVolatility] = {}
    for h in horizons:
        h = int(h)
        total_var = float(cumulative[h - 1])
        sigma = float(np.sqrt(max(total_var, MIN_SIGMA**2)))
        per_bar = float(np.sqrt(max(total_var / h, MIN_SIGMA**2)))
        out[h] = HorizonVolatility(
            horizon_bars=h,
            sigma=sigma,
            method="gjr_garch" if gjr else "garch",
            per_bar_sigma=per_bar,
            annualized=annualize_horizon(sigma, h, bar_minutes),
            diagnostics={
                "n_obs": int(len(tail)),
                "cumulative_variance": total_var,
                "persistence": float(
                    np.sum(fitted.params[1:]) if len(fitted.params) > 1 else np.nan
                ),
            },
        )
    return VolatilityCurve(
        method="gjr_garch" if gjr else "garch",
        by_horizon=out,
        diagnostics={"n_obs": int(len(tail)), "window": int(window)},
    )


def horizon_volatility_curve(
    returns: pd.Series,
    horizons: Sequence[int],
    *,
    method: str = "auto",
    bar_minutes: int = 15,
    garch_window: int = 4000,
    gjr: bool = False,
    har_windows: Sequence[int] = (1, 4, 24, 96),
) -> VolatilityCurve:
    """Best available horizon-aligned curve; never returns an annualised value."""
    horizons = [int(h) for h in horizons]
    if not horizons:
        raise ValueError("horizon_volatility_curve requires at least one horizon")
    method = (method or "auto").lower()
    if method in {"auto", "garch", "gjr_garch"}:
        try:
            curve = garch_curve(
                returns,
                horizons,
                window=garch_window,
                gjr=(method == "gjr_garch") or gjr,
                bar_minutes=bar_minutes,
            )
            if all(
                np.isfinite(v.sigma) and v.sigma > 0
                for v in curve.by_horizon.values()
            ):
                return curve
            raise ValueError("GARCH curve contained a non-positive sigma")
        except Exception as exc:  # noqa: BLE001 - documented fallback
            LOGGER.warning("GARCH volatility failed, falling back to HAR: %s", exc)
            if method in {"garch", "gjr_garch"}:
                raise
    try:
        return har_curve(
            returns,
            horizons,
            windows=har_windows,
            bar_minutes=bar_minutes,
        )
    except Exception as exc:  # noqa: BLE001 - documented fallback
        LOGGER.warning("HAR volatility failed, falling back to trailing: %s", exc)
        return trailing_curve(returns, horizons, bar_minutes=bar_minutes)


def direction_probabilities(
    mean_log_return: float,
    sigma: float,
    neutral_band: float,
) -> Dict[str, float]:
    """Probability of UP / NEUTRAL / DOWN under a normal predictive density."""
    from math import erf, sqrt

    mu = float(mean_log_return)
    sd = max(float(sigma), MIN_SIGMA)
    band = abs(float(neutral_band))

    def cdf(x: float) -> float:
        return 0.5 * (1.0 + erf((x - mu) / (sd * sqrt(2.0))))

    p_down = cdf(-band)
    p_up = 1.0 - cdf(band)
    p_neutral = max(0.0, 1.0 - p_down - p_up)
    total = p_down + p_neutral + p_up
    if total <= 0:
        return {"DOWN": 1.0 / 3.0, "NEUTRAL": 1.0 / 3.0, "UP": 1.0 / 3.0}
    return {
        "DOWN": p_down / total,
        "NEUTRAL": p_neutral / total,
        "UP": p_up / total,
    }
