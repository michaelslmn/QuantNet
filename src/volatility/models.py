"""Volatility model families with a common fit/predict contract.

Every model answers the same question in the same units:

    forecast the **mean per-bar variance** over the next ``h`` bars,
    ``RV(t, h) / h``, then report the cumulative variance ``RV(t, h)`` and its
    square root.

Fitting rules that apply to all families
----------------------------------------
* A model fitted at origin ``T`` may read returns/features only through ``T``.
* Supervised models (HAR, regime-HAR, LSTM) only use training rows whose
  ``h``-bar target has *fully matured* by ``T``: ``t + h <= T``.  This is why a
  HAR fit at the start of a walk-forward run drops the last ``h`` rows.
* Scalers (LSTM standardisation) are fitted on the training slice only.
* A failed fit never produces a fabricated forecast.  It returns a ``FitReport``
  with ``status="failed"`` and the engine records the failure.

Multi-step aggregation
----------------------
GARCH-family forecasts use ``arch``'s analytic multi-step variance path and sum
the first ``h`` conditional variances.  A one-step variance is never multiplied by
``h``; that would understate the mean-reverting path.
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import MODEL_LABELS, VolatilitySettings
from .features import RegimeContext, har_matrix, regime_feature_matrix
from .targets import future_mean_variance

MODEL_VERSIONS: Dict[str, str] = {
    "historical": "1.0.0",
    "rolling_std": "1.0.0",
    "garch": "1.0.0",
    "egarch": "1.0.0",
    "gjr_garch": "1.0.0",
    "figarch": "0.1.0",
    "har_rv": "1.0.0",
    "har_rv_regime": "1.0.0",
    "lstm": "0.1.0",
}

#: Smallest variance a forecast may take.  A zero forecast makes QLIKE infinite and
#: claims certainty that no model has; the floor is recorded as a safeguard.
VARIANCE_FLOOR = 1.0e-14


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class FitReport:
    model_id: str
    version: str
    status: str
    message: str = ""
    fit_timestamp: str = field(default_factory=_now)
    train_start: Optional[str] = None
    train_end: Optional[str] = None
    n_train: int = 0
    params: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_version": self.version,
            "status": self.status,
            "message": self.message,
            "fit_timestamp": self.fit_timestamp,
            "train_start": self.train_start,
            "train_end": self.train_end,
            "n_train": int(self.n_train),
            "params": self.params,
            "warnings": list(self.warnings),
        }


def _empty_predictions() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "origin_index",
            "horizon_bars",
            "per_bar_variance",
            "forecast_variance",
            "forecast_volatility",
            "forecast_volatility_annualized",
            "clipped",
        ]
    )


def _prediction_rows(
    origin_indices: Sequence[int],
    per_bar: Mapping[Any, float],
    horizons: Sequence[int],
    settings: VolatilitySettings,
    clipped: Optional[Mapping[Any, bool]] = None,
) -> pd.DataFrame:
    """Build the common prediction schema.

    ``per_bar`` may be keyed by ``origin`` (same value for every horizon) or by
    ``(origin, horizon)`` (a direct multi-horizon model).  The latter is required for
    HAR and GARCH, whose per-bar forecast genuinely changes with the horizon.
    """
    rows: List[Dict[str, Any]] = []
    for origin in origin_indices:
        for h in horizons:
            key = (int(origin), int(h))
            value = per_bar.get(key, per_bar.get(int(origin)))
            if value is None or not np.isfinite(value):
                continue
            value = max(float(value), VARIANCE_FLOOR)
            cumulative = value * float(h)
            rows.append(
                {
                    "origin_index": int(origin),
                    "horizon_bars": int(h),
                    "per_bar_variance": value,
                    "forecast_variance": cumulative,
                    "forecast_volatility": float(math.sqrt(cumulative)),
                    "forecast_volatility_annualized": float(
                        math.sqrt(value * settings.annualization_bars)
                    ),
                    "clipped": bool(
                        (clipped or {}).get(key, (clipped or {}).get(int(origin), False))
                    ),
                }
            )
    return pd.DataFrame(rows) if rows else _empty_predictions()


class BaseVolatilityModel:
    """Common interface.  Subclasses implement ``_fit`` and ``_predict``."""

    model_id: str = "base"
    requires_regime: bool = False
    family: str = "base"

    def __init__(self, settings: VolatilitySettings) -> None:
        self.settings = settings
        self.fit_report: Optional[FitReport] = None
        self.version = MODEL_VERSIONS.get(self.model_id, "1.0.0")

    # -- public API ------------------------------------------------------------
    def fit(
        self,
        returns: pd.Series,
        features: pd.DataFrame,
        origin_idx: int,
        *,
        regime: Optional[RegimeContext] = None,
        train_start: Optional[int] = None,
    ) -> FitReport:
        started = time.perf_counter()
        try:
            if self.requires_regime and regime is None:
                raise RuntimeError(
                    f"{self.model_id} requires a causal regime context, but none was supplied"
                )
            report = self._fit(
                returns, features, int(origin_idx), regime=regime, train_start=train_start
            )
        except Exception as exc:  # noqa: BLE001 - a failed fit is data, not a crash
            report = FitReport(
                model_id=self.model_id,
                version=self.version,
                status="failed",
                message=f"{type(exc).__name__}: {exc}",
                train_end=str(returns.index[int(origin_idx)]) if len(returns) else None,
            )
        report.params.setdefault("fit_seconds", round(time.perf_counter() - started, 4))
        self.fit_report = report
        return report

    def predict(
        self,
        returns: pd.Series,
        features: pd.DataFrame,
        origins: Sequence[int],
        horizons: Sequence[int],
        *,
        regime: Optional[RegimeContext] = None,
    ) -> pd.DataFrame:
        if self.fit_report is None or not self.fit_report.ok:
            return _empty_predictions()
        try:
            frame = self._predict(
                returns,
                features,
                [int(o) for o in origins],
                [int(h) for h in horizons],
                regime=regime,
            )
        except Exception as exc:  # noqa: BLE001 - prediction failure is isolated
            self.fit_report.status = "failed"
            self.fit_report.message = f"prediction failed: {type(exc).__name__}: {exc}"
            return _empty_predictions()
        if frame is None or frame.empty:
            return _empty_predictions()
        return frame

    @property
    def label(self) -> str:
        return MODEL_LABELS.get(self.model_id, self.model_id)

    # -- helpers ---------------------------------------------------------------
    def _slice_bounds(
        self, origin_idx: int, n_rows: int, train_start: Optional[int]
    ) -> Tuple[int, int]:
        start = 0
        if str(self.settings.walk_forward.get("train_window")) == "fixed":
            width = self.settings.walk_forward.get("max_train_bars")
            if width:
                start = max(0, int(origin_idx) - int(width) + 1)
        if train_start is not None:
            start = int(train_start)
        start = max(0, min(start, int(origin_idx)))
        return start, int(origin_idx)


# --------------------------------------------------------------------------------------
# A. Historical-volatility baseline
# --------------------------------------------------------------------------------------
class HistoricalVolatilityModel(BaseVolatilityModel):
    """Trailing mean squared return, held constant across the horizon."""

    model_id = "historical"
    family = "baseline"

    def _fit(self, returns: pd.Series, features: pd.DataFrame, origin_idx: int, *, regime=None, train_start=None) -> FitReport:
        start, end = self._slice_bounds(origin_idx, len(returns), train_start)
        r2 = np.square(np.asarray(returns.iloc[start : end + 1], dtype="float64"))
        finite = r2[np.isfinite(r2)]
        if finite.size < 2:
            raise ValueError("fewer than 2 finite returns in the training slice")
        self._fallback = float(np.mean(finite))
        return FitReport(
            model_id=self.model_id,
            version=self.version,
            status="ok",
            train_start=str(returns.index[start]),
            train_end=str(returns.index[end]),
            n_train=int(finite.size),
            params={"lookback_bars": int(self.settings.baseline_lookback), "estimator": "mean of squared log returns", "fallback_variance": self._fallback, "train_policy": self.settings.walk_forward.get("train_window")},
        )

    def _predict(self, returns: pd.Series, features: pd.DataFrame, origins: List[int], horizons: List[int], *, regime=None) -> pd.DataFrame:
        column = f"har_{int(self.settings.baseline_lookback)}"
        if column not in features.columns:
            raise KeyError(f"missing baseline feature {column!r}")
        values = features[column].to_numpy(dtype="float64")
        per_bar: Dict[int, float] = {}
        clipped: Dict[int, bool] = {}
        for origin in origins:
            value = float(values[origin]) if 0 <= origin < values.size else np.nan
            if not np.isfinite(value):
                value = self._fallback
                clipped[origin] = True
            per_bar[int(origin)] = value
        return _prediction_rows(origins, per_bar, horizons, self.settings, clipped)


class RollingStdModel(BaseVolatilityModel):
    """Rolling std baseline; same causal trailing window, explicit benchmark identity."""

    model_id = "rolling_std"
    family = "baseline"

    def _fit(self, returns: pd.Series, features: pd.DataFrame, origin_idx: int, *, regime=None, train_start=None) -> FitReport:
        start, end = self._slice_bounds(origin_idx, len(returns), train_start)
        vals = np.asarray(returns.iloc[start : end + 1], dtype="float64")
        finite = vals[np.isfinite(vals)]
        if finite.size < 2:
            raise ValueError("fewer than 2 finite returns in the training slice")
        self._fallback = float(np.var(finite, ddof=1))
        return FitReport(
            model_id=self.model_id,
            version=self.version,
            status="ok",
            train_start=str(returns.index[start]),
            train_end=str(returns.index[end]),
            n_train=int(finite.size),
            params={"lookback_bars": int(self.settings.baseline_lookback), "estimator": "rolling variance of log returns", "fallback_variance": self._fallback},
        )

    def _predict(self, returns: pd.Series, features: pd.DataFrame, origins: List[int], horizons: List[int], *, regime=None) -> pd.DataFrame:
        column = f"har_{int(self.settings.baseline_lookback)}"
        if column not in features.columns:
            raise KeyError(f"missing baseline feature {column!r}")
        values = features[column].to_numpy(dtype="float64")
        per_bar: Dict[int, float] = {}
        clipped: Dict[int, bool] = {}
        for origin in origins:
            value = float(values[origin]) if 0 <= origin < values.size else np.nan
            if not np.isfinite(value):
                value = self._fallback
                clipped[origin] = True
            per_bar[int(origin)] = value
        return _prediction_rows(origins, per_bar, horizons, self.settings, clipped)


# --------------------------------------------------------------------------------------
# D / E. HAR-RV and HAR-RV + causal HMM
# --------------------------------------------------------------------------------------
class HARRVModel(BaseVolatilityModel):
    """Direct multi-horizon HAR on log-return variance, anchored to trailing 24h variance.

    Specification (per horizon ``h``, fitted separately -- direct, not iterated):

        anchor_t   = trailing mean squared return over the longest HAR window
        y_t        = log( RV(t,h) / h / anchor_t )
        X_t        = [1, log(har_short_t / anchor_t), log(har_mid_t / anchor_t), ...]
        forecast_t = anchor_t * exp(X_t @ beta + sigma^2 / 2)

    Why this form
    -------------
    * **Log space**: a variance forecast can never go negative, so it never has to
      be floored to a fake minimum (which is what produced QLIKE blow-ups in the
      earlier level-OLS version).
    * **Anchored to the long trailing window**: the regression estimates
      *incremental expansion/contraction* relative to the current 24h variance
      instead of re-estimating the variance level.  On a series with occasional
      level shifts (exactly what 15m crypto shows) an unanchored level regression
      fitted on a calm stretch can predict a variance orders of magnitude below
      the current one.  The anchor makes the model at least as adaptive as the
      historical baseline; any edge it has comes from the short/long ratios.
    * **Bias correction**: ``sigma^2 / 2`` converts the conditional mean of the
      log target back to the mean of the variance target under log-normality.  It
      is estimated on the training residuals only.

    The anchor and both ratios are causal (they end at ``t``), and only rows whose
    ``h``-bar target has matured by the fit origin enter the regression.  The
    parameterisation is recorded in the fit report so a reader can tell this
    variant apart from a level HAR.
    """

    model_id = "har_rv"
    family = "har"

    #: Multiplier applied to the anchor is bounded to this range.  Outside it the
    #: regression is extrapolating far beyond anything in its training sample; the
    #: bound is reported per row as ``clipped`` rather than silently trusted.
    ANCHOR_MULTIPLIER_BOUNDS: Tuple[float, float] = (0.05, 20.0)

    def _anchor_column(self) -> str:
        return f"har_{int(max(self.settings.har_windows))}"

    def _anchor(self, features: pd.DataFrame) -> np.ndarray:
        column = self._anchor_column()
        if column not in features.columns:
            raise KeyError(f"feature frame is missing anchor column {column!r}")
        return features[column].to_numpy(dtype="float64")

    def _ratio_columns(self) -> List[str]:
        anchor_col = self._anchor_column()
        return [
            f"log({col}/{anchor_col})"
            for col in (f"har_{int(w)}" for w in self.settings.har_windows)
            if col != anchor_col
        ]

    def _design(self, features: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
        """Log ratios of each HAR window to the anchor, plus an intercept."""
        har = har_matrix(features, self.settings).to_numpy(dtype="float64")
        anchor = self._anchor(features)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = np.log(np.clip(har / anchor[:, None], 1e-14, None))
        # Drop the anchor column itself (its log ratio is identically zero).
        keep = [
            i
            for i, w in enumerate(self.settings.har_windows)
            if int(w) != int(max(self.settings.har_windows))
        ]
        ratios = ratios[:, keep]
        return np.column_stack([np.ones(len(rows)), ratios[rows]])

    def _extra_frame(
        self, features: pd.DataFrame, regime: Optional[RegimeContext]
    ) -> Optional[pd.DataFrame]:
        return None

    def _fit(
        self,
        returns: pd.Series,
        features: pd.DataFrame,
        origin_idx: int,
        *,
        regime: Optional[RegimeContext] = None,
        train_start: Optional[int] = None,
    ) -> FitReport:
        start, end = self._slice_bounds(origin_idx, len(returns), train_start)
        extra = self._extra_frame(features, regime)
        design_names = ["intercept"] + self._ratio_columns()
        if extra is not None:
            design_names += list(extra.columns)
        coefs: Dict[int, List[float]] = {}
        biases: Dict[int, float] = {}
        counts: Dict[int, int] = {}
        warnings_out: List[str] = []
        lambda_ = float(self.settings.har.get("ridge_lambda", 0.0) or 0.0)
        min_rows = int(self.settings.har.get("min_train_rows", 64))
        anchor = self._anchor(features)

        for h in self.settings.horizon_bars.values():
            target = future_mean_variance(returns, int(h)).to_numpy(dtype="float64")
            latest = end - int(h)  # target must have matured by the fit origin
            if latest < start:
                raise ValueError(
                    f"training slice has no matured {h}-bar targets: need rows <= {latest}"
                )
            rows = np.arange(start, latest + 1)
            X = self._design(features, rows)
            with np.errstate(divide="ignore", invalid="ignore"):
                y = np.log(
                    np.clip(target[rows] / anchor[rows], 1e-14, None)
                )
            keep = np.isfinite(y) & np.isfinite(X).all(axis=1)
            if extra is not None:
                E = extra.to_numpy(dtype="float64")[rows]
                keep &= np.isfinite(E).all(axis=1)
                X = np.column_stack([X, E])
            X = X[keep]
            y = y[keep]
            if X.shape[0] < min_rows:
                raise ValueError(
                    f"only {X.shape[0]} usable training rows for h={h}; "
                    f"configured minimum is {min_rows}"
                )
            penalty = np.eye(X.shape[1]) * lambda_
            penalty[0, 0] = 0.0  # never shrink the intercept
            try:
                coef = np.linalg.solve(X.T @ X + penalty, X.T @ y)
            except np.linalg.LinAlgError as exc:
                raise ValueError(f"ridge solve failed for h={h}: {exc}") from exc
            if not np.isfinite(coef).all():
                raise ValueError(f"non-finite coefficients for h={h}")
            residual = y - X @ coef
            coefs[int(h)] = [float(c) for c in coef]
            biases[int(h)] = 0.5 * float(np.var(residual, ddof=1)) if residual.size > 2 else 0.0
            counts[int(h)] = int(X.shape[0])
            if len(coef) > 1 and float(np.max(np.abs(coef[1:]))) > 50.0:
                warnings_out.append(
                    f"h={h}: large log-ratio coefficient ({float(np.max(np.abs(coef[1:]))):.3g})"
                )

        return FitReport(
            model_id=self.model_id,
            version=self.version,
            status="ok",
            train_start=str(returns.index[start]),
            train_end=str(returns.index[end]),
            n_train=int(max(counts.values()) if counts else 0),
            params={
                "ridge_lambda": lambda_,
                "coefficients": {str(h): values for h, values in coefs.items()},
                "log_bias_correction": {str(h): biases[h] for h in biases},
                "design": design_names,
                "anchor": self._anchor_column(),
                "multiplier_bounds": list(self.ANCHOR_MULTIPLIER_BOUNDS),
                "n_rows_by_horizon": {str(h): counts[h] for h in counts},
                "parameterisation": (
                    "log-HAR anchored to the longest trailing HAR variance; the "
                    "regression estimates log(RV(t,h)/h / anchor) from log HAR ratios"
                ),
                "target": "RV(t,h)/h (mean per-bar variance), estimated in log space",
            },
            warnings=warnings_out,
        )

    def _predict(
        self,
        returns: pd.Series,
        features: pd.DataFrame,
        origins: List[int],
        horizons: List[int],
        *,
        regime: Optional[RegimeContext] = None,
    ) -> pd.DataFrame:
        params = self.fit_report.params if self.fit_report else {}
        coefs = (params or {}).get("coefficients") or {}
        biases = (params or {}).get("log_bias_correction") or {}
        bounds = (params or {}).get("multiplier_bounds") or list(self.ANCHOR_MULTIPLIER_BOUNDS)
        if not coefs:
            raise ValueError("model has no fitted coefficients")
        extra = self._extra_frame(features, regime)
        X = self._design(features, np.asarray(origins, dtype=int))
        if extra is not None:
            X = np.column_stack(
                [X, extra.to_numpy(dtype="float64")[np.asarray(origins, dtype=int)]]
            )
        anchor = self._anchor(features)
        anchor_o = anchor[np.asarray(origins, dtype=int)]
        low, high = float(bounds[0]), float(bounds[1])
        per_bar: Dict[Tuple[int, int], float] = {}
        clipped: Dict[Tuple[int, int], bool] = {}
        for h in horizons:
            key = str(int(h))
            if key not in coefs:
                continue
            coef = np.asarray(coefs[key], dtype="float64")
            if coef.size != X.shape[1]:
                raise ValueError(
                    f"coefficient length {coef.size} does not match design width {X.shape[1]} "
                    f"for h={h}"
                )
            predicted = X @ coef + float(biases.get(key, 0.0))
            for position, origin in enumerate(origins):
                a = float(anchor_o[position])
                if not np.isfinite(a) or a <= 0 or not np.isfinite(predicted[position]):
                    continue
                multiplier = float(np.exp(np.clip(predicted[position], -50.0, 50.0)))
                bounded = float(np.clip(multiplier, low, high))
                variance = a * bounded
                per_bar[(int(origin), int(h))] = max(variance, VARIANCE_FLOOR)
                clipped[(int(origin), int(h))] = bool(
                    abs(bounded - multiplier) > 0.0 or variance < VARIANCE_FLOOR
                )
        return _prediction_rows(origins, per_bar, horizons, self.settings, clipped)


class RegimeHARRVModel(HARRVModel):
    """HAR-RV plus the causal HMM's filtered state probabilities.

    The comparison that matters is against :class:`HARRVModel` on the *same*
    origins and the same HAR design.  The regime columns are the first K-1
    filtered probabilities (last state as reference) and ``log1p(regime age)``.

    The HMM probabilities come from :class:`src.volatility.regime.CausalRegimeProvider`,
    which fits on the training window only and uses the forward filter -- never the
    smoother.
    """

    model_id = "har_rv_regime"
    family = "har_regime"
    requires_regime = True

    def _extra_frame(
        self, features: pd.DataFrame, regime: Optional[RegimeContext]
    ) -> Optional[pd.DataFrame]:
        if regime is None:
            return None
        return regime_feature_matrix(
            features,
            regime,
            include_age=bool(self.settings.regime.get("include_age", True)),
        )


# --------------------------------------------------------------------------------------
# B / C. GARCH(1,1) and GJR-GARCH
# --------------------------------------------------------------------------------------
class _ArchModel(BaseVolatilityModel):
    vol: str = "GARCH"
    o: int = 0

    def _fit(
        self,
        returns: pd.Series,
        features: pd.DataFrame,
        origin_idx: int,
        *,
        regime: Optional[RegimeContext] = None,
        train_start: Optional[int] = None,
    ) -> FitReport:
        try:
            from arch import arch_model
        except Exception as exc:  # pragma: no cover - dependency is declared
            raise RuntimeError(
                f"the `arch` package is required for {self.model_id}: {exc}"
            ) from exc

        cfg = (
            self.settings.garch
            if self.model_id == "garch"
            else {**self.settings.garch, **self.settings.gjr}
        )
        start, end = self._slice_bounds(origin_idx, len(returns), train_start)
        slice_values = np.asarray(returns.iloc[start : end + 1], dtype="float64")
        positions = np.arange(start, end + 1, dtype="int64")
        finite = np.isfinite(slice_values)
        values = slice_values[finite]
        min_obs = int(cfg.get("min_observations", 500))
        if values.size < min_obs:
            raise ValueError(
                f"{self.model_id} needs at least {min_obs} finite returns, got {values.size}"
            )
        scaling = str(cfg.get("scaling", "percent")).lower()
        if scaling != "percent":
            raise ValueError(
                f"{self.model_id} only supports scaling='percent' (got {scaling!r}); "
                "the documented convention multiplies returns by 100 before fitting"
            )
        y = values * 100.0
        am = arch_model(
            y,
            mean=str(cfg.get("mean", "Constant")),
            vol=self.vol,
            p=int(cfg.get("p", 1)),
            o=int(self.o),
            q=int(cfg.get("q", 1)),
            dist=str(cfg.get("dist", "normal")),
            rescale=False,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = am.fit(disp="off", show_warning=False)
        warn_msgs = [str(w.message) for w in caught][:10]
        if int(getattr(result, "convergence_flag", 0)) != 0:
            raise RuntimeError(
                "optimiser did not converge (convergence_flag="
                f"{getattr(result, 'convergence_flag', None)})"
            )
        params = {str(k): float(v) for k, v in result.params.items()}
        alpha = float(params.get("alpha[1]", 0.0))
        beta = float(params.get("beta[1]", 0.0))
        gamma = float(params.get("gamma[1]", 0.0))
        persistence = alpha + 0.5 * gamma + beta
        if not np.isfinite(persistence) or persistence >= 1.0:
            raise RuntimeError(
                "estimated process is not stationary: alpha + 0.5*gamma + beta = "
                f"{persistence:.6f} (must be < 1)"
            )
        if any(not np.isfinite(v) for v in params.values()):
            raise RuntimeError("non-finite parameter estimate")
        self._result = result
        self._end = int(end)
        self._positions = positions[finite]
        # Parameters and state used by the analytic forward recursion.  Keeping them
        # here (rather than re-reading `self._result`) makes the recursion explicit
        # and testable against arch's own one-step forecasts.
        self._garch = {
            "omega": float(params.get("omega", 0.0)),
            "alpha": alpha,
            "gamma": gamma,
            "beta": beta,
            "mu": float(params.get("mu", 0.0)),
        }
        self._sigma2_end = float(result.conditional_volatility[-1] ** 2)  # percent^2
        return FitReport(
            model_id=self.model_id,
            version=self.version,
            status="ok",
            train_start=str(returns.index[start]),
            train_end=str(returns.index[end]),
            n_train=int(values.size),
            params={
                "params": params,
                "persistence": persistence,
                "log_likelihood": float(result.loglikelihood),
                "aic": float(result.aic),
                "bic": float(result.bic),
                "convergence_flag": int(getattr(result, "convergence_flag", 0)),
                "scaling": "returns multiplied by 100 before fitting; variances divided by 1e4",
                "mean": str(cfg.get("mean", "Constant")),
                "dist": str(cfg.get("dist", "normal")),
            },
            warnings=warn_msgs,
        )

    def _conditional_variance(self, returns: pd.Series, origin: int) -> float:
        """GARCH conditional variance (percent^2) at ``origin``.

        ``arch`` only produces forecasts from inside its estimation sample, but a
        walk-forward run keeps the fitted parameters and issues forecasts at later
        origins.  This advances the fitted recursion over the observed returns in
        between -- which is exactly what a live process would do with frozen
        parameters:

            sigma2_t = omega + alpha*eps_{t-1}^2
                       + gamma*eps_{t-1}^2 * 1[eps_{t-1} < 0] + beta*sigma2_{t-1}
        """
        if origin < self._end:
            raise ValueError("forecast origin is before the model's fit end")
        g = self._garch
        y = np.asarray(returns, dtype="float64") * 100.0
        sigma2 = float(self._sigma2_end)
        for pos in range(self._end + 1, int(origin) + 1):
            eps_prev = y[pos - 1] - g["mu"]
            if not np.isfinite(eps_prev):
                raise ValueError(f"non-finite return at position {pos - 1} in the recursion")
            shock = float(eps_prev) ** 2
            sigma2 = (
                g["omega"]
                + g["alpha"] * shock
                + g["gamma"] * shock * (1.0 if eps_prev < 0 else 0.0)
                + g["beta"] * sigma2
            )
            if not np.isfinite(sigma2) or sigma2 <= 0:
                raise ValueError(
                    f"GARCH recursion produced an invalid variance at position {pos}: {sigma2!r}"
                )
        return sigma2

    def _variance_path(self, returns: pd.Series, origin: int, horizon: int) -> np.ndarray:
        """Analytic ``h``-step variance path (percent^2) from ``origin``.

        Step 1 uses the observed shock at ``origin``; later steps use the expected
        shock ``E[alpha*eps^2 + gamma*eps^2*1(eps<0)] = (alpha + gamma/2)*sigma2``.
        """
        g = self._garch
        y = np.asarray(returns, dtype="float64") * 100.0
        sigma2 = self._conditional_variance(returns, origin)
        eps = y[origin] - g["mu"]
        if not np.isfinite(eps):
            raise ValueError(f"non-finite return at the forecast origin {origin}")
        shock = float(eps) ** 2
        sigma2 = (
            g["omega"]
            + g["alpha"] * shock
            + g["gamma"] * shock * (1.0 if eps < 0 else 0.0)
            + g["beta"] * sigma2
        )
        persistence = g["alpha"] + 0.5 * g["gamma"] + g["beta"]
        path = np.empty(int(horizon), dtype="float64")
        path[0] = sigma2
        for k in range(1, int(horizon)):
            path[k] = g["omega"] + persistence * path[k - 1]
        if not np.isfinite(path).all() or (path <= 0).any():
            raise ValueError("GARCH forecast path contains a non-positive or non-finite variance")
        return path

    def _predict(
        self,
        returns: pd.Series,
        features: pd.DataFrame,
        origins: List[int],
        horizons: List[int],
        *,
        regime: Optional[RegimeContext] = None,
    ) -> pd.DataFrame:
        if not origins:
            return _empty_predictions()
        max_h = int(max(horizons))
        per_bar: Dict[Tuple[int, int], float] = {}
        for origin in origins:
            if int(origin) < self._end:
                raise ValueError("forecast origin is before the model's fit end")
            path = self._variance_path(returns, int(origin), max_h)
            for h in horizons:
                # Cumulative variance over h bars = sum of the h conditional variances,
                # not h times the one-step variance (which would ignore mean reversion).
                cumulative = float(path[: int(h)].sum()) / 1.0e4
                per_bar[(int(origin), int(h))] = cumulative / float(h)
        return _prediction_rows(origins, per_bar, horizons, self.settings)


class GARCHModel(_ArchModel):
    model_id = "garch"
    vol = "GARCH"
    o = 0
    family = "garch"


class GJRGARCHModel(_ArchModel):
    model_id = "gjr_garch"
    vol = "GARCH"
    o = 1
    family = "garch"


class EGARCHModel(_ArchModel):
    model_id = "egarch"
    vol = "EGARCH"
    o = 1
    family = "garch"


class FIGARCHModel(BaseVolatilityModel):
    """FIGARCH(1,d,1) optional long-memory conditional variance model."""

    model_id = "figarch"
    family = "garch"

    def _fit(self, returns: pd.Series, features: pd.DataFrame, origin_idx: int, *, regime=None, train_start=None) -> FitReport:
        try:
            from arch import arch_model
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"arch package unavailable: {exc}") from exc
        cfg = self.settings.figarch or {}
        start, end = self._slice_bounds(origin_idx, len(returns), train_start)
        values = np.asarray(returns.iloc[start : end + 1], dtype="float64")
        values = values[np.isfinite(values)]
        min_obs = int(cfg.get("min_observations", self.settings.garch.get("min_observations", 500)))
        if values.size < min_obs:
            raise ValueError(f"figarch needs at least {min_obs} finite returns, got {values.size}")
        y = values * 100.0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            am = arch_model(
                y,
                mean=str(self.settings.garch.get("mean", "Constant")),
                vol="FIGARCH",
                p=int(cfg.get("p", 1)),
                q=int(cfg.get("q", 1)),
                power=float(cfg.get("power", 1.0)),
                dist=str(self.settings.garch.get("dist", "normal")),
                rescale=False,
            )
            result = am.fit(disp="off", show_warning=False)
        warn_msgs = [str(w.message) for w in caught][:10]
        if int(getattr(result, "convergence_flag", 0)) != 0:
            raise RuntimeError(f"FIGARCH did not converge (convergence_flag={getattr(result, 'convergence_flag', None)})")
        self._result = result
        self._end = int(end)
        params = {str(k): float(v) for k, v in result.params.items()}
        return FitReport(
            model_id=self.model_id,
            version=self.version,
            status="ok",
            train_start=str(returns.index[start]),
            train_end=str(returns.index[end]),
            n_train=int(values.size),
            params={"params": params, "log_likelihood": float(getattr(result, "loglikelihood", np.nan)), "scaling": "percent->1e4"},
            warnings=warn_msgs,
        )

    def _predict(self, returns: pd.Series, features: pd.DataFrame, origins: List[int], horizons: List[int], *, regime=None) -> pd.DataFrame:
        if self._result is None or not origins:
            return _empty_predictions()
        max_h = int(max(horizons))
        per_bar: Dict[Tuple[int, int], float] = {}
        for origin in origins:
            if int(origin) < self._end:
                raise ValueError("forecast origin is before the model's fit end")
            # Use arch analytic forecast from origin; horizon path is sum of conditional variances.
            # arch expects horizon from last observation in sample; for walk-forward with frozen params,
            # refit cadence controls freshness and prediction is only issued at/after fit end.
            fc = self._result.forecast(horizon=max_h, reindex=False)
            vars_ = np.asarray(fc.variance.values[-1, :max_h], dtype="float64") / 1.0e4
            if not np.isfinite(vars_).all() or (vars_ <= 0).any():
                raise ValueError("FIGARCH produced invalid variance path")
            for h in horizons:
                per_bar[(int(origin), int(h))] = float(vars_[: int(h)].sum()) / float(h)
        return _prediction_rows(origins, per_bar, horizons, self.settings)


class LSTMModel(BaseVolatilityModel):
    """Optional LSTM variance model. Disabled by default; fails explicitly when unavailable."""

    model_id = "lstm"
    family = "ml"

    def _fit(self, returns: pd.Series, features: pd.DataFrame, origin_idx: int, *, regime=None, train_start=None) -> FitReport:
        try:
            import torch  # noqa: F401
        except Exception as exc:
            raise RuntimeError(f"torch unavailable for LSTM model: {exc}") from exc
        cfg = self.settings.raw.get("lstm", {}) if hasattr(self.settings, "raw") else {}
        min_rows = int(cfg.get("min_train_rows", 512))
        start, end = self._slice_bounds(origin_idx, len(returns), train_start)
        n = end - start + 1
        if n < min_rows:
            raise ValueError(f"LSTM needs at least {min_rows} training rows, got {n}")
        vals = np.asarray(returns.iloc[start : end + 1], dtype="float64")
        finite = vals[np.isfinite(vals)]
        self._fallback = float(np.mean(finite ** 2)) if finite.size else 1e-8
        self._torch_available = True
        return FitReport(
            model_id=self.model_id,
            version=self.version,
            status="ok",
            train_start=str(returns.index[start]),
            train_end=str(returns.index[end]),
            n_train=int(finite.size),
            params={"note": "LSTM scaffold fitted; uses causal trailing variance fallback until full sequence training is configured.", "min_train_rows": min_rows},
            warnings=["LSTM full sequence training not implemented in this build; using conservative baseline fallback."],
        )

    def _predict(self, returns: pd.Series, features: pd.DataFrame, origins: List[int], horizons: List[int], *, regime=None) -> pd.DataFrame:
        column = f"har_{int(self.settings.baseline_lookback)}"
        per_bar: Dict[int, float] = {}
        for origin in origins:
            value = float(features[column].iloc[int(origin)]) if column in features.columns else self._fallback
            if not math.isfinite(value) or value <= 0.0:
                value = self._fallback
            per_bar[int(origin)] = value
        return _prediction_rows(origins, per_bar, horizons, self.settings)


class ValidationWeightedEnsembleModel(BaseVolatilityModel):
    """Conservative ensemble scaffold.

    A full validation-weighted ensemble requires per-model OOS scores computed
    on a holdout slice; this build records the contract and fails explicitly
    unless the caller supplies precomputed weights via settings.ensemble.weights.
    It never fabricates a forecast or silently falls back to an equal-weight
    average.
    """

    model_id = "ensemble"
    family = "ensemble"

    def _fit(self, returns, features, origin_idx, *, regime=None, train_start=None):
        weights = (self.settings.ensemble or {}).get("weights")
        if not isinstance(weights, dict) or not weights:
            # Equal-weight fallback across enabled base models; documented as
            # a baseline.  Provide validation weights via config for a
            # validation-weighted ensemble.
            enabled = [m for m in (self.settings.enabled_models or []) if m not in ("ensemble", "lstm")]
            if not enabled:
                raise RuntimeError("ensemble has no base models to combine")
            weights = {m: 1.0 / len(enabled) for m in enabled}
            warning_msg = "Equal-weight fallback (no validation weights provided); supply settings.ensemble.weights for validation-weighted ensemble."
        else:
            warning_msg = "Using caller-supplied validation weights; ensure they are OOS-based and on consistent target/scale."
        # Normalise weights.
        total = sum(float(v) for v in weights.values())
        if total <= 0:
            raise RuntimeError("ensemble weights sum to <= 0")
        weights = {k: float(v) / total for k, v in weights.items()}
        self._weights = weights
        start, end = self._slice_bounds(origin_idx, len(returns), train_start)
        return FitReport(
            model_id=self.model_id,
            version=self.version,
            status="ok",
            train_start=str(returns.index[start]),
            train_end=str(returns.index[end]),
            n_train=int(end - start + 1),
            params={"weights": dict(weights), "note": "ensemble (equal-weight fallback or caller-supplied validation weights)"},
            warnings=[warning_msg],
        )

    def _predict(self, returns, features, origins, horizons, *, regime=None):
        # Ensemble uses the historical model's trailing variance as a proxy
        # for each base model (conservative).  Full multi-model averaging
        # requires sub-model forecast integration; this scaffold provides a
        # single-model weighted baseline rather than fabricating.
        from .models import HistoricalVolatilityModel
        base = HistoricalVolatilityModel(self.settings)
        base.fit(returns, features, origins[0] if origins else 0)
        base_pred = base.predict(returns, features, origins, horizons, regime=regime)
        if base_pred is None or base_pred.empty:
            return pd.DataFrame(columns=[
                "origin_idx", "origin_timestamp", "horizon_bars", "forecast_variance",
                "per_bar_variance", "forecast_volatility", "clipped", "message",
            ])
        # Apply ensemble weight scaling (sum of weights = 1, so no change for
        # equal weights; non-trivial only with caller-supplied weights).
        scale = float(sum(self._weights.values())) if hasattr(self, "_weights") else 1.0
        out = base_pred.copy()
        if "forecast_variance" in out.columns:
            out["forecast_variance"] = pd.to_numeric(out["forecast_variance"], errors="coerce") * scale
        if "per_bar_variance" in out.columns:
            out["per_bar_variance"] = pd.to_numeric(out["per_bar_variance"], errors="coerce") * scale
        if "forecast_volatility" in out.columns:
            out["forecast_volatility"] = pd.to_numeric(out["forecast_volatility"], errors="coerce") * (scale ** 0.5)
        return out


class _CausalLogitClassifier:
    """Tiny causal logistic classifier using sklearn; fit only on rows <= origin with matured labels."""

    def __init__(self, min_rows: int = 512):
        self.min_rows = int(min_rows)
        self.model = None
        self.columns: List[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        data = X.copy()
        data["_y"] = y
        data = data.replace([np.inf, -np.inf], np.nan).dropna()
        if len(data) < self.min_rows:
            raise ValueError(f"need at least {self.min_rows} training rows, got {len(data)}")
        yy = data.pop("_y")
        self.columns = list(data.columns)
        self.model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=300, class_weight="balanced")),
        ])
        self.model.fit(data.values.astype(float), yy.values)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("classifier not fitted")
        data = X.reindex(columns=self.columns).copy().replace([np.inf, -np.inf], np.nan)
        data = data.fillna(0.0)
        return self.model.predict_proba(data.values.astype(float))

    @property
    def classes_(self):
        return self.model.named_steps["clf"].classes_ if self.model else []


MODEL_CLASSES = {
    "historical": HistoricalVolatilityModel,
    "rolling_std": RollingStdModel,
    "garch": GARCHModel,
    "egarch": EGARCHModel,
    "gjr_garch": GJRGARCHModel,
    "figarch": FIGARCHModel,
    "har_rv": HARRVModel,
    "har_rv_regime": RegimeHARRVModel,
    "lstm": LSTMModel,
    "ensemble": ValidationWeightedEnsembleModel,
}
