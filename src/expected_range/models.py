"""Candidate models for expected high/low ranges.

Two candidates are fitted per horizon:

* ``volatility`` - a ridge model on horizon-scaled HAR realized variance, ATR and
  regime flags.  This is the statistically fitted version of approach A; a bare
  ATR multiplier is never used as a confidence interval.
* ``quantile`` - LightGBM quantile heads for the lower, median and upper future
  high/low log offsets (approach B).

Both candidates are subsequently calibrated with joint split conformal scores
(approach C) in :mod:`src.expected_range.calibration`.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .config import ExpectedRangeSettings
from .features import FeatureBundle


class ExpectedRangeModelError(RuntimeError):
    """A candidate model could not be fitted or used."""


def _finite_medians(values: np.ndarray) -> np.ndarray:
    medians = np.nanmedian(values, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    return medians


def _matrix(frame: pd.DataFrame, columns: Sequence[str], indices: Sequence[int]) -> np.ndarray:
    values = np.array(
        frame.loc[:, list(columns)].to_numpy(dtype="float64")[np.asarray(indices, dtype="int64")],
        copy=True,
    )
    values[~np.isfinite(values)] = np.nan
    return values


def _impute_train(values: np.ndarray, medians: np.ndarray) -> np.ndarray:
    out = values.copy()
    missing = ~np.isfinite(out)
    if missing.any():
        rows, cols = np.where(missing)
        out[rows, cols] = medians[cols]
    return out


def horizon_design_frame(
    bundle: FeatureBundle, horizon_bars: int, settings: ExpectedRangeSettings
) -> pd.DataFrame:
    """Add horizon-scaled volatility columns to a causal feature frame."""
    frame = bundle.frame.copy()
    cfg = settings.models["volatility"]
    weights = [float(value) for value in cfg["har_weights"]]
    total_weight = float(np.sum(weights))
    weights = [value / total_weight for value in weights]
    windows = [int(value) for value in cfg["har_windows"]]
    variance = pd.Series(0.0, index=frame.index, dtype="float64")
    valid = pd.Series(True, index=frame.index, dtype=bool)
    for weight, window in zip(weights, windows):
        column = f"rv_sq_{window}"
        if column in frame.columns:
            component = frame[column]
        else:
            component = (
                frame["ret_1"].pow(2).rolling(window, min_periods=window).mean()
                if "ret_1" in frame.columns
                else pd.Series(np.nan, index=frame.index)
            )
        variance = variance.add(weight * component.fillna(0.0), fill_value=0.0)
        valid &= component.notna()
    variance = variance.where(valid)
    horizon = float(horizon_bars)
    frame["expected_sigma_h"] = np.sqrt(np.maximum(variance.to_numpy(), 0.0) * horizon)
    frame["atr_sigma_h"] = (
        bundle.atr_pct.to_numpy() * np.sqrt(horizon) * float(cfg["atr_weight"])
    )
    range_columns = [c for c in frame.columns if c.startswith("range_pct_")]
    frame["range_pct"] = (
        frame[range_columns[0]] if range_columns else pd.Series(np.nan, index=frame.index)
    )
    return frame.replace([np.inf, -np.inf], np.nan)


def volatility_columns(frame: pd.DataFrame) -> list[str]:
    wanted = [
        "expected_sigma_h",
        "atr_sigma_h",
        "range_pct",
        "ret_24",
        "market_bull",
        "market_bear",
        "vol_high",
        "vol_low",
        "adx",
    ]
    return [column for column in wanted if column in frame.columns]


def quantile_columns(frame: pd.DataFrame, settings: ExpectedRangeSettings) -> list[str]:
    extra = ["expected_sigma_h", "atr_sigma_h", "range_pct"]
    del settings  # The horizon-specific design frame already carries all settings.
    columns = [column for column in frame.columns]
    for column in extra:
        if column in frame.columns and column not in columns:
            columns.append(column)
    return columns


class CandidateModel:
    """Common interface used by the walk-forward engine."""

    name = "candidate"
    feature_columns: list[str] = []

    def fit(
        self,
        frame: pd.DataFrame,
        columns: Sequence[str],
        train: np.ndarray,
        targets: Mapping[str, np.ndarray],
        settings: ExpectedRangeSettings,
    ) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def predict_many(self, values: np.ndarray) -> Dict[str, np.ndarray]:
        raise NotImplementedError  # pragma: no cover - abstract

    def predict_one(self, values: np.ndarray) -> Dict[str, float]:
        output = self.predict_many(np.asarray(values, dtype="float64").reshape(1, -1))
        result: Dict[str, float] = {}
        for key in ("lower", "median", "upper"):
            value = float(np.asarray(output[key])[0])
            result[key] = value if np.isfinite(value) else np.nan
        return _enforce_order(result)

    def version(self) -> str:
        return self.name


def _enforce_order(values: Dict[str, float]) -> Dict[str, float]:
    lower = float(values.get("lower", np.nan))
    median = float(values.get("median", np.nan))
    upper = float(values.get("upper", np.nan))
    if np.isfinite(median):
        if np.isfinite(lower):
            lower = min(lower, median)
        if np.isfinite(upper):
            upper = max(upper, median)
    if np.isfinite(lower) and np.isfinite(upper):
        upper = max(upper, lower)
    return {"lower": lower, "median": median, "upper": upper}


class VolatilityRangeModel(CandidateModel):
    """Horizon-scaled HAR + ATR ridge model with causal regime flags."""

    name = "volatility"

    def __init__(self) -> None:
        self.models: Dict[str, Ridge] = {}
        self.medians: np.ndarray = np.array([])
        self.feature_columns: list[str] = []
        self.n_train = 0

    def fit(
        self,
        frame: pd.DataFrame,
        columns: Sequence[str],
        train: np.ndarray,
        targets: Mapping[str, np.ndarray],
        settings: ExpectedRangeSettings,
    ) -> None:
        self.feature_columns = list(columns)
        raw = _matrix(frame, columns, train)
        if raw.shape[0] < 10:
            raise ExpectedRangeModelError("volatility model needs at least 10 training rows")
        self.medians = _finite_medians(raw)
        X = _impute_train(raw, self.medians)
        alpha = float(settings.models["volatility"]["ridge_alpha"])
        for key in ("lower", "median", "upper"):
            y = np.asarray(targets[key], dtype="float64")[train]
            if not np.isfinite(y).any():
                raise ExpectedRangeModelError(f"no finite {key} target in training rows")
            model = Ridge(alpha=alpha)
            model.fit(X, y)
            self.models[key] = model
        self.n_train = int(len(train))

    def predict_many(self, values: np.ndarray) -> Dict[str, np.ndarray]:
        if not self.models:
            raise ExpectedRangeModelError("volatility model is not fitted")
        values = np.array(values, dtype="float64", copy=True)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        missing = ~np.isfinite(values)
        if missing.any():
            rows, cols = np.where(missing)
            values[rows, cols] = self.medians[cols]
        return {key: np.asarray(model.predict(values), dtype="float64") for key, model in self.models.items()}

    def version(self) -> str:
        payload = {"model": self.name, "n_train": self.n_train, "columns": self.feature_columns}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]
        return f"volatility-ridge-{digest}"

    def regime_adjustment(self) -> Dict[str, Any]:
        if "median" not in self.models:
            return {}
        coefficients = dict(zip(self.feature_columns, self.models["median"].coef_.tolist()))
        keys = ["market_bull", "market_bear", "vol_high", "vol_low", "adx"]
        return {key: float(coefficients[key]) for key in keys if key in coefficients}


class QuantileRangeModel(CandidateModel):
    """LightGBM conditional quantile heads for the three range boundaries."""

    name = "quantile"

    def __init__(self, settings: ExpectedRangeSettings) -> None:
        self.settings = settings
        self.models: Dict[str, Any] = {}
        self.medians: np.ndarray = np.array([])
        self.feature_columns: list[str] = []
        self.n_train = 0

    @property
    def quantiles(self) -> list[float]:
        return [float(value) for value in self.settings.targets["quantiles"]]

    def fit(
        self,
        frame: pd.DataFrame,
        columns: Sequence[str],
        train: np.ndarray,
        targets: Mapping[str, np.ndarray],
        settings: ExpectedRangeSettings,
    ) -> None:
        try:
            import lightgbm as lgb
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ExpectedRangeModelError("lightgbm is not installed") from exc
        self.feature_columns = list(columns)
        raw = _matrix(frame, columns, train)
        if raw.shape[0] < 20:
            raise ExpectedRangeModelError("quantile model needs at least 20 training rows")
        self.medians = _finite_medians(raw)
        X = _impute_train(raw, self.medians)
        cfg = settings.models["quantile"]
        params = {
            "objective": "quantile",
            "n_estimators": int(cfg["n_estimators"]),
            "learning_rate": float(cfg["learning_rate"]),
            "num_leaves": int(cfg["num_leaves"]),
            "min_child_samples": int(cfg["min_child_samples"]),
            "subsample": float(cfg["subsample"]),
            "colsample_bytree": float(cfg["colsample_bytree"]),
            "reg_lambda": float(cfg["reg_lambda"]),
            "random_state": int(cfg["random_state"]),
            "verbosity": int(cfg.get("verbosity", -1)),
            "n_jobs": 1,
        }
        for name, quantile in zip(("lower", "median", "upper"), self.quantiles):
            y = np.asarray(targets[name], dtype="float64")[train]
            if not np.isfinite(y).any():
                raise ExpectedRangeModelError(f"no finite {name} target in training rows")
            model = lgb.LGBMRegressor(**{**params, "alpha": quantile})
            model.fit(X, y)
            self.models[name] = model
        self.n_train = int(len(train))

    def predict_many(self, values: np.ndarray) -> Dict[str, np.ndarray]:
        if not self.models:
            raise ExpectedRangeModelError("quantile model is not fitted")
        values = np.array(values, dtype="float64", copy=True)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        missing = ~np.isfinite(values)
        if missing.any():
            rows, cols = np.where(missing)
            values[rows, cols] = self.medians[cols]
        out = {
            name: np.asarray(model.predict(values), dtype="float64")
            for name, model in self.models.items()
        }
        lower, median, upper = out["lower"], out["median"], out["upper"]
        median = np.maximum(np.minimum(median, upper), lower)
        upper = np.maximum(upper, median)
        lower = np.minimum(lower, median)
        return {"lower": lower, "median": median, "upper": upper}

    def version(self) -> str:
        cfg = self.settings.models["quantile"]
        payload = {
            "model": self.name,
            "params": cfg,
            "quantiles": self.quantiles,
            "n_train": self.n_train,
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]
        return f"quantile-lgbm-{digest}"

    def regime_adjustment(self) -> Dict[str, Any]:
        return {
            "regime_features": ["market_bull", "market_bear", "vol_high", "vol_low"],
            "note": "regime flags are causal model inputs; no shared volatility assumption",
        }


def build_candidate(
    name: str, settings: ExpectedRangeSettings
) -> CandidateModel:
    if name == "volatility":
        return VolatilityRangeModel()
    if name == "quantile":
        return QuantileRangeModel(settings)
    raise ExpectedRangeModelError(f"unknown candidate model {name!r}")
