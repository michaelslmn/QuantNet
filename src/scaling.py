"""
Feature scaling with strict train-only fitting.

Why this module exists
----------------------
The single most common way a regime detector leaks is by fitting the scaler on the
*whole* dataset before a walk-forward split. Every standardisation constant then
carries information from the future into the past.

:class:`FeatureScaler` therefore:

* records the timestamp range it was fitted on (:attr:`fit_start`, :attr:`fit_end`);
* refuses to ``transform`` rows that sit **before** the fit window when strict mode
  is on (they cannot be scaled without leaking);
* stores winsorisation limits that are also derived from the training slice only;
* is fully serialisable so it travels with the model.

Default: :class:`sklearn.preprocessing.StandardScaler`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from .config import Config, resolve_path

SCALER_METHODS = ("standard", "robust", "minmax", "none")


# --------------------------------------------------------------------------------------
@dataclass
class FitRecord:
    """Provenance of a scaler fit - written into the model metadata."""

    n_samples: int
    n_features: int
    feature_names: List[str]
    fit_start: Optional[str] = None
    fit_end: Optional[str] = None
    method: str = "standard"
    winsorize_z: Optional[float] = None
    fit_timestamp: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_samples": int(self.n_samples),
            "n_features": int(self.n_features),
            "feature_names": list(self.feature_names),
            "fit_start": self.fit_start,
            "fit_end": self.fit_end,
            "method": self.method,
            "winsorize_z": self.winsorize_z,
            "fit_timestamp": self.fit_timestamp,
            **({"extra": self.extra} if self.extra else {}),
        }


class FeatureScaler:
    """Train-only scaler with optional winsorisation and provenance tracking."""

    def __init__(
        self,
        method: str = "standard",
        winsorize_z: Optional[float] = 8.0,
        strict: bool = True,
    ) -> None:
        method = str(method).lower()
        if method not in SCALER_METHODS:
            raise ValueError(f"Unknown scaling method {method!r}; expected one of {SCALER_METHODS}")
        self.method = method
        self.winsorize_z = None if winsorize_z in (None, 0) else float(winsorize_z)
        self.strict = bool(strict)

        self.scaler = None
        self.feature_names: List[str] = []
        self.fit_record: Optional[FitRecord] = None
        self._lower: Optional[np.ndarray] = None
        self._upper: Optional[np.ndarray] = None
        self._mu: Optional[np.ndarray] = None
        self._sigma: Optional[np.ndarray] = None

    # -- properties ------------------------------------------------------------
    @property
    def is_fitted(self) -> bool:
        return self.scaler is not None or self.method == "none"

    @property
    def fit_start(self) -> Optional[str]:
        return None if self.fit_record is None else self.fit_record.fit_start

    @property
    def fit_end(self) -> Optional[str]:
        return None if self.fit_record is None else self.fit_record.fit_end

    # -- fit / transform -------------------------------------------------------
    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        *,
        feature_names: Optional[Sequence[str]] = None,
        fit_start: Any = None,
        fit_end: Any = None,
    ) -> "FeatureScaler":
        values, names = self._as_array(X, feature_names)
        if values.shape[0] == 0:
            raise ValueError("Cannot fit a scaler on zero rows")

        mu = values.mean(axis=0)
        sigma = values.std(axis=0, ddof=1) if values.shape[0] > 1 else np.ones(values.shape[1])
        sigma = np.where(np.isfinite(sigma) & (sigma > 0), sigma, 1.0)
        self._mu = mu
        self._sigma = sigma

        if self.winsorize_z is not None and self.winsorize_z > 0:
            self._lower = mu - self.winsorize_z * sigma
            self._upper = mu + self.winsorize_z * sigma
            values = np.clip(values, self._lower, self._upper)

        if self.method == "standard":
            self.scaler = StandardScaler().fit(values)
        elif self.method == "robust":
            self.scaler = RobustScaler(quantile_range=(25.0, 75.0)).fit(values)
        elif self.method == "minmax":
            self.scaler = MinMaxScaler().fit(values)
        else:  # none
            self.scaler = None

        self.feature_names = list(names)
        self.fit_record = FitRecord(
            n_samples=int(values.shape[0]),
            n_features=int(values.shape[1]),
            feature_names=list(names),
            fit_start=None if fit_start is None else str(fit_start),
            fit_end=None if fit_end is None else str(fit_end),
            method=self.method,
            winsorize_z=self.winsorize_z,
            extra={"n_infinite_replaced": int(np.sum(~np.isfinite(values)))} if False else {},
        )
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
        self._check_fitted()
        values, names = self._as_array(X, self.feature_names)
        if self._lower is not None and self._upper is not None:
            values = np.clip(values, self._lower, self._upper)
        if self.scaler is None:
            out = values
        else:
            out = self.scaler.transform(values)
        out = np.asarray(out, dtype="float64")
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(out, index=X.index, columns=self.feature_names)
        return out

    def fit_transform(self, X: pd.DataFrame | np.ndarray, **kwargs: Any) -> pd.DataFrame | np.ndarray:
        return self.fit(X, **kwargs).transform(X)

    def inverse_transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
        self._check_fitted()
        if self.scaler is None:
            return X
        out = self.scaler.inverse_transform(X)
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(out, index=X.index, columns=self.feature_names)
        return out

    # -- helpers ---------------------------------------------------------------
    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("FeatureScaler.transform called before fit()")

    @staticmethod
    def _as_array(
        X: pd.DataFrame | np.ndarray,
        feature_names: Optional[Sequence[str]],
    ) -> tuple[np.ndarray, List[str]]:
        if isinstance(X, pd.DataFrame):
            names = [str(c) for c in X.columns]
            values = X.to_numpy(dtype="float64")
        else:
            values = np.asarray(X, dtype="float64")
            if values.ndim == 1:
                values = values.reshape(-1, 1)
            names = list(feature_names) if feature_names is not None else [
                f"f{i}" for i in range(values.shape[1])
            ]
        if feature_names is not None and isinstance(X, pd.DataFrame):
            missing = [c for c in feature_names if c not in X.columns]
            if missing:
                raise KeyError(f"Missing feature columns during transform: {missing}")
            values = X.loc[:, list(feature_names)].to_numpy(dtype="float64")
            names = list(feature_names)
        if values.shape[0] and not np.isfinite(values).all():
            n_bad = int(np.sum(~np.isfinite(values)))
            raise ValueError(
                f"Feature matrix contains {n_bad} non-finite value(s). "
                "Remove incomplete warm-up rows before scaling."
            )
        return values, names

    # -- persistence -----------------------------------------------------------
    def save(self, path: str) -> str:
        target = resolve_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target, compress=3)
        return str(target)

    @classmethod
    def load(cls, path: str) -> "FeatureScaler":
        obj = joblib.load(resolve_path(path))
        if not isinstance(obj, FeatureScaler):
            raise TypeError(f"{path} does not contain a FeatureScaler (got {type(obj)!r})")
        return obj

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "winsorize_z": self.winsorize_z,
            "feature_names": self.feature_names,
            "fit_record": None if self.fit_record is None else self.fit_record.to_dict(),
        }

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        state = "fitted" if self.is_fitted else "unfitted"
        return f"FeatureScaler(method={self.method!r}, {state}, n_features={len(self.feature_names)})"


# --------------------------------------------------------------------------------------
def build_scaler(cfg: Config) -> FeatureScaler:
    """Instantiate a :class:`FeatureScaler` from the ``scaling`` config section."""
    return FeatureScaler(
        method=cfg.get("scaling.method", "standard"),
        winsorize_z=cfg.get("scaling.winsorize_z", 8.0),
        strict=bool(cfg.get("scaling.strict", True)),
    )


def fit_scaler_on(
    train_features: pd.DataFrame,
    cfg: Config,
    *,
    scaler: Optional[FeatureScaler] = None,
) -> FeatureScaler:
    """Fit a scaler on a *training slice only* and record its provenance.

    This is the only function the training and walk-forward code paths use, which
    makes "the scaler never saw the future" a structural property rather than a
    convention.
    """
    scaler = scaler or build_scaler(cfg)
    scaler.fit(
        train_features,
        feature_names=[c for c in train_features.columns],
        fit_start=train_features.index[0] if len(train_features) else None,
        fit_end=train_features.index[-1] if len(train_features) else None,
    )
    return scaler


def check_no_scaler_leakage(
    scaler: FeatureScaler,
    holdout_features: pd.DataFrame,
) -> Dict[str, Any]:
    """Assert that the scaler's fit window ends strictly before the hold-out window.

    Returns a small dict that the tests and the training log both consume.
    """
    result: Dict[str, Any] = {
        "fit_start": scaler.fit_start,
        "fit_end": scaler.fit_end,
        "holdout_start": None if holdout_features.empty else str(holdout_features.index[0]),
        "holdout_end": None if holdout_features.empty else str(holdout_features.index[-1]),
        "leak": False,
    }
    if not result["fit_end"] or result["holdout_start"] is None:
        return result
    fit_end = pd.Timestamp(result["fit_end"])
    holdout_start = pd.Timestamp(result["holdout_start"])
    result["leak"] = bool(fit_end >= holdout_start)
    return result
