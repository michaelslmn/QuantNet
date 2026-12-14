"""Point and quantile forecast models for forward log returns.

Families
--------
``zero``
    The mandatory baseline: predict a zero log return for every origin.  Any
    model that cannot beat it has no demonstrated edge.
``ridge``
    Ridge regression on median-imputed, standard-scaled features.  Both the
    imputer and the scaler are fitted on the training window only.
``lightgbm``
    Gradient boosting with a Huber (default) or L2 objective and chronological
    early stopping.
``xgboost``
    Gradient boosting with squared error and chronological early stopping.
``quantile``
    Three LightGBM quantile regressors (Q10/Q50/Q90); the Q50 head is the point
    forecast and Q10/Q90 form an asymmetric interval.
``catboost``
    Optional CatBoost regressor; disabled by default.

Every model sees only rows supplied by the walk-forward engine, which has
already purged overlapping labels.  No model writes to the ledger; that is the
sole responsibility of :mod:`src.expected_return.walk_forward`.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .config import ExpectedReturnSettings, model_label

_NORMAL_80_Z = 1.2815515655446004


class ExpectedReturnModelError(RuntimeError):
    """A model could not be fitted or could not predict."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _library_version(package: str) -> Optional[str]:
    try:
        return metadata.version(package)
    except Exception:  # pragma: no cover - package metadata missing
        return None


def _params_hash(params: Mapping[str, Any]) -> str:
    blob = json.dumps(dict(params), sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


@dataclass
class FitReport:
    model_id: str
    version: str
    ok: bool
    message: str = ""
    train_start: Optional[str] = None
    train_end: Optional[str] = None
    validation_start: Optional[str] = None
    validation_end: Optional[str] = None
    n_train: int = 0
    n_validation: int = 0
    fit_timestamp: str = ""
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


class BaseExpectedReturnModel:
    model_id = "base"

    def __init__(self, params: Optional[Mapping[str, Any]] = None) -> None:
        self.params = dict(params or {})
        self.report: Optional[FitReport] = None
        self._fitted = False

    # -- lifecycle -------------------------------------------------------------
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        train_index: Optional[Any] = None,
        validation_index: Optional[Any] = None,
    ) -> FitReport:
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict_quantiles(self, X: np.ndarray) -> Dict[float, np.ndarray]:
        mean = self.predict(X)
        return {0.5: mean}

    def feature_importance(self) -> Dict[str, float]:
        return {}

    def version(self) -> str:
        return f"{self.model_id}-{_params_hash(self.params)}"

    # -- helpers ---------------------------------------------------------------
    @staticmethod
    def _as_2d(X: Any) -> np.ndarray:
        out = np.asarray(X, dtype="float64")
        if out.ndim == 1:
            out = out.reshape(-1, 1)
        return out

    @staticmethod
    def _as_1d(y: Any) -> np.ndarray:
        return np.asarray(y, dtype="float64").reshape(-1)


class ZeroModel(BaseExpectedReturnModel):
    """Predict a zero forward log return."""

    model_id = "zero"

    def fit(self, X, y, *, X_val=None, y_val=None, train_index=None, validation_index=None):
        self._fitted = True
        self.report = FitReport(
            model_id=self.model_id,
            version=self.version(),
            ok=True,
            train_start=str(train_index[0]) if train_index is not None and len(train_index) else None,
            train_end=str(train_index[-1]) if train_index is not None and len(train_index) else None,
            n_train=int(len(self._as_1d(y))),
            fit_timestamp=_utc_now(),
            notes=["Zero-return baseline; features are ignored."],
        )
        return self.report

    def predict(self, X):
        X = self._as_2d(X)
        return np.zeros(len(X), dtype="float64")


class RidgeModel(BaseExpectedReturnModel):
    """Ridge regression with train-only imputation and scaling."""

    model_id = "ridge"

    def fit(self, X, y, *, X_val=None, y_val=None, train_index=None, validation_index=None):
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        X = self._as_2d(X)
        y = self._as_1d(y)
        if len(X) == 0:
            raise ExpectedReturnModelError("ridge received an empty training set")
        alpha = float(self.params.get("alpha", 1.0))
        pipeline = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            Ridge(alpha=alpha),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipeline.fit(X, y)
        self._pipeline = pipeline
        self._fitted = True
        self.report = FitReport(
            model_id=self.model_id,
            version=self.version(),
            ok=True,
            train_start=str(train_index[0]) if train_index is not None and len(train_index) else None,
            train_end=str(train_index[-1]) if train_index is not None and len(train_index) else None,
            validation_start=str(validation_index[0]) if validation_index is not None and len(validation_index) else None,
            validation_end=str(validation_index[-1]) if validation_index is not None and len(validation_index) else None,
            n_train=int(len(X)),
            n_validation=int(len(X_val)) if X_val is not None else 0,
            fit_timestamp=_utc_now(),
            notes=[
                f"alpha={alpha}",
                "SimpleImputer(median) and StandardScaler fitted on training rows only.",
            ],
        )
        return self.report

    def predict(self, X):
        X = self._as_2d(X)
        return np.asarray(self._pipeline.predict(X), dtype="float64")

    def feature_importance(self) -> Dict[str, float]:
        try:
            coef = np.abs(np.asarray(self._pipeline[-1].coef_, dtype="float64"))
        except Exception:  # pragma: no cover - defensive
            return {}
        total = float(coef.sum())
        if total <= 0:
            return {}
        names = getattr(self, "_feature_names", None)
        if not names or len(names) != coef.size:
            names = [f"x{i}" for i in range(coef.size)]
        return {str(n): float(v / total) for n, v in zip(names, coef)}

    def set_feature_names(self, names: Sequence[str]) -> None:
        self._feature_names = list(names)


class _BoostingModel(BaseExpectedReturnModel):
    library = ""
    package = ""

    def _notes(self) -> List[str]:
        version = _library_version(self.package)
        return [f"{self.library} {version or 'unknown version'}"]


class LightGBMModel(_BoostingModel):
    model_id = "lightgbm"
    library = "lightgbm"
    package = "lightgbm"

    def fit(self, X, y, *, X_val=None, y_val=None, train_index=None, validation_index=None):
        import lightgbm as lgb

        X = self._as_2d(X)
        y = self._as_1d(y)
        if len(X) == 0:
            raise ExpectedReturnModelError("lightgbm received an empty training set")
        params = dict(self.params)
        objective = str(params.get("objective", "huber"))
        model_kwargs: Dict[str, Any] = {
            "n_estimators": int(params.get("n_estimators", 400)),
            "learning_rate": float(params.get("learning_rate", 0.03)),
            "num_leaves": int(params.get("num_leaves", 31)),
            "min_child_samples": int(params.get("min_child_samples", 40)),
            "subsample": float(params.get("subsample", 0.8)),
            "subsample_freq": 1,
            "colsample_bytree": float(params.get("colsample_bytree", 0.8)),
            "reg_lambda": float(params.get("reg_lambda", 1.0)),
            "objective": objective,
            "random_state": int(params.get("random_state", 42)),
            "n_jobs": -1,
            "verbose": -1,
        }
        if objective == "huber":
            model_kwargs["alpha"] = float(params.get("huber_alpha", 1.0))
        model = lgb.LGBMRegressor(**model_kwargs)
        fit_kwargs: Dict[str, Any] = {}
        notes = self._notes()
        if X_val is not None and y_val is not None and len(X_val) >= 20:
            rounds = int(params.get("early_stopping_rounds", 40))
            model_kwargs_stop = lgb.early_stopping(rounds, verbose=False)
            fit_kwargs["eval_set"] = [(self._as_2d(X_val), self._as_1d(y_val))]
            fit_kwargs["callbacks"] = [model_kwargs_stop]
            notes.append(f"early stopping with {rounds} rounds on a chronological tail.")
        else:
            notes.append("no validation slice; fixed number of boosting rounds.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X, y, **fit_kwargs)
        self._model = model
        self._fitted = True
        self.report = FitReport(
            model_id=self.model_id,
            version=self.version(),
            ok=True,
            train_start=str(train_index[0]) if train_index is not None and len(train_index) else None,
            train_end=str(train_index[-1]) if train_index is not None and len(train_index) else None,
            validation_start=str(validation_index[0]) if validation_index is not None and len(validation_index) else None,
            validation_end=str(validation_index[-1]) if validation_index is not None and len(validation_index) else None,
            n_train=int(len(X)),
            n_validation=int(len(X_val)) if X_val is not None else 0,
            fit_timestamp=_utc_now(),
            notes=notes,
        )
        return self.report

    def predict(self, X):
        X = self._as_2d(X)
        return np.asarray(self._model.predict(X), dtype="float64")

    def feature_importance(self) -> Dict[str, float]:
        try:
            values = np.asarray(self._model.feature_importances_, dtype="float64")
        except Exception:  # pragma: no cover - defensive
            return {}
        total = float(values.sum())
        if total <= 0:
            return {}
        names = getattr(self, "_feature_names", None)
        if not names or len(names) != values.size:
            names = [f"x{i}" for i in range(values.size)]
        return {str(n): float(v / total) for n, v in zip(names, values)}

    def set_feature_names(self, names: Sequence[str]) -> None:
        self._feature_names = list(names)


class XGBoostModel(_BoostingModel):
    model_id = "xgboost"
    library = "xgboost"
    package = "xgboost"

    def fit(self, X, y, *, X_val=None, y_val=None, train_index=None, validation_index=None):
        import xgboost as xgb

        X = self._as_2d(X)
        y = self._as_1d(y)
        if len(X) == 0:
            raise ExpectedReturnModelError("xgboost received an empty training set")
        params = dict(self.params)
        model = xgb.XGBRegressor(
            n_estimators=int(params.get("n_estimators", 400)),
            learning_rate=float(params.get("learning_rate", 0.03)),
            max_depth=int(params.get("max_depth", 6)),
            min_child_weight=float(params.get("min_child_weight", 5)),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            reg_lambda=float(params.get("reg_lambda", 1.0)),
            objective=str(params.get("objective", "reg:squarederror")),
            tree_method="hist",
            random_state=int(params.get("random_state", 42)),
            n_jobs=-1,
            verbosity=0,
            eval_metric="rmse",
        )
        notes = self._notes()
        fit_kwargs: Dict[str, Any] = {"verbose": False}
        if X_val is not None and y_val is not None and len(X_val) >= 20:
            rounds = int(params.get("early_stopping_rounds", 40))
            model.set_params(early_stopping_rounds=rounds)
            fit_kwargs["eval_set"] = [(self._as_2d(X_val), self._as_1d(y_val))]
            notes.append(f"early stopping with {rounds} rounds on a chronological tail.")
        else:
            notes.append("no validation slice; fixed number of boosting rounds.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X, y, **fit_kwargs)
        self._model = model
        self._fitted = True
        self.report = FitReport(
            model_id=self.model_id,
            version=self.version(),
            ok=True,
            train_start=str(train_index[0]) if train_index is not None and len(train_index) else None,
            train_end=str(train_index[-1]) if train_index is not None and len(train_index) else None,
            validation_start=str(validation_index[0]) if validation_index is not None and len(validation_index) else None,
            validation_end=str(validation_index[-1]) if validation_index is not None and len(validation_index) else None,
            n_train=int(len(X)),
            n_validation=int(len(X_val)) if X_val is not None else 0,
            fit_timestamp=_utc_now(),
            notes=notes,
        )
        return self.report

    def predict(self, X):
        X = self._as_2d(X)
        return np.asarray(self._model.predict(X), dtype="float64")

    def feature_importance(self) -> Dict[str, float]:
        try:
            values = np.asarray(self._model.feature_importances_, dtype="float64")
        except Exception:  # pragma: no cover - defensive
            return {}
        total = float(values.sum())
        if total <= 0:
            return {}
        names = getattr(self, "_feature_names", None)
        if not names or len(names) != values.size:
            names = [f"x{i}" for i in range(values.size)]
        return {str(n): float(v / total) for n, v in zip(names, values)}

    def set_feature_names(self, names: Sequence[str]) -> None:
        self._feature_names = list(names)


class QuantileModel(_BoostingModel):
    """LightGBM Q10/Q50/Q90 regression."""

    model_id = "quantile"
    library = "lightgbm"
    package = "lightgbm"

    def fit(self, X, y, *, X_val=None, y_val=None, train_index=None, validation_index=None):
        import lightgbm as lgb

        X = self._as_2d(X)
        y = self._as_1d(y)
        if len(X) == 0:
            raise ExpectedReturnModelError("quantile received an empty training set")
        params = dict(self.params)
        quantiles = [float(q) for q in params.get("quantiles", [0.1, 0.5, 0.9])]
        models: Dict[float, Any] = {}
        notes = self._notes()
        for q in quantiles:
            model = lgb.LGBMRegressor(
                n_estimators=int(params.get("n_estimators", 300)),
                learning_rate=float(params.get("learning_rate", 0.03)),
                num_leaves=int(params.get("num_leaves", 31)),
                min_child_samples=int(params.get("min_child_samples", 40)),
                subsample=float(params.get("subsample", 0.8)),
                subsample_freq=1,
                colsample_bytree=float(params.get("colsample_bytree", 0.8)),
                reg_lambda=float(params.get("reg_lambda", 1.0)),
                objective="quantile",
                alpha=q,
                random_state=int(params.get("random_state", 42)) + int(round(q * 100)),
                n_jobs=-1,
                verbose=-1,
            )
            fit_kwargs: Dict[str, Any] = {}
            if X_val is not None and y_val is not None and len(X_val) >= 20:
                fit_kwargs["eval_set"] = [(self._as_2d(X_val), self._as_1d(y_val))]
                fit_kwargs["callbacks"] = [
                    lgb.early_stopping(
                        int(params.get("early_stopping_rounds", 40)), verbose=False
                    )
                ]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X, y, **fit_kwargs)
            models[q] = model
        if 0.5 not in models:
            # Use the median of the configured quantiles as the point forecast.
            models[0.5] = models[sorted(models)[len(models) // 2]]
        self._models = models
        self._fitted = True
        if X_val is not None and y_val is not None and len(X_val) >= 20:
            notes.append("early stopping applied per quantile head.")
        self.report = FitReport(
            model_id=self.model_id,
            version=self.version(),
            ok=True,
            train_start=str(train_index[0]) if train_index is not None and len(train_index) else None,
            train_end=str(train_index[-1]) if train_index is not None and len(train_index) else None,
            validation_start=str(validation_index[0]) if validation_index is not None and len(validation_index) else None,
            validation_end=str(validation_index[-1]) if validation_index is not None and len(validation_index) else None,
            n_train=int(len(X)),
            n_validation=int(len(X_val)) if X_val is not None else 0,
            fit_timestamp=_utc_now(),
            notes=notes,
        )
        return self.report

    def predict(self, X):
        return self.predict_quantiles(X)[0.5]

    def predict_quantiles(self, X):
        X = self._as_2d(X)
        raw = {
            q: np.asarray(model.predict(X), dtype="float64")
            for q, model in sorted(self._models.items())
        }
        # Enforce non-crossing quantiles without changing the median.
        if 0.5 in raw:
            for q in list(raw):
                if q < 0.5:
                    raw[q] = np.minimum(raw[q], raw[0.5])
                elif q > 0.5:
                    raw[q] = np.maximum(raw[q], raw[0.5])
        ordered = sorted(raw)
        for left, right in zip(ordered, ordered[1:]):
            raw[right] = np.maximum(raw[right], raw[left])
        return raw

    def feature_importance(self) -> Dict[str, float]:
        try:
            values = np.mean(
                [
                    np.asarray(m.feature_importances_, dtype="float64")
                    for m in self._models.values()
                ],
                axis=0,
            )
        except Exception:  # pragma: no cover - defensive
            return {}
        total = float(values.sum())
        if total <= 0:
            return {}
        names = getattr(self, "_feature_names", None)
        if not names or len(names) != values.size:
            names = [f"x{i}" for i in range(values.size)]
        return {str(n): float(v / total) for n, v in zip(names, values)}

    def set_feature_names(self, names: Sequence[str]) -> None:
        self._feature_names = list(names)


class CatBoostModel(_BoostingModel):
    model_id = "catboost"
    library = "catboost"
    package = "catboost"

    def fit(self, X, y, *, X_val=None, y_val=None, train_index=None, validation_index=None):
        from catboost import CatBoostRegressor

        X = self._as_2d(X)
        y = self._as_1d(y)
        if len(X) == 0:
            raise ExpectedReturnModelError("catboost received an empty training set")
        params = dict(self.params)
        model = CatBoostRegressor(
            iterations=int(params.get("iterations", 400)),
            depth=int(params.get("depth", 6)),
            learning_rate=float(params.get("learning_rate", 0.03)),
            l2_leaf_reg=float(params.get("l2_leaf_reg", 3.0)),
            random_seed=int(params.get("random_seed", 42)),
            loss_function="RMSE",
            verbose=False,
            allow_writing_files=False,
        )
        fit_kwargs: Dict[str, Any] = {}
        notes = self._notes()
        if X_val is not None and y_val is not None and len(X_val) >= 20:
            fit_kwargs["eval_set"] = (self._as_2d(X_val), self._as_1d(y_val))
            fit_kwargs["early_stopping_rounds"] = int(
                params.get("early_stopping_rounds", 40)
            )
            notes.append("early stopping on a chronological tail.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X, y, **fit_kwargs)
        self._model = model
        self._fitted = True
        self.report = FitReport(
            model_id=self.model_id,
            version=self.version(),
            ok=True,
            train_start=str(train_index[0]) if train_index is not None and len(train_index) else None,
            train_end=str(train_index[-1]) if train_index is not None and len(train_index) else None,
            validation_start=str(validation_index[0]) if validation_index is not None and len(validation_index) else None,
            validation_end=str(validation_index[-1]) if validation_index is not None and len(validation_index) else None,
            n_train=int(len(X)),
            n_validation=int(len(X_val)) if X_val is not None else 0,
            fit_timestamp=_utc_now(),
            notes=notes,
        )
        return self.report

    def predict(self, X):
        X = self._as_2d(X)
        return np.asarray(self._model.predict(X), dtype="float64")

    def feature_importance(self) -> Dict[str, float]:
        try:
            values = np.asarray(self._model.get_feature_importance(), dtype="float64")
        except Exception:  # pragma: no cover - defensive
            return {}
        total = float(values.sum())
        if total <= 0:
            return {}
        names = getattr(self, "_feature_names", None)
        if not names or len(names) != values.size:
            names = [f"x{i}" for i in range(values.size)]
        return {str(n): float(v / total) for n, v in zip(names, values)}


MODEL_REGISTRY: Dict[str, type[BaseExpectedReturnModel]] = {
    "zero": ZeroModel,
    "ridge": RidgeModel,
    "lightgbm": LightGBMModel,
    "xgboost": XGBoostModel,
    "quantile": QuantileModel,
    "catboost": CatBoostModel,
}


def build_model(model_id: str, settings: ExpectedReturnSettings) -> BaseExpectedReturnModel:
    """Instantiate an enabled model by id."""
    if model_id not in MODEL_REGISTRY:
        raise ExpectedReturnModelError(f"unknown model {model_id!r}")
    if model_id not in settings.enabled_models:
        raise ExpectedReturnModelError(
            f"model {model_id!r} is disabled; enabled: {list(settings.enabled_models)}"
        )
    params = dict(settings.models.get(model_id, {}))
    return MODEL_REGISTRY[model_id](params)


def available_model_families() -> Dict[str, bool]:
    """Report which optional libraries are importable."""
    import importlib.util

    return {
        "lightgbm": importlib.util.find_spec("lightgbm") is not None,
        "xgboost": importlib.util.find_spec("xgboost") is not None,
        "catboost": importlib.util.find_spec("catboost") is not None,
        "arch": importlib.util.find_spec("arch") is not None,
    }
