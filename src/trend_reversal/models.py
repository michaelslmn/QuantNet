"""Calibrated classifiers for reversal outcomes.

Four tabular families are compared: logistic regression, LightGBM, XGBoost and
random forest.  No sequence model is used by default: with tabular reversal
features there is no evidence that an LSTM/TCN is better, and complexity is not
assumed to be superior.

Calibration is fitted only on the chronological validation slice.  A missing or
single-class calibration fold falls back to the uncalibrated probabilities and
records that fact rather than inventing a mapping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import MODEL_LABELS, MODEL_ORDER, TrendReversalSettings

MIN_CALIBRATION_ROWS = 30


class TrendReversalModelError(RuntimeError):
    """A model family failed to import or fit."""


@dataclass
class FitReport:
    model_id: str
    version: str
    ok: bool
    message: str = ""
    n_train: int = 0
    n_validation: int = 0
    n_features: int = 0
    classes: Tuple[str, ...] = ()
    calibration_active: bool = False
    calibration_method: str = "none"
    notes: List[str] = field(default_factory=list)
    fit_timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "version": self.version,
            "ok": self.ok,
            "message": self.message,
            "n_train": self.n_train,
            "n_validation": self.n_validation,
            "n_features": self.n_features,
            "classes": list(self.classes),
            "calibration_active": self.calibration_active,
            "calibration_method": self.calibration_method,
            "notes": list(self.notes),
            "fit_timestamp": self.fit_timestamp,
        }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _version(module_name: str) -> str:
    try:
        module = __import__(module_name)
        return str(getattr(module, "__version__", "unknown"))
    except Exception:  # pragma: no cover - optional dependency
        return "missing"


def _finite_matrix(frame: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    block = frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
    return block.fillna(block.median()).fillna(0.0).to_numpy(dtype=float)


def _make_estimator(
    model_id: str,
    params: Mapping[str, Any],
    n_classes: int,
) -> Tuple[Any, str]:
    if model_id == "logistic_regression":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return (
            make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=float(params.get("C", 1.0)),
                    max_iter=int(params.get("max_iter", 2000)),
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
            f"sklearn-{_version('sklearn')}",
        )
    if model_id == "lightgbm":
        from lightgbm import LGBMClassifier, early_stopping, log_evaluation

        kwargs = {
            "n_estimators": int(params.get("n_estimators", 250)),
            "learning_rate": float(params.get("learning_rate", 0.04)),
            "num_leaves": int(params.get("num_leaves", 15)),
            "min_child_samples": int(params.get("min_child_samples", 40)),
            "subsample": float(params.get("subsample", 0.8)),
            "colsample_bytree": float(params.get("colsample_bytree", 0.8)),
            "reg_lambda": float(params.get("reg_lambda", 1.0)),
            "random_state": int(params.get("random_state", 42)),
            "verbosity": -1,
            "n_jobs": 1,
        }
        if params.get("early_stopping_rounds"):
            kwargs["callbacks"] = [
                early_stopping(int(params["early_stopping_rounds"]), verbose=False),
                log_evaluation(period=0),
            ]
        return LGBMClassifier(**kwargs), f"lightgbm-{_version('lightgbm')}"
    if model_id == "xgboost":
        from xgboost import XGBClassifier

        kwargs = {
            "n_estimators": int(params.get("n_estimators", 250)),
            "learning_rate": float(params.get("learning_rate", 0.04)),
            "max_depth": int(params.get("max_depth", 4)),
            "min_child_weight": float(params.get("min_child_weight", 5)),
            "subsample": float(params.get("subsample", 0.8)),
            "colsample_bytree": float(params.get("colsample_bytree", 0.8)),
            "reg_lambda": float(params.get("reg_lambda", 1.0)),
            "random_state": int(params.get("random_state", 42)),
            "n_jobs": 1,
            "eval_metric": "mlogloss" if n_classes > 2 else "logloss",
        }
        # xgboost >= 2 removed the constructor argument; it belongs to ``fit``.
        return XGBClassifier(**kwargs), f"xgboost-{_version('xgboost')}"
    if model_id == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        max_features = params.get("max_features", "sqrt")
        return (
            RandomForestClassifier(
                n_estimators=int(params.get("n_estimators", 250)),
                min_samples_leaf=int(params.get("min_samples_leaf", 20)),
                max_features=max_features if isinstance(max_features, (int, str)) else "sqrt",
                random_state=int(params.get("random_state", 42)),
                n_jobs=int(params.get("n_jobs", 1)),
            ),
            f"sklearn-{_version('sklearn')}",
        )
    raise TrendReversalModelError(f"unknown model {model_id!r}")


@dataclass
class FittedClassifier:
    model_id: str
    version: str
    classes: Tuple[str, ...]
    estimator: Any
    calibrators: Dict[str, Any]
    calibration_method: str
    feature_columns: Tuple[str, ...]
    report: FitReport

    def predict_proba(self, frame: pd.DataFrame) -> pd.DataFrame:
        raw = np.asarray(self.estimator.predict_proba(_finite_matrix(frame, self.feature_columns)))
        estimator_classes = list(getattr(self.estimator, "classes_", range(raw.shape[1])))
        aligned = np.zeros((raw.shape[0], len(self.classes)), dtype=float)
        for j, name in enumerate(self.classes):
            if j < raw.shape[1] and j < len(estimator_classes):
                aligned[:, j] = raw[:, j]
        if self.calibrators:
            calibrated = np.zeros_like(aligned)
            for j, name in enumerate(self.classes):
                calibrator = self.calibrators.get(name)
                if calibrator is None:
                    calibrated[:, j] = aligned[:, j]
                    continue
                source = aligned[:, j].reshape(-1, 1)
                if hasattr(calibrator, "predict_proba"):
                    calibrated[:, j] = calibrator.predict_proba(source)[:, 1]
                else:  # isotonic
                    calibrated[:, j] = np.clip(calibrator.predict(aligned[:, j]), 0.0, 1.0)
            total = calibrated.sum(axis=1)
            aligned = np.divide(
                calibrated,
                total[:, None],
                out=np.zeros_like(calibrated),
                where=total[:, None] > 0,
            )
        return pd.DataFrame(aligned, columns=list(self.classes), index=frame.index)


def _fit_calibrators(
    raw: np.ndarray,
    y: np.ndarray,
    classes: Sequence[str],
    method: str,
) -> Tuple[Dict[str, Any], bool]:
    if method == "none" or len(y) < MIN_CALIBRATION_ROWS:
        return {}, False
    out: Dict[str, Any] = {}
    for j, name in enumerate(classes):
        target = (y == j).astype(int)
        if target.sum() < 5 or target.sum() > len(target) - 5:
            continue
        source = raw[:, j].reshape(-1, 1)
        if method == "isotonic":
            from sklearn.isotonic import IsotonicRegression

            out[name] = IsotonicRegression(out_of_bounds="clip").fit(raw[:, j], target)
        else:
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            out[name] = make_pipeline(
                StandardScaler(), LogisticRegression(C=1e6, max_iter=1000)
            ).fit(source, target)
    return out, bool(out)


def fit_classifier(
    model_id: str,
    frame: pd.DataFrame,
    labels: pd.Series,
    settings: TrendReversalSettings,
    *,
    validation_frame: Optional[pd.DataFrame] = None,
    validation_labels: Optional[pd.Series] = None,
) -> FittedClassifier:
    """Fit one classifier with chronological validation-based calibration."""
    classes = tuple(c for c in labels.dropna().unique().tolist())
    if not classes:
        raise TrendReversalModelError(f"no labels available for {model_id}")
    order = {"continuation": 0, "to_bullish": 1, "to_bearish": 2}
    classes = tuple(sorted(classes, key=lambda c: order.get(c, 99)))
    y = pd.Series(labels).map({c: i for i, c in enumerate(classes)}).to_numpy(dtype=int)
    features = tuple(frame.columns)
    params = settings.models.get(model_id, {})
    estimator, version = _make_estimator(model_id, params, len(classes))

    notes: List[str] = []
    eval_set = None
    if validation_frame is not None and validation_labels is not None and len(validation_labels):
        try:
            vy = pd.Series(validation_labels).map({c: i for i, c in enumerate(classes)})
            valid = vy.notna() & vy.isin(range(len(classes)))
            eval_set = [
                (
                    _finite_matrix(validation_frame.iloc[np.where(valid.to_numpy())[0]], features),
                    vy[valid].to_numpy(dtype=int),
                )
            ]
        except Exception as exc:  # pragma: no cover - defensive
            notes.append(f"validation alignment failed: {exc}")
            eval_set = None

    fit_kwargs: Dict[str, Any] = {}
    if eval_set and model_id in {"lightgbm", "xgboost"}:
        fit_kwargs["eval_set"] = eval_set
        fit_kwargs["verbose"] = False
        if model_id == "xgboost" and params.get("early_stopping_rounds"):
            fit_kwargs["early_stopping_rounds"] = int(params["early_stopping_rounds"])
    try:
        estimator.fit(_finite_matrix(frame, features), y, **fit_kwargs)
    except TypeError:
        # Older library signatures may not accept eval_set/verbose.
        estimator.fit(_finite_matrix(frame, features), y)
        notes.append("fit without early stopping (library signature)")
    except Exception as exc:
        raise TrendReversalModelError(f"{model_id} fit failed: {exc}") from exc

    calibration_method = settings.calibration
    calibrators: Dict[str, Any] = {}
    calibrated = False
    if eval_set:
        raw = np.asarray(estimator.predict_proba(eval_set[0][0]))
        vy = eval_set[0][1]
        calibrators, calibrated = _fit_calibrators(raw, vy, classes, calibration_method)

    report = FitReport(
        model_id=model_id,
        version=version,
        ok=True,
        n_train=int(len(y)),
        n_validation=int(len(eval_set[0][1])) if eval_set else 0,
        n_features=len(features),
        classes=classes,
        calibration_active=calibrated,
        calibration_method=calibration_method if calibrated else "none",
        notes=notes,
        fit_timestamp=_utc_now(),
    )
    if not calibrated and calibration_method != "none":
        report.notes.append("calibration inactive: insufficient validation rows or classes")
    return FittedClassifier(
        model_id=model_id,
        version=version,
        classes=classes,
        estimator=estimator,
        calibrators=calibrators,
        calibration_method=report.calibration_method,
        feature_columns=features,
        report=report,
    )


def model_confidence(probabilities: Sequence[float]) -> float:
    """Heuristic agreement score: 1 - normalised Shannon entropy.

    This is a confidence *about the probability vector*, not a claim of
    accuracy.  It is documented as such in the UI.
    """
    raw = np.asarray(probabilities, dtype=float)
    values = np.clip(raw[np.isfinite(raw)], 0.0, 1.0)
    total = values.sum()
    if total <= 0 or len(values) < 2:
        return float("nan")
    values = values / total
    entropy = -np.sum(np.where(values > 0, values * np.log(values), 0.0))
    return float(1.0 - entropy / np.log(len(values)))


def available_models() -> Dict[str, bool]:
    checks = {
        "logistic_regression": ("sklearn",),
        "lightgbm": ("lightgbm",),
        "xgboost": ("xgboost",),
        "random_forest": ("sklearn",),
    }
    out: Dict[str, bool] = {}
    for model_id in MODEL_ORDER:
        try:
            for module in checks[model_id]:
                __import__(module)
            out[model_id] = True
        except Exception:  # pragma: no cover - optional dependency
            out[model_id] = False
    return out


def model_description(model_id: str) -> str:
    return MODEL_LABELS.get(model_id, model_id)


__all__ = [
    "FitReport",
    "FittedClassifier",
    "TrendReversalModelError",
    "available_models",
    "fit_classifier",
    "model_confidence",
    "model_description",
]
