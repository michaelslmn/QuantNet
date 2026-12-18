"""Task-appropriate tabular models with calibrated probability wrapper."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def available_models() -> Dict[str, bool]:
    out = {"baseline": True, "logistic": True, "ridge": True, "random_forest": True, "lightgbm": False, "lstm": False, "gru": False}
    try:
        import lightgbm  # noqa: F401
        out["lightgbm"] = True
    except Exception:
        pass
    return out


class BaselineModel:
    def __init__(self, kind: str):
        self.kind = kind
        self.value_ = 0.0
        self.proba_ = 0.5

    def fit(self, X: pd.DataFrame, y: pd.Series):
        y = pd.Series(y).dropna()
        self.value_ = float(y.median()) if len(y) else 0.0
        self.proba_ = float((y > 0).mean()) if len(y) else 0.5
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.value_, dtype=float)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = float(np.clip(self.proba_, 0.0, 1.0))
        return np.vstack([1 - p, p]).T


def make_model(model_id: str, kind: str, params: Dict[str, Any] | None = None):
    params = dict(params or {})
    if model_id == "baseline":
        return BaselineModel(kind)
    if kind == "classification":
        if model_id in ("logistic", "lightgbm"):
            if model_id == "logistic":
                clf = LogisticRegression(C=float(params.get("C", 1.0)), max_iter=int(params.get("max_iter", 400)), class_weight="balanced")
            else:
                from lightgbm import LGBMClassifier
                clf = LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=20, random_state=42, verbosity=-1)
            try:
                return CalibratedClassifierCV(Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", clf)]), method="isotonic", cv=3)
            except Exception:
                return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", clf)])
        if model_id == "random_forest":
            rf = RandomForestClassifier(n_estimators=int(params.get("n_estimators", 120)), max_depth=int(params.get("max_depth", 6)), random_state=int(params.get("random_state", 42)), class_weight="balanced_subsample", n_jobs=1)
            try:
                return CalibratedClassifierCV(Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", rf)]), method="isotonic", cv=3)
            except Exception:
                return Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", rf)])
        clf = LogisticRegression(max_iter=300, class_weight="balanced")
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", clf)])
    if model_id in ("ridge", "baseline"):
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=float(params.get("alpha", 1.0))))])
    if model_id == "random_forest":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("reg", RandomForestRegressor(n_estimators=int(params.get("n_estimators", 120)), max_depth=int(params.get("max_depth", 6)), random_state=int(params.get("random_state", 42)), n_jobs=1))])
    if model_id == "lightgbm":
        from lightgbm import LGBMRegressor
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("reg", LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=15, random_state=42, verbosity=-1))])
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=1.0))])


def predict_model(model: Any, kind: str, X: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    pred = np.asarray(model.predict(X), dtype=float)
    proba = None
    if kind == "classification":
        if hasattr(model, "predict_proba"):
            try:
                p = np.asarray(model.predict_proba(X))
                if p.ndim == 2 and p.shape[1] >= 2:
                    proba = p[:, -1]
            except Exception:
                proba = None
        if proba is None:
            proba = np.clip(pred, 0, 1)
        pred = (proba >= 0.5).astype(float)
    return pred, proba
