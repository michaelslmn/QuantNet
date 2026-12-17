"""Simple model registry for liquidity intelligence."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class FitResult:
    model_id: str
    task: str
    horizon: str
    ok: bool
    message: str = ""
    n_train: int = 0


def available_models() -> Dict[str, bool]:
    out = {"baseline": True, "rolling": True, "ridge": True, "random_forest": True, "lightgbm": False, "tcn": False, "lstm": False, "gru": False}
    try:
        import lightgbm  # noqa: F401
        out["lightgbm"] = True
    except Exception:
        pass
    try:
        import torch  # noqa: F401
        out["tcn"] = False  # optional, not implemented by default
        out["lstm"] = False
        out["gru"] = False
    except Exception:
        pass
    return out


class BaselineModel:
    def __init__(self, kind: str):
        self.kind = kind
        self.value_ = 0.0
        self.proba_ = 0.0
        self.classes_ = None

    def fit(self, X: pd.DataFrame, y: pd.Series):
        y = pd.Series(y).dropna()
        if y.empty:
            self.value_ = 0.0
            self.proba_ = 0.0
            return self
        if self.kind == "classification":
            self.proba_ = float((y.astype(float) > 0.5).mean())
            self.value_ = 1.0 if self.proba_ >= 0.5 else 0.0
            self.classes_ = np.array([0, 1])
        elif self.kind == "multiclass":
            vc = y.astype(str).value_counts(normalize=True)
            self.classes_ = np.array(vc.index.tolist())
            self.proba_ = vc.to_dict()
            self.value_ = str(vc.index[0])
        else:
            self.value_ = float(y.astype(float).mean())
        return self

    def predict(self, X: pd.DataFrame):
        n = len(X)
        if self.kind == "multiclass":
            return np.array([self.value_ for _ in range(n)], dtype=object)
        return np.full(n, self.value_, dtype=float)

    def predict_proba(self, X: pd.DataFrame):
        n = len(X)
        if self.kind == "classification":
            p = np.clip(self.proba_, 0.001, 0.999)
            return np.vstack([1 - p, np.full(n, p)]).T
        if self.kind == "multiclass":
            classes = list(self.classes_) if self.classes_ is not None else ["UNKNOWN"]
            probs = np.array([[float(self.proba_.get(c, 0.0)) for c in classes] for _ in range(n)], dtype=float)
            if probs.size == 0:
                probs = np.ones((n, 1), dtype=float)
            return probs
        return None


def _prep_X(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in X.columns:
        if X[c].dtype == bool:
            X[c] = X[c].astype(float)
        elif not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = pd.to_numeric(X[c], errors="coerce")
    return X.replace([np.inf, -np.inf], np.nan)


def fit_model(model_id: str, task_kind: str, X: pd.DataFrame, y: pd.Series, cfg: Dict[str, Any]) -> Any:
    X = _prep_X(X)
    y = pd.Series(y)
    mask = y.notna()
    X = X.loc[mask]
    y = y.loc[mask]
    if task_kind == "classification":
        y = y.astype(float)
    elif task_kind == "multiclass":
        y = y.astype(str)
    else:
        y = y.astype(float)

    if len(X) < 20 or y.nunique() < (2 if task_kind != "regression" else 1):
        m = BaselineModel(task_kind)
        m.fit(X, y)
        return m

    if model_id in ("baseline", "rolling"):
        # rolling is handled by caller via feature; model is baseline predictor
        m = BaselineModel(task_kind)
        m.fit(X, y)
        return m

    if model_id == "ridge":
        if task_kind == "classification":
            model = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500, class_weight="balanced"))])
            model.fit(X, y.astype(int))
            return model
        if task_kind == "multiclass":
            model = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500, multi_class="auto"))])
            model.fit(X, y.astype(str))
            return model
        model = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("reg", Ridge(alpha=float(cfg.get("alpha", 1.0))))])
        model.fit(X, y.astype(float))
        return model

    if model_id == "random_forest":
        if task_kind == "classification":
            model = RandomForestClassifier(n_estimators=int(cfg.get("n_estimators", 120)), max_depth=cfg.get("max_depth", 6), random_state=int(cfg.get("random_state", 42)), class_weight="balanced_subsample")
            model.fit(SimpleImputer(strategy="median").fit_transform(X), y.astype(int))
            return ("rf_clf", model, list(X.columns))
        if task_kind == "multiclass":
            model = RandomForestClassifier(n_estimators=int(cfg.get("n_estimators", 120)), max_depth=cfg.get("max_depth", 6), random_state=int(cfg.get("random_state", 42)))
            model.fit(SimpleImputer(strategy="median").fit_transform(X), y.astype(str))
            return ("rf_mc", model, list(X.columns))
        model = RandomForestRegressor(n_estimators=int(cfg.get("n_estimators", 120)), max_depth=cfg.get("max_depth", 6), random_state=int(cfg.get("random_state", 42)))
        model.fit(SimpleImputer(strategy="median").fit_transform(X), y.astype(float))
        return ("rf_reg", model, list(X.columns))

    if model_id == "lightgbm":
        try:
            import lightgbm as lgb
            Xi = SimpleImputer(strategy="median").fit_transform(X)
            if task_kind == "classification":
                model = lgb.LGBMClassifier(n_estimators=int(cfg.get("n_estimators", 200)), learning_rate=float(cfg.get("learning_rate", 0.05)), num_leaves=int(cfg.get("num_leaves", 31)), subsample=0.9, colsample_bytree=0.9, random_state=42)
                model.fit(Xi, y.astype(int))
                return ("lgb_clf", model, list(X.columns))
            if task_kind == "multiclass":
                model = lgb.LGBMClassifier(n_estimators=int(cfg.get("n_estimators", 200)), learning_rate=float(cfg.get("learning_rate", 0.05)), num_leaves=int(cfg.get("num_leaves", 31)), random_state=42)
                model.fit(Xi, y.astype(str))
                return ("lgb_mc", model, list(X.columns))
            model = lgb.LGBMRegressor(n_estimators=int(cfg.get("n_estimators", 200)), learning_rate=float(cfg.get("learning_rate", 0.05)), num_leaves=int(cfg.get("num_leaves", 31)), subsample=0.9, colsample_bytree=0.9, random_state=42)
            model.fit(Xi, y.astype(float))
            return ("lgb_reg", model, list(X.columns))
        except Exception:
            m = BaselineModel(task_kind)
            m.fit(X, y)
            return m

    # tcn/lstm/gru not enabled by default in this environment; fallback explicit.
    m = BaselineModel(task_kind)
    m.fit(X, y)
    return m


def predict_model(model: Any, task_kind: str, X: pd.DataFrame) -> Dict[str, Any]:
    X = _prep_X(X)
    out: Dict[str, Any] = {"pred_value": None, "pred_proba": None, "pred_label": None}
    if model is None or len(X) == 0:
        return out
    # tuple-wrapped sklearn models
    if isinstance(model, tuple):
        kind, est, cols = model
        Xi = X.reindex(columns=cols)
        imp = SimpleImputer(strategy="median")
        Xv = imp.fit_transform(Xi) if hasattr(est, "n_features_in_") is False else imp.fit_transform(Xi)
        # better: use estimator with stored n_features assumption; just impute
        try:
            Xv = SimpleImputer(strategy="median").fit_transform(Xi)
        except Exception:
            Xv = np.zeros((len(Xi), len(cols)))
        if kind in ("rf_reg", "lgb_reg"):
            out["pred_value"] = float(est.predict(Xv)[-1])
            return out
        if kind in ("rf_clf", "lgb_clf"):
            proba = est.predict_proba(Xv)[-1]
            classes = list(getattr(est, "classes_", [0, 1]))
            if len(classes) == 2:
                p1 = float(proba[classes.index(1)] if 1 in classes else proba[-1])
                out["pred_proba"] = p1
                out["pred_label"] = "1" if p1 >= 0.5 else "0"
                out["pred_value"] = p1
            else:
                idx = int(np.argmax(proba))
                out["pred_label"] = str(classes[idx])
                out["pred_proba"] = float(proba[idx])
                out["pred_value"] = float(proba[idx])
            return out
        if kind in ("rf_mc", "lgb_mc"):
            proba = est.predict_proba(Xv)[-1]
            classes = list(getattr(est, "classes_", []))
            idx = int(np.argmax(proba))
            out["pred_label"] = str(classes[idx]) if classes else None
            out["pred_proba"] = float(np.max(proba))
            return out

    if isinstance(model, BaselineModel):
        pred = model.predict(X)
        if task_kind == "classification":
            p = float(model.predict_proba(X)[-1, 1])
            out["pred_proba"] = p
            out["pred_value"] = p
            out["pred_label"] = "1" if p >= 0.5 else "0"
        elif task_kind == "multiclass":
            out["pred_label"] = str(pred[-1])
            probs = model.predict_proba(X)[-1]
            out["pred_proba"] = float(np.max(probs)) if len(probs) else None
        else:
            out["pred_value"] = float(pred[-1])
        return out

    # sklearn pipeline
    if task_kind == "classification":
        if hasattr(model, "predict_proba"):
            p = float(model.predict_proba(X)[-1, 1])
            out["pred_proba"] = p
            out["pred_value"] = p
            out["pred_label"] = "1" if p >= 0.5 else "0"
        else:
            v = float(model.predict(X)[-1])
            out["pred_value"] = v
            out["pred_label"] = "1" if v >= 0.5 else "0"
        return out
    if task_kind == "multiclass":
        pred = model.predict(X)[-1]
        out["pred_label"] = str(pred)
        if hasattr(model, "predict_proba"):
            out["pred_proba"] = float(np.max(model.predict_proba(X)[-1]))
        return out
    out["pred_value"] = float(model.predict(X)[-1])
    return out
