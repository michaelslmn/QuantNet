"""Model registry for market-structure tasks.

Task-appropriate, no forced model-per-task. Baseline is mandatory.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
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
    message: str = ''
    n_train: int = 0


def available_models() -> Dict[str, bool]:
    out = {'baseline': True, 'logistic': True, 'ridge': True, 'lightgbm': False, 'xgboost': False}
    try:
        import lightgbm  # noqa: F401
        out['lightgbm'] = True
    except Exception:
        pass
    try:
        import xgboost  # noqa: F401
        out['xgboost'] = True
    except Exception:
        pass
    return out


class BaselineModel:
    def __init__(self, kind: str = 'classification'):
        self.kind = kind
        self.value_ = 0.0
        self.proba_ = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series):
        y = pd.Series(y).dropna()
        if self.kind == 'classification':
            self.proba_ = float((y.astype(float).mean())) if len(y) else 0.0
            self.value_ = 1.0 if self.proba_ >= 0.5 else 0.0
        else:
            self.value_ = float(y.astype(float).median()) if len(y) else 0.0
            self.proba_ = np.nan
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.value_, dtype=float)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.clip(self.proba_ if np.isfinite(self.proba_) else 0.0, 0.0, 1.0)
        return np.vstack([1-p, p]).T


def make_model(model_id: str, task_kind: str, params: Dict[str, Any] | None = None):
    params = dict(params or {})
    if model_id == 'baseline':
        return BaselineModel(kind=task_kind)
    if task_kind == 'classification':
        if model_id == 'logistic':
            return Pipeline([
                ('imp', SimpleImputer(strategy='median')),
                ('sc', StandardScaler()),
                ('clf', LogisticRegression(C=float(params.get('C',1.0)), max_iter=int(params.get('max_iter',400)), class_weight='balanced')),
            ])
        if model_id == 'lightgbm':
            from lightgbm import LGBMClassifier
            p = {'n_estimators':200,'learning_rate':0.05,'num_leaves':31,'min_child_samples':20,'subsample':0.8,'colsample_bytree':0.8,'random_state':42,'verbosity':-1}
            p.update({k:v for k,v in params.items() if k!='enabled'})
            return Pipeline([('imp', SimpleImputer(strategy='median')), ('clf', LGBMClassifier(**p))])
        if model_id == 'xgboost':
            from xgboost import XGBClassifier
            p = {'n_estimators':200,'learning_rate':0.05,'max_depth':4,'subsample':0.8,'colsample_bytree':0.8,'random_state':42,'eval_metric':'logloss','verbosity':0}
            p.update({k:v for k,v in params.items() if k!='enabled'})
            return Pipeline([('imp', SimpleImputer(strategy='median')), ('clf', XGBClassifier(**p))])
        # fallback
        return make_model('logistic', task_kind, params)
    else:
        if model_id in ('ridge','logistic'):
            return Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler()), ('reg', Ridge(alpha=float(params.get('alpha',1.0))))])
        if model_id == 'lightgbm':
            from lightgbm import LGBMRegressor
            p = {'n_estimators':200,'learning_rate':0.05,'num_leaves':31,'min_child_samples':20,'subsample':0.8,'colsample_bytree':0.8,'random_state':42,'verbosity':-1}
            p.update({k:v for k,v in params.items() if k!='enabled'})
            return Pipeline([('imp', SimpleImputer(strategy='median')), ('reg', LGBMRegressor(**p))])
        if model_id == 'xgboost':
            from xgboost import XGBRegressor
            p = {'n_estimators':200,'learning_rate':0.05,'max_depth':4,'subsample':0.8,'colsample_bytree':0.8,'random_state':42,'verbosity':0}
            p.update({k:v for k,v in params.items() if k!='enabled'})
            return Pipeline([('imp', SimpleImputer(strategy='median')), ('reg', XGBRegressor(**p))])
        return make_model('ridge', task_kind, params)


def fit_model(model_id: str, task_kind: str, params: Dict[str, Any], X_train: pd.DataFrame, y_train: pd.Series):
    model = make_model(model_id, task_kind, params)
    model.fit(X_train, y_train)
    return model


def predict_model(model: Any, task_kind: str, X_pred: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    pred = np.asarray(model.predict(X_pred), dtype=float)
    proba = None
    if task_kind == 'classification':
        if hasattr(model, 'predict_proba'):
            try:
                p = model.predict_proba(X_pred)
                proba = np.asarray(p)[:, -1]
            except Exception:
                proba = None
        if proba is None:
            proba = np.clip(pred, 0.0, 1.0)
        pred = (proba >= 0.5).astype(float)
    return pred, proba


def fit_predict(model_id: str, task_kind: str, params: Dict[str, Any], X_train: pd.DataFrame, y_train: pd.Series, X_pred: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray], Any]:
    model = fit_model(model_id, task_kind, params, X_train, y_train)
    pred, proba = predict_model(model, task_kind, X_pred)
    return pred, proba, model
