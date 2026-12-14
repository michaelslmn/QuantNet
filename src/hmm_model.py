"""
Gaussian HMM training, multi-state model comparison, and the persisted model bundle.

Contents
--------
* :func:`fit_gaussian_hmm`      - multi-start EM fit (non-convex objective, so we
                                  restart from several seeds and keep the best LLF)
* :func:`n_hmm_parameters`      - exact parameter count for AIC / BIC
* :func:`hmm_metrics`           - LLF, AIC, BIC, occupancy, persistence, durations,
                                  transition stability, interpretability warnings
* :func:`compare_state_counts`  - the 2..6 state comparison table
* :func:`select_state_count`    - a *balanced* selection rule (never "lowest BIC at any cost")
* :class RegimeModel`           - model + scaler + feature list + labels + metadata,
                                  with filtered/smoothed/Viterbi decoding
"""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import os
import platform
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from hmmlearn import hmm
from hmmlearn.base import ConvergenceMonitor
from hmmlearn.hmm import GaussianHMM

from .config import Config, resolve_path
from .scaling import FeatureScaler, build_scaler, fit_scaler_on

COVARIANCE_TYPES = ("full", "diag", "tied", "spherical")


def count_hmm_parameters(n_components: int, n_features: int, covariance_type: str) -> int:
    """Number of free parameters in a Gaussian HMM.

    Used as an overfitting guard: with 26 features and a full covariance, a 4-state
    model already has >1,500 free parameters, so short training slices cannot support
    it no matter how many EM iterations you run.
    """
    k, d = int(n_components), int(n_features)
    start = k - 1
    trans = k * (k - 1)
    means = k * d
    if covariance_type == "full":
        covars = k * d * (d + 1) // 2
    elif covariance_type == "diag":
        covars = k * d
    elif covariance_type == "spherical":
        covars = k
    elif covariance_type == "tied":
        covars = d * (d + 1) // 2
    else:
        raise ValueError(f"unknown covariance_type {covariance_type!r}")
    return start + trans + means + covars


class ConvergenceWarning(UserWarning):
    """hmmlearn has no exported convergence warning class, so we define our own.

    ``hmmlearn`` signals "Model is not converging. Current: ..."
    via :class:`UserWarning` from its internal convergence monitor. Capturing it
    explicitly is how we make sure EM warnings are reported instead of swallowed.
    """

    PATTERN = "not converging"

    @classmethod
    def from_warning(cls, warning: warnings.WarningMessage) -> Optional[str]:
        text = str(warning.message)
        if cls.PATTERN in text.lower() or "converg" in text.lower():
            return text
        return None


def _collect_convergence(warning_list: Sequence[warnings.WarningMessage]) -> List[str]:
    messages: List[str] = []
    for w in warning_list:
        text = ConvergenceWarning.from_warning(w)
        if text and text not in messages:
            messages.append(text)
    return messages


@contextlib.contextmanager
def _captured_hmmlearn_logs() -> Iterator[List[str]]:
    """Collect hmmlearn's *logging* output about convergence.

    hmmlearn reports "Model is not converging" through the ``logging`` module, not
    through ``warnings``, so a plain ``catch_warnings`` block misses it and it leaks to
    stderr as scary noise mid-run. Capture it and surface it in the diagnostics so the
    run stays readable and the condition is reported once, in the diagnostics.
    """
    messages: List[str] = []

    class _Collector(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            try:
                text = record.getMessage().splitlines()[0]
            except Exception:  # pragma: no cover - defensive
                return
            if text not in messages:
                messages.append(text)

    handler = _Collector(level=logging.WARNING)
    logger = logging.getLogger("hmmlearn")
    previous_level = logger.level
    previous_propagate = logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    logger.propagate = False
    try:
        yield messages
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate


# ======================================================================================
# Fitting
# ======================================================================================
def _copy_covar_state(src: GaussianHMM) -> np.ndarray:
    """Copy a fitted model's internal covariance storage.

    ``GaussianHMM.covars_`` is a *materialising* getter: for ``diag``/``tied``/
    ``spherical`` it expands the compact storage into a full ``(K, d, d)`` matrix.
    Assigning that back to a model with the same (non-full) ``covariance_type`` fails
    hmmlearn's shape validation, which breaks warm starting for every covariance type
    except ``full``. ``_covars_`` is the compact form the setter actually expects.
    """
    internal = getattr(src, "_covars_", None)
    if internal is not None:
        return np.array(internal, copy=True)
    return np.array(src.covars_, copy=True)


def _one_start(
    X: np.ndarray,
    n_components: int,
    *,
    covariance_type: str,
    n_iter: int,
    tol: float,
    min_covar: float,
    seed: int,
    init_from: Optional[GaussianHMM] = None,
) -> GaussianHMM:
    """Fit one EM run, optionally warm-started from a previous solution.

    Warm starting is what makes multi-restart affordable. A cold EM run on 40k x 26
    takes ~40 s, whereas restarting from an already-good solution converges in well
    under a second and reaches the same log-likelihood. So "1 cold start + N warm
    restarts" explores local optima at a fraction of the cost of N cold starts.
    """
    warm = (
        init_from is not None
        and int(init_from.n_components) == n_components
        and str(init_from.covariance_type) == covariance_type
        and np.asarray(init_from.means_).shape[1] == X.shape[1]
    )
    model = GaussianHMM(
        n_components=n_components,
        covariance_type=covariance_type,
        n_iter=n_iter,
        tol=tol,
        min_covar=min_covar,
        random_state=seed,
        implementation="log",
        init_params="" if warm else "stmc",
    )
    if warm:
        model.startprob_ = np.array(init_from.startprob_, dtype="float64", copy=True)
        model.transmat_ = np.array(init_from.transmat_, dtype="float64", copy=True)
        model.means_ = np.array(init_from.means_, dtype="float64", copy=True)
        model.covars_ = _copy_covar_state(init_from)
        model.monitor_ = ConvergenceMonitor(tol=tol, n_iter=n_iter, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        model.fit(X)
    return model


def fit_gaussian_hmm(
    X: pd.DataFrame | np.ndarray,
    n_components: int,
    cfg: Optional[Config] = None,
    *,
    seeds: Optional[Sequence[int]] = None,
    verbose: bool = False,
    init_from: Optional[GaussianHMM] = None,
) -> Tuple[GaussianHMM, Dict[str, Any]]:
    """Fit a :class:`GaussianHMM` with multiple restarts and keep the best log-likelihood.

    EM is non-convex: a single random initialisation can land in a poor local optimum
    and produce a degenerate (collapsed) state. Restarting from several seeds and taking
    the best final log-likelihood makes the result reproducible *and* much more stable.

    The first restart is cold; every subsequent restart warm-starts from the best
    solution so far, which costs ~1% of a cold run for the same or better likelihood.

    Returns
    -------
    (model, diagnostics)
    """
    if cfg is None:
        from .config import load_config
        cfg = load_config()

    values = X.to_numpy(dtype="float64") if isinstance(X, pd.DataFrame) else np.asarray(X, dtype="float64")
    if values.ndim != 2:
        raise ValueError("HMM input must be 2-D")
    if not np.isfinite(values).all():
        raise ValueError("HMM input contains non-finite values")
    if values.shape[0] < 10 * n_components:
        raise ValueError(
            f"Not enough samples ({values.shape[0]}) to fit {n_components} states; "
            "need at least 10x n_components rows."
        )

    covariance_type = str(cfg.get("hmm.covariance_type", "full")).lower()
    if covariance_type not in COVARIANCE_TYPES:
        raise ValueError(f"covariance_type must be one of {COVARIANCE_TYPES}, got {covariance_type!r}")

    n_features = int(values.shape[1])
    n_params = count_hmm_parameters(n_components, n_features, covariance_type)
    rows_per_param = values.shape[0] / max(n_params, 1)
    min_rows = int(cfg.get("hmm.min_rows_per_parameter", 20))
    sample_warning: Optional[str] = None
    if rows_per_param < min_rows:
        sample_warning = (
            f"under-determined: {values.shape[0]:,} rows for {n_params:,} free parameters "
            f"= {rows_per_param:.1f} rows/parameter (recommended >= {min_rows}). "
            f"EM may not converge and walk-forward estimates will be unstable. Raise "
            f"walk_forward.initial_train_size, cut the feature set, or use "
            f"hmm.covariance_type=diag."
        )
        if bool(cfg.get("hmm.strict_sample_guard", False)):
            raise ValueError(sample_warning)

    n_iter = int(cfg.get("hmm.n_iter", 300))
    tol = float(cfg.get("hmm.tol", 1e-4))
    min_covar = float(cfg.get("hmm.min_covar", 1e-3))
    n_init = max(1, int(cfg.get("hmm.n_init", 5)))
    base_seed = int(cfg.get("hmm.random_state", cfg.get("project.seed", 42)))

    if seeds is None:
        seeds = [base_seed + 1000 * i for i in range(n_init)]

    best_model: Optional[GaussianHMM] = None
    best_llf = -np.inf
    history: List[Dict[str, Any]] = []
    convergence_messages: List[str] = []
    warm_from = init_from

    t0 = time.time()
    for i, seed in enumerate(seeds):
        cold = warm_from is None
        try:
            with warnings.catch_warnings(record=True) as caught, _captured_hmmlearn_logs() as logs:
                warnings.simplefilter("always")
                model = _one_start(
                    values, n_components,
                    covariance_type=covariance_type, n_iter=n_iter,
                    tol=tol, min_covar=min_covar, seed=seed, init_from=warm_from,
                )
                llf = float(model.score(values))
                log_messages = list(logs)
            for msg in _collect_convergence(caught) + log_messages:
                convergence_messages.append(f"restart {i} (seed={seed}): {msg}")
        except Exception as exc:  # pragma: no cover - hmmlearn numerical edge cases
            history.append({"restart": i, "seed": seed, "cold_start": cold, "error": repr(exc)})
            continue
        history.append({
            "restart": i, "seed": seed, "cold_start": cold,
            "log_likelihood": llf, "n_iter_used": int(model.n_iter),
            "seconds": round(time.time() - t0, 2),
        })
        if llf > best_llf:
            best_llf, best_model = llf, model
            warm_from = model
        if verbose:
            print(f"    restart {i} seed={seed} {'cold ' if cold else 'warm '} "
                  f"llf={llf:,.2f} iters={model.n_iter} "
                  f"({history[-1]['seconds']:.1f}s elapsed)")

    if best_model is None:
        raise RuntimeError(f"All {len(seeds)} HMM restarts failed: {history}")

    best_seed = None
    best_restart = None
    for h in history:
        if h.get("log_likelihood") is not None and abs(h["log_likelihood"] - best_llf) < 1e-9:
            best_seed, best_restart = h["seed"], h["restart"]
            break

    diagnostics = {
        "n_components": int(n_components),
        "covariance_type": covariance_type,
        "n_features": int(values.shape[1]),
        "n_samples": int(values.shape[0]),
        "n_parameters": int(n_params),
        "rows_per_parameter": round(rows_per_param, 2),
        "sample_size_warning": sample_warning,
        "seeds_tried": list(seeds),
        "n_restarts_failed": int(sum(1 for h in history if "error" in h)),
        "n_cold_starts": int(sum(1 for h in history if h.get("cold_start"))),
        "best_seed": best_seed,
        "best_restart": best_restart,
        "log_likelihood": best_llf,
        "fit_seconds": round(time.time() - t0, 2),
        "restarts": history,
        "convergence_warnings": sorted(set(convergence_messages)),
        "converged": len(convergence_messages) == 0,
    }

    if verbose:
        print(f"[hmm] n_components={n_components} cov={covariance_type} "
              f"best_llf={best_llf:,.2f} seed={best_seed} restarts={len(seeds)} "
              f"params={n_params:,} rows/param={rows_per_param:.1f} "
              f"({diagnostics['fit_seconds']}s)")
        if sample_warning:
            print(f"[hmm][warn] {sample_warning}")
        for msg in diagnostics["convergence_warnings"]:
            print(f"[hmm][warn] {msg}")

    return best_model, diagnostics


# ======================================================================================
# Model selection metrics
# ======================================================================================
def n_hmm_parameters(n_components: int, n_features: int, covariance_type: str = "full") -> int:
    """Exact free-parameter count of a ``GaussianHMM`` (used for AIC / BIC).

    * start probabilities            : ``K - 1``
    * transition matrix              : ``K * (K - 1)``
    * emission means                 : ``K * d``
    * emission covariance            : depends on ``covariance_type``
    """
    k, d = int(n_components), int(n_features)
    params = (k - 1) + k * (k - 1) + k * d
    if covariance_type == "full":
        params += k * d * (d + 1) // 2
    elif covariance_type == "diag":
        params += k * d
    elif covariance_type == "tied":
        params += d * (d + 1) // 2
    elif covariance_type == "spherical":
        params += k
    else:  # pragma: no cover - validated upstream
        raise ValueError(f"Unknown covariance_type {covariance_type!r}")
    return params


def _run_lengths(sequence: np.ndarray) -> List[np.ndarray]:
    """Lengths of consecutive equal-value runs in a 1-D integer sequence."""
    seq = np.asarray(sequence).ravel()
    if seq.size == 0:
        return []
    boundaries = np.flatnonzero(np.diff(seq) != 0) + 1
    return np.split(seq, boundaries)


def empirical_durations(sequence: np.ndarray, state: int) -> np.ndarray:
    runs = _run_lengths(sequence)
    return np.array([len(r) for r in runs if r.size and int(r[0]) == int(state)], dtype="float64")


def transition_stability(
    matrix_a: np.ndarray,
    X: np.ndarray,
    sequence: np.ndarray,
) -> float:
    """Half-sample / full-sample transition-matrix agreement in ``[0, 1]``.

    ``1 - mean|A_half - A_full| / 2``. A value near 0 means the transition structure is
    not stable across the sample, which is a warning sign for a *usable* regime model.
    """
    mid = len(sequence) // 2
    a_full = _empirical_transition(sequence)
    a_half = _empirical_transition(sequence[:mid])
    if a_half is None or a_full is None:
        return float("nan")
    return float(1.0 - np.abs(a_half - a_full).sum() / (2.0 * a_full.size))


def _empirical_transition(sequence: np.ndarray) -> Optional[np.ndarray]:
    seq = np.asarray(sequence).ravel()
    if seq.size < 2:
        return None
    k = int(seq.max()) + 1
    counts = np.zeros((k, k), dtype="float64")
    np.add.at(counts, (seq[:-1], seq[1:]), 1.0)
    row = counts.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        probs = np.where(row > 0, counts / row, 0.0)
    return probs


def state_diagnostic_rows(
    states: np.ndarray,
    n_components: int,
    transmat: np.ndarray,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Per-state occupancy / duration / persistence rows plus warning strings."""
    n = len(states)
    rows: List[Dict[str, Any]] = []
    warnings_out: List[str] = []
    for s in range(n_components):
        durations = empirical_durations(states, s)
        n_obs = int(np.sum(states == s))
        pct = n_obs / n if n else 0.0
        theoretical = 1.0 / (1.0 - transmat[s, s]) if transmat[s, s] < 1.0 else np.inf
        rows.append({
            "state": s,
            "n_obs": n_obs,
            "pct_obs": pct,
            "mean_duration": float(durations.mean()) if durations.size else 0.0,
            "median_duration": float(np.median(durations)) if durations.size else 0.0,
            "min_duration": float(durations.min()) if durations.size else 0.0,
            "max_duration": float(durations.max()) if durations.size else 0.0,
            "n_spells": int(durations.size),
            "self_transition": float(transmat[s, s]),
            "theoretical_duration": float(theoretical),
        })
        if pct < 0.01:
            warnings_out.append(
                f"state {s}: occupancy {pct:.2%} < 1% - the state is nearly unused "
                "and its parameters are poorly identified"
            )
        if durations.size and durations.mean() < 2.0:
            warnings_out.append(
                f"state {s}: mean spell length {durations.mean():.2f} bars - "
                "the state is essentially noise"
            )
    return rows, warnings_out


def hmm_metrics(
    model: GaussianHMM,
    X: pd.DataFrame | np.ndarray,
    *,
    sequence: Optional[np.ndarray] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
    min_occupancy_pct: float = 0.02,
    min_duration: float = 4.0,
) -> Dict[str, Any]:
    """Full diagnostic record for one candidate state count."""
    values = X.to_numpy(dtype="float64") if isinstance(X, pd.DataFrame) else np.asarray(X, dtype="float64")
    n_samples, n_features = values.shape
    k = int(model.n_components)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        llf = float(model.score(values))
    n_params = n_hmm_parameters(k, n_features, str(model.covariance_type))
    aic = -2.0 * llf + 2.0 * n_params
    bic = -2.0 * llf + n_params * np.log(n_samples)

    if sequence is None:
        sequence = model.predict(values)
    sequence = np.asarray(sequence).ravel()

    transmat = np.asarray(model.transmat_, dtype="float64")
    rows, warns = state_diagnostic_rows(sequence, k, transmat)

    occupancies = np.array([r["pct_obs"] for r in rows], dtype="float64")
    durations = np.array([r["mean_duration"] for r in rows], dtype="float64")
    a_full = _empirical_transition(sequence)
    n_pairs_used = int(np.sum(a_full > 0)) if a_full is not None else 0

    row_entropy = []
    for i in range(k):
        p = transmat[i]
        nz = p[p > 0]
        row_entropy.append(float(-(nz * np.log(nz)).sum() / np.log(k)) if k > 1 and nz.size else 0.0)
    mean_row_entropy = float(np.mean(row_entropy)) if row_entropy else 0.0

    if occupancies.min() < min_occupancy_pct:
        warns.append(
            f"min state occupancy {occupancies.min():.2%} < threshold {min_occupancy_pct:.2%}"
        )
    if k > 1 and durations.min() < min_duration:
        warns.append(
            f"shortest average state duration {durations.min():.1f} bars < threshold {min_duration:.0f}"
        )
    stability = transition_stability(transmat, values, sequence)
    if not np.isnan(stability) and stability < 0.70 and k > 1:
        warns.append(f"transition structure only {stability:.2f} stable between sample halves")

    if diagnostics and not diagnostics.get("converged", True):
        for msg in diagnostics.get("convergence_warnings", [])[:3]:
            warns.append(f"convergence: {msg}")

    metrics: Dict[str, Any] = {
        "n_components": k,
        "n_features": n_features,
        "n_samples": n_samples,
        "covariance_type": str(model.covariance_type),
        "n_parameters": n_params,
        "log_likelihood": llf,
        "aic": float(aic),
        "bic": float(bic),
        "aic_per_obs": float(aic / n_samples),
        "bic_per_obs": float(bic / n_samples),
        "min_occupancy": float(occupancies.min()),
        "max_occupancy": float(occupancies.max()),
        "mean_occupancy": float(occupancies.mean()),
        "min_avg_duration": float(durations.min()),
        "mean_avg_duration": float(durations.mean()),
        "max_avg_duration": float(durations.max()),
        "mean_self_transition": float(np.mean(np.diag(transmat))),
        "transition_entropy": mean_row_entropy,
        "transition_stability": float(stability),
        "n_transition_pairs_used": n_pairs_used,
        "n_transition_pairs_total": k * k,
        "n_warnings": len(warns),
        "warnings": warns,
        "per_state": rows,
    }
    return metrics


# ======================================================================================
# Model comparison / selection
# ======================================================================================
def compare_state_counts(
    X: pd.DataFrame,
    cfg: Optional[Config] = None,
    *,
    candidates: Optional[Sequence[int]] = None,
    verbose: bool = True,
    keep_models: bool = True,
    X_holdout: Optional[pd.DataFrame] = None,
    scaler: Optional[FeatureScaler] = None,
) -> Tuple[pd.DataFrame, Dict[int, GaussianHMM], Dict[int, Dict[str, Any]]]:
    """Fit one HMM per candidate state count and build the comparison table.

    When ``X_holdout`` is supplied, each candidate is additionally scored by its
    **out-of-sample predictive log-likelihood**: the causal forward filter is seeded
    with the last *training* posterior and then run over the held-out bars. That number
    is the only part of the table that cannot be improved by adding parameters, and
    it is what the ``balanced`` selection rule uses.

    ``scaler`` must be fitted on ``X`` only - never on the holdout.
    """
    if cfg is None:
        from .config import load_config
        cfg = load_config()
    candidates = list(candidates or cfg.get("hmm.candidate_states", [2, 3, 4, 5, 6]))

    min_occ = float(cfg.get("hmm.min_state_occupancy_pct", 0.02))
    min_dur = float(cfg.get("hmm.min_avg_duration_bars", 4))

    if scaler is None:
        scaler = fit_scaler_on(X, cfg)
    X_train_scaled = scaler.transform(X)
    X_hold_scaled = scaler.transform(X_holdout) if X_holdout is not None else None

    models: Dict[int, GaussianHMM] = {}
    diags: Dict[int, Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []
    holdout_log_scales: Dict[int, np.ndarray] = {}

    n_jobs = int(cfg.get("hmm.parallel_n_jobs", 1) or 1)
    if n_jobs < 0:
        try:
            n_jobs = max(1, len(os.sched_getaffinity(0)))
        except AttributeError:  # pragma: no cover - non-Linux
            n_jobs = max(1, os.cpu_count() or 1)
    t_compare = time.time()

    def _evaluate(k: int) -> Tuple[int, GaussianHMM, Dict[str, Any], Dict[str, Any], Optional[np.ndarray]]:
        try:
            model, diag = fit_gaussian_hmm(X_train_scaled, k, cfg, verbose=False)
        except Exception as exc:
            return k, None, {}, {"n_components": k, "error": str(exc)}, None

        train_alpha, _ = forward_filter(model, X_train_scaled)
        m = hmm_metrics(model, X_train_scaled, sequence=np.argmax(train_alpha, axis=1),
                        diagnostics=diag, min_occupancy_pct=min_occ, min_duration=min_dur)
        row = {kk: vv for kk, vv in m.items() if kk not in {"per_state", "warnings"}}
        row["warnings"] = "; ".join(m["warnings"])
        row["best_seed"] = diag.get("best_seed")
        row["n_restarts_failed"] = diag.get("n_restarts_failed")
        row["fit_seconds"] = diag.get("fit_seconds")
        row["in_sample_loglik_per_obs"] = float(m["log_likelihood"] / m["n_samples"])

        scales = None
        if X_hold_scaled is not None:
            scales = _holdout_log_scales(model, X_hold_scaled, train_alpha[-1])
            total = float(scales.sum())
            row["holdout_n_obs"] = int(len(scales))
            row["holdout_loglik"] = total
            row["holdout_loglik_per_obs"] = total / len(scales)
            row["holdout_loglik_per_obs_se"] = (
                float(np.std(scales, ddof=1) / np.sqrt(len(scales))) if len(scales) > 1 else np.nan
            )
        return k, model, diag, row, scales

    results: List[Tuple[int, Optional[GaussianHMM], Dict[str, Any], Dict[str, Any], Optional[np.ndarray]]]
    if n_jobs != 1 and len(candidates) > 1:
        if verbose:
            print(f"[compare] fitting {len(candidates)} candidates in parallel "
                  f"(n_jobs={n_jobs}); this is the slowest step")
        results = list(joblib.Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
            joblib.delayed(_evaluate)(k) for k in candidates
        ))
    else:
        results = []
        for k in candidates:
            results.append(_evaluate(k))
            if verbose:
                kk, mm, dd, rr, ss = results[-1]
                if mm is None:
                    print(f"[compare] k={k} FAILED: {rr.get('error')}")
                else:
                    extra = (f"  holdoutLLF/obs={rr['holdout_loglik_per_obs']:>9.4f}"
                             if "holdout_loglik_per_obs" in rr else "")
                    print(f"[compare] k={kk:>2}  llf={rr['log_likelihood']:>14,.2f}  "
                          f"AIC={rr['aic']:>14,.2f}  BIC={rr['bic']:>14,.2f}  "
                          f"min_occ={rr['min_occupancy']:.2%}  "
                          f"min_dur={rr['min_avg_duration']:.1f}  "
                          f"stab={rr['transition_stability']:.2f}{extra}  "
                          f"warns={rr['n_warnings']}  ({rr.get('fit_seconds')}s)")

    for k, model, diag, row, scales in sorted(results, key=lambda r: r[0]):
        if model is None:
            rows.append(row)
            continue
        holdout_log_scales[k] = scales
        rows.append(row)
        diags[k] = diag
        if keep_models:
            models[k] = model

    if verbose and n_jobs != 1:
        for _, _, _, rr, _ in sorted(results, key=lambda r: r[0]):
            if "error" in rr:
                print(f"[compare] k={rr['n_components']} FAILED: {rr['error']}")
            else:
                extra = (f"  holdoutLLF/obs={rr['holdout_loglik_per_obs']:>9.4f}"
                         if "holdout_loglik_per_obs" in rr else "")
                print(f"[compare] k={int(rr['n_components']):>2}  "
                      f"llf={rr['log_likelihood']:>14,.2f}  AIC={rr['aic']:>14,.2f}  "
                      f"BIC={rr['bic']:>14,.2f}  min_occ={rr['min_occupancy']:.2%}  "
                      f"min_dur={rr['min_avg_duration']:.1f}  "
                      f"stab={rr['transition_stability']:.2f}{extra}  "
                      f"warns={rr['n_warnings']}  ({rr.get('fit_seconds')}s)")
    if verbose:
        print(f"[compare] {len(candidates)} candidates finished in {time.time() - t_compare:.1f}s")

    table = pd.DataFrame(rows).sort_values("n_components").reset_index(drop=True)
    if "bic" in table.columns:
        table["delta_bic"] = table["bic"] - table["bic"].min()
    if "aic" in table.columns:
        table["delta_aic"] = table["aic"] - table["aic"].min()
    if {"log_likelihood", "n_components"}.issubset(table.columns):
        table["delta_llf"] = table["log_likelihood"] - table["log_likelihood"].max()
    if "holdout_loglik_per_obs" in table.columns:
        table["delta_holdout_loglik_per_obs"] = (
            table["holdout_loglik_per_obs"] - table["holdout_loglik_per_obs"].max()
        )
    table.attrs["holdout_log_scales"] = holdout_log_scales
    return table, models, diags


def _holdout_log_scales(
    model: GaussianHMM, X_holdout: np.ndarray, initial_posterior: np.ndarray
) -> np.ndarray:
    """Per-bar predictive log-likelihood on the holdout, seeded by the train posterior."""
    alpha_train_tail = np.asarray(initial_posterior, dtype="float64")
    _, scales = forward_filter(model, X_holdout, initial_posterior=alpha_train_tail)
    return scales


def selection_score(
    row: pd.Series,
    *,
    min_occupancy_pct: float,
    min_duration: float,
) -> float:
    """Composite score used by the ``balanced`` rule (lower is better).

    The primary term is **out-of-sample predictive density** when a holdout was
    supplied, i.e. the negated mean predictive log-likelihood per held-out bar. In-sample
    BIC is deliberately *not* the primary term: with tens of thousands of 15-minute bars
    and a 20-plus dimensional feature vector, in-sample criteria keep rewarding extra
    states long after they stop helping out of sample.

    Structural penalties (lower is better) are added on top:

    * collapsed state: occupancy below ``min_occupancy_pct``
    * noise state: mean spell length below ``min_duration`` bars
    * unstable transition matrix (first-half vs second-half disagreement)
    * excessive churn (normalised row entropy of the transition matrix)
    """
    penalties = 0.0
    if row["min_occupancy"] < min_occupancy_pct:
        penalties += 5.0 * (min_occupancy_pct - row["min_occupancy"]) / max(min_occupancy_pct, 1e-9)
    if row["min_avg_duration"] < min_duration:
        penalties += 5.0 * (min_duration - row["min_avg_duration"]) / max(min_duration, 1e-9)
    stability = row.get("transition_stability", np.nan)
    if not np.isnan(stability):
        penalties += 2.0 * max(0.0, 0.85 - stability)
    entropy = row.get("transition_entropy", np.nan)
    if not np.isnan(entropy):
        penalties += 1.5 * max(0.0, entropy - 0.85)

    holdout = row.get("holdout_loglik_per_obs", np.nan)
    if holdout is not None and np.isfinite(holdout):
        return float(-holdout + penalties)
    return float(0.6 * row["bic_per_obs"] + penalties)


def select_state_count(
    table: pd.DataFrame,
    cfg: Optional[Config] = None,
) -> Tuple[int, str, Dict[str, Any]]:
    """Choose ``n_components`` and *explain* the choice in plain language.

    Selection = lowest composite score, then a **one-standard-error rule**: among the
    candidates that are not meaningfully worse than the best, take the *smallest* state
    count. This is the standard CV parsimony rule and it is what stops the pipeline
    from shipping a 6-state model when 4 states predict held-out data just as well.
    """
    if cfg is None:
        from .config import load_config
        cfg = load_config()

    min_occ = float(cfg.get("hmm.min_state_occupancy_pct", 0.02))
    min_dur = float(cfg.get("hmm.min_avg_duration_bars", 4))
    requested = int(cfg.get("hmm.n_components", 4))
    rule = str(cfg.get("hmm.selection_rule", "balanced")).lower()

    usable = table.dropna(subset=["bic"]).copy()
    if usable.empty:
        raise ValueError("No candidate model produced usable metrics")

    usable["eligible"] = (
        (usable["min_occupancy"] >= min_occ) & (usable["min_avg_duration"] >= min_dur)
    )
    usable["balanced_score"] = [
        selection_score(r, min_occupancy_pct=min_occ, min_duration=min_dur)
        for _, r in usable.iterrows()
    ]

    best_bic_k = int(usable.loc[usable["bic"].idxmin(), "n_components"])
    best_aic_k = int(usable.loc[usable["aic"].idxmin(), "n_components"])
    best_holdout_k = None
    if "holdout_loglik_per_obs" in usable.columns and usable["holdout_loglik_per_obs"].notna().any():
        best_holdout_k = int(usable.loc[usable["holdout_loglik_per_obs"].idxmax(), "n_components"])

    eligible = usable[usable["eligible"]]
    pool = eligible if not eligible.empty else usable

    if rule == "manual":
        chosen = requested if requested in set(usable["n_components"]) else best_bic_k
    elif rule == "bic":
        chosen = int(pool.loc[pool["bic"].idxmin(), "n_components"])
    elif rule == "aic":
        chosen = int(pool.loc[pool["aic"].idxmin(), "n_components"])
    else:  # balanced
        best_row = pool.loc[pool["balanced_score"].idxmin()]
        best_score = float(best_row["balanced_score"])
        se = float(best_row.get("holdout_loglik_per_obs_se", np.nan) or np.nan)
        if not np.isfinite(se):
            se = 0.0
        within = pool[pool["balanced_score"] <= best_score + se]
        chosen = int(within["n_components"].min())

    chosen_row = usable.loc[usable["n_components"] == chosen].iloc[0]
    usable_sorted = usable.sort_values(["balanced_score", "n_components"])

    reasons: List[str] = []
    reasons.append(
        f"selection_rule='{rule}'. Every candidate was scored on out-of-sample predictive "
        f"density (mean per-bar predictive log-likelihood on the untouched hold-out) plus "
        f"penalties for state occupancy < {min_occ:.0%}, mean spell length < {min_dur:.0f} bars, "
        f"transition-matrix instability and churn."
    )
    if rule == "balanced":
        reasons.append(
            "composite ranking (best first): "
            + ", ".join(
                f"k={int(r.n_components)}(score={r.balanced_score:,.4f}"
                f"{'' if r.eligible else ', INELIGIBLE'})"
                for r in usable_sorted.itertuples()
            )
            + "."
        )
        best_k = int(usable_sorted["n_components"].iloc[0])
        se = float(usable_sorted["holdout_loglik_per_obs_se"].iloc[0]) if "holdout_loglik_per_obs_se" in usable_sorted.columns else np.nan
        reasons.append(
            f"one-standard-error rule: the best score is k={best_k}; the 1-SE band "
            f"({'se = %.5f' % se if np.isfinite(se) else 'se unavailable, band = 0'}) "
            f"includes k={sorted(int(k) for k in pool.loc[pool['balanced_score'] <= float(usable_sorted['balanced_score'].iloc[0]) + (se if np.isfinite(se) else 0.0), 'n_components'])}, "
            f"and the smallest of those is k={chosen}."
        )
    reasons.append(
        f"in-sample criteria alone: lowest BIC is k={best_bic_k}, lowest AIC is k={best_aic_k}"
        + (f", best hold-out predictive density is k={best_holdout_k}." if best_holdout_k is not None else ".")
    )
    if "holdout_loglik_per_obs" in usable.columns and usable["holdout_loglik_per_obs"].notna().any():
        parts = ", ".join(
            f"k={int(r['n_components'])}: {r['holdout_loglik_per_obs']:+.4f}"
            for _, r in usable.iterrows()
        )
        reasons.append(f"hold-out predictive log-likelihood per bar -> {parts}.")
    reasons.append(
        f"k={chosen} profile: min occupancy {chosen_row['min_occupancy']:.2%}, "
        f"shortest mean state duration {chosen_row['min_avg_duration']:.1f} bars "
        f"({chosen_row['min_avg_duration'] * 0.25:.1f} h), "
        f"transition stability {chosen_row['transition_stability']:.2f}, "
        f"mean self-transition {chosen_row['mean_self_transition']:.3f}."
    )
    if not eligible.empty and chosen in set(eligible["n_components"]):
        reasons.append("all states of the selected model clear the occupancy/duration floors.")
    else:
        reasons.append(
            "WARNING: no candidate cleared the structural floors, so the choice rests on "
            "predictive density alone. Review hmm.min_state_occupancy_pct / "
            "hmm.min_avg_duration_bars or the feature set."
        )
    if rule == "manual":
        reasons.append(f"rule='manual': the configured hmm.n_components={requested} was used.")

    explanation = " ".join(reasons)
    detail = {
        "rule": rule,
        "chosen": chosen,
        "best_bic_k": best_bic_k,
        "best_aic_k": best_aic_k,
        "best_holdout_k": best_holdout_k,
        "eligible_states": sorted(int(k) for k in eligible["n_components"]) if not eligible.empty else [],
        "ranking": usable_sorted[[c for c in ("n_components", "bic", "bic_per_obs",
                                             "holdout_loglik_per_obs", "balanced_score", "eligible")
                                  if c in usable_sorted.columns]].to_dict(orient="records"),
    }
    return chosen, explanation, detail


# ======================================================================================
# Decoding: filtered vs smoothed vs Viterbi
# ======================================================================================
def _model_arrays(model: GaussianHMM) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    start = np.asarray(model.startprob_, dtype="float64")
    trans = np.asarray(model.transmat_, dtype="float64")
    means = np.asarray(model.means_, dtype="float64")
    covars = model.covars_
    return start, trans, means, np.asarray(covars, dtype="float64")


def _log_emission(model: GaussianHMM, x: np.ndarray) -> np.ndarray:
    """``log N(x_t | state)`` for every ``t`` and state, via ``GaussianHMM._compute_log_likelihood``."""
    values = np.asarray(x, dtype="float64")
    try:
        log_b = model._compute_log_likelihood(values)  # type: ignore[attr-defined]
    except AttributeError:  # pragma: no cover - hmmlearn internal change
        log_b = hmm._base.CategoricalHMM  # not used; fail loudly
        raise
    return np.asarray(log_b, dtype="float64")


def forward_filter(
    model: GaussianHMM,
    X: pd.DataFrame | np.ndarray,
    *,
    initial_posterior: Optional[np.ndarray] = None,
    return_scale: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Causal forward algorithm.

    ``P(z_t | y_1..y_t)`` - uses observations up to and including ``t`` and nothing
    after. This is the **live-safe** posterior.

    Parameters
    ----------
    initial_posterior:
        Optional ``(K,)`` posterior from the previous call, enabling O(1) streaming.
    return_scale:
        Also return the per-step log-normalisation constants, which are exactly the
        predictive log-likelihoods.

    Returns
    -------
    (posteriors ``(T, K)``, log_scales ``(T,)``)
    """
    values = X.to_numpy(dtype="float64") if isinstance(X, pd.DataFrame) else np.asarray(X, dtype="float64")
    start, trans, _, _ = _model_arrays(model)
    log_b = _log_emission(model, values)            # (T, K)
    k = trans.shape[0]
    t_steps = log_b.shape[0]

    alpha = np.empty((t_steps, k), dtype="float64")
    scales = np.empty(t_steps, dtype="float64")

    log_trans = np.log(np.clip(trans, 1e-300, None))
    log_start = np.log(np.clip(start, 1e-300, None))

    if initial_posterior is not None:
        prev = np.asarray(initial_posterior, dtype="float64")
        prev = prev / prev.sum() if prev.sum() > 0 else np.full(k, 1.0 / k)
        log_prev = np.log(np.clip(prev, 1e-300, None))
    else:
        # P(z_1) = startprob. Dropping it would silently assume a uniform initial
        # distribution and disagree with the streaming filter, which starts from the
        # fitted startprob.
        log_prev = log_start

    for t in range(t_steps):
        # Predict: P(z_t | y_1..y_{t-1}). The transition is skipped only for the very
        # first bar of a fresh run, where P(z_1) = startprob already.
        if t == 0 and initial_posterior is None:
            log_pred = log_prev
        else:
            log_pred = _logsumexp(log_prev[:, None] + log_trans, axis=0)
        log_pred = log_pred + log_b[t]
        log_norm = float(_logsumexp(log_pred))
        alpha[t] = np.exp(log_pred - log_norm)
        scales[t] = log_norm
        log_prev = np.log(np.clip(alpha[t], 1e-300, None))

    return alpha, scales


def _logsumexp(a: np.ndarray, axis: int = 0) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


def forward_backward(
    model: GaussianHMM,
    X: pd.DataFrame | np.ndarray,
) -> np.ndarray:
    """Baum-Welch smoothing: ``P(z_t | y_1..y_T)``. **Research only - uses the future.**"""
    values = X.to_numpy(dtype="float64") if isinstance(X, pd.DataFrame) else np.asarray(X, dtype="float64")
    return filtered_to_smoothed(model, forward_filter(model, values)[0])


def filtered_to_smoothed(model: GaussianHMM, filtered: np.ndarray) -> np.ndarray:
    """Convert filtered posteriors into smoothed posteriors (future information enters here)."""
    gam = np.asarray(filtered, dtype="float64")
    log_gam = np.log(np.clip(gam, 1e-300, None))
    trans = np.asarray(model.transmat_, dtype="float64")
    log_trans = np.log(np.clip(trans, 1e-300, None))

    t_steps, k = log_gam.shape
    beta = np.zeros((t_steps, k), dtype="float64")
    for t in range(t_steps - 2, -1, -1):
        # beta_t(j) = sum_i P_ij * gamma_{t+1}(i)
        beta[t] = np.exp(log_trans @ log_gam[t + 1] - _logsumexp(log_trans @ log_gam[t + 1]))
    smooth = gam * beta
    row = smooth.sum(axis=1, keepdims=True)
    row[row <= 0] = 1.0
    return smooth / row


def viterbi_path(model: GaussianHMM, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Most likely state *path* (uses the whole sample). Research visualisations only."""
    values = X.to_numpy(dtype="float64") if isinstance(X, np.ndarray) else np.asarray(X, dtype="float64")
    return np.asarray(model.predict(values), dtype="int64")


def filtered_states(model: GaussianHMM, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Hard online state: ``argmax_t P(z_t | y_1..y_t)``."""
    alpha, _ = forward_filter(model, X)
    return np.argmax(alpha, axis=1).astype("int64")


def smoothed_states(model: GaussianHMM, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Hard research state: ``argmax_t P(z_t | y_1..y_T)``."""
    probs = smoothed_posteriors(model, X)
    return np.argmax(probs, axis=1).astype("int64")


def smoothed_posteriors(model: GaussianHMM, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """``P(z_t | y_1..y_T)`` - FUTURE-INFORMED. Research use only."""
    values = X.to_numpy(dtype="float64") if isinstance(X, pd.DataFrame) else np.asarray(X, dtype="float64")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        probs = model.predict_proba(values)
    return np.asarray(probs, dtype="float64")


def filtered_posteriors(model: GaussianHMM, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """``P(z_t | y_1..y_t)`` - LIVE SAFE."""
    alpha, _ = forward_filter(model, X)
    return alpha


def predictive_log_likelihood(model: GaussianHMM, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """One-step-ahead predictive log-likelihood per bar: ``log p(y_t | y_{<t})``."""
    _, scales = forward_filter(model, X)
    return scales


# ======================================================================================
# Persisted bundle
# ======================================================================================
def library_versions() -> Dict[str, str]:
    """Version fingerprint written into ``experiment_metadata.json``."""
    import hmmlearn
    import sklearn

    return {
        "python": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "hmmlearn": getattr(hmmlearn, "__version__", "unknown"),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": __import__("scipy").__version__,
        "joblib": joblib.__version__,
    }


@dataclass
class RegimeModel:
    """Everything needed to reproduce a regime reading in production.

    Bundling the scaler and the exact feature list with the HMM is deliberate: a model
    without its scaler and column order is not a model.
    """

    hmm: GaussianHMM
    scaler: FeatureScaler
    feature_names: List[str]
    config: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    # -- convenience -----------------------------------------------------------
    @property
    def n_components(self) -> int:
        return int(self.hmm.n_components)

    @property
    def regime_labels(self) -> Dict[int, str]:
        return {int(k): str(v) for k, v in self.metadata.get("regime_labels", {}).items()}

    @property
    def regime_keys(self) -> Dict[int, str]:
        return {int(k): str(v) for k, v in self.metadata.get("regime_keys", {}).items()}

    def scale(self, features: pd.DataFrame) -> np.ndarray:
        """Apply the train-fitted scaler and assert the column order matches training."""
        missing = [c for c in self.feature_names if c not in features.columns]
        if missing:
            raise KeyError(f"Missing feature columns: {missing}")
        ordered = features.loc[:, self.feature_names]
        return np.asarray(self.scaler.transform(ordered), dtype="float64")

    # -- decoding --------------------------------------------------------------
    def filtered(self, features: pd.DataFrame) -> np.ndarray:
        return filtered_posteriors(self.hmm, self.scale(features))

    def smoothed(self, features: pd.DataFrame) -> np.ndarray:
        return smoothed_posteriors(self.hmm, self.scale(features))

    def states(self, features: pd.DataFrame, kind: str = "filtered") -> Tuple[np.ndarray, np.ndarray]:
        kind = kind.lower()
        if kind in {"filtered", "online", "live"}:
            probs = self.filtered(features)
        elif kind in {"smoothed", "research"}:
            probs = self.smoothed(features)
        else:
            raise ValueError(f"kind must be 'filtered' or 'smoothed', got {kind!r}")
        return np.argmax(probs, axis=1).astype("int64"), probs

    # -- persistence -----------------------------------------------------------
    def save(self, path: str) -> str:
        target = resolve_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target, compress=3)
        return str(target)

    @classmethod
    def load(cls, path: str) -> "RegimeModel":
        obj = joblib.load(resolve_path(path))
        if not isinstance(obj, RegimeModel):
            raise TypeError(f"{path} does not contain a RegimeModel (got {type(obj)!r})")
        return obj


def build_model_bundle(
    X_scaled_train: pd.DataFrame,
    hmm_model: GaussianHMM,
    scaler: FeatureScaler,
    cfg: Config,
    *,
    feature_names: Optional[Sequence[str]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> RegimeModel:
    """Assemble a :class:`RegimeModel` with metadata populated from the config."""
    names = list(feature_names or X_scaled_train.columns)
    metadata: Dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": int(cfg.get("project.seed", 42)),
        "hmm_random_state": int(cfg.get("hmm.random_state", 42)),
        "covariance_type": str(hmm_model.covariance_type),
        "n_components": int(hmm_model.n_components),
        "n_features": len(names),
        "feature_names": names,
        "scaler": scaler.to_dict(),
        "library_versions": library_versions(),
        "config_snapshot": cfg.as_dict(),
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    return RegimeModel(
        hmm=hmm_model,
        scaler=scaler,
        feature_names=names,
        config=cfg.as_dict(),
        metadata=metadata,
    )


def log_convergence_report(metrics: Dict[str, Any]) -> None:
    """Print EM convergence information - never hide a warning."""
    warns = metrics.get("warnings", [])
    if not warns:
        print("[hmm] no structural warnings")
        return
    print(f"[hmm] {len(warns)} warning(s):")
    for w in warns:
        print(f"  - {w}")
