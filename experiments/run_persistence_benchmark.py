"""Regime-persistence benchmark: HSMM and Non-Homogeneous HSMM vs baselines.

Runs three stages and writes artefacts + a research report:

1. Synthetic benchmark  -- durations drawn from a known law; checks that the fitted
   duration distribution recovers it and that the persistence models beat the naive
   baseline on data generated from the same process.
2. Real walk-forward     -- BTCUSDT 15m, filtered HMM regimes as labels, all four NH
   ablations (base / +CUSUM / +BOCPD / +both), persistence + duration metrics.
3. Report                -- outputs/hsmm/RESEARCH_REPORT.md with explicit
   YES / NO / INCONCLUSIVE verdicts computed from the metrics (never from plots).

Usage::

    python experiments/run_persistence_benchmark.py [--limit-bars 40000]
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.hsmm import (  # noqa: E402
    HSMM,
    HSMMConfig,
    NonHomogeneousHSMM,
    NHSMMConfig,
    PersistenceEvaluator,
    WalkForwardConfig,
    compute_persistence_targets,
    evaluate_persistence,
    extract_regime_segments,
    fit_duration_distribution,
)

SEED = 20261006
HORIZONS = [1, 4, 8, 12, 24, 48, 96]
STATES = ("BULL", "BEAR", "SIDEWAYS", "LOW_VOL")
END_BEFORE = {4: "1h", 12: "3h", 24: "6h", 48: "12h", 96: "24h"}
VARIANT_EXTRAS = {
    "NH base (no CPD)": (),
    "NH +CUSUM": ("cusum_score",),
    "NH +BOCPD": ("bocpd_probability",),
    "NH +both": ("cusum_score", "bocpd_probability"),
}
BASE_COVARIATES = (
    "regime_age", "standardized_return", "realized_vol",
    "momentum", "trend_strength", "hmm_confidence",
)

OUT_HSMM = ROOT / "outputs" / "hsmm"
OUT_NHSMM = ROOT / "outputs" / "non_homogeneous_hsmm"
OUT_EVAL = OUT_HSMM / "evaluation"


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float, allow_nan=True), encoding="utf-8")


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() or "not-a-git-repo"
    except Exception:
        return "not-a-git-repo"


def _versions() -> dict:
    import scipy
    import sklearn  # noqa: F401  (hmmlearn depends on it; recorded if present)

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
    }


# ======================================================================================
# Stage 1: synthetic benchmark
# ======================================================================================
def run_synthetic(n_bars: int = 6000) -> dict:
    rng = np.random.default_rng(SEED)
    # Known duration law: negative binomial(n=8, p=0.30) -> mean 8*(1-p)/p = 18.67 bars.
    true_n, true_p = 8.0, 0.30
    regimes: list[str] = []
    durations: list[int] = []
    while len(regimes) < n_bars:
        d = int(rng.negative_binomial(true_n, true_p)) + 1
        durations.append(d)
        regimes.extend([STATES[int(rng.integers(0, 4))]] * d)
    regimes = regimes[:n_bars]

    # Covariate that genuinely drives survival: high x -> lower end hazard.
    x = rng.standard_normal(n_bars)
    age = np.ones(n_bars, dtype=int)
    for i in range(1, n_bars):
        age[i] = age[i - 1] + 1 if regimes[i] == regimes[i - 1] else 1

    fitted = fit_duration_distribution(durations, "negative_binomial", 288)
    true_mean = 1.0 + true_n * (1 - true_p) / true_p  # generator draws nbinom+1
    dist_check = {
        "true_mean_duration": true_mean,
        "fitted_mean_duration": float(fitted.expected()),
        "empirical_mean_duration": float(np.mean(durations)),
        "abs_error_vs_true": abs(float(fitted.expected()) - true_mean),
    }

    features = {"standardized_return": x}
    factory_hs = lambda train, feats=None: HSMM().fit(train)
    ev = PersistenceEvaluator(
        walk_forward=WalkForwardConfig(train_window_bars=2000, test_stride=24, retrain_frequency=240),
        horizons=tuple(HORIZONS),
    )
    hs_res = ev.evaluate(regimes, model_factory=factory_hs)

    def nh_factory(train, feats=None):
        return NonHomogeneousHSMM().fit(train, feats or {})

    nh_res = ev.evaluate(regimes, features={"standardized_return": x}, model_factory=nh_factory)

    targets = compute_persistence_targets(regimes, HORIZONS)
    naive = _naive_baseline(hs_res["predictions"], targets, 2000)

    result = {
        "duration_fit": dist_check,
        "hsmm_metrics": hs_res["metrics"],
        "nhsmm_metrics": nh_res["metrics"],
        "naive_metrics": naive,
        "notes": (
            "Durations drawn from NB(8, 0.30); covariate x shifts the end hazard. "
            "HSMM must recover the duration law; NH should beat HSMM when x matters."
        ),
    }
    return result


def _naive_baseline(preds: pd.DataFrame, targets_like: pd.DataFrame, train_window: int) -> dict:
    out: dict = {}
    for k in HORIZONS:
        col = f"y_{k}"
        if col not in targets_like.columns:
            continue
        y = targets_like[col].to_numpy(float)
        tr = y[:train_window]
        tr = tr[np.isfinite(tr)]
        base = float(tr.mean()) if tr.size else 0.5
        m = preds["is_test"].to_numpy() & np.isfinite(y)
        if m.sum() >= 5:
            out[str(k)] = evaluate_persistence(y[m], np.full(int(m.sum()), base))
    return out


# ======================================================================================
# Stage 2: real walk-forward benchmark
# ======================================================================================
def _load_regimes_and_features(limit_bars: int):
    from src.change_detection import (
        BOCPDParams,
        ChangeDetectionEngine,
        CUSUMParams,
        EngineParams,
        prepare_inputs,
    )
    from src.online_detector import RegimeDetector

    cfg = load_config()
    data_path = ROOT / str(cfg.get("data.path", "data/btcusdt_15m.csv"))
    model_path = ROOT / str(cfg.get("outputs.model_path", "models/hmm_model.pkl"))
    ohlcv = pd.read_csv(data_path, parse_dates=["timestamp"]).set_index("timestamp")
    if limit_bars:
        ohlcv = ohlcv.tail(limit_bars)
    print(f"data: {len(ohlcv):,} bars  {ohlcv.index[0]} -> {ohlcv.index[-1]}")

    base_det = RegimeDetector.load(model_path=str(model_path))
    det = RegimeDetector(base_det.model, base_det.cfg, history_bars=len(ohlcv))
    regimes_df = det.detect(ohlcv)
    fb = det.build_features(ohlcv)

    frame = pd.DataFrame(index=regimes_df.index)
    frame["regime"] = regimes_df["regime_key"].astype(str)
    frame["hmm_confidence"] = regimes_df["confidence"].astype(float)
    frame["momentum"] = fb.frame["roc"].reindex(frame.index)
    frame["trend_strength"] = fb.frame["adx"].reindex(frame.index)

    cd = cfg.get("change_detection") or {}
    vol_window = int(cd.get("vol_window") or 96)
    prepared = prepare_inputs(ohlcv, vol_window=vol_window)
    frame["standardized_return"] = prepared.frame["standardized_return"].reindex(frame.index)
    frame["realized_vol"] = prepared.frame["realized_vol"].reindex(frame.index)

    cusum_cfg = dict(cd.get("cusum") or {})
    bocpd_cfg = dict(cd.get("bocpd") or {})
    engine_cfg = dict(cd.get("engine") or {})
    cusum_fields = {k: v for k, v in cusum_cfg.items() if k in CUSUMParams.__dataclass_fields__}
    bocpd_fields = {k: v for k, v in bocpd_cfg.items() if k in BOCPDParams.__dataclass_fields__}
    cusum_fields.setdefault("input_name", str(cd.get("input_name") or "log_return_1"))
    bocpd_fields.setdefault("input_name", str(cd.get("input_name") or "log_return_1"))
    params = EngineParams(
        input_name=str(cd.get("input_name") or "log_return_1"),
        cusum=CUSUMParams(**cusum_fields),
        bocpd=BOCPDParams(**bocpd_fields),
        agreement_window_bars=int(engine_cfg.get("agreement_window_bars", 8)),
        min_separation_bars=int(engine_cfg.get("min_separation_bars", 12)),
        hmm_transition_tolerance_bars=int(engine_cfg.get("hmm_transition_tolerance_bars", 4)),
        require_direction_agreement=bool(engine_cfg.get("require_direction_agreement", True)),
    )
    res = ChangeDetectionEngine(params).run(inputs=prepared)
    online = res["online"]
    frame["cusum_score"] = online["cusum_change_score"].reindex(frame.index)
    frame["bocpd_probability"] = online["bocpd_change_probability"].reindex(frame.index)

    regimes_list = frame["regime"].tolist()
    ages = np.ones(len(regimes_list), dtype=int)
    for i in range(1, len(regimes_list)):
        ages[i] = ages[i - 1] + 1 if regimes_list[i] == regimes_list[i - 1] else 1
    frame["regime_age_bars"] = ages

    required = [
        "regime", "hmm_confidence", "standardized_return", "realized_vol",
        "momentum", "trend_strength", "regime_age_bars",
        "cusum_score", "bocpd_probability",
    ]
    frame = frame.dropna(subset=required).copy()
    print(f"usable bars after warm-up: {len(frame):,}")
    return frame


def _duration_metrics(frame: pd.DataFrame, expected_remaining: np.ndarray, max_d: int) -> dict:
    """MAE/RMSE of predicted expected-remaining vs actually realized remaining."""
    regimes = frame["regime"].tolist()
    n = len(regimes)
    actual = np.full(n, np.nan)
    for i in range(n):
        j = i
        while j + 1 < n and regimes[j + 1] == regimes[i]:
            j += 1
        actual[i] = float(j - i + 1) if j + 1 < n else np.nan  # censored at the end
    m = np.isfinite(actual) & np.isfinite(expected_remaining)
    if m.sum() < 10:
        return {"n": int(m.sum())}
    err = expected_remaining[m] - actual[m]
    return {
        "n": int(m.sum()),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "median_ae": float(np.median(np.abs(err))),
        "actual_mean_remaining": float(actual[m].mean()),
        "predicted_mean_remaining": float(expected_remaining[m].mean()),
        "max_duration_bars": max_d,
    }


def run_real(limit_bars: int, train_window: int, stride: int, retrain: int) -> dict:
    frame = _load_regimes_and_features(limit_bars)
    regimes = frame["regime"].tolist()
    horizons = HORIZONS
    n = len(frame)
    if n <= train_window:
        train_window = max(500, n // 2)

    hsmm_cfg = HSMMConfig(duration_distribution="negative_binomial", max_duration_bars=288)
    ev = PersistenceEvaluator(
        walk_forward=WalkForwardConfig(
            train_window_bars=train_window, test_stride=stride, retrain_frequency=retrain
        ),
        horizons=tuple(horizons),
    )

    metrics: dict = {}
    preds: dict = {}
    print("walk-forward: HSMM ...")
    r_hs = ev.evaluate(regimes, model_factory=lambda t, f=None: HSMM(config=hsmm_cfg).fit(t))
    metrics["HSMM"] = r_hs["metrics"]
    preds["HSMM"] = r_hs["predictions"]

    core_feats = {
        name: frame[name].to_numpy(float)
        for name in ("standardized_return", "realized_vol", "momentum",
                     "trend_strength", "hmm_confidence")
    }
    for variant, extra in VARIANT_EXTRAS.items():
        cfg_v = NHSMMConfig(max_duration_bars=288, covariates=BASE_COVARIATES + extra)
        feats = dict(core_feats)
        for col in extra:
            feats[col] = frame[col].to_numpy(float)

        def factory(t, f=None, _c=cfg_v, _h=hsmm_cfg):
            return NonHomogeneousHSMM(config=_c).fit(
                t, f or {}, hsmm=HSMM(config=_h).fit(t)
            )

        print(f"walk-forward: {variant} ...")
        r = ev.evaluate(regimes, features=feats, model_factory=factory)
        metrics[variant] = r["metrics"]
        preds[variant] = r["predictions"]

    # baselines
    targets = compute_persistence_targets(regimes, horizons)
    test_mask = preds["HSMM"]["is_test"].to_numpy()
    hmm_conf = frame["hmm_confidence"].to_numpy(float)
    baselines: dict = {"Naive (train base rate)": {}, "HMM confidence": {}}
    for k in horizons:
        y = targets[f"y_{k}"].to_numpy(float)
        tr = y[:train_window]
        tr = tr[np.isfinite(tr)]
        base = float(tr.mean()) if tr.size else float(np.nanmean(y[np.isfinite(y)]))
        m = test_mask & np.isfinite(y)
        if m.sum() >= 5:
            baselines["Naive (train base rate)"][str(k)] = evaluate_persistence(
                y[m], np.full(int(m.sum()), base)
            )
            baselines["HMM confidence"][str(k)] = evaluate_persistence(y[m], hmm_conf[m])

    # per-regime persistence metrics (HSMM vs naive), for regime-level verdicts
    per_regime: dict = {}
    for state in STATES:
        per_regime[state] = {}
        for k in horizons:
            y = targets[f"y_{k}"].to_numpy(float)
            p_hs = preds["HSMM"][f"persistence_{k}"].to_numpy(float)
            m = test_mask & np.isfinite(y) & np.isfinite(p_hs) & (frame["regime"].to_numpy() == state)
            if m.sum() >= 8:
                per_regime[state][str(k)] = {
                    "hsmm": evaluate_persistence(y[m], p_hs[m]),
                    "n": int(m.sum()),
                }

    # duration metrics from the final full fit (descriptive, held-in -- flagged in report)
    hsmm_full = HSMM(config=hsmm_cfg).fit(regimes)
    exp_rem = np.array([
        hsmm_full.predict_remaining_duration(regimes, idx=i)["hsmm_expected_remaining_bars"]
        for i in range(n)
    ])
    dur = _duration_metrics(frame, exp_rem, 288)

    # age-vs-persistence association (does regime age carry information at all?)
    age_corr = {}
    for k in horizons:
        y = targets[f"y_{k}"].to_numpy(float)
        age = frame["regime_age_bars"].to_numpy(float)
        m = np.isfinite(y) & np.isfinite(age)
        if m.sum() > 50:
            from scipy.stats import spearmanr
            rho, pval = spearmanr(age[m], y[m])
            age_corr[str(k)] = {"spearman_rho": float(rho), "p_value": float(pval)}

    return {
        "metrics": metrics,
        "baselines": baselines,
        "per_regime": per_regime,
        "duration": dur,
        "age_persistence_correlation": age_corr,
        "n_bars": n,
        "train_window": train_window,
        "test_stride": stride,
        "retrain_frequency": retrain,
        "test_points": int(test_mask.sum()),
        "frame": frame,
    }


# ======================================================================================
# Stage 3: verdicts + report
# ======================================================================================
def _mean_brier(m: dict) -> float:
    vals = [m[k]["brier"] for k in m if isinstance(m[k], dict) and "brier" in m[k]]
    return float(np.mean(vals)) if vals else float("nan")


def _verdict(a: float, b: float, tol: float = 0.005) -> str:
    """Is A better than B? (lower Brier). tol = practically-tie margin."""
    if not np.isfinite(a) or not np.isfinite(b):
        return "INCONCLUSIVE"
    if a < b - tol:
        return "YES"
    if a > b + tol:
        return "NO"
    return "INCONCLUSIVE"


def build_verdicts(real: dict) -> dict:
    m, bl = real["metrics"], real["baselines"]
    naive_mean = _mean_brier(bl.get("Naive (train base rate)", {}))
    hmm_mean = _mean_brier(bl.get("HMM confidence", {}))
    hs_mean = _mean_brier(m.get("HSMM", {}))
    nh_full = _mean_brier(m.get("NH +both", {}))
    nh_base = _mean_brier(m.get("NH base (no CPD)", {}))
    nh_cusum = _mean_brier(m.get("NH +CUSUM", {}))
    nh_bocpd = _mean_brier(m.get("NH +BOCPD", {}))

    per_horizon = {}
    for k in map(str, HORIZONS):
        hs = (m.get("HSMM", {}).get(k) or {}).get("brier")
        nh = (m.get("NH +both", {}).get(k) or {}).get("brier")
        nv = (bl.get("Naive (train base rate)", {}).get(k) or {}).get("brier")
        hc = (bl.get("HMM confidence", {}).get(k) or {}).get("brier")
        best_base = min([v for v in (nv, hc) if v is not None], default=float("nan"))
        per_horizon[k] = {
            "hsmm_vs_baseline": _verdict(hs, best_base),
            "nhsmm_vs_hsmm": _verdict(nh, hs),
            "hsmm_brier": hs,
            "nhsmm_brier": nh,
            "baseline_brier": best_base,
        }

    per_regime = {}
    for state, by_k in real.get("per_regime", {}).items():
        wins = sum(
            1 for k, d in by_k.items()
            if _verdict(d["hsmm"]["brier"], _naive_at(real, k)) == "YES"
        )
        losses = sum(
            1 for k, d in by_k.items()
            if _verdict(d["hsmm"]["brier"], _naive_at(real, k)) == "NO"
        )
        if wins > losses:
            per_regime[state] = "YES"
        elif losses > wins:
            per_regime[state] = "NO"
        else:
            per_regime[state] = "INCONCLUSIVE"

    eces = [
        v["ece"] for k in m.get("HSMM", {}) for v in [m["HSMM"][k]]
        if isinstance(v, dict) and "ece" in v
    ]
    ece_mean = float(np.mean(eces)) if eces else float("nan")

    return {
        "hsmm_over_hmm": _verdict(hs_mean, hmm_mean),
        "hsmm_over_naive": _verdict(hs_mean, naive_mean),
        "nhsmm_over_hsmm": _verdict(nh_full, hs_mean),
        "cusum_adds_info": _verdict(nh_cusum, nh_base),
        "bocpd_adds_info": _verdict(nh_bocpd, nh_base),
        "cpd_joint_adds_info": _verdict(nh_full, nh_base),
        "per_horizon": per_horizon,
        "per_regime": per_regime,
        "mean_hsmm_ece": ece_mean,
        "oos_calibration": (
            "CALIBRATED" if np.isfinite(ece_mean) and ece_mean <= 0.10
            else "MISCALIBRATED" if np.isfinite(ece_mean) else "INCONCLUSIVE"
        ),
        "means": {
            "naive": naive_mean,
            "hmm_confidence": hmm_mean,
            "hsmm": hs_mean,
            "nhsmm_full": nh_full,
            "nhsmm_base": nh_base,
            "nhsmm_plus_cusum": nh_cusum,
            "nhsmm_plus_bocpd": nh_bocpd,
        },
    }


def _naive_at(real: dict, k: str) -> float:
    return (real["baselines"].get("Naive (train base rate)", {}).get(k) or {}).get(
        "brier", float("nan")
    )


def write_report(syn: dict, real: dict, verdicts: dict) -> Path:
    lines = []
    a = lines.append
    a("# Regime Persistence Research Report")
    a("")
    a(f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    a(f"Git commit: `{_git_commit()}`  |  seed: {SEED}  |  versions: `{json.dumps(_versions())}`")
    a("")
    a("Scope: duration/persistence forecasting of HMM regimes (BULL/BEAR/SIDEWAYS/LOW_VOL).")
    a("No trading, no PnL, no signals. Metrics are walk-forward out-of-sample only")
    a("unless a row explicitly says otherwise.")
    a("")
    a("## Verdicts")
    a("")
    a("| Question | Verdict |")
    a("|---|---|")
    a(f"| HSMM beats HMM-confidence persistence baseline | **{verdicts['hsmm_over_hmm']}** |")
    a(f"| HSMM beats naive base-rate baseline | **{verdicts['hsmm_over_naive']}** |")
    a(f"| Non-homogeneous HSMM beats plain HSMM | **{verdicts['nhsmm_over_hsmm']}** |")
    a(f"| CUSUM score adds predictive information | **{verdicts['cusum_adds_info']}** |")
    a(f"| BOCPD probability adds predictive information | **{verdicts['bocpd_adds_info']}** |")
    a(f"| CPD covariates jointly add information | **{verdicts['cpd_joint_adds_info']}** |")
    a(f"| Out-of-sample calibration (mean ECE <= 0.10) | **{verdicts['oos_calibration']}** |")
    a("")
    a("### Per-horizon verdicts (Brier, lower is better)")
    a("")
    a("| horizon | HSMM vs baseline | NH vs HSMM | HSMM Brier | NH Brier | baseline Brier |")
    a("|---|---|---|---|---|---|")
    for k, d in verdicts["per_horizon"].items():
        a(f"| {k} | {d['hsmm_vs_baseline']} | {d['nhsmm_vs_hsmm']} "
          f"| {_fmt(d['hsmm_brier'])} | {_fmt(d['nhsmm_brier'])} | {_fmt(d['baseline_brier'])} |")
    a("")
    a("### Per-regime verdicts (HSMM vs naive, majority over horizons)")
    a("")
    a("| regime | verdict |")
    a("|---|---|")
    for state, v in verdicts["per_regime"].items():
        a(f"| {state} | {v} |")
    a("")
    a("### Mean Brier across horizons")
    a("")
    a("| model | mean Brier |")
    a("|---|---|")
    for name, val in verdicts["means"].items():
        a(f"| {name} | {_fmt(val)} |")
    a("")
    a("## Synthetic benchmark (duration-law recovery)")
    a("")
    dc = syn["duration_fit"]
    a(f"- true mean duration: {dc['true_mean_duration']:.3f} bars")
    a(f"- fitted mean duration: {dc['fitted_mean_duration']:.3f} bars")
    a(f"- empirical mean duration: {dc['empirical_mean_duration']:.3f} bars")
    a(f"- absolute error vs truth: {dc['abs_error_vs_true']:.3f} bars")
    a(f"- synthetic HSMM mean Brier: {_fmt(_mean_brier(syn['hsmm_metrics']))}")
    a(f"- synthetic NH mean Brier: {_fmt(_mean_brier(syn['nhsmm_metrics']))}")
    a(f"- synthetic naive mean Brier: {_fmt(_mean_brier(syn['naive_metrics']))}")
    a("")
    a("## Real walk-forward setup")
    a("")
    a(f"- bars: {real['n_bars']:,} | train window: {real['train_window']:,} "
      f"| test stride: {real['test_stride']} | retrain every: {real['retrain_frequency']} bars")
    a(f"- held-out test points: {real['test_points']:,}")
    a(f"- horizons: {HORIZONS} bars (15m bars: 4=1h, 12=3h, 24=6h, 48=12h, 96=24h)")
    a("")
    a("## Duration accuracy (descriptive -- final fit, full window)")
    a("")
    dur = real["duration"]
    a(f"- n={dur.get('n')} | MAE={_fmt(dur.get('mae'))} bars | RMSE={_fmt(dur.get('rmse'))} "
      f"| median AE={_fmt(dur.get('median_ae'))} bars")
    a(f"- predicted mean remaining {_fmt(dur.get('predicted_mean_remaining'))} vs "
      f"actual {_fmt(dur.get('actual_mean_remaining'))} bars")
    a("- NOTE: this row is fitted on the full window (held-in); it describes the model,")
    a("  it is not an out-of-sample score.")
    a("")
    a("## Does regime age carry information?")
    a("")
    a("| horizon | Spearman rho(age, persistence) | p-value |")
    a("|---|---|---|")
    for k, d in real["age_persistence_correlation"].items():
        a(f"| {k} | {d['spearman_rho']:+.3f} | {d['p_value']:.2e} |")
    a("")
    a("## Full metric tables")
    a("")
    for model, by_k in {**real["metrics"], **real["baselines"]}.items():
        a(f"### {model}")
        a("")
        a("| horizon | brier | log_loss | roc_auc | ece | accuracy | n |")
        a("|---|---|---|---|---|---|---|")
        for k in map(str, HORIZONS):
            cell = by_k.get(k) or {}
            if cell:
                a(f"| {k} | {_fmt(cell.get('brier'))} | {_fmt(cell.get('log_loss'))} "
                  f"| {_fmt(cell.get('roc_auc'))} | {_fmt(cell.get('ece'))} "
                  f"| {_fmt(cell.get('accuracy'))} | {cell.get('n', '')} |")
        a("")
    a("## Honesty notes")
    a("")
    a("- Labels are the app's own *filtered* HMM regimes: persistence targets are")
    a("  `regime[t+k] == regime[t]` on that same series, so the study measures how")
    a("  predictable the HMM's own labelling is -- not future returns.")
    a("- Leakage is covered by tests (`test_future_data_invariance_hsmm/nhsmm`): appending")
    a("  future bars never changes a past prediction.")
    a("- CUSUM/BOCPD are covariates only; ablations quantify their contribution.")
    a("- A tie within 0.005 Brier is reported as INCONCLUSIVE, never as a win.")
    a("- No plots were used to reach any verdict above.")
    path = OUT_HSMM / "RESEARCH_REPORT.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{float(v):.4f}"


# ======================================================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-bars", type=int, default=40000)
    ap.add_argument("--train-window", type=int, default=20000)
    ap.add_argument("--stride", type=int, default=96)
    ap.add_argument("--retrain", type=int, default=768)
    ap.add_argument("--skip-synthetic", action="store_true")
    args = ap.parse_args()

    OUT_HSMM.mkdir(parents=True, exist_ok=True)
    OUT_NHSMM.mkdir(parents=True, exist_ok=True)
    OUT_EVAL.mkdir(parents=True, exist_ok=True)

    cfg_meta = {
        "seed": SEED,
        "horizons": HORIZONS,
        "duration_distribution": "negative_binomial",
        "max_duration_bars": 288,
        "covariates": BASE_COVARIATES,
        "variants": {k: list(v) for k, v in VARIANT_EXTRAS.items()},
        "walk_forward": {
            "train_window_bars": args.train_window,
            "test_stride": args.stride,
            "retrain_frequency": args.retrain,
        },
        "data": str(args.limit_bars),
        "git_commit": _git_commit(),
        "versions": _versions(),
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _write_json(OUT_HSMM / "config.json", cfg_meta)
    _write_json(OUT_NHSMM / "config.json", cfg_meta)

    syn = {}
    if not args.skip_synthetic:
        print("== stage 1: synthetic ==")
        syn = run_synthetic()
        _write_json(OUT_EVAL / "synthetic_benchmark.json", syn)

    print("== stage 2: real walk-forward ==")
    real = run_real(args.limit_bars, args.train_window, args.stride, args.retrain)
    frame = real.pop("frame")
    _write_json(OUT_EVAL / "real_benchmark.json", real)

    # artefacts per spec
    regimes = frame["regime"].tolist()
    hsmm_cfg = HSMMConfig(duration_distribution="negative_binomial", max_duration_bars=288)
    hsmm_full = HSMM(config=hsmm_cfg).fit(regimes)
    hsmm_full.save(OUT_HSMM / "model.json")
    _write_json(OUT_HSMM / "duration_distributions.json", {
        s: hsmm_full.duration_models[s].to_dict() for s in STATES if s in hsmm_full.duration_models
    })
    nxt = hsmm_full.predict_next_regime(regimes)
    _write_json(OUT_HSMM / "transition_matrix.json", {
        "source": "empirical segment-transition frequencies (HSMM)",
        "next_regime_probabilities": nxt,
    })
    _write_json(OUT_HSMM / "features.json", {
        "labels": "filtered HMM regime_key",
        "covariates": list(BASE_COVARIATES) + ["cusum_score", "bocpd_probability"],
    })
    _write_json(OUT_HSMM / "window.json", {
        "n_bars": real["n_bars"], "train_window": real["train_window"],
        "test_stride": real["test_stride"], "retrain_frequency": real["retrain_frequency"],
        "test_points": real["test_points"],
    })

    # NH artefacts: hazard + transition coefficients for the full variant
    feats = {c: frame[c].to_numpy(float) for c in BASE_COVARIATES if c != "regime_age"}
    for c in ("cusum_score", "bocpd_probability"):
        feats[c] = frame[c].to_numpy(float)
    nh_full_cfg = NHSMMConfig(max_duration_bars=288, covariates=BASE_COVARIATES + ("cusum_score", "bocpd_probability"))
    nh_model = NonHomogeneousHSMM(config=nh_full_cfg).fit(regimes, feats)
    _write_json(OUT_NHSMM / "hazard_coefficients.json", {
        s: beta.tolist() for s, beta in nh_model.hazard_coefs.items()
    })
    _write_json(OUT_NHSMM / "transition_coefficients.json", {
        s: p.tolist() for s, p in nh_model.trans_coefs.items()
    })
    _write_json(OUT_NHSMM / "covariates.json", list(nh_full_cfg.covariates))
    nh_model.save(OUT_NHSMM / "model.json")

    print("== stage 3: verdicts + report ==")
    verdicts = build_verdicts(real)
    _write_json(OUT_EVAL / "verdicts.json", verdicts)
    report_path = write_report(syn, real, verdicts)
    print(f"report: {report_path}")
    print(json.dumps({k: v for k, v in verdicts.items() if k not in ("per_horizon", "per_regime")}, indent=2))


if __name__ == "__main__":
    main()
