#!/usr/bin/env python
"""
train.py - fit the BTC/USDT HMM regime detector end to end.

Pipeline
--------
1.  load OHLCV (CSV / Parquet), validate, print a full data-quality report
2.  build the causal feature set, then run an empirical no-lookahead self-audit
3.  reserve a final untouched hold-out segment
4.  fit one HMM per candidate state count (2..6) and report AIC / BIC / occupancy /
    persistence / durations / transition stability / warnings
5.  select the state count with a balanced, explained rule
6.  characterise and label the discovered states from measured statistics
7.  score every out-of-sample bar by walk-forward (chronological, expanding window,
    filtered posteriors, refit every 96 bars) and run the full validation layer:
    persistence, durations, semantic transitions, post-hoc forward outcomes,
    posterior calibration, four transparent baselines, block-bootstrap intervals
    and a truncation-based non-repainting test
8.  write the validation artefacts + forensic JSON report + figures
9.  refit the production model on all history, export artefacts + metadata

Examples
--------
    python train.py                      # walk-forward validation is the DEFAULT
    python train.py --data data/btcusdt_15m.csv --states 4 --seed 42
    python train.py --data data/btcusdt_15m.parquet --covariance-type diag
    python train.py --no-walk-forward --no-figures
    python train.py --preset fast                        # smoke run
    python train.py --set walk_forward.retrain_every=192 --set walk_forward.test_step=4
    python train.py --set hmm.n_init=9 --set walk_forward.max_folds=0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import SEED, __version__
from src.config import (
    Config,
    apply_overrides,
    dump_config,
    load_config,
    resolve_path,
)
from src.data_loader import load_ohlcv
from src.evaluation import (
    attach_future_outcomes,
    detect_state_instability,
    duration_distribution,
    duration_statistics,
    future_outcome_by_regime,
    most_common_transitions,
    regime_edge_report,
    regime_persistence_report,
    self_transition_table,
    transition_matrix,
)
from src.features import assert_no_future_dependence, compute_features
from src.hmm_model import (
    RegimeModel,
    build_model_bundle,
    compare_state_counts,
    fit_gaussian_hmm,
    forward_filter,
    hmm_metrics,
    library_versions,
    log_convergence_report,
    select_state_count,
    smoothed_posteriors,
)
from src.online_detector import RegimeDetector, describe_current_regime
from src.regime_interpreter import (
    assign_regime_labels,
    build_probability_payload,
    build_regime_profiles,
    compute_state_statistics,
)
from src.scaling import check_no_scaler_leakage, fit_scaler_on
from src.validation import apply_repairs, summarise_for_print, validate_ohlcv
from src.visualization import (
    load_colors,
    plot_baseline_comparison,
    plot_confidence_bucket_outcomes,
    plot_confidence_distribution,
    plot_duration_histogram_by_regime,
    plot_duration_distribution,
    plot_forward_metric_by_regime,
    plot_model_comparison,
    plot_price_with_regimes,
    plot_regime_probabilities,
    plot_single_probability,
    plot_state_profiles,
    plot_transition_matrix,
    plot_walk_forward,
    plot_wf_price_with_regimes,
    plot_wf_semantic_probabilities,
)
from src.walk_forward import run_walk_forward
from src.wf_validation import (
    CANONICAL_HORIZON,
    HORIZONS,
    _leakage_verdict,
    build_validation_report,
    run_validation,
    write_validation_artifacts,
)

BANNER = r"""
+---------------------------------------------------------------------------+
|  BTC/USDT HMM MARKET REGIME DETECTOR  -  training pipeline                |
|  latent states are DISCOVERED, then interpreted from measured statistics   |
|  every reported regime is FILTERED (live-safe): candles <= T only          |
+---------------------------------------------------------------------------+
"""


# ======================================================================================
# CLI
# ======================================================================================
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="train.py",
        description="Train the BTC/USDT HMM market regime detector.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default=None, help="YAML config file (default: config/default.yaml)")
    p.add_argument("--data", default=None, help="CSV/Parquet OHLCV path")
    p.add_argument("--states", type=int, default=None, help="number of HMM states")
    p.add_argument("--candidate-states", default=None,
                   help="comma-separated candidate state counts, e.g. 2,3,4,5,6")
    p.add_argument("--covariance-type", default=None, choices=["full", "diag", "tied", "spherical"])
    p.add_argument("--seed", type=int, default=None, help="global random seed")
    p.add_argument("--n-init", type=int, default=None, help="EM restarts per model")
    p.add_argument("--n-iter", type=int, default=None, help="max EM iterations")
    p.add_argument("--selection-rule", default=None, choices=["balanced", "bic", "aic", "manual"])
    p.add_argument("--out-dir", default=None, help="output directory")
    p.add_argument("--model-path", default=None, help="path for the saved model bundle")
    p.add_argument("--validation-dir", default=None,
                   help="directory for the walk-forward validation artefacts "
                        "(default: <out-dir>/walk_forward)")
    p.add_argument("--walk-forward", dest="walk_forward", action="store_true", default=None,
                   help="run the walk-forward validation (this is the DEFAULT; the flag "
                        "exists for readability and for symmetry with --no-walk-forward)")
    p.add_argument("--no-walk-forward", dest="walk_forward", action="store_false",
                   help="skip walk-forward validation (explicit opt-out)")
    p.add_argument("--no-figures", action="store_true", help="skip figure rendering")
    p.add_argument("--no-validation-figures", action="store_true",
                   help="skip the walk-forward validation figures only")
    p.add_argument("--no-validation", action="store_true",
                   help="run walk-forward but skip the post-hoc validation tables/report")
    p.add_argument("--leakage-probe", type=int, default=None, metavar="N",
                   help="truncation cut points for the non-repainting test (default 5)")
    p.add_argument("--no-leakage-probe", action="store_true",
                   help="skip the empirical no-lookahead self-audit (not recommended)")
    p.add_argument("--skip-model-comparison", action="store_true",
                   help="fit only --states, skipping the 2..6 comparison table")
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   metavar="key.sub=value", help="override any config key (repeatable)")
    p.add_argument("--preset", default=None, choices=["fast", "colab", "full"],
                   help="quality/runtime trade-off preset; 'fast' is a smoke test, "
                        "'colab' is recommended for a free Colab runtime, 'full' is the "
                        "production setting from config/default.yaml")
    p.add_argument("--quiet", action="store_true", help="reduce console output")
    return p


# Runtime presets. A full-covariance EM fit on 40k x 26 features costs ~40 s per cold
# restart, so the quality settings below are what make the difference between a
# 3-minute and a 30-minute run. Restarts after the first are warm-started and nearly free.
PRESETS: Dict[str, Dict[str, Any]] = {
    "fast": {
        "hmm.n_init": 1, "hmm.n_iter": 100, "hmm.candidate_states": [2, 3, 4],
        "hmm.parallel_n_jobs": 1,
        "walk_forward.initial_train_fraction": 0.70,
        "walk_forward.minimum_train_bars": 2000,
        "walk_forward.test_step": 12, "walk_forward.max_folds": 3,
        "walk_forward.n_init": 1, "walk_forward.n_iter": 80,
        "validation.bootstrap_n_boot": 200, "validation.leakage_points": 2,
    },
    "colab": {
        "hmm.n_init": 3, "hmm.n_iter": 200, "hmm.candidate_states": [2, 3, 4, 5, 6],
        "hmm.parallel_n_jobs": 2,
        "walk_forward.initial_train_fraction": 0.70,
        "walk_forward.minimum_train_bars": 30000,
        "walk_forward.test_step": 4, "walk_forward.max_folds": 20,
        "walk_forward.n_init": 1, "walk_forward.n_iter": 150,
        "validation.bootstrap_n_boot": 500, "validation.leakage_points": 3,
    },
    "full": {},
}


def _flatten(nested: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    """Turn the nested dict ``apply_overrides`` returns into dotted ``Config.set`` keys."""
    flat: Dict[str, Any] = {}
    for key, value in nested.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{dotted}."))
        else:
            flat[dotted] = value
    return flat


def config_from_args(args: argparse.Namespace) -> Config:
    # Precedence, lowest to highest:
    #   config/default.yaml  <  --preset  <  --set key.sub=value  <  dedicated flags
    # A preset is a *starting point*, so an explicit --set on the command line must
    # survive it. Applying the preset last (as this used to) meant
    # `--preset fast --set walk_forward.test_step=1` silently scored every 12th bar.
    cfg = load_config(args.config)
    if args.preset:
        for key, value in PRESETS[args.preset].items():
            cfg.set(key, value)
    for dotted, value in _flatten(apply_overrides(args.overrides)).items():
        cfg.set(dotted, value)
    if args.data:
        cfg.set("data.path", args.data)
    if args.states is not None:
        cfg.set("hmm.n_components", int(args.states))
    if args.candidate_states:
        cfg.set("hmm.candidate_states", [int(x) for x in args.candidate_states.split(",")])
    if args.covariance_type:
        cfg.set("hmm.covariance_type", args.covariance_type)
    if args.seed is not None:
        cfg.set("project.seed", int(args.seed))
        cfg.set("hmm.random_state", int(args.seed))
    if args.n_init is not None:
        cfg.set("hmm.n_init", int(args.n_init))
    if args.n_iter is not None:
        cfg.set("hmm.n_iter", int(args.n_iter))
    if args.selection_rule:
        cfg.set("hmm.selection_rule", args.selection_rule)
    if args.out_dir:
        out = args.out_dir
        cfg.set("outputs.dir", out)
        cfg.set("outputs.figures_dir", f"{out}/figures")
        cfg.set("outputs.validation_dir", f"{out}/walk_forward")
        cfg.set("outputs.validation_figures_dir", f"{out}/walk_forward/figures")
        cfg.set("outputs.predictions_csv", f"{out}/regime_predictions.csv")
        cfg.set("outputs.statistics_csv", f"{out}/regime_statistics.csv")
        cfg.set("outputs.transition_matrix_csv", f"{out}/transition_matrix.csv")
        cfg.set("outputs.model_comparison_csv", f"{out}/model_comparison.csv")
        cfg.set("outputs.walk_forward_csv", f"{out}/regime_predictions.csv")
        cfg.set("outputs.regime_profiles_csv", f"{out}/regime_profiles.csv")
        cfg.set("outputs.future_outcomes_csv", f"{out}/future_outcomes.csv")
        cfg.set("outputs.metadata_path", f"{out}/experiment_metadata.json")
        cfg.set("outputs.data_quality_csv", f"{out}/data_quality_report.json")
        # The model bundle must follow --out-dir too. These default to the
        # hardcoded models/ directory, so a smoke run into a temp out-dir used
        # to overwrite the user's trained model and labelling with results from
        # whatever data the run happened to use. --model-path still wins below.
        cfg.set("outputs.model_path", f"{out}/models/hmm_model.pkl")
        cfg.set("outputs.scaler_path", f"{out}/models/feature_scaler.pkl")
        cfg.set("outputs.feature_config_path", f"{out}/models/feature_config.yaml")
        cfg.set("outputs.regime_labelling_path", f"{out}/models/regime_labelling.json")
    if args.validation_dir:
        cfg.set("outputs.validation_dir", args.validation_dir)
        cfg.set("outputs.validation_figures_dir", f"{args.validation_dir}/figures")
    if args.leakage_probe is not None:
        cfg.set("validation.leakage_points", int(args.leakage_probe))
    if args.model_path:
        cfg.set("outputs.model_path", args.model_path)
    return cfg


# ======================================================================================
# Helpers
# ======================================================================================
def hr(title: str = "", width: int = 78) -> str:
    if not title:
        return "-" * width
    return f"\n{'-' * width}\n{title}\n{'-' * width}"


def export_csv(frame: pd.DataFrame, path: str, *, index: bool = True) -> str:
    target = resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=index)
    return str(target)


def _set_global_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def frame_to_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """JSON-safe list-of-dicts from a DataFrame.

    ``DataFrame.to_json`` lost its ``default=`` hook in pandas 3, so sanitise the
    object dtypes explicitly first. NaN/NaT become ``None`` rather than the string
    ``"NaN"``, which would otherwise leak into the metadata file.
    """
    if df is None or df.empty:
        return []
    safe = df.copy()
    for column in safe.columns:
        series = safe[column]
        if pd.api.types.is_datetime64_any_dtype(series):
            safe[column] = series.astype(object).where(series.notna(), None)
        elif series.dtype == object:
            safe[column] = series.map(
                lambda v: None if (v is None or (isinstance(v, float) and not np.isfinite(v)))
                else (v.isoformat() if isinstance(v, (pd.Timestamp, datetime)) else v)
            )
        elif pd.api.types.is_float_dtype(series):
            safe[column] = series.astype(object).where(series.notna(), None)
    return json.loads(safe.to_json(orient="records"))


def write_json(payload: Dict[str, Any], path: str) -> str:
    target = resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_json_default)
    return str(target)


# ======================================================================================
# Main
# ======================================================================================
def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = config_from_args(args)
    seed = int(cfg.get("project.seed", SEED))
    _set_global_seed(seed)
    quiet = bool(args.quiet)
    started = time.time()

    def say(*parts: Any) -> None:
        if not quiet:
            print(*parts, flush=True)

    if not quiet:
        print(BANNER)
        say(f"config        : {args.config or 'config/default.yaml'}")
        say(f"data          : {cfg.get('data.path')}")
        say(f"timeframe     : {cfg.get('data.timeframe')}")
        say(f"seed          : {seed}")

    # ---------------------------------------------------------------- 1. data ----
    say(hr("STEP 1/9  DATA LOADING + QUALITY REPORT"))
    raw_path = str(cfg.get("data.path"))
    ohlcv, load_report = load_ohlcv(raw_path, cfg)
    say(f"loaded {load_report.n_rows_loaded:,} rows from {load_report.source_path} ({load_report.file_format})")
    for note in load_report.notes:
        say(f"  note: {note}")

    dq = validate_ohlcv(ohlcv, str(cfg.get("data.timeframe", "15m")))
    stats_summary = summarise_for_print(ohlcv)
    dq.price_stats = stats_summary["price_stats"]
    dq.volume_stats = stats_summary["volume_stats"]
    dq.print_report()
    write_json(dq.to_dict(), str(cfg.get("outputs.data_quality_csv")))

    if not dq.ok and bool(cfg.get("data.drop_invalid_ohlc", True)):
        say("ERROR-level data issues found -> applying the repair plan")
        ohlcv = apply_repairs(ohlcv, dq, fill_gaps=False)
        dq = validate_ohlcv(ohlcv, str(cfg.get("data.timeframe", "15m")))
        dq.price_stats = stats_summary["price_stats"]
        dq.volume_stats = stats_summary["volume_stats"]
    elif not dq.ok:
        say("ERROR-level data issues remain and drop_invalid_ohlc=false -> aborting")
        return 2

    # ------------------------------------------------------------ 2. features ----
    say(hr("STEP 2/9  CAUSAL FEATURE ENGINEERING"))
    bundle = compute_features(ohlcv, cfg)
    say(f"feature rows      : {bundle.n_rows:,} (from {bundle.n_rows_input:,} candles, "
        f"warmup {bundle.warmup_bars} bars, bar_lag={bundle.bar_lag})")
    say(f"HMM inputs ({len(bundle.hmm_columns)}): {', '.join(bundle.hmm_columns)}")
    say(f"evidence only ({len(bundle.evidence_columns)}): {', '.join(bundle.evidence_columns)}")
    feature_summary = bundle.summary()
    export_csv(feature_summary, str(resolve_path(cfg.get("outputs.dir")) / "feature_summary.csv"), index=False)

    if bundle.n_rows < 500:
        say(f"ERROR: only {bundle.n_rows} usable feature rows. Need at least 500.")
        return 2

    # ------------------------------------------------- 2b. no-lookahead audit ----
    leakage_report: Dict[str, Any] = {"performed": False}
    if not args.no_leakage_probe:
        say(hr("STEP 2b/9  NO-LOOKAHEAD SELF-AUDIT (empirical)"))
        probe = assert_no_future_dependence(ohlcv, cfg, n_probe=5)
        n_leaks = int(probe["leak"].sum()) if not probe.empty else 0
        max_diff = float(probe["abs_diff"].max()) if not probe.empty else 0.0
        leakage_report = {
            "performed": True,
            "method": "recompute features on df[:T]; the row at T must be identical",
            "n_cells_tested": int(len(probe)),
            "n_leaking_cells": n_leaks,
            "max_abs_difference": max_diff,
            "passed": n_leaks == 0,
        }
        say(f"tested {leakage_report['n_cells_tested']} (cut-point, feature) cells; "
            f"leaking cells = {n_leaks}; max |diff| = {max_diff:.3e}")
        if not leakage_report["passed"]:
            say("ERROR: a feature depends on future candles. Aborting.")
            return 3
    export_csv(probe if not args.no_leakage_probe else pd.DataFrame(),
               str(resolve_path(cfg.get("outputs.dir")) / "leakage_probe.csv"), index=False)

    # ------------------------------------------------------ 3. hold-out split ----
    say(hr("STEP 3/9  DEVELOPMENT / HOLD-OUT SPLIT"))
    n_total = bundle.n_rows
    holdout = cfg.get("evaluation.holdout_bars")
    holdout = int(holdout) if holdout else int(min(5000, max(0, int(0.2 * n_total))))
    holdout = max(0, min(holdout, max(0, n_total - 1000)))
    dev = bundle.frame.iloc[: n_total - holdout] if holdout > 0 else bundle.frame
    hold = bundle.frame.iloc[n_total - holdout:] if holdout > 0 else bundle.frame.iloc[0:0]
    say(f"development bars : {len(dev):,}  [{dev.index[0]} -> {dev.index[-1]}]")
    if holdout:
        say(f"hold-out bars    : {len(hold):,}  [{hold.index[0]} -> {hold.index[-1]}]"
            f"  (untouched by state-count selection)")
    else:
        say("hold-out bars    : 0 (all evaluation comes from walk-forward)")

    X_dev = dev.loc[:, bundle.hmm_columns]
    y_dev_close = ohlcv["close"].astype("float64").reindex(dev.index)

    # ------------------------------------------------- 4. model comparison -------
    say(hr("STEP 4/9  HMM STATE-COUNT COMPARISON"))
    comparison = pd.DataFrame()
    models: Dict[int, Any] = {}
    chosen = int(cfg.get("hmm.n_components", 4))
    X_hold = hold.loc[:, bundle.hmm_columns] if holdout > 0 else None
    # Scaler for the comparison is fitted on the DEVELOPMENT slice only.
    comparison_scaler = fit_scaler_on(X_dev, cfg)

    if args.skip_model_comparison:
        say("skipped by --skip-model-comparison; fitting the configured state count only")
        selection_explanation = "model comparison skipped; hmm.n_components used as configured"
        selection_detail: Dict[str, Any] = {"rule": "skipped", "chosen": chosen}
    else:
        comparison, models, diags = compare_state_counts(
            X_dev, cfg,
            candidates=cfg.get("hmm.candidate_states", [2, 3, 4, 5, 6]),
            verbose=not quiet, X_holdout=X_hold, scaler=comparison_scaler,
        )
        show_cols = [c for c in ("n_components", "log_likelihood", "aic", "bic", "delta_bic",
                                 "holdout_loglik_per_obs", "delta_holdout_loglik_per_obs",
                                 "min_occupancy", "min_avg_duration", "mean_self_transition",
                                 "transition_stability", "n_warnings") if c in comparison.columns]
        say("")
        say("CANDIDATE COMPARISON (all candidates reported, none hidden):")
        say(comparison[show_cols].to_string(index=False, float_format=lambda v: f"{v:,.5g}"))
        say("")
        for _, row in comparison.iterrows():
            if row.get("warnings"):
                say(f"k={int(row['n_components'])} warnings: {row['warnings']}")
        chosen, selection_explanation, selection_detail = select_state_count(comparison, cfg)
        say("")
        say(f"SELECTED n_components = {chosen}")
        for sentence in _wrap(selection_explanation, 76):
            say("  " + sentence)

    if not comparison.empty:
        export_csv(comparison, str(cfg.get("outputs.model_comparison_csv")), index=False)

    # ------------------------------------ 5. scaler + final dev-set model -------
    say(hr("STEP 5/9  FITTING THE DEV-SET MODEL"))
    scaler_dev = fit_scaler_on(X_dev, cfg)
    X_dev_scaled = scaler_dev.transform(X_dev)
    dev_model, dev_diag = fit_gaussian_hmm(X_dev_scaled, chosen, cfg, verbose=not quiet)
    dev_metrics = hmm_metrics(dev_model, X_dev_scaled, diagnostics=dev_diag)
    say(f"log-likelihood = {dev_metrics['log_likelihood']:,.2f}   "
        f"AIC = {dev_metrics['aic']:,.2f}   BIC = {dev_metrics['bic']:,.2f}   "
        f"params = {dev_metrics['n_parameters']:,}")
    log_convergence_report(dev_metrics)
    say(f"scaler fitted on [{scaler_dev.fit_start} -> {scaler_dev.fit_end}] "
        f"({scaler_dev.fit_record.n_samples:,} rows) - train slice only")

    # -------------------------------------------- 6. decode + interpret ----------
    say(hr("STEP 6/9  LATENT STATE DISCOVERY + INTERPRETATION"))
    dev_filtered, dev_scales = forward_filter(dev_model, X_dev_scaled)
    dev_smoothed = smoothed_posteriors(dev_model, X_dev_scaled)
    dev_f_states = np.argmax(dev_filtered, axis=1)
    dev_s_states = np.argmax(dev_smoothed, axis=1)

    dev_ohlcv = ohlcv.reindex(dev.index)
    profiles, audits = assign_regime_labels(
        compute_state_statistics(dev_s_states, dev, posteriors=dev_smoothed, ohlcv=dev_ohlcv),
        cfg,
    )
    labels = {int(r["state"]): str(r["label"]) for _, r in profiles.iterrows()}
    keys = {int(r["state"]): str(r["regime_key"]) for _, r in profiles.iterrows()}
    profile_table = build_regime_profiles(profiles)

    pd.set_option("display.width", 200)
    say("")
    say(profile_table[[
        "state", "label", "mean_return", "annualized_vol", "adx", "rsi", "atr_percent",
        "avg_duration", "pct_obs",
    ]].to_string(index=False, float_format=lambda v: f"{v:,.5g}"))
    say("")
    for _, r in profiles.iterrows():
        say(f"State {int(r['state'])} -> {r['label']}")
        say(f"   {r['interpretation']}")
    say("")
    say("NOTE: state indices carry no meaning. Labels were derived from the measured")
    say("      statistics above by the documented rule cascade in regime_interpreter.py.")

    # ------------------------------------------------ 7. transitions / durations -
    say(hr("STEP 7/9  TRANSITIONS, DURATIONS, STATE SEPARABILITY"))
    trans_counts = transition_matrix(dev_s_states, chosen, labels, counts=True)
    trans_probs = transition_matrix(dev_s_states, chosen, labels, counts=False)
    durations = duration_statistics(dev_s_states, chosen, labels)
    duration_dist = duration_distribution(dev_s_states, chosen, labels)
    persistence = regime_persistence_report(dev_s_states, chosen, labels)
    separability = detect_state_instability(X_dev_scaled, dev_s_states, chosen)

    say("P(next regime | current regime):")
    say(trans_probs.to_string(float_format=lambda v: f"{v:,.3f}"))
    say("")
    say("Regime durations:")
    say(durations.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    say("")
    common = most_common_transitions(dev_s_states, chosen, labels, top_n=8)
    if not common.empty:
        say("Most common transitions (descriptive only - NOT causal):")
        say(common.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    say("")
    say(f"flip rate = {persistence['flip_rate']:.4f}   "
        f"mean regime duration = {persistence['mean_regime_duration_bars']:.1f} bars "
        f"({persistence['mean_regime_duration_bars'] * 0.25:.1f} h)")
    say(f"state separability (mean Fisher ratio) = {separability['mean_fisher_ratio']:.3f}")

    # ------------------------------------------- 7b. hold-out (out-of-sample) ---
    holdout_report: Dict[str, Any] = {}
    holdout_predictions = pd.DataFrame()
    if holdout > 0:
        say("")
        say(hr("STEP 7b/9  HELD-OUT EVALUATION (never seen by state-count selection)"))
        X_hold = hold.loc[:, bundle.hmm_columns]
        X_hold_scaled = scaler_dev.transform(X_hold)
        leak_check = check_no_scaler_leakage(scaler_dev, X_hold)
        alpha_hold, _ = forward_filter(dev_model, X_hold_scaled, initial_posterior=dev_filtered[-1])
        hold_states = np.argmax(alpha_hold, axis=1)
        holdout_predictions = pd.DataFrame({
            "timestamp": hold.index,
            "filtered_state": hold_states,
            "regime_label": [labels.get(int(s), f"State {s}") for s in hold_states],
            "regime_key": [keys.get(int(s), "SIDEWAYS") for s in hold_states],
            "state_probability": alpha_hold.max(axis=1),
            "confidence": alpha_hold.max(axis=1),
            "posterior_type": "filtered",
            "split": "holdout",
        })
        top2 = np.partition(alpha_hold, -2, axis=1)[:, -2] if alpha_hold.shape[1] > 1 else alpha_hold.max(axis=1)
        holdout_predictions["confidence_gap"] = holdout_predictions["confidence"] - top2
        for s in range(chosen):
            holdout_predictions[f"p_state_{s}"] = alpha_hold[:, s]

        held_labels = pd.Series(holdout_predictions["regime_label"]).value_counts()
        holdout_report = {
            "n_bars": int(len(holdout_predictions)),
            "scaler_leakage": leak_check,
            "regime_mix": {str(k): int(v) for k, v in held_labels.items()},
            "regime_mix_pct": {str(k): float(v / len(holdout_predictions)) for k, v in held_labels.items()},
            "mean_confidence": float(holdout_predictions["confidence"].mean()),
            "flip_rate": regime_persistence_report(hold_states, chosen, labels)["flip_rate"],
        }
        say(f"scaler leakage check : {leak_check}")
        say(f"regime mix            : {holdout_report['regime_mix_pct']}")
        say(f"mean confidence       : {holdout_report['mean_confidence']:.3f}")
        say(f"flip rate             : {holdout_report['flip_rate']:.4f}")

    # ------------------------------------------------- 8. walk-forward ----------
    say(hr("STEP 8/9  WALK-FORWARD VALIDATION (out-of-sample, live-safe)"))
    wf_result = None
    wf_validation = None
    wf_summary = pd.DataFrame()
    exports: Dict[str, str] = {}
    validation_dir = str(cfg.get("outputs.validation_dir", "outputs/walk_forward"))
    run_wf = bool(cfg.get("walk_forward.enabled", True)) and (args.walk_forward is not False)
    if run_wf:
        wf_cfg_summary = (
            f"initial_train_fraction={cfg.get('walk_forward.initial_train_fraction')}  "
            f"minimum_train_bars={cfg.get('walk_forward.minimum_train_bars')}  "
            f"test_step={cfg.get('walk_forward.test_step')}  "
            f"retrain_every={cfg.get('walk_forward.retrain_every')}  "
            f"expanding={cfg.get('walk_forward.expanding')}  "
            f"align_states={cfg.get('walk_forward.align_states')}  "
            f"max_folds={cfg.get('walk_forward.max_folds') or 'unlimited'}"
        )
        say(wf_cfg_summary)
        _warn_if_walk_forward_is_enormous(cfg, bundle.frame, chosen, say)
        wf_result = run_walk_forward(
            bundle.frame, cfg, ohlcv=ohlcv, n_components=chosen, verbose=not quiet,
        )
        wf_summary = wf_result.summary()
        say("")
        say("Out-of-sample regime behaviour (filtered states only):")
        say(wf_summary.to_string(index=False, float_format=lambda v: f"{v:,.5g}"))
        say(f"initial training window = {wf_result.diagnostics['initial_train_size']:,} bars "
            f"({wf_result.diagnostics['initial_train_fraction_realised']:.1%} of history), "
            f"scored every {wf_result.diagnostics['step']} bar(s)")
        say(f"posterior sums to 1.0 within {wf_result.diagnostics['posterior_max_sum_error']:.2e} "
            f"on every out-of-sample bar")
        export_csv(wf_result.predictions, str(cfg.get("outputs.walk_forward_csv")), index=False)
        export_csv(wf_summary, str(resolve_path(cfg.get("outputs.dir")) / "walk_forward_summary.csv"), index=False)

        # ------------------------------------------- 8c. validation layer -----
        if not args.no_validation:
            say("")
            say(hr("STEP 8c/9  VALIDATION LAYER (post-hoc; cannot change a prediction)"))
            horizons = {k: int(v) for k, v in (cfg.get("validation.horizons", HORIZONS) or {}).items()}
            transmat = wf_result.diagnostics.get("final_anchored_transmat")
            wf_validation = run_validation(
                wf_result.predictions,
                ohlcv=ohlcv,
                features=bundle.frame,
                cfg=cfg,
                horizons=horizons,
                transmat=np.asarray(transmat, dtype="float64") if transmat else None,
                reference_keys=wf_result.diagnostics.get("reference_keys"),
                reference_labels=wf_result.diagnostics.get("reference_labels"),
                walk_forward_diagnostics=wf_result.diagnostics,
                n_boot=int(cfg.get("validation.bootstrap_n_boot", 1000)),
                seed=int(cfg.get("validation.bootstrap_seed", 42)),
                leakage_points=int(cfg.get("validation.leakage_points", 5)),
                n_components=chosen,
                run_baselines=bool(cfg.get("validation.run_baselines", True)),
                run_leakage=bool(cfg.get("validation.run_leakage_test", True)),
            )
            report = build_validation_report(wf_validation, cfg=cfg, context={
                "data": {
                    "path": raw_path,
                    "n_candles": int(load_report.n_rows_loaded),
                    "range_start": str(ohlcv.index[0]),
                    "range_end": str(ohlcv.index[-1]),
                    "timeframe": str(cfg.get("data.timeframe", "15m")),
                },
                "model": {
                    "n_components": chosen,
                    "covariance_type": str(cfg.get("hmm.covariance_type")),
                    "selection_rule": str(cfg.get("hmm.selection_rule")),
                    "seed": seed,
                },
            })
            written = write_validation_artifacts(
                wf_validation, validation_dir, report=report, verbose=not quiet,
            )
            exports.update({f"validation.{k}": v for k, v in written.items()})
            say("")
            say("Validation artefacts:")
            for name, path in written.items():
                say(f"  {name:<42}: {path}")
            _print_validation_digest(wf_validation, say, validation_dir)
    else:
        say("skipped (walk_forward.enabled=false or --no-walk-forward)")

    # ------------------------------------- 8b. future-outcome association -------
    say(hr("STEP 8b/9  FUTURE-OUTCOME ASSOCIATION (evaluation only, computed after prediction)"))
    horizons = {k: int(v) for k, v in (cfg.get("evaluation.future_horizons", {}) or {}).items()}
    close = ohlcv["close"].astype("float64")

    in_sample_pred = pd.DataFrame({
        "timestamp": dev.index,
        "filtered_state": dev_f_states,
        "regime_label": [labels.get(int(s), f"State {s}") for s in dev_f_states],
        "regime_key": [keys.get(int(s), "SIDEWAYS") for s in dev_f_states],
        "state_probability": dev_filtered.max(axis=1),
        "confidence": dev_filtered.max(axis=1),
        "smoothed_state_RESEARCH_ONLY": dev_s_states,
        "smoothed_regime_RESEARCH_ONLY": [labels.get(int(s), f"State {s}") for s in dev_s_states],
        "smoothed_probability_RESEARCH_ONLY": dev_smoothed.max(axis=1),
        "posterior_type": "filtered",
        "split": "in_sample",
    })
    f_top2 = np.partition(dev_filtered, -2, axis=1)[:, -2] if dev_filtered.shape[1] > 1 else dev_filtered.max(axis=1)
    in_sample_pred["confidence_gap"] = in_sample_pred["confidence"] - f_top2
    for s in range(chosen):
        in_sample_pred[f"p_state_{s}"] = dev_filtered[:, s]
        in_sample_pred[f"p_state_{s}_smoothed_RESEARCH_ONLY"] = dev_smoothed[:, s]
    in_sample_pred["one_step_ahead_log_likelihood"] = dev_scales
    for col in ("log_return_15m", "realized_vol_annualized", "atr_percent", "adx", "rsi",
                "volume_zscore", "ema_slope", "close_position_in_range"):
        if col in dev.columns:
            in_sample_pred[col] = dev[col].to_numpy()
    in_sample_pred["close"] = y_dev_close.to_numpy()
    in_sample_pred = attach_future_outcomes(in_sample_pred, close, horizons)

    future_table = future_outcome_by_regime(in_sample_pred, horizons=list(horizons))
    edge = regime_edge_report(future_table)
    if not future_table.empty:
        say("In-sample association, current regime -> subsequent behaviour:")
        cols = ["regime", "n_obs", "pct_obs"] + [
            c for c in future_table.columns
            if c.endswith("_mean") and ("future_return" in c or "future_vol" in c)
        ]
        say(future_table[cols].to_string(index=False, float_format=lambda v: f"{v:,.5g}"))
        say("")
        say("These forward columns were computed AFTER the regime was fixed and are")
        say("never inputs to any predictor. Sample sizes are small (15m bars) so treat")
        say("|t| < 2 results as indistinguishable from noise.")

    wf_future = pd.DataFrame()
    wf_future_table = pd.DataFrame()
    if wf_result is not None and not wf_result.predictions.empty:
        wf_future = wf_result.predictions.copy()
        wf_future_table = future_outcome_by_regime(wf_future, horizons=list(horizons))
        if not wf_future_table.empty:
            say("")
            say("Walk-forward (out-of-sample) association, regime -> subsequent behaviour:")
            cols = ["regime", "n_obs", "pct_obs"] + [
                c for c in wf_future_table.columns
                if c.endswith("_mean") and ("future_return" in c or "future_vol" in c)
            ]
            say(wf_future_table[cols].to_string(index=False, float_format=lambda v: f"{v:,.5g}"))
    export_csv(future_table, str(cfg.get("outputs.future_outcomes_csv")), index=False)

    # ------------------------------------------- 9. production model + exports ---
    say(hr("STEP 9/9  PRODUCTION MODEL, ARTEFACTS AND METADATA"))
    refit = bool(cfg.get("hmm.refit_on_full_history", True)) and bundle.n_rows > len(dev)
    if refit:
        say("refitting the production model on ALL feature history "
            "(live detection should use every candle available)")
        prod_scaler = fit_scaler_on(bundle.matrix(), cfg)
        X_prod = prod_scaler.transform(bundle.matrix())
        prod_hmm, prod_diag = fit_gaussian_hmm(X_prod, chosen, cfg, verbose=not quiet)
        prod_filtered = forward_filter(prod_hmm, X_prod)[0]
        prod_smoothed = smoothed_posteriors(prod_hmm, X_prod)
        prod_s_states = np.argmax(prod_smoothed, axis=1)
        prod_profiles, prod_audits = assign_regime_labels(
            compute_state_statistics(
                prod_s_states, bundle.frame, posteriors=prod_smoothed,
                ohlcv=ohlcv.reindex(bundle.frame.index),
            ),
            cfg,
        )
        prod_labels = {int(r["state"]): str(r["label"]) for _, r in prod_profiles.iterrows()}
        prod_keys = {int(r["state"]): str(r["regime_key"]) for _, r in prod_profiles.iterrows()}
        prod_metrics = hmm_metrics(prod_hmm, X_prod, diagnostics=prod_diag)
        profile_table = build_regime_profiles(prod_profiles)
        labels, keys, profiles = prod_labels, prod_keys, prod_profiles
        dev_filtered, dev_s_states = prod_filtered, prod_s_states
        dev_smoothed = prod_smoothed
        dev_model, dev_metrics, dev_diag = prod_hmm, prod_metrics, prod_diag
        scaler_dev = prod_scaler
        X_dev = bundle.matrix()
        dev = bundle.frame
        audits = prod_audits
    else:
        say("production model = dev-set model (no full-history refit configured)")

    bundle_model = build_model_bundle(
        bundle.matrix(), dev_model, scaler_dev, cfg,
        feature_names=bundle.hmm_columns,
        extra_metadata={
            "regime_labels": {str(k): v for k, v in labels.items()},
            "regime_keys": {str(k): v for k, v in keys.items()},
            "training_range": {"start": str(dev.index[0]), "end": str(dev.index[-1]), "n_bars": int(len(dev))},
            "model_selection": selection_detail,
            "model_selection_explanation": selection_explanation,
            "in_sample_metrics": {k: v for k, v in dev_metrics.items() if k not in {"per_state"}},
            "holdout_evaluation": holdout_report,
            "walk_forward": None if wf_result is None else wf_result.to_dict(),
            "leakage_audit": leakage_report,
            "data_quality": {"ok": dq.ok, "worst_severity": dq.worst_severity,
                             "n_errors": len(dq.errors), "n_warnings": len(dq.warnings)},
            "feature_bar_lag": bundle.bar_lag,
            "windows": bundle.windows,
        },
    )
    model_path = bundle_model.save(str(cfg.get("outputs.model_path")))
    say(f"saved model bundle      : {model_path}")
    scaler_path = scaler_dev.save(str(cfg.get("outputs.scaler_path")))
    say(f"saved feature scaler    : {scaler_path}")
    feat_cfg_path = dump_config(cfg, str(cfg.get("outputs.feature_config_path")))
    say(f"saved effective config  : {feat_cfg_path}")
    write_json({
        "labels": {str(k): v for k, v in labels.items()},
        "keys": {str(k): v for k, v in keys.items()},
        "thresholds": cfg.section("interpretation"),
        "audits": audits,
        "profiles": frame_to_records(profile_table),
        "note": "Labels are inferred from measured state statistics, never assumed from state indices.",
    }, str(cfg.get("outputs.regime_labelling_path")))
    say(f"saved regime labelling  : {cfg.get('outputs.regime_labelling_path')}")

    # ---- prediction exports ---------------------------------------------------
    prod_pred = in_sample_pred
    if refit:
        prod_pred = pd.DataFrame({
            "timestamp": bundle.frame.index,
            "filtered_state": np.argmax(prod_filtered, axis=1),
            "regime_label": [labels.get(int(s), f"State {s}")
                             for s in np.argmax(prod_filtered, axis=1)],
            "regime_key": [keys.get(int(s), "SIDEWAYS")
                           for s in np.argmax(prod_filtered, axis=1)],
            "state_probability": prod_filtered.max(axis=1),
            "confidence": prod_filtered.max(axis=1),
            "smoothed_state_RESEARCH_ONLY": prod_s_states,
            "smoothed_regime_RESEARCH_ONLY": [labels.get(int(s), f"State {s}") for s in prod_s_states],
            "smoothed_probability_RESEARCH_ONLY": prod_smoothed.max(axis=1),
            "posterior_type": "filtered",
            "split": "full_history_in_sample",
        })
        p_top2 = np.partition(prod_filtered, -2, axis=1)[:, -2] if prod_filtered.shape[1] > 1 else prod_filtered.max(axis=1)
        prod_pred["confidence_gap"] = prod_pred["confidence"] - p_top2
        for s in range(chosen):
            prod_pred[f"p_state_{s}"] = prod_filtered[:, s]
            prod_pred[f"p_state_{s}_smoothed_RESEARCH_ONLY"] = prod_smoothed[:, s]
        prod_pred["close"] = close.reindex(bundle.frame.index).to_numpy()
        for col in ("log_return_15m", "realized_vol_annualized", "atr_percent", "adx",
                    "rsi", "volume_zscore", "ema_slope", "close_position_in_range"):
            if col in bundle.frame.columns:
                prod_pred[col] = bundle.frame[col].to_numpy()
        prod_pred = attach_future_outcomes(prod_pred, close, horizons)

    exports["regime_predictions"] = export_csv(prod_pred, str(cfg.get("outputs.predictions_csv")), index=False)
    exports["regime_statistics"] = export_csv(
        profiles, str(cfg.get("outputs.statistics_csv")), index=False)
    exports["regime_profiles"] = export_csv(
        profile_table, str(cfg.get("outputs.regime_profiles_csv")), index=False)
    exports["transition_matrix"] = export_csv(
        trans_probs, str(cfg.get("outputs.transition_matrix_csv")))
    exports["durations"] = export_csv(
        durations, str(resolve_path(cfg.get("outputs.dir")) / "regime_durations.csv"), index=False)
    exports["transitions_top"] = export_csv(
        common, str(resolve_path(cfg.get("outputs.dir")) / "most_common_transitions.csv"), index=False)
    exports["holdout_predictions"] = (
        export_csv(holdout_predictions, str(resolve_path(cfg.get("outputs.dir")) / "holdout_predictions.csv"), index=False)
        if not holdout_predictions.empty else "n/a"
    )
    if wf_result is not None:
        exports["walk_forward_summary"] = export_csv(
            wf_summary, str(resolve_path(cfg.get("outputs.dir")) / "walk_forward_summary.csv"), index=False)
        exports["walk_forward_future"] = (
            export_csv(wf_future_table, str(resolve_path(cfg.get("outputs.dir")) / "walk_forward_future_outcomes.csv"), index=False)
            if not wf_future_table.empty else "n/a"
        )
    for name, path in exports.items():
        say(f"exported {name:<26}: {path}")

    # ---- metadata -------------------------------------------------------------
    metadata = {
        "experiment": {
            "project": str(cfg.get("project.name", "btc_hmm_regime")),
            "package_version": __version__,
            "seed": seed,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(time.time() - started, 2),
            "train_command": "python " + " ".join(sys.argv),
        },
        "data": {
            "path": raw_path,
            "format": load_report.file_format,
            "n_candles": int(load_report.n_rows_loaded),
            "range_start": str(ohlcv.index[0]),
            "range_end": str(ohlcv.index[-1]),
            "timeframe": str(cfg.get("data.timeframe", "15m")),
            "n_duplicate_timestamps_removed": load_report.n_duplicate_timestamps_removed,
            "inferred_freq": load_report.inferred_freq,
            "timezone": str(ohlcv.index.tz),
        },
        "features": {
            "list": bundle.hmm_columns,
            "n_features": len(bundle.hmm_columns),
            "evidence_only": bundle.evidence_columns,
            "params": bundle.params,
            "windows": bundle.windows,
            "warmup_bars": bundle.warmup_bars,
            "bar_lag": bundle.bar_lag,
            "n_feature_rows": int(bundle.n_rows),
        },
        "scaling": scaler_dev.to_dict(),
        "hmm": {
            "n_components": chosen,
            "covariance_type": str(dev_model.covariance_type),
            "n_iter": int(cfg.get("hmm.n_iter", 300)),
            "tol": float(cfg.get("hmm.tol", 1e-4)),
            "n_init": int(cfg.get("hmm.n_init", 5)),
            "random_seed": int(cfg.get("hmm.random_state", seed)),
            "startprob": dev_model.startprob_.tolist(),
            "transmat": dev_model.transmat_.tolist(),
            "means_scaled": dev_model.means_.tolist(),
            "n_free_parameters": int(dev_diag.get("n_parameters", 0)),
            "rows_per_parameter": dev_diag.get("rows_per_parameter"),
            "in_sample_metrics": {k: v for k, v in dev_metrics.items() if k not in {"per_state"}},
        },
        "model_selection": {
            "rule": str(cfg.get("hmm.selection_rule", "balanced")),
            "chosen_n_components": chosen,
            "explanation": selection_explanation,
            "detail": selection_detail,
            "comparison_table": frame_to_records(comparison)
            if not comparison.empty else [],
        },
        "regimes": {
            "labels": {str(k): v for k, v in labels.items()},
            "keys": {str(k): v for k, v in keys.items()},
            "profiles": frame_to_records(profile_table),
        },
        "validation": {
            "in_sample_persistence": persistence,
            "state_separability": separability,
            "holdout": holdout_report,
            "walk_forward": None if wf_result is None else wf_result.to_dict(),
            "walk_forward_regime_summary": (
                frame_to_records(wf_result.summary())
                if wf_result is not None else []
            ),
            "walk_forward_validation": (
                None if wf_validation is None else wf_validation.metadata
            ),
            "report_path": (
                None if wf_validation is None
                else str(resolve_path(cfg.get("outputs.validation_dir", "outputs/walk_forward"))
                         / "hmm_walk_forward_report.json")
            ),
        },
        "leakage_audit": leakage_report,
        "data_quality": {k: v for k, v in dq.to_dict().items() if k != "checks"} | {
            "checks": [c.to_dict() for c in dq.checks]
        },
        "environment": library_versions(),
        "config": cfg.as_dict(),
        "exports": exports,
    }
    meta_path = write_json(metadata, str(cfg.get("outputs.metadata_path")))
    say(f"saved experiment metadata: {meta_path}")

    # ---- figures --------------------------------------------------------------
    if bool(cfg.get("outputs.save_figures", True)) and not args.no_figures:
        say("")
        say("rendering figures ...")
        figs = resolve_path(cfg.get("outputs.figures_dir"))
        colors = load_colors(cfg)
        try:
            plot_price_with_regimes(
                close.reindex(prod_pred["timestamp"]), prod_pred["filtered_state"].to_numpy(),
                labels=labels, keys=keys, colors=colors,
                title="BTC/USDT - discovered regimes (FILTERED, live-safe)",
                subtitle=f"{len(prod_pred):,} bars | {chosen} states | seed {seed}",
                save_path=str(figs / "regime_overlay.png"),
            )
            plot_price_with_regimes(
                close.reindex(prod_pred["timestamp"]), prod_pred["smoothed_state_RESEARCH_ONLY"].to_numpy(),
                labels=labels, keys=keys, colors=colors,
                title="BTC/USDT - smoothed regimes (RESEARCH ONLY - uses future bars)",
                subtitle="never use this for a live signal",
                save_path=str(figs / "regime_overlay_smoothed_research_only.png"),
            )
            prob_cols = {f"p_state_{s}": labels.get(s, f"State {s}") for s in range(chosen)}
            plot_regime_probabilities(
                pd.DatetimeIndex(prod_pred["timestamp"]),
                prod_pred[list(prob_cols)].rename(columns=prob_cols),
                labels=labels, keys=keys, colors=colors,
                save_path=str(figs / "regime_probabilities_filtered.png"),
            )
            plot_regime_probabilities(
                pd.DatetimeIndex(prod_pred["timestamp"]),
                prod_pred[[f"p_state_{s}_smoothed_RESEARCH_ONLY" for s in range(chosen)]]
                .rename(columns={f"p_state_{s}_smoothed_RESEARCH_ONLY": labels.get(s, f"State {s}")
                                 for s in range(chosen)}),
                labels=labels, keys=keys, colors=colors,
                watermark="SMOOTHED - RESEARCH ONLY",
                save_path=str(figs / "regime_probabilities_smoothed_research_only.png"),
            )
            plot_transition_matrix(trans_probs, save_path=str(figs / "transition_matrix.png"))
            plot_duration_distribution(duration_dist, labels=labels, keys=keys, colors=colors,
                                       save_path=str(figs / "regime_durations.png"))
            plot_state_profiles(profiles, colors=colors, save_path=str(figs / "state_profiles.png"))
            if not comparison.empty:
                plot_model_comparison(comparison, save_path=str(figs / "model_comparison.png"))
            if wf_result is not None and not wf_result.predictions.empty:
                plot_walk_forward(wf_result.predictions, colors=colors,
                                  save_path=str(figs / "walk_forward.png"))
            if wf_validation is not None and not args.no_validation_figures:
                _render_validation_figures(
                    wf_validation, colors,
                    str(cfg.get("outputs.validation_figures_dir", "outputs/walk_forward/figures")),
                    say,
                )
            say(f"figures written to {figs}")
        except Exception as exc:  # pragma: no cover - plotting must never kill training
            say(f"WARNING: figure rendering failed: {exc!r}")

    # ---- current regime -------------------------------------------------------
    detector = RegimeDetector(bundle_model, cfg)
    payload = detector.detect_current_regime(ohlcv)
    say("")
    say(hr("CURRENT REGIME (live-safe reading)"))
    describe_current_regime(payload)
    write_json(payload, str(resolve_path(cfg.get("outputs.dir")) / "current_regime.json"))
    say(f"wrote {resolve_path(cfg.get('outputs.dir')) / 'current_regime.json'}")
    say(f"elapsed: {time.time() - started:.1f}s")
    return 0


def _wrap(text: str, width: int) -> List[str]:
    words = str(text).split()
    lines: List[str] = []
    current: List[str] = []
    length = 0
    for w in words:
        if length + len(w) + 1 > width:
            lines.append(" ".join(current))
            current, length = [w], len(w)
        else:
            current.append(w)
            length += len(w) + 1
    if current:
        lines.append(" ".join(current))
    return lines


def _warn_if_walk_forward_is_enormous(
    cfg: Config, frame: pd.DataFrame, n_components: int, say: Any,
) -> None:
    """Print the projected refit count *before* the loop starts.

    Walk-forward refits the HMM every ``retrain_every`` bars, and each refit is a
    full EM fit on the whole expanding training slice. On a multi-year 15m series
    the requested schedule can mean hundreds of refits and tens of hours. Discovering
    that three hours in is the difference between a useful warning and a dead session,
    so the arithmetic is shown up front.
    """
    n = len(frame)
    wf = cfg.section("walk_forward")
    fraction = wf.get("initial_train_fraction", None)
    configured_size = wf.get("initial_train_size", None)
    minimum = int(wf.get("minimum_train_bars", 0) or 0)
    if configured_size is not None:
        start = int(configured_size)
    elif fraction is not None:
        start = int(np.floor(float(fraction) * n))
    else:
        start = 10_000
    start = max(start, minimum, 20 * int(n_components))
    remaining = n - start
    if remaining <= 0:
        return

    step = max(1, int(wf.get("test_step", None) or wf.get("step", None) or 1))
    retrain_every = max(1, int(wf.get("retrain_every", 96)))
    cap = int(wf.get("max_folds", 0) or 0)
    planned_full = int(np.ceil(remaining / step))
    planned = planned_full
    refits_full = int(np.ceil(remaining / retrain_every))
    refits = refits_full
    truncated_by_cap = False
    if cap > 0:
        truncated_by_cap = min(planned_full, cap * step) < planned_full
        planned = min(planned, cap * step)
        refits = min(refits, cap)
    oos_days = planned * 15 / 1440.0

    say("")
    say(f"  projected out-of-sample bars : {planned:,} "
        f"({oos_days:,.1f} days) out of {remaining:,} available"
        + (f"  [capped by max_folds={cap:,} from {planned_full:,}]"
           if truncated_by_cap else ""))
    say(f"  projected HMM refits         : {refits:,} "
        f"(every {retrain_every} bars, n_init={wf.get('n_init')}, n_iter={wf.get('n_iter')})")
    if refits >= 40:
        hours = refits * 5 / 60.0  # ~5 min/refit for a 4-state full-covariance fit
        say("")
        say(f"  WARNING: {refits:,} refits at ~5 min each is roughly {hours:,.0f} hours.")
        say("  The configured schedule is faithful to the brief but is not a laptop run.")
        say("  Levers, best first:")
        say("    --set walk_forward.retrain_every=672")
        say("        refit weekly instead of daily: keeps every out-of-sample bar,")
        say("        ~7x fewer EM fits. Best coverage-per-unit-runtime trade.")
        say("    --preset colab")
        say("        coarser scoring and a bounded fold count.")
        say("    --set walk_forward.max_folds=20")
        say("        NOTE this caps FOLDS, so with step=1 it also throws away all but")
        say(f"        20 out-of-sample bars. It buys runtime by giving up coverage.")
        say("  (No settings were changed. Ctrl-C now if this is not what you want.)")
    if oos_days < 7:
        say("")
        say(f"  WARNING: {oos_days:,.1f} days of out-of-sample data is far too little to")
        say("  support any conclusion. The report will say so, but the numbers will be")
        say("  published anyway. Raise max_folds or lower test_step for a real sample.")
        if truncated_by_cap:
            say(f"  (max_folds={cap:,} is the cause: it caps FOLDS, and with test_step=1")
            say("   each fold is a single scored bar, so it also throws away coverage.)")
    say("")


def _render_validation_figures(
    result: Any,
    colors: Dict[str, str],
    figures_dir: str,
    say: Any,
) -> None:
    """Render the walk-forward validation figures.

    Each figure is wrapped independently: one missing plot must not cost the reader
    the other eleven, and a plotting failure must never kill a finished training run.
    """
    target = Path(figures_dir)
    target.mkdir(parents=True, exist_ok=True)
    preds = result.predictions
    horizon_ret = f"forward_return_{CANONICAL_HORIZON}"
    horizon_vol = f"forward_vol_{CANONICAL_HORIZON}"

    jobs = [
        ("01_price_regime_background", lambda p: plot_wf_price_with_regimes(
            preds, colors=colors,
            title="Walk-forward regimes on price  [FILTERED - LIVE SAFE]",
            subtitle=f"{len(preds):,} out-of-sample bars | semantic labels | orange = model refit",
            save_path=str(p))),
        ("02_regime_probabilities", lambda p: plot_regime_probabilities(
            pd.DatetimeIndex(preds["timestamp"]),
            preds[[c for c in preds.columns if c.startswith("p_state_")]].rename(
                columns={c: f"State {c.rsplit('_', 1)[-1]}" for c in preds.columns
                         if c.startswith("p_state_")}),
            save_path=str(p))),
        ("03_semantic_probability_stack", lambda p: plot_wf_semantic_probabilities(
            preds, colors=colors, save_path=str(p))),
        ("04_probability_bear", lambda p: plot_single_probability(
            preds, "p_bear", colors=colors, save_path=str(p))),
        ("05_probability_bull", lambda p: plot_single_probability(
            preds, "p_bull", colors=colors, save_path=str(p))),
        ("06_transition_matrix", lambda p: plot_transition_matrix(
            result.transitions, save_path=str(p))),
        ("07_forward_return_6h_by_regime", lambda p: plot_forward_metric_by_regime(
            preds, horizon_ret, colors=colors, ylabel="6h forward log return",
            title="6h forward return by regime (out-of-sample, post-hoc)", save_path=str(p))),
        ("08_forward_return_24h_by_regime", lambda p: plot_forward_metric_by_regime(
            preds, "forward_return_96bars", colors=colors, ylabel="24h forward log return",
            title="24h forward return by regime (out-of-sample, post-hoc)", save_path=str(p))),
        ("09_forward_vol_by_regime", lambda p: plot_forward_metric_by_regime(
            preds, horizon_vol, colors=colors, ylabel="6h realized volatility",
            title="Forward volatility by regime", log_scale=True, save_path=str(p))),
        ("10_confidence_distribution", lambda p: plot_confidence_distribution(
            preds, colors=colors, save_path=str(p))),
        ("11_confidence_bucket_outcomes", lambda p: plot_confidence_bucket_outcomes(
            result.confidence_buckets, colors=colors, save_path=str(p))),
        ("12_duration_distribution", lambda p: plot_duration_histogram_by_regime(
            result.durations, colors=colors, save_path=str(p))),
        ("13_baseline_comparison", lambda p: plot_baseline_comparison(
            result.baselines, colors=colors, save_path=str(p))),
    ]

    written = 0
    for name, render in jobs:
        try:
            render(target / f"{name}.png")
            written += 1
        except Exception as exc:  # pragma: no cover - plotting must never kill training
            say(f"WARNING: figure {name} failed: {exc!r}")
    say(f"validation figures written to {target} ({written}/{len(jobs)})")


def _print_validation_digest(result: Any, say: Any, validation_dir: str) -> None:
    say("")
    say("A. CURRENT IDENTIFICATION (out-of-sample, filtered posteriors only)")
    if not result.regime_statistics.empty:
        cols = [c for c in ("semantic_regime", "n_bars", "pct_of_oos", "mean_confidence",
                            "mean_forward_return_6h", "mean_forward_vol_6h")
                if c in result.regime_statistics.columns]
        say(result.regime_statistics[cols].to_string(index=False, float_format=lambda v: f"{v:,.5g}"))

    say("")
    say("B. PERSISTENCE - P(same regime at T+h | regime at T)")
    if not result.persistence.empty:
        say(result.persistence[["horizon_label", "semantic_regime", "n_pairs", "pct_same_regime"]]
            .to_string(index=False, float_format=lambda v: f"{v:,.4g}"))

    say("")
    say("C. CONDITIONAL FUTURE BEHAVIOUR (6h window, computed AFTER the prediction)")
    if not result.transitions.empty:
        say(result.transitions.to_string(float_format=lambda v: f"{v:,.3f}"))
    if not result.baselines.empty and "class_spread_return_6h" in result.baselines.columns:
        spread = result.baselines.drop_duplicates("model")[["model", "class_spread_return_6h"]]
        say("")
        say("Best-minus-worst mean forward return across each model's own classes:")
        say(spread.to_string(index=False, float_format=lambda v: f"{v:,.5g}"))

    say("")
    say("D. POSTERIOR CALIBRATION - does higher confidence precede better outcomes?")
    if not result.confidence_buckets.empty:
        cols = [c for c in ("bucket", "n_bars", "mean_forward_return", "mean_forward_vol",
                            "pct_forward_return_positive") if c in result.confidence_buckets.columns]
        say(result.confidence_buckets[cols].to_string(index=False, float_format=lambda v: f"{v:,.5g}"))

    say("")
    say("E. LEAKAGE / NON-REPAINTING")
    verdict = _leakage_verdict(result.leakage)
    if verdict.get("performed"):
        say(f"  truncation tests : {verdict['n_checks']} assertions, "
            f"{verdict['n_failed']} failed -> {'PASS' if verdict['passed'] else 'FAIL'}")
        say(f"  max feature prefix difference      : {verdict.get('max_feature_prefix_diff'):.3e}")
        say(f"  max posterior repaint (filtered)   : {verdict.get('max_posterior_repaint'):.3e}")
        if verdict.get("smoothed_would_have_repainted_by") is not None:
            say(f"  a smoothed path WOULD have moved by: "
                f"{verdict['smoothed_would_have_repainted_by']:.3e}  (report-only contrast)")
    else:
        say("  not run (pass --no-validation or a no-leakage flag to skip)")

    say("")
    say("F. TRADING USEFULNESS - bootstrap 95% intervals on the 6h forward return")
    if not result.bootstrap.empty:
        sub = result.bootstrap[(result.bootstrap["metric"] == "return")
                               & (result.bootstrap["horizon_label"] == CANONICAL_HORIZON)]
        if not sub.empty:
            cols = [c for c in ("semantic_regime", "n", "mean", "ci_low", "ci_high",
                                "excludes_zero") if c in sub.columns]
            say(sub[cols].to_string(index=False, float_format=lambda v: f"{v:,.5g}"))
        say("")
        say("No PnL, Sharpe or cost-adjusted return is reported: the project has no")
        say("position-sizing, fee, slippage or funding model, so such a number would be")
        say("an assumption dressed up as a result.")
    say("")
    say(f"Full forensic report: {Path(validation_dir) / 'hmm_walk_forward_report.json'}")


if __name__ == "__main__":
    raise SystemExit(main())
