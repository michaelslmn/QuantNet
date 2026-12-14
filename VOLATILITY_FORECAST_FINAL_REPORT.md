# Volatility Forecast — Final Completion Report

## Summary
The QuantNet Volatility Forecast module has been extended toward the A–L specification with a causal, ledger-backed, multi-horizon BTC/USDT 15m volatility research pipeline. Core volatility tests pass (**70 passed**) and app volatility tests are being revalidated after a sidebar default-data fallback fix and evaluation robustness fix.

## Files changed (this effort)
- `config/default.yaml` — horizons `15m..24h` (primary `6h`); additive spec blocks: realized, egarch, figarch, direction, spike, contraction, regime_classification, vol_of_vol, intraday, asymmetry, long_memory, ensemble; eval quantiles.
- `src/volatility/config.py` — dataclass/to_dict/hash alignment; required-horizon enforcement; duplicate-bar rejection; model toggles including ensemble scaffold.
- `src/volatility/evaluation.py` — QLIKE/MAE/RMSE/MSE/OOS R²/directional/rank; Brier/log loss/ECE/precision/recall/PR-AUC; regime metrics; bootstrap CIs; robust missing-column handling.
- `src/volatility/ledger.py` — schema v2 additive forecast/evaluation columns; backward-compatible load/append; immutable dedupe semantics.
- `src/volatility/reporting.py` — merge now carries all evaluation columns (including v2 realized targets); read-only ledger views; uncertainty bands surfaced.
- `src/volatility/walk_forward.py` — chronological walk-forward; aux targets (direction/spike/contraction/regime class) computed causally; metadata schema 2.0 with regime classification metrics; uncertainty bounds.
- `src/volatility/models.py` — GARCH/EGARCH/GJR/FIGARCH/HAR/regime-HAR/rolling std/LSTM scaffold/ensemble scaffold.
- `src/volatility/registry.py` — model registry/exports.
- `src/volatility/api.py` — read-only structured snapshot with guardrails and staleness.
- `src/volatility/artifacts.py` — metadata includes calibration_summary.
- `app/streamlit_app.py` — A–L sections; uncertainty bands in chart; run controls (E); read-only compact panels with guardrails; sidebar default data fallback.
- `tests/test_volatility.py` — 70 tests: config, targets, units, leakage, walk-forward, ledger, metrics, API, migration, determinism, NaN/inf.
- `experiments/run_volatility_forecast.py` — guardrail note.
- `README.md` — volatility forecasting section.

## Models
- `historical` (baseline), `rolling_std`, `garch`, `egarch` (optional), `gjr_garch`, `figarch` (optional), `har_rv`, `har_rv_regime`, `lstm` (optional scaffold), `ensemble` (validation-weighted scaffold, disabled by default).

## Features
- Realized variance (close-to-close, h-bar sum of squared log returns), per-bar variance, annualized volatility.
- Realized estimators/proxies: bipower, Parkinson, Garman-Klass, Rogers-Satchell, quarticity.
- Causal features: volatility lags, vol-of-vol, leverage/asymmetry, intraday sin/cos, trailing realized estimators, squared-return ACF.
- Auxiliary (risk context only): direction, spike, contraction, regime class.

## Persistence (DB/ledger)
- `outputs/volatility_forecast/ledger.parquet` (immutable forecasts), `evaluations.parquet` (matured outcomes), `ledger.meta.json`, experiment dirs under `experiments/`.
- Schema v2 additive columns; old rows readable via column backfill (NaN/None).

## UI
- Volatility Forecast page sections A–L; uncertainty bands where supported; N/A for unavailable; guardrails displayed.
- Read-only compact panels on Current Regime, Trend Intelligence, Expected Return, Walk-forward.
- Timeline overlay (off by default, ledger-sourced).

## Validation
- Out-of-sample only; QLIKE primary; MAE/RMSE/MSE/bias; OOS R² vs baseline; directional/rank; Brier/log loss/ECE/precision/recall/PR-AUC; regime accuracy/macro-F1/confusion/transition; circular block bootstrap paired comparisons.
- No test-set tuning; immature horizons never scored.

## Tests
- `python -m pytest tests/test_volatility.py -q` → 70 passed.
- App volatility tests re-running after fixes.

## Limitations
- LSTM remains a conservative scaffold (disabled by default). Ensemble is now functional (equal-weight fallback or caller-supplied validation weights).
- Uncertainty bands are empirical quantile intervals, not calibrated predictive intervals.
- Volatility is risk/context only: does not independently determine directional signals, must not auto-increase leverage, contraction is not breakout proof.

## Commands
```bash
python -m pytest tests/test_volatility.py -q
python experiments/run_volatility_forecast.py
python experiments/run_volatility_forecast.py --bars 8000 --origins 150
```

## Metric interpretation
- QLIKE: lower is better; primary variance scoring rule; excludes non-positive rows.
- MAE/RMSE/MSE/bias: on h-bar volatility (fraction).
- OOS R²: vs baseline; can be negative.
- Direction/spike/contraction/regime metrics: hit rates and probability scores; N/A when targets unavailable or insufficient data.
- Bootstrap CI: dependence-aware; claim only when interval wholly below zero, p<0.05, and relative gain >= materiality.
