# HMM Market Regime Detector

A Gaussian Hidden Markov Model that labels BTC/USDT 15-minute candles into market
regimes (trend, chop, volatility), and reports the **current** regime in a form a risk
engine can consume directly.

The project's defining constraint is **causality**. Every number the detector reports
for bar `T` is computed only from candles that had already closed at `T`. Filtered
posteriors are live-safe; smoothed posteriors are quarantined behind explicit
research-only column names. The test suite exists to keep that true.

---

## Contents

- [What it does](#what-it-does)
- [Install](#install)
- [Quick start](#quick-start)
- [Data format](#data-format)
- [Training](#training)
- [Detection](#detection)
- [Dashboard](#dashboard)
  - [Classifier audit](#classifier-audit)
- [Volatility forecasting](#volatility-forecasting)
- [Binance Futures Testnet trading bot](#binance-futures-testnet-trading-bot)
- [Trend strength intelligence](#trend-strength-intelligence)
- [Expected return forecasting](#expected-return-forecasting)
- [Authentication and RBAC](#authentication-and-rbac)
- [Expected high-low price range](#expected-high-low-price-range)
- [Trend reversal intelligence](#trend-reversal-intelligence)
- [Outputs](#outputs)
- [How it works](#how-it-works)
- [Causality and leakage](#causality-and-leakage)
- [Configuration](#configuration)
- [Testing](#testing)
- [Performance](#performance)
- [Google Colab](#google-colab)
- [Limitations](#limitations)

---

## What it does

1. **Loads and validates** OHLCV data (CSV or Parquet) into a canonical, timezone-aware,
   de-duplicated frame, and reports gaps, bad candles, and coverage.
2. **Builds causal features** — returns, log returns, realized volatility at several
   horizons, ATR-normalized ranges, RSI, ADX, trend slope, volume z-score, and
   range position.
3. **Scales on the training slice only**, with optional winsorization at a
   training-derived bound.
4. **Fits a Gaussian HMM** with multi-restart EM, comparing 2..6 states and selecting by
   BIC/AIC or a balanced rule.
5. **Interprets the states** by profiling each one's returns, volatility, trend strength
   and duration, then assigning a human label (Bull Trend, Bear Trend, High Volatility,
   Low Volatility, Sideways, ...).
6. **Validates out-of-sample** with an expanding/rolling walk-forward, refitting the
   scaler and model per fold and carrying the filter state forward causally.
7. **Detects the current regime** live-safe, and exports a QuantNet-style JSON payload.
8. **Fetches current candles** from the Binance public API (no key required), appending
   incrementally to a local file and never writing the still-forming bar.
9. **Visualizes** everything in `outputs/figures/` and a Streamlit dashboard.
10. **Forecasts BTC/USDT 15m volatility** as a first-class causal research module:
    horizons 15m/30m/1h/2h/4h/6h/12h/24h (primary 6h), conditional volatility families
    (historical/rolling/GARCH/GJR/EGARCH/FIGARCH optional, HAR-RV, causal HMM-HAR-RV),
    realized-estimator diagnostics (close, bipower, quarticity, Parkinson, GK, RS),
    direction/spike/contraction/regime-class risk probabilities with explicit N/A when
    unavailable, and strict walk-forward OOS evaluation recorded in immutable ledgers.
11. **Estimates confirmation-only reversal probabilities** from objective BOS/CHoCH
    events, calibrated walk-forward models and an immutable out-of-sample ledger, without
    changing any signal, forecast or risk setting.

---

## Install

Requires Python 3.10+ (developed on 3.12).

```bash
pip install -r requirements.txt
```

Core dependencies: `numpy`, `pandas`, `scikit-learn`, `hmmlearn`, `scipy`, `PyYAML`,
`joblib`, `pyarrow`, `matplotlib`, `plotly`, `streamlit`, `pytest`.

---

## Quick start

The repository ships a **synthetic** dataset so the pipeline runs out of the box. It
comes from a known regime-generating process, so the planted Bull/Bear drift is real
*in the data* but is not evidence of real-market predictive power — see
[Limitations](#limitations). A real BTCUSDT futures parquet also sits in `data/`
if you want to swap it in with `--data`.

```bash
# 1. Smoke test (~2 min on a laptop): 4 states, diagonal covariance, no walk-forward.
python train.py --preset fast --skip-model-comparison \
                --states 4 --covariance-type diag --no-walk-forward

# 2. Read the current regime.
python detect.py

# 3. QuantNet-style payload.
python detect.py --quantnet

# 4. Dashboard.
streamlit run app/streamlit_app.py
```

Regenerate the synthetic series at any time (it is fully deterministic):

```bash
python scripts/make_sample_data.py --n 40000 --out data/btcusdt_15m.csv \
                                   --start 2024-01-01 --seed 42
```

To run the real walk-forward validation, see
[Runtime reality check](#runtime-reality-check) first — the default schedule is
faithful to the methodology but is not a quick run.

---

## Data format

CSV or Parquet with a `timestamp` column (or a datetime index) and OHLCV columns.
Column names are case-insensitive; `timestamp` may be in milliseconds or microseconds
since epoch, or any string pandas can parse.

```csv
timestamp,open,high,low,close,volume
2024-01-01 00:00:00,42150.2,42188.4,42102.7,42160.9,184.22
2024-01-01 00:15:00,42160.9,42210.0,42150.1,42188.3,176.84
```

The loader normalises to lowercase, orders OHLCV first, attaches a UTC
`DatetimeIndex` named `timestamp`, sorts, and de-duplicates. Validation enforces
`low <= min(open, close) <= max(open, close) <= high` and positive prices/volume, and
reports any interval gaps.

To generate fresh synthetic data:

```bash
python scripts/make_sample_data.py --out data/btcusdt_15m.csv --n 40000
```

It also generates `data/btcusdt_15m_truth.csv` containing the latent states, so the
detector's accuracy can be measured against ground truth. Useful flags:
`--with-truth`, `--drop 0.01` (inject gaps), `--duplicate`, `--naive-timestamps`
(exercise the loader's timezone handling), `--format parquet`, `--seed N`.

---

## Training

```bash
python train.py --preset colab
```

The bundled parquet is the default, so `--data` is only needed for your own file.

### Presets

| Preset | What it does | Use for |
| --- | --- | --- |
| `fast` | 3 candidate states, **3 walk-forward folds x 12 bars**, short EM, 2k initial WF bars | Smoke tests, CI. Produces only ~0.8 days of OOS data — not a result |
| `colab` | 3 restarts (1 cold + 2 warm), parallel candidate comparison, 30k initial WF bars, 20 folds x 4 bars | Free Colab runtimes (recommended) |
| `full` | Defaults from `config/default.yaml`: 300 iterations, 5 restarts, daily refits, no fold cap | Production |

### Runtime reality check

`config/default.yaml` asks for what the methodology actually wants: 70% initial
training, **every bar scored**, and a **refit every 96 bars (once a day)**. On a
multi-year 15m series that is tens of thousands of out-of-sample bars and
**hundreds of HMM refits**, which is a multi-day job rather than a laptop run.
`train.py` prints the projection and the runtime estimate *before* starting the loop,
so you never find out an hour in:

```
projected out-of-sample bars : 73,800 (768.8 days) out of 73,800 available
projected HMM refits         : 769 (every 96 bars, n_init=2, n_iter=150)
WARNING: 769 refits at ~5 min each is roughly 64 hours.
```

Levers, best first:

| Change | Effect |
| --- | --- |
| `--set walk_forward.retrain_every=672` | Refit weekly instead of daily: **keeps every OOS bar**, ~7x fewer EM fits. Best coverage-per-runtime trade |
| `--set walk_forward.retrain_every=2016` | Twice a month; far fewer EM fits |
| `--preset colab` | Coarser scoring, bounded fold count |
| `--set walk_forward.max_folds=N` | Caps *folds*. With `test_step: 1` that also discards all but `N` scored bars — it buys runtime by giving up coverage, not a free lunch |

`--out-dir DIR` redirects **everything it writes**, including the model bundle in
`models/`, so a run into a scratch directory cannot overwrite your trained model.

The report itself refuses to over-claim: `coverage.adequate` is `false` below 90
days of OOS data, and an `INADEQUATE COVERAGE` verdict is repeated in
`limitations` rather than buried.

### Useful flags

| Flag | Effect |
| --- | --- |
| `--data PATH` | Train on a different series. Defaults to the synthetic `data/btcusdt_15m.csv`; use `data/BTCUSDT_binance-futures_15m.parquet` for real market data |
| `--states N` | Fit exactly `N` states, skipping the comparison table |
| `--candidate-states 2,3,4,5,6` | State counts to compare |
| `--covariance-type {full,diag,tied,spherical}` | Covariance structure (see below) |
| `--selection-rule {balanced,bic,aic,manual}` | How the winning state count is chosen |
| `--seed N` | Global seed |
| `--n-init N` / `--n-iter N` | EM restarts / max iterations |
| `--walk-forward` | Run walk-forward validation. **This is already the default**; the flag exists for readability |
| `--no-walk-forward` | Skip OOS validation (faster; not recommended for real use) |
| `--no-validation` | Run walk-forward but skip the post-hoc validation tables/report |
| `--validation-dir DIR` | Where the validation artefacts go (default: `<out-dir>/walk_forward`) |
| `--no-validation-figures` | Render the training figures but not the 13 validation figures |
| `--leakage-probe N` / `--no-leakage-probe` | Truncation cut points for the no-lookahead self-audit, or skip it |
| `--skip-model-comparison` | Fit only `--states` |
| `--no-figures` | Skip figure rendering |
| `--out-dir DIR` | Write outputs elsewhere |
| `--set key.sub=value` | Override any config key; repeatable |

Any config value can be overridden without editing YAML:

```bash
python train.py --set hmm.covariance_type=diag --set hmm.n_components=3
```

### Covariance structure matters

A 4-state **full**-covariance HMM over the 26 HMM features has 1,523 free parameters
and needs a very long history to be identified (`diag` needs only 223). The trainer
estimates the parameter count and warns when the sample is thin:

```
under-determined: 10,000 rows for 1,523 free parameters
= 6.6 rows/parameter (recommended >= 10.0)
```

Options when that fires: use `diag` covariance, fewer features, more data, or fewer
states. Set `hmm.strict_sample_guard: true` to make this fatal instead of advisory.

### Warm starts

Each fit runs one cold EM start, then warm-starts the remaining restarts from the best
solution so far. A cold EM run on 39,787 x 26 features takes ~40 s; a warm restart converges in well
under a second to the same log-likelihood. This makes multi-restart fitting affordable.

Warm starting is deliberately **off** for cross-fold walk-forward refits
(`walk_forward.warm_start: false`), because the scaler is refit per fold and the
previous fold's parameters would be in the wrong units.

---

## Detection

```bash
# Pretty report.
python detect.py

# Machine-readable payload.
python detect.py --json

# QuantNet fields only.
python detect.py --quantnet

# Last 24 filtered readings.
python detect.py --history 24
```

### Exact streaming across invocations

For a production loop that must not re-decode history every call, save and restore the
forward-filter state:

```bash
python detect.py --state-in state.json  --state-out state.json
```

The carried state is bit-for-bit equivalent to one continuous pass, and the test suite
asserts `max|stream - batch| = 0.0`.

### Output conventions

- All regime columns are **filtered** by default.
- Smoothed columns are suffixed `_RESEARCH_ONLY` and require an explicit flag
  (`--research`). They are never emitted by default.
- `posterior_type` is `"filtered"` on every emitted row.

---

## Dashboard

```bash
streamlit run app/streamlit_app.py
```

Sixteen pages:

| Page | Shows |
| --- | --- |
| Current regime | Latest label, confidence, probability bars, QuantNet payload; additive expected-return and trend-reversal ledger panels |
| Timeline (at a time) | Pick any date/time and read the regime at that bar; optional volatility, trend, expected-return and reversal overlays |
| Price & regimes | Price with regime overlay, filtered vs smoothed toggle; additive **EXPECTED PRICE RANGE** section with calibrated future high-low intervals |
| Transitions | Empirical and fitted transition matrices, common transitions |
| Durations | Spell-length distribution per regime |
| Regime persistence | How long a regime tends to last, by horizon |
| Walk-forward | OOS regime summary, per-fold diagnostics, leakage audit; additive expected-return and trend-reversal validation panels |
| Model & diagnostics | Parameters, convergence, BIC/AIC, data quality, raw JSON |
| Classifier audit | HMM labels graded against a transparent reference, agreement only |
| Change detection | CUSUM, BOCPD and PELT overlays on the price series |
| Volatility Forecast | Volatility-model configuration, run, and out-of-sample evaluation; additive expected-return and trend-reversal ledger panels |
| Trend Intelligence | Causal trend strength, multi-horizon forecasts, calibrated probabilities, HMM comparison; sections J–N add confirmation-only reversal probabilities |
| Expected Return Forecast | Forward log-return forecasts at five horizons, model comparison, horizon-aligned uncertainty, immutable ledger history |
| Market Structure & Price Action Intelligence | Causal structure/swing/range/breakout forecasts, immutable walk-forward ledger, matured-outcome metrics |
| Download data | Fetch current candles from the Binance public API into a local file |
| Access control | Admin-only view of demo users, roles and permissions |

Read-only apart from the download page and the explicit **Run** actions on **Change
detection**, **Volatility Forecast**, **Trend Intelligence**, **Expected Return
Forecast** and the **EXPECTED PRICE RANGE** run panel on Price & regimes: the dashboard
never refits the regime model. It reads the saved bundle and the exported CSVs.

**Volatility Forecast**, **Trend Intelligence**, **Expected Return Forecast** and
**Change detection** are ungated: they work without a trained HMM bundle, because their
walk-forwards use their own causal models rather than the regime bundle.

### Authentication and RBAC

Sign-in is enabled by default (`auth.enabled: true` in `config/default.yaml`). It is a
local demo identity store in `src/auth.py` (PBKDF2 password hashes, no external service):

| Username | Password | Role | Access |
| --- | --- | --- | --- |
| `admin` | `admin123` | admin | Everything, including **Access control** |
| `analyst` | `analyst123` | analyst | Read, run models, upload/download data; no user management |
| `viewer` | `viewer123` | viewer | Read-only pages; no run, upload, download or user management |

Viewers can still read the Market Structure ledger, but the **Run walk-forward** control
is hidden. Replace the sample users with a real identity provider before deploying the
app to an untrusted network.

### Downloading current data

The **Download data** page fetches OHLCV candles from the Binance public REST API. No API
key and no account are involved, so there is nothing to configure and nothing to leak.

- **Incremental.** If the destination already exists, only the missing bars are
  fetched. A seven-year file is not re-downloaded to append one candle.
- **All history on request.** *How far back* offers *All available data*, which asks
  the exchange for every candle it holds from before any listing and lets the exchange
  clamp the start to the symbol's first bar. That is safer than hard-coding a listing
  date per symbol: USD-M futures return 247k 15m bars from 2019-09-08, spot returns
  319k from 2017-08-17.
- **The still-forming bar is never written.** The exchange's last kline is still
  moving; writing it would put a candle on disk that never existed in that form.
  Re-run later to pick it up once it closes.
- **Rate limits are respected.** `418`/`429` responses are retried after the interval
  the server asks for in `Retry-After`, and requests are paced.
- **HTTP 451 / geo-blocking can be routed through a proxy.** The Download page has a
  *Proxy settings (for HTTP 451)* expander. Use *Futures API base URL* if your relay
  mirrors `/fapi/v1/klines`; use *Proxy URL template* if it fetches a full URL. The
  template supports `{url}` (raw target) and `{urlencoded}` (percent-encoded target),
  e.g. `https://proxy.example/raw?url={urlencoded}`. A normal HTTP(S) proxy can also be
  entered, but it must exit in a region Binance allows. In Streamlit Cloud these can be
  provided as secrets: `BINANCE_FUTURES_BASE_URL`, `BINANCE_PROXY_URL_TEMPLATE`, and
  `HTTPS_PROXY`.
- A minimal Cloudflare Worker relay is included at `deploy/binance-proxy-worker.js`.
  Deploy it and point *Futures API base URL* at the worker URL. The worker only allows
  public klines/exchange-info/time paths and forwards the query string unchanged. It
  still needs egress from an allowed region; if Cloudflare's egress is blocked, use a
  relay hosted elsewhere.
- **No proxy needed:** choose *Binance Vision archive (no proxy needed)* as the data
  source. It reads the same candles from Binance's public daily/monthly CSV archive on
  `data.binance.vision`, which is served from CloudFront and does not use the geo-blocked
  REST endpoint. It is published after each UTC day closes, so the newest hours may lag.
  The REST API mode also falls back to the archive automatically on HTTP 451.

### Automatic latest-data updates from GitHub

For a live tail without waiting for the Vision archive, GitHub Actions refreshes
`data/sincestart.parquet` from the Binance **REST API** using GitHub-hosted runners,
which are outside the region that blocks Streamlit Cloud. The workflow
`.github/workflows/update-data.yml` runs every 30 minutes and can also be dispatched manually.
It re-fetches the last 2 days of 15m futures candles and commits only when the data
changes, which triggers a Streamlit Cloud redeploy. Automatic Vercel Git deployments
from `main` are disabled in `vercel.json` so scheduled data and signal-state commits do
not create Vercel production builds; manual Vercel deployments remain available.

`scripts/update_data_from_binance.py` is the same updater runnable by hand. A minimal
Android client lives in `android/`; it only asks GitHub to run the workflow, so the
phone does not need Binance access. See `android/README.md` for build and token steps.
- **Gaps are reported, not hidden.** Missing periods are counted and shown. Exchange
  gaps are real, and the feature builder treats them as elapsed time. BTCUSDT spot is
  notably gappy in 2017-2019 (565 missing 15m periods, the worst a 34-hour outage on
  2018-02-09); futures history is continuous.

#### Spot and futures are not interchangeable

Pick the market explicitly. Spot (`/api/v3/klines`) and USD-M futures
(`/fapi/v1/klines`) are separate books with different liquidity, and futures have
funding and open interest that do not exist on spot. A series spliced from both looks
continuous but is not, so the downloader records the symbol, interval, and market in a
`<file>.meta.json` sidecar and **refuses to append** to a file built from a different
one. For files predating the sidecar, a name containing `futures`/`perp` is taken as
evidence.

The bundled `data/BTCUSDT_binance-futures_15m.parquet` is USD-M futures and must be
updated with `market="futures"`.

#### Amending data you already have

The page's **Mode** control offers *Amend the active data*, which is the path to use when
you already hold a series — an upload, or a file you downloaded earlier — and want it
brought up to date.

- The **active** series is whatever the sidebar is using, and the page shows its candle
  count, range, and detected interval.
- The interval is inferred from the modal bar spacing, so a file with gaps in it still
  resolves correctly and the exchange's bars line up with the stored ones.
- *Re-fetch overlap (days)* defaults to 1. Those days are **re-fetched and overwrite**
  what you had, which is what repairs a tail that was saved while a candle was still
  forming or that is simply wrong. Everything newer is appended.
- History before the overlap is never touched, and your in-memory series is not mutated.
- The result is written to a new file and **becomes the dashboard's active data**
  immediately. *Stop using the amended file* in the sidebar reverts to your upload.

The same operation from Python, for data that is not a file:

```python
from src.market_data import BinanceKlinesClient, amend_frame, save_frame
result, amended = amend_frame(BinanceKlinesClient("BTCUSDT", "15m", market="futures"),
                              my_dataframe, lookback_days=1)
save_frame(amended, "data/amended_15m.parquet")
```

`update_local_file` is the same merge, applied to a path.

#### From the shell

Which is what to use in a cron job:

```bash
python -c "from src.market_data import BinanceKlinesClient, update_local_file; \
print(update_local_file(BinanceKlinesClient('BTCUSDT','15m',market='futures'), \
                        'data/BTCUSDT_binance-futures_15m.parquet').summary())"
```

Add `all_history=True` for a first-time pull of everything the exchange holds:

```bash
python -c "from src.market_data import BinanceKlinesClient, update_local_file; \
print(update_local_file(BinanceKlinesClient('BTCUSDT','15m',market='futures'), \
                        'data/full_15m.parquet', all_history=True).summary())"
```

That is a few hundred paginated requests, so pass `progress=` to report percentage in
long-running jobs.

**Downloading is not retraining.** The bundle in `models/` was fitted on one specific
series, and its state means and scaler describe that series. Pointing it at a different
one produces confident-looking readings that mean nothing. To use new data, retrain on
it:

```bash
python train.py --data data/BTCUSDT_binance-futures_15m.parquet --preset fast --no-walk-forward
```

### Uploading your own data

The sidebar has an **Upload OHLCV (CSV / Parquet)** control. A `.csv` or `.parquet` file
uploaded there replaces the configured `data.path` for every data-driven page until you
remove the file, so you can query any OHLCV series you have on hand without editing the
config or writing anything to disk.

Uploads are *not* a laxer path than disk. `load_ohlcv_bytes()` funnels the bytes through
the same validation pipeline as `load_ohlcv()`, so an uploaded file gets identical
treatment:

- column names are matched case-insensitively and via the alias table (`Open`/`OPEN`,
  Binance-style names, `Ts`/`Time`/`Date`, and so on);
- millisecond, microsecond and nanosecond epoch columns are detected and converted to a
  UTC `DatetimeIndex`;
- rows are de-duplicated, sorted and windowed exactly as on disk;
- a file that cannot be parsed is **rejected with the reason shown in the sidebar**
  (missing columns, no timestamp column, wrong format), and the dashboard falls back to
  the configured path rather than silently analysing a partial frame.

A model bundle is still required, and the uploaded series must be long enough to clear
feature warm-up (200 candles by default). The data is only read — the model is never
retrained on an upload.

### Point-in-time queries

`RegimeDetector.regime_at(ohlcv, timestamp)` answers *"what did the detector say at
2024-03-01 14:15?"*. The candle series is truncated at the target bar **before** anything
is computed, so no later bar can influence the result — the no-look-ahead property is
structural, not incidental. The test suite asserts that truncating the input leaves the
answer unchanged, and that a bar-by-bar stream anchored at the same origin reproduces it
to machine precision.

- A time that is not exactly a candle resolves to the most recent bar that had closed,
  and the payload reports the offset (`exact_bar: false`, `offset_minutes: 7.0`).
- Naive timestamps are interpreted as UTC, matching the loader.
- Times outside the data, or inside the feature warm-up window, raise a `ValueError`
  naming the valid range.
- Bars that follow a missing candle are flagged via `preceded_by_gap`.
- `feature_values` exposes the exact inputs behind the call, so any reading is auditable.
- Forward returns are attached only under keys suffixed `_FUTURE_INFO`, because they are
  unavailable to the filter at the queried time.

### Classifier audit

**Classifier audit** in the dashboard grades the model against a *reference regime* built
from raw OHLCV by rules you can read. It is deliberately **not a backtest**: no position
is taken, no capital is at risk and no PnL is computed. The only question is whether the
label the model prints is one a simple, transparent reading of the tape would also print,
and then whether either label corresponds to anything that actually happened next.

The reference (`src/reference_regime.py`) never sees the model's features, so this is not
the model marking its own homework. Its rules:

| Label | Rule |
| --- | --- |
| `BULL` / `BEAR` | Drift over the trend window exceeds `trend_snr` × the volatility-scaled noise expected over that same window. Adaptive to current volatility, with no fitted parameters. |
| `LOW_VOL` | Realized volatility below `low_vol_ratio` × its own trailing median. Applied **last**, so a quiet tape is called quiet whatever its drift. |
| `SIDEWAYS` | Everything else, plus every bar before the volatility baseline has enough history. |

Two properties are enforced by the test suite rather than assumed:

- **Causality.** The label on bar *t* uses bars up to *t* and nothing after it. Rewriting
  the entire future leaves every earlier label bit-for-bit identical.
- **Honest warm-up.** A bar with no volatility baseline is marked `ref_ready: false` and
  excluded from scoring, rather than being silently defaulted to `SIDEWAYS` and then
  counted as if the reference had actually said so.

The page reports raw agreement *and* Cohen's kappa. Agreement alone flatters a lazy
classifier: always answering `SIDEWAYS` scores well whenever `SIDEWAYS` is common, so
kappa is what says whether the two classifiers are doing more than that.

It also prints forward returns after each bar grouped by each classifier's own label, with
a Welch **t**-statistic per regime. A label only earns its place if the following bars
behave differently, and with tens of thousands of bars a 0.1% edge looks impressive in a
table while meaning nothing. A small |t| is the warning.

Reading the results honestly:

- **In-sample predictions are flagged loudly.** Agreement with data the model was fitted
  on measures memorisation, not generalisation. Use `holdout_predictions.csv`.
- **Predictions and candles must come from the same series.** The audit checks for shared
  timestamps and refuses to render otherwise, because comparing a model against candles
  it never saw drops every bar and looks deceptively like "they agree on nothing".
- **The reference is a yardstick, not the truth.** It is a different, simpler set of
  opinions about the same tape, so disagreement means one of the two is reading the market
  differently. It does not by itself say which is right.
- **The thresholds are judgement calls, not fitted parameters.** They are exposed in the
  sidebar so you can see how far the score is being driven by that choice.
- **`LOW_VOL` is a transition, not a property.** Because it compares against a trailing
  median, a permanently quiet tape eventually stops being "low vol" once calm becomes the
  new normal.

---

## Volatility forecasting

A separate subsystem (`src/volatility/`) that forecasts **how much** the market will move,
never in which direction. It has its own page (**Volatility Forecast**), its own
configuration block, its own causal HMM, and its own append-only ledger. It does not need
the regime bundle in `models/` and never writes to it.

### Target and units

```
RV(t, h) = sum_{i=1..h} r_{t+i}^2          r = one-bar log return
```

| Quantity | Unit |
| --- | --- |
| One-bar return | log return, fraction (0.001 = 0.1%) |
| Variance | fraction², cumulative over the `h` bars |
| Volatility | `sqrt(variance)`, fraction |
| Annualised volatility | `sqrt(per_bar_variance * annualization_bars)`, default 35,040 bars/year |

Horizons are defined once in `config/default.yaml` and every table labels them:
**1h / 3h / 6h / 12h / 24h** = 4 / 12 / 24 / 48 / 96 bars at 15m, with **6h (24 bars) as
the primary research horizon**. The page defaults to it.

Because the target is a *sum of squared returns*, it is a variance forecast. No sign, no
expected return, no position is implied anywhere in the code or the UI. Every table that
shows `h-bar vol` also shows `h-bar move ($)` beside it: the one-sigma expected move in
quote currency, computed as `h-bar vol` multiplied by the close at the forecast's origin
(e.g. 1.8% on a $50,000 bar -> about $900). Historical origins are priced at their own
origin close, never at the latest price. Telegram agreement alerts (checked every
30 minutes) append the latest persisted 6h GARCH volatility and its one-sigma dollar
move, e.g.
`Volatility (6h, GARCH(1,1)): 1.469% | 1-sigma move: $750.11`.

Agreement alerts also attach a live REST liquidity snapshot from Binance USD-M
futures: 25 bps book depth and imbalance, largest resting bid/ask walls, 15-minute
aggressive buy/sell flow, large prints (`>= $100k` by default), largest individual prints,
open interest, funding, mark price, and nearest supply/demand zones inferred from the
largest walls. Missing sources are isolated (`Liquidity: N/A` if nothing is available;
raw errors stay in the structured record). Liquidations are not included by this REST
snapshot because Binance's force-order REST endpoint requires credentials and public
liquidation events need the websocket collector.

The same structured snapshot is written to `outputs/signals/history.jsonl` (and the latest
one to `outputs/signals/state.json`) as `liquidity`, alongside a non-executing
`trade_setup` object: `ENTER_LONG`/`ENTER_SHORT`/`NO_TRADE`, entry reference, take-profit
at `entry ± entry * forecast_volatility`, nearest opposite-side order-block stop candidate
with a `0.10%` buffer, and risk/reward. `scripts/hourly_signals.py --no-liquidity` skips
the live snapshot for offline runs.

### Models

| Id | Family | Notes |
| --- | --- | --- |
| `historical` | Historical volatility | **Mandatory comparator.** Trailing mean squared return over `baseline.lookback_bars`, held flat across horizons. No model can be reported as better without beating this on the same origins. |
| `garch` | GARCH(1,1) | Fitted with `arch` on returns × 100. Multi-step variance comes from an explicit analytic recursion, not `arch.forecast`, so a frozen fit can forecast past its own sample. |
| `gjr_garch` | GJR-GARCH(1,1,1) | Same machinery, asymmetric response to negative shocks. |
| `har_rv` | HAR-RV | Anchored log-space ridge regression on `[log(har_4/anchor), log(har_24/anchor)]` with anchor `har_96`; multiplier bounded to `[0.05, 20]` and clipping recorded. |
| `har_rv_regime` | HAR-RV + causal HMM | Adds the first *K−1* **filtered** state probabilities and `log1p(regime age)`. |
| `lstm` | LSTM / TCN | Implemented but **disabled by default** (`lstm.enabled: false`); needs PyTorch and is not in `requirements.txt`. Failures are isolated to this model. |

The regime features come from `CausalRegimeProvider`, which fits a Gaussian HMM once on a
burn-in window ending **before** the first forecast origin and then runs the **forward
filter** only. Smoothed posteriors are never used; state names are volatility ranks
(`LOW_VOL` … `HIGH_VOL`), not bull/bear. An optional `regime.refit_every_bars` refits
causally and writes probabilities only for rows at or after the refit origin.

### What stops look-ahead

- Features are trailing windows ending at the origin; the label is a forward sum that
  begins at `t+1`.
- The target is a rolling window sum shifted back by `h` bars, so a matured label is
  bitwise independent of anything after it (a reverse cumsum is *not*: cancellation lets
  later bars perturb the last bits).
- Timestamps are validated against the configured bar size before anything is fitted. A gap
  wider than `data.max_gap_bars` is refused with the timestamp named, because "24 bars" is
  ambiguous across a hole.
- Training windows end at the origin; the scaler/imputer is fitted on that window only.
  There are no centered windows, no backfill, no random splits, and no full-sample
  normalisation.
- Walk-forward is chronological. Refits are scheduled separately from forecasts
  (`refit_every_bars` vs `forecast_every_bars`), a forecast is stored **before** its outcome
  exists, and an immature horizon is never scored.
- The ledger is append-only: a run adds a new `experiment_id`; an existing `forecast_id` is
  never overwritten, and an existing evaluation always wins. `write_experiment` refuses to
  replace a directory unless `overwrite=True` / the UI's explicit checkbox is set.
- The Timeline overlay **reads the ledger**; it never recomputes a past forecast with
  today's parameters. It selects only forecasts with `origin <= the queried time`, draws
  each forecast at its origin and its outcome at maturity, and shows a **latest forecast
  per selected model** snapshot above the chart — the Timeline equivalent of section A,
  read from the same ledger rows. When the stored forecasts all matured before the drawn
  window, both the overlay and the page say so and name the newest stored origin instead of
  showing an unexplained `N/A` / `0 (0)`.

### Metrics

| Metric | Definition | When undefined |
| --- | --- | --- |
| QLIKE | `y/f − log(y/f) − 1`, ratios clipped to `[1e-12, 1e12]` | `N/A` + reason when no positive pair exists |
| MAE / RMSE | On volatility, `sqrt(variance)` | `N/A` + reason |
| bias | mean(forecast − realised) volatility | `N/A` + reason |

Broken down by horizon, HMM regime, volatility level (terciles of trailing variance) and
chronological third. Paired improvements against `historical` use a **circular block
bootstrap** with block length ≥ the horizon; if fewer than two blocks exist there is no
interval and no significance claim. A row is only reported as an improvement when the
interval excludes zero **and** the relative gain clears `evaluation.min_relative_improvement`
(2%). A metric that is undefined is `N/A` with a reason — never zero.

### Running it

From the page: choose models, origins, and horizons, then **Run forecast** (latest origin
only) or **Run walk-forward evaluation**. Progress is reported and a failing model is
isolated; the others still produce forecasts. Opening the page is read-only and never
starts a fit: a latest-candle forecast fits on the trailing interactive window
(`runtime.auto_refresh_window_bars`, default 15,000 bars), and optional on-load
auto-refresh is disabled by default (`runtime.auto_refresh_on_load: false`) because
fitting all models while opening the page blocks the UI. Auxiliary
direction/spike/contraction/regime-class fits are computed once per origin and horizon
and shared across variance models rather than refitted once per model. Because Streamlit
Cloud resets its filesystem on each automated redeploy, the durable ledger
(`outputs/volatility_forecast/ledger.parquet` and `ledger.meta.json`) is committed to the
repository and refreshed every 30 minutes by the data workflow via
`scripts/update_volatility_forecast.py`; the page opens instantly from that ledger while
explicit runs append to it.

From the shell, for a reproducible experiment with the same code path:

```bash
python experiments/run_volatility_forecast.py                        # 15k bars, 400 origins, all enabled models
python experiments/run_volatility_forecast.py --bars 8000 --origins 150
# Same action as the page's "Forecast at the latest closed bar": no future outcomes are invented.
python experiments/run_volatility_forecast.py --data data/sincestart.parquet --bars 40000 --latest
python experiments/run_volatility_forecast.py --models historical har_rv --summary-only
```

Every run writes a new `experiment_id`. Nothing is overwritten; `--overwrite` exists but
must be asked for.

A `--latest` run on 2026-11-27 appended **20 forecasts** at the newest closed candle,
`2026-11-27 05:00`, to the existing 10,000 rows. No evaluation row was fabricated for
those origins. `gjr_garch` failed its stationarity check in that segment and was reported
as a failure, so it correctly has no forecast at the new origin; the other four models did
produce one.

### Artefacts

Under `outputs/volatility_forecast/` (redirect with `QUANTNET_VOLATILITY_DIR`):

| Path | Contents |
| --- | --- |
| `ledger.parquet` | One row per forecast: ids, origin, data cutoff, model + version, horizons, config hash, dataset hash, training window, units, generation timestamp, filtered regime probabilities, status |
| `evaluations.parquet` | One row per **matured** forecast: realised variance/volatility, outcome window, QLIKE, errors |
| `ledger.meta.json` | Row counts and schema version |
| `experiments/<experiment_id>/metadata.json` | Provenance: target, units, spacing report, dataset/config hashes, refit cadence, regime protocol, fit reports, runtime |
| `.../config_snapshot.yaml` | The resolved volatility configuration for that run |
| `.../metrics.csv`, `ranking.csv`, `comparisons.csv` | Scores, out-of-sample ranking, paired bootstrap comparisons |
| `.../by_regime.csv`, `by_volatility_level.csv`, `by_period.csv` | Error breakdowns |
| `.../calibration.csv` | Predicted-volatility bins vs realised |
| `.../forecasts.csv`, `evaluations.csv` | The run's own rows, for re-analysis |
| `.../fit_reports.json`, `failures.csv`, `ledger_reference.json` | Model fit details, isolated failures, pointer to the ledger rows |

### Configuration

`volatility_forecast:` in `config/default.yaml` — this block is the only place horizons and
units are defined.

| Key | Purpose |
| --- | --- |
| `enabled`, `symbol`, `timeframe` | Master switch and the market the settings describe |
| `horizons_bars`, `primary_horizon` | Horizon table (label → bars) and the research default |
| `annualization_bars` | Per-year bar count for annualised volatility |
| `data.require_regular_spacing`, `data.max_gap_bars` | Timestamp-spacing refusal threshold |
| `features.har_windows_bars`, `features.realized_vol_window_bars`, `features.min_history_bars` | Feature windows and warm-up |
| `baseline.lookback_bars` | Comparator window |
| `garch.*`, `gjr_garch.*` | GARCH/GJR order, mean, distribution, percent scaling, minimum observations |
| `har.*` | Ridge penalty, minimum training rows |
| `regime.*` | HMM components, covariance, EM iterations/restarts, burn-in, refit cadence, feature toggles |
| `lstm.*` | Optional network, disabled by default |
| `walk_forward.*` | Initial/minimum training bars, expanding vs fixed window, refit and forecast cadence, origin cap, warm-up |
| `evaluation.*` | Minimum sample count, QLIKE epsilon, bootstrap reps/block/seed, volatility bins, materiality threshold |
| `artifacts.*` | Output directory and file names |
| `runtime.max_seconds`, `runtime.on_model_failure` | Runtime guard and failure isolation |
| `runtime.auto_refresh_window_bars`, `runtime.auto_refresh_on_load` | Trailing training window for latest-candle forecasts and opt-in page-load auto-refresh (off by default) |

Malformed values raise `VolatilityConfigError` naming the offending field. `config/default.yaml`
is never written by the app or by a run.

### A measured example (bundled synthetic fixture, not a market claim)

`data/btcusdt_15m.csv`, last 15,000 bars (2026-03-04 → 2026-08-07 UTC), 400 origins every
24 bars, refit every 672 bars, five models, horizons 1-24h:

- 10,000 forecasts, 9,960 matured, 40 immature, 0 failures.
- Wall clock **87.6 s** (engine 74.6 s); tracemalloc peak 147 MB, process peak working set
  563 MB.
- Mean QLIKE at 6h (n = 399): `har_rv_regime` 0.0908, `har_rv` 0.0985, `historical` 0.0997,
  `gjr_garch` 0.2940, `garch` 0.2962.
- Best model per horizon: 1h `historical` 0.2867 (n=400); 3h/6h/12h/24h `har_rv_regime`
  0.1288 / 0.0908 / 0.0811 / 0.1067 (n=399/399/398/396).
- Paired vs the baseline at 6h: `har_rv_regime` −0.0089 QLIKE, 95% CI
  [−0.0211, −0.0008], p = 0.002, 8.9% relative → **supported**. `har_rv` −0.0013,
  CI [−0.0040, 0.0005] → **not supported**.
- The regime variant is supported at 3h-24h and **not** at 1h, where the baseline wins.
- `har_rv` at 24h is statistically distinguishable (CI excludes zero) but only 1.4% better,
  below the 2% materiality bar, so the page reports `claim_improvement = False`.
- GARCH is *not* better here despite a lower MAE at 1h (0.000004 vs 0.000005): it
  under-forecasts after the volatility step (bias −1.0e-5 at 6h), and QLIKE punishes that
  far more than MAE does. In the high-volatility tercile its QLIKE is 7.77 against 0.82
  for `har_rv_regime`.

That the HMM-conditioned HAR helped **on this fixture** is a measurement, not a general
result. The fixture has real volatility clustering and a sharp late-sample vol rise; a
different series can and should produce a different ranking. Re-run on your own candles
before believing any of it.

---

## Binance Futures Testnet trading bot

`scripts/paper_trade.py` is an optional executor for the scheduled 30-minute
3-model agreement signals. It reads `outputs/signals/state.json` (`last_trade_setup`) and sends orders
only to **Binance USD-M Futures Testnet** (`https://testnet.binancefuture.com` by
default) — never the real-money endpoints. The bot enforces the fixed trade rules:

- one position at a time;
- no forced holding-time exit by default (`paper_trading.max_hold_hours: null`), so
  positions stay open until TP/SL or manual close; set a positive number of hours
  only if you explicitly want a timed market close;
- take profit at full `1.0 ×` the 6-hour forecast volatility from the actual entry fill;
- stop loss beyond the nearest opposite **Pine-style candle order block** plus
  `0.10%` buffer (below the demand-zone low for longs, above the supply-zone high
  for shorts); candle order blocks are the last opposite-coloured candle before a
  break of the prior 25-bar high/low, stay active until price closes beyond their
  far edge, and are computed from the same 15m OHLCV used by the signal models.
  Live order-book walls remain a fallback when candle order blocks are unavailable;
- enter only when the live market price is close to the relevant order block:
  for `BEAR`/short entries the mark must be within `max_order_block_distance_pct`
  (default `1.0%`) of the supply block, and for `BULL`/long entries within the
  same distance of the demand block; a mark already inside the zone counts as
  `0%` distance. If the mark is farther than this, the bot skips with
  `order_block_too_far`;
- skip if there is no valid order-block zone or the recomputed live `R:R < 1.0`
  (the R:R is recomputed from the actual entry mark/fill; the signal-time
  reference R:R is informational only);
- size every new trade with `25%` of current account equity as margin at `25x`
  isolated leverage (notional = margin x 25), recalculated from the live testnet
  account balance before each entry; a fixed margin can still be forced with
  `--margin-usdt` for testing.

A setup is only eligible when the latest check still has all three models agreeing
(`last_agreement.all_agree == true`), `last_checked` matches the signal's
`checked_at`, and the signal is no older than `max_signal_age_minutes` (90 minutes by
default). New signals are ignored while a position is open. TP/SL are recomputed from
the actual entry fill; if protection cannot be placed, the bot cancels open orders and
flattens the position at market. The last processed signal, open position, last decision
and last close are stored in `outputs/paper_trading/state.json`; entry/exit/aborted
events go to `outputs/paper_trading/trades.jsonl` (both git-ignored). Configuration
defaults live under `paper_trading:` in `config/default.yaml`.

### Testnet setup and usage

1. Create/log in to a [Binance Futures Testnet](https://testnet.binancefuture.com/)
   account and generate an API key/secret there. On the testnet account, switch the
   position mode to **One-way** (`dualSidePosition=false`); hedge mode is blocked.
2. Set the credentials as environment variables (never commit them):
   ```bash
   export BINANCE_TESTNET_API_KEY="your-testnet-key"
   export BINANCE_TESTNET_API_SECRET="your-testnet-secret"
   ```
   On PowerShell use `$env:BINANCE_TESTNET_API_KEY = "..."` and the same for the
   secret. Optional `BINANCE_TESTNET_BASE_URL` (or `--base-url`) selects a different
   testnet/demo host.
3. Preview the latest persisted setup using public testnet market data only — no keys,
   no orders, no state writes:
   ```bash
   python scripts/paper_trade.py --dry-run
   ```
4. Run one live testnet cycle, then start the polling loop (default every 60 seconds):
   ```bash
   python scripts/paper_trade.py --once
   python scripts/paper_trade.py
   ```
   Useful overrides: `--signal-state`, `--state-dir`, `--margin-pct`, `--margin-usdt`,
   `--leverage`, `--config`. Dry-run cannot read the private account balance, so in
   percentage sizing mode it reports the plan without a quantity unless you pass
   `--margin-usdt` to preview a fixed notional. Stop the loop with Ctrl+C. Before the
   first signal workflow run after a schema change, `outputs/signals/state.json` may
   not contain `last_trade_setup`; the bot logs "No trade_setup in signal state;
   waiting" and does nothing until one is written.

### Run it online for free (GitHub Actions)

The scheduled workflow `.github/workflows/paper-trade.yml` runs the bot online every
15 minutes without keeping your PC on. Each run performs one cycle
(`python scripts/paper_trade.py --once`) and exits. The Cloudflare Worker also
dispatches this workflow on a `*/15 * * * *` cron so runs are not dependent on
GitHub's best-effort scheduler; the workflow's concurrency group keeps overlapping
runs serialized. The signal workflow `update-data.yml` checks every 30 minutes (with
a per-slot gate), sends Telegram notifications on agreement, and dispatches
`paper-trade.yml` immediately after committing a new signal, so trades are entered as
soon as the signal is ready rather than waiting for the next 15-minute tick. The
manual `hourly-signals.yml` workflow does the same immediate dispatch. The bot's
15-minute tick remains as backup/position-management polling. When an entry fills,
the bot posts a separate Telegram message directly below the signal notification
(`QuantNet TESTNET trade ENTERED`) with the side, entry price, quantity, margin and
leverage, take profit, stop loss, risk/reward and signal ID. Skipped signals and
failed entries do not send an entry notification; the message is sent only through
Telegram and does not block or roll back a filled trade if delivery fails.

1. Keep the GitHub repository **public**. Standard GitHub-hosted Actions minutes are
   free for public repositories; a private repository would consume the limited free
   monthly quota.
2. Add the testnet credentials as repository secrets under **Settings -> Secrets and
   variables -> Actions -> New repository secret**:
   - `BINANCE_TESTNET_API_KEY`
   - `BINANCE_TESTNET_API_SECRET`
   The bot reuses the same `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` and
   `TELEGRAM_CHAT_IDS` repository secrets as the hourly signal workflow for entry
   notifications (local runs can instead use `config/telegram.local.json`).
   Optionally add a repository variable `BINANCE_TESTNET_BASE_URL` if using the Demo
   Trading host instead of `https://testnet.binancefuture.com`.
3. The workflow runs on its own schedule and can also be started from **Actions ->
   Testnet trading bot -> Run workflow**.

The bot's `state.json` and `trades.jsonl` are committed to a separate
`paper-trading-state` branch (not `main`) after each cycle. The workflow clones that
branch into a temporary directory and passes it via `--state-dir`; it never commits
API keys. To inspect the cloud state locally:

```bash
git fetch origin paper-trading-state
git show FETCH_HEAD:state.json
git show FETCH_HEAD:trades.jsonl
```

Notes:

- GitHub schedules are best-effort and can be delayed or skipped; the Cloudflare
  15-minute dispatch is the primary trigger and the GitHub schedule is a backup. TP/SL
  protection orders are held by Binance and remain active between runs. There is no
  forced 6-hour exit by default; positions remain open until TP/SL or manual close.
  If `paper_trading.max_hold_hours` is set to a positive number, the time stop is
  checked on each cycle and may fire a few minutes late.
- Do not run the local polling loop against the same testnet account while the cloud
  workflow is enabled, or both will see and try to manage the same position.
- To pause cloud trading, disable the workflow in the **Actions** tab. Open protection
  orders can be cancelled and any open position flattened manually on the testnet site.
- If the testnet secrets are not configured, scheduled runs skip cleanly instead of
  failing.

The testnet account needs enough available fake USDT to cover the configured margin
(25% of account equity by default). The bot does not
place real-money orders and does not guarantee testnet fills; it is for validating
execution and bracket placement before any live discussion.

---

## Trend strength intelligence

A separate subsystem (`src/trend_intelligence/`) that measures, classifies and forecasts
**trend strength** at 1h / 3h / 6h / 12h / 24h. It reuses the existing ATR, ADX, EMA,
Wilder smoothing, `FeatureScaler`, Gaussian HMM and forward filter rather than
re-implementing them, and it never changes an existing signal or risk setting.

### Strength and direction are separate

- **Direction** is the sign of a weighted consensus of signed indicators (EMA
  separation, ATR-scaled slope, +DI/-DI balance, Aroon oscillator, displacement/ATR).
  A dead band (`score.neutral_band`, default `0.15`) produces `NEUTRAL`, which is the
  operational ranging definition used by the targets.
- **Strength** is a 0–100 index built from the *magnitude* of eleven bounded
  components: ADX, ADXR, Aroon oscillator, Kaufman efficiency, choppiness, normalised
  EMA separation, MA slope/ATR, rolling R², trend persistence, directional-movement
  strength and price displacement/ATR. A strong bearish trend scores as high as a
  strong bullish one; the direction column says which it is. A strong bearish market
  therefore cannot be labelled bullish.
- The indicators are **correlated measurements of the same latent behaviour**, not
  eleven independent confirmations. The weights are a documented modelling choice,
  not truth. The score is an aggregate index, not a probability.
- The five category cut points (`Very Weak` → `Very Strong`) are quantiles of the
  training-window score (`calibration_quantiles`, default `[0.2, 0.4, 0.6, 0.8]`),
  frozen before the first out-of-sample origin. They are never tuned on test rows.

Displayed labels combine the two variables, e.g. `Strong bearish`, `Strong bullish`,
or `Neutral / ranging` when the category is the configured ranging category or the
direction is `NEUTRAL`.

### Targets come from realised future behaviour

For origin `t` and horizon `h` (in bars), every target uses bars after `t` only and is
NaN until `t + h` has closed:

| Target | Definition |
| --- | --- |
| `target_score` | the same causal 0–100 score at `t + h` |
| `target_delta_score` | `target_score - score(t)` |
| `target_strength_event` | strengthening / stable / weakening around `strength_change_threshold` (±5 points by default) |
| `target_direction` | BULL / NEUTRAL / BEAR at `t + h` |
| continuation / reversal | for non-neutral origins: future direction equals / opposes the origin direction |
| ranging | future direction is `NEUTRAL` |
| forward efficiency | Kaufman efficiency of the next `h` bars |
| forward displacement/ATR | net move over the horizon scaled by ATR and √h |
| forward persistence | share of the next `h` bars whose direction agrees |
| forward consistency | share of next-h bar returns whose sign matches the net move |

Continuation and reversal are **undefined** at a neutral origin and stay `NaN`; they
are never silently replaced by zero. The probability sets are separate:
strength change sums to one, future direction sums to one, and
continuation/reversal/ranging sums to one only for non-neutral origins.

### Walk-forward and models

- Strictly chronological expanding (or fixed) windows. Training rows end at
  `fit_origin - h`, so every training label has matured before the parameters are
  used. There is no shuffle, no test-set scaler/threshold/model selection, and the
  category cut points are calibrated on the training prefix only.
- Refit cadence and forecast cadence are independent and both are written to the
  experiment metadata. Forecasts are issued every `forecast_every_bars`; parameters
  are refit every `refit_every_bars`.
- Models: a causal Markov/persistence baseline (mandatory comparator), LightGBM,
  XGBoost and CatBoost tabular benchmarks, and `lightgbm_regime` — the same LightGBM
  configuration plus filtered HMM posterior features. Optional TCN/LSTM heads are
  implemented but disabled by default.
- The HMM is an **independent context model**, fitted on an early burn-in window and
  advanced with the forward filter. The smoother is never used, no future HMM state
  enters a feature, and HMM states are not equated with trend labels. Whether the
  HMM probabilities help is answered by a paired block-bootstrap comparison against
  the identical model without them, not by assumption.
- Calibration is isotonic per class on the chronological tail of each training
  window, followed by renormalisation. It never sees a test row; when there are too
  few rows the raw probabilities are kept and `calibration_active` records that.
- Uncertainty is the empirical 10th–90th residual interval from the calibration
  slice, reported as a marginal (not regime-conditional) quantity.

### Metrics

Score forecasts: MAE, RMSE, R², Spearman and the directional accuracy of the *score
change*. Categories and directions: accuracy, macro-F1, balanced accuracy, confusion
matrices and per-class precision/recall. Probabilities: Brier, log loss, ECE and
reliability bins. Coverage is reported as the actual count of matured out-of-sample
rows per model and horizon; the 1,000-point target is flagged, never fabricated.

Optional conditional trading diagnostics (expectancy, profit factor, Sortino, maximum
drawdown, cost sensitivity with costs and slippage) are labelled **research only**.
Trades overlap, there is no position sizing or stop, and no profitability claim is
made.

### Commands

```bash
# Full real walk-forward on the bundled candles (all enabled models, HMM context).
python experiments/run_trend_intelligence.py \
    --refit-every 5376 --forecast-every 20 --origins 1200

# Fast smoke run: two models, in memory, nothing written.
python experiments/run_trend_intelligence.py \
    --models persistence lightgbm --bars 20000 --origins 200 --summary-only

# Extend an existing experiment with newly arrived candles (predict-only, no refit).
python experiments/run_trend_intelligence.py --data data/sincestart.parquet \
    --experiment-id <id> --refresh
```

Artifacts go to `outputs/trend_intelligence/` (`QUANTNET_TREND_DIR` overrides it):
the append-only `predictions.parquet` and `outcomes.parquet`, plus one
self-contained `experiments/<id>/` directory per run with metadata, CSVs, metrics,
comparisons, diagnostics, coverage, fit reports and the indicator/target
documentation. Predictions are immutable; actual outcomes are attached in a separate
table only after their horizon matures.

Every run also writes a **model bundle** to
`outputs/trend_intelligence/bundles/<id>.pkl`: the last segment's fitted objects, the
frozen category thresholds, the training window and the causal-HMM fit index. It makes
a routine candle update cheap:

```bash
# Append forecasts for bars newer than the last ledger origin. No refit.
python experiments/run_trend_intelligence.py --data data/sincestart.parquet \
    --experiment-id <id> --refresh
```

A refresh rebuilds indicators and features on the same window plus the new bars,
advances the frozen HMM filter, and scores **only origins after the last ledger
origin**. It never edits an existing row, never recalibrates a cut point, and never
pretends to have refitted. Appended rows keep the original `refit_index` and
`refit_timestamp`, so provenance is exact, and `experiments/<id>/refresh_log.json`
records each extension. The **Trend Intelligence** page exposes the same action as
**Fast refresh** when it detects staleness. Outcomes are still attached only after
maturity; a refresh also attaches any older forecast that has matured since the run.

If the indicator, score, target or regime definitions changed since the run, the refresh
uses the settings stored in the bundle (so the feature matrix still matches the model)
and reports a warning; a fresh walk-forward is required to adopt the new definitions.
Walk-forward cadence and the model list are not treated as feature changes. Bundles are
a derived cache: deleting one costs a full walk-forward, nothing more. The
per-experiment CSVs and `metadata.json` describe the original run; the shared ledger is
canonical.

### Timeline overlay

The **Timeline** page exposes the same subsystem as an off-by-default **Trend
Intelligence overlay**. It reads the immutable trend ledger and never refits or rewrites
a stored forecast. Two clocks are enforced separately:

- a forecast is drawn only when its **origin** (`timestamp`) is at or before the queried
  bar;
- a realised score is drawn only when its **outcome timestamp** is also at or before the
  queried bar, so a maturity that had not happened yet is reported as `pending`.

The blue line is recomputed causally from the candle prefix with the frozen category cut
points (taken from the selected experiment's metadata when present), not from the
ledger's future columns. Circles are forecasts at their origin; red hollow diamonds are
realised scores at maturity. The overlay also shows the latest forecast snapshot and its
separately-summed probability sets, and a CSV of the rows it drew. Changing the config
does not change what a past origin predicted.

### Integration API

```python
from src.trend_intelligence import TrendIntelligenceAPI

snapshot = TrendIntelligenceAPI().snapshot(horizon="6h")
print(snapshot["trend_strength_score"], snapshot["trend_direction"])
print(snapshot["prob_strengthening"], snapshot["forecast_uncertainty"])
```

The documented fields are `trend_strength_score`, `trend_direction`,
`trend_strength_category`, `prob_strengthening`, `prob_weakening`,
`prob_continuation`, `prob_reversal`, `forecast_horizon` and
`forecast_uncertainty`, plus provenance (timestamp, age, model, version, HMM regime,
interval and staleness). Pass `last_candle_timestamp=` to have the API compute age and
staleness; without it, `stale` is `None` ("not checked"), never a false claim of
freshness. The API never refits and never alters a signal. Consuming modules must opt
in, and any new trading rule needs its own backtest.

### A measured example (bundled synthetic fixture, not a market claim)

`data/btcusdt_15m.csv`, all 91,200 bars (2024-01-01 → 2026-08-07 UTC), initial
training 8,000 bars, 1,041 forecast origins every 20 bars, refit every 5,376 bars
(16 chronological segments), expanding window, all five models and the independent
HMM:

- 26,025 forecasts, **26,005 matured**, 20 immature, **0 failures**. Every
  model/horizon pair has **≥1,000 matured out-of-sample points** (1,039–1,041).
- Wall clock **3,166.9 s** (engine 3,149.5 s); 16 refits. CatBoost on the expanding
  window dominates runtime.
- Best model per horizon by out-of-sample MAE: 1h `lightgbm_regime` 5.47
  (R² 0.805, n=1,041); 3h `persistence` 10.53 (R² 0.389, n=1,041); 6h `catboost`
  12.20 (R² 0.027, n=1,040); 12h `catboost` 12.55 (R² −0.066, n=1,040); 24h
  `catboost` 13.81 (R² −0.226, n=1,039).
- The causal Markov baseline is genuinely competitive: it wins 3h and is within
  ~0.5 MAE at 6h. At 12h and 24h no model has positive R², so none of them should be
  read as explaining the level of the future score.
- HMM context vs the same LightGBM without it: 1h MAE difference **−0.122**
  [−0.245, −0.033] (interval excludes zero in this fixture); 6h +0.019
  [−0.114, 0.166]; 24h −0.051 [−0.188, 0.095]. The 1h result is evidence for this
  fixture only; the longer horizons are indistinguishable.
- Strength-probability Brier/ECE at 1h: 0.54 / 0.028 (`catboost`). Longer horizons
  are harder: across all models and horizons Brier is 0.52–0.64 and ECE 0.03–0.07.
- Research-only trade diagnostics: 1h directional forecasts had net expectancy
  −0.00071 per trade after 5 bps + 1 bp slippage; at 24h the "predicted strong"
  subset had +0.00997 with profit factor 2.96. Trades overlap, there is no position
  sizing or stop, and this is a property of the synthetic fixture, not a
  profitability claim.
- Example API snapshot for that experiment's last 6h origin: score 38.1, `BEAR`,
  category `Strong`, P(continuation) 0.353. Supplying the fixture's last candle
  (23:45) makes it 19 bars old and `stale=True`; without a candle the API reports
  `stale=None` because freshness was not checked. Staleness is reported rather than
  hidden or assumed.

A separate, bounded refresh on the real Binance futures file
(`data/sincestart.parquet`, last 15,000 bars) lives in
`outputs/trend_intelligence/experiments/trend_real_btcusdt_20261107/`. It exists to
keep the dashboard current: 43,775 forecasts, 43,520 matured, 1,751 origins, 2
chronological refits, last origin 2026-11-07 05:15 (the last candle), 648 s engine.
Best MAE per horizon: 1h `catboost` 6.09 (R² 0.747, n=1,749); 3h `catboost` 10.30
(R² 0.299, n=1,747); 6h `lightgbm` 12.22 (R² −0.015, n=1,744); 12h `catboost` 13.06
(R² −0.200, n=1,738); 24h `lightgbm_regime` 13.82 (R² −0.203, n=1,726). Only 1h and
3h have positive R². It is a refresh, not a replacement for the full benchmark above.
The matching 61 MB model bundle makes subsequent candle updates a predict-only
append.

### Caveats

- The score is an index, not a probability. A good score forecast does not imply a
  profitable trade.
- Overlapping h-bar targets make the effective sample smaller than the row count, and
  the bootstrap intervals describe sampling uncertainty, not p-values.
- Category cut points are training quantiles, so "Very Strong" means "strong relative
  to the training window", not an absolute market law.
- Results on the bundled synthetic fixture are a measurement of that fixture, not a
  claim about BTC or crypto markets generally. Re-run on your own candles.

---

## Expected return forecasting

A separate subsystem (`src/expected_return/`) that forecasts the **forward log return**
at 1h / 3h / 6h / 12h / 24h on 15-minute bars. It does not change the regime model, the
trend score, or any existing target: it consumes the same candles, writes its own
append-only ledger, and is read by additive panels on the pages that already exist.

### Target and units

For origin `t` and horizon `h` (in bars):

```text
y(t, h) = ln(Close[t + h] / Close[t])
```

A simple return is displayed as `exp(y) - 1` and never mixed with a log return in the
same column. A target exists only when bar `t + h` has closed; otherwise it is `NaN`
and never enters training or scoring. The five configured horizons are 4, 12, 24, 48 and
96 bars; `6h` (24 bars) is the primary horizon.

Volatility is always **horizon-aligned**: a 6h return is paired with a 6h log-return
standard deviation, never a per-bar or annualised one. `sigma` is stored in full-horizon
log-return units; the page additionally shows it as a percentage of the origin price.
The 80% interval is `mean ± z80 * sigma`, except for the quantile model, which uses its
own stored Q10/Q90.

### Models

| Model | Role |
| --- | --- |
| `zero` | Mandatory zero-return comparator; every skill metric is measured against it |
| `ridge` | Linear benchmark with train-only scaling and imputation |
| `lightgbm` | Gradient-boosted mean, Huber or L2 loss, early stopping on the chronological validation tail |
| `xgboost` | Independent boosted-tree mean benchmark |
| `quantile` | LightGBM Q10/Q50/Q90 for an asymmetric predictive interval |
| `catboost` | Optional benchmark, disabled by default |
| `ensemble_equal` | Mean of the fitted non-zero base models |
| `ensemble_weighted` | Inverse-validation-MSE weighted mean of the same models |

Ensembles never include the zero baseline. Direction is `UP`, `DOWN` or `NEUTRAL`
around the configured neutral band (5 bps by default), and the three probabilities are
derived from a normal predictive density around the stored horizon `sigma`.

### Causality and the walk-forward

- Rows are processed strictly in time. There are no random splits, no shuffled rows and
  no future-fitted scaler or imputer: every transform is fitted on the training slice
  only.
- For horizon `h` at fit origin `F`, training rows must satisfy `i + h <= F`. The
  chronological validation tail is the last `validation_fraction` of eligible rows, and
  training is purged so that `i + h <= validation_start`. Overlapping labels cannot
  leak across the split.
- Refit cadence and forecast cadence are independent, and each prediction records its
  `refit_index`, `refit_timestamp`, `train_start`, `train_end`, `n_train`,
  `n_validation`, `config_hash`, `model_version` and `feature_set`.
- The HMM context is the existing causal Gaussian HMM, fitted at a burn-in and advanced
  with the forward filter. The smoother is never called, and filtered posteriors are the
  only state features.
- Features are trailing-only and prefix-stable. The target builder lives in a separate
  module (`targets.py`) and no target column exists in the feature frame.

### Uncertainty

- `har` (default) fits a HAR-RV regression per forecast origin and scales it to the full
  horizon.
- `garch` / `gjr_garch` are refreshed at each walk-forward refit and scale the one-step
  variance to the horizon.
- `auto` tries GARCH and falls back to HAR when the fit fails.
- Every row stores `sigma_method` so a fallback is visible, not hidden.

### Immutable ledger

`outputs/expected_return/predictions.parquet` holds forecasts; outcomes are attached
later to a separate `outcomes.parquet` only when the horizon matures. A stored forecast
is never edited: re-appending an identical row is a no-op, and a conflicting payload for
the same `prediction_id` raises. A retrain creates a new `experiment_id` and
`model_version`, so old rows keep the provenance of the model that actually produced
them. Writes are atomic, and each experiment also gets a self-contained directory under
`outputs/expected_return/experiments/<id>/` with predictions, outcomes, metrics,
comparisons, fit reports and a manifest.

### The page (sections A–H)

| Section | Shows |
| --- | --- |
| A | Status and provenance: ledger size, matured outcomes, experiment count, latest origin, config hash |
| B | Horizon, model, causal cutoff and history length |
| C | Latest causal forecast: expected return, direction, P(up), 80% interval, horizon sigma |
| D | Forecast term structure across all five horizons, with intervals |
| E | Forecast history and realised outcomes, with immature rows reported as `pending` |
| F | Matured model comparison ranked by MAE, with zero-baseline skill and paired-bootstrap verdict |
| G | Horizon-aligned uncertainty: mean sigma, realised interval coverage and the gap to nominal |
| H | Chronological period breakdown, causal regime breakdown, research-only economic simulation and the leakage guards |

### Additive integration

- **Current regime** (signals): a compact latest-forecast panel read from the ledger.
- **Volatility Forecast** (forecasts): a compact expected-return panel below the
  volatility artefacts.
- **Walk-forward** (validation): an expected-return comparison over matured rows only.
- **Timeline**: an off-by-default **Expected Return overlay**. A forecast is drawn only
  when its origin is at or before the queried bar; a realised return is drawn only when
  its outcome timestamp is also at or before it. Immature maturities are `pending`, not
  zero and not the forecast. The overlay never refits or rewrites a stored row.

### Commands

```bash
# Smoke run on the real futures candles, nothing persisted.
python experiments/run_expected_return.py \
    --data data/sincestart.parquet \
    --models zero ridge lightgbm --bars 20000 --origins 10 --no-ledger --no-artifacts

# Bounded run that appends to the ledger and writes an experiment directory.
python experiments/run_expected_return.py --bars 40000 --origins 200

# Refresh to the newest downloaded candle. The default 96-bar cadence can stop
# up to 24 h before the last bar, so --forecast-every 1 forces a final origin on
# the latest closed candle. New origins have pending outcomes, not fake metrics.
python experiments/run_expected_return.py --bars 40000 --origins 200 --forecast-every 1

# Restrict the uncertainty model, e.g. HAR-RV.
python experiments/run_expected_return.py --volatility har --origins 100

# Inspect the latest persisted snapshot from Python.
python -c "from src.expected_return.api import get_expected_return; print(get_expected_return(horizon='6h'))"
```

Artifacts go to `outputs/expected_return/`, overridable with
`QUANTNET_EXPECTED_RETURN_DIR`. The CLI prints per-model MAE/RMSE, directional hit rate,
MAE skill against zero, interval coverage, the volatility method actually used, model
failures, and a research-only economic simulation for the primary horizon. No metric is
fabricated: a horizon without matured rows reports `N/A`.

`--origins` thins the requested number of forecasts evenly across the **whole loaded
history**; it does not shorten the date span. `--forecast-every` changes the origin cadence
for that run and is part of the recorded config hash; use `1` when the goal is to move the
latest origin onto the newest closed candle. With `refit_every_bars: 8064` (84 days) that
span drives how many full refits the run performs, so bounding the span with `--bars` is
what actually makes a run quick. A full-history run (2019-2026) is ~30 refits of five
horizons and six models, plus a one-off ~70 s causal HMM forward filter; expect minutes,
not seconds.

A catch-up run on 2026-11-27 appended **7,035 predictions** to the existing **5,145**,
moving the latest origin from `2026-11-24 13:30` to the newest closed candle,
`2026-11-27 05:00`. The 35 forecasts at that origin are intentionally unscored: their
outcomes have not matured yet. Old rows were untouched; the two runs have different
config hashes because `--forecast-every` is part of the provenance.

### Caveats

- The expected return is a forecast of a conditional mean, not a promise. On liquid
  15-minute crypto data the signal-to-noise ratio is low and the zero baseline is a hard
  comparator.
- Overlapping horizons make forecast errors dependent; the paired bootstrap reports
  sampling uncertainty, not a p-value or a profitability claim.
- The research-only economic simulation charges configured fees and slippage on both
  legs, permits overlapping positions and ignores sizing, stops and funding. It is a
  diagnostic, not a strategy.
- The production HMM bundle must be retrained on the same market regime as the candles
  being forecast; a bundle trained on synthetic data is out-of-distribution on 2026
  futures, and regime labels should be treated as unavailable until it is refreshed.

---

## Expected high-low price range

A separate causal subsystem (`src/expected_range/`) shown as **EXPECTED PRICE RANGE**
at the bottom of the existing **Price & regimes** page. It forecasts the **entire future
high-low trading range**, not a future close. Nothing about expected return, trend
reversal, signals or risk limits changes.

### Target and horizon clock

For an origin candle `T` and horizon `h` bars, the target window is `[T+1, T+h]`:

```
upper_target = ln(max(high[T+1:T+h+1]) / close[T])
lower_target = ln(min(low[T+1:T+h+1])  / close[T])
median_target = ln(close[T+h] / close[T])
```

A row is mature only when bar `T+h` exists. The canonical 6h view is `24 x 15m`;
1h/3h/12h/24h are also configured. Forecasts and outcomes use separate clocks, and an
immature forecast stays pending with no outcome row.

### Candidates and calibration

Two causal candidates are fitted per horizon:

- **volatility** - ridge heads on horizon-scaled HAR realized variance, ATR, trailing
  range, momentum and causal market/volatility regime flags. This is the statistically
  fitted version of the ATR/realized-volatility approach; a raw ATR multiplier is never
  presented as a validated confidence interval.
- **quantile** - LightGBM Q10/Q50/Q90 heads for the three log-price offsets.

Calibration is **joint split conformal**. For raw bounds `[L, U]` and realised extremes
`[low, high]`, the nonconformity score is `max(high - U, L - low)`. The correction at an
origin is the finite-sample conformal quantile of scores whose full horizon had matured
at or before that origin. Candidate selection uses the lowest recent **out-of-sample**
joint interval score; with no matured scores the configured model priority is used and
the row is labelled uncalibrated.

All displayed prices are exponentiated log bounds multiplied by the origin close. The
section shows current price, expected high/low, range, width, target confidence level,
horizon, and clearly labels expansion/contraction, price position and regime adjustment.
Validation reports joint, upper-extreme and lower-extreme PICP, MPIW, coverage deviation
and interval score overall and by market regime, volatility regime and horizon. When the
matured sample is below `evaluation.min_samples`, the page says the interval is **not yet
validated**; the shown confidence is always the target, never a fabricated achieved rate.

### Reproduction

```bash
# Full chronological walk-forward; appends ledgers and writes an experiment folder.
python experiments/run_expected_range.py --data data/sincestart.parquet --bars 40000

# Forecast only at the newest closed candle, seeded from matured ledger history.
python experiments/run_expected_range.py --data data/sincestart.parquet --bars 40000 --latest

# Smoke run, nothing persisted.
python experiments/run_expected_range.py --bars 20000 --origins 10 --summary-only
```

`QUANTNET_EXPECTED_RANGE_DIR` redirects the append-only ledgers. The Streamlit section
offers the same two actions and clears its cached view after a run.

### Measured walk-forward on `data/sincestart.parquet`

40,000 candles (`2025-10-06 13:15Z` to `2026-11-27 05:00Z`), 293 chronological origins,
9 refits, 1,465 forecasts and 1,460 matured outcomes. Metrics below are recomputed from
the append-only ledgers and count only matured rows. The immutable experiment directory
preserves the original run; no stored row was rewritten when immature rows were excluded
from the summary:

| Metric | Value |
| --- | --- |
| Target confidence | 80.00% |
| Joint PICP | 80.14% |
| Upper-extreme PICP | 90.55% |
| Lower-extreme PICP | 89.45% |
| MPIW | 3.35% of origin price |
| Coverage deviation | +0.14 percentage points |
| Mean joint interval score | 0.038784 |
| PICP on conformal-calibrated rows | 80.66% (n=1,360) |

By market regime: SIDEWAYS 84.11% (n=535), BEAR 78.57% (n=490), BULL 77.01% (n=435).
By volatility regime: LOW 84.73% (n=524), MID 80.00% (n=360), HIGH 76.04% (n=576).
By horizon: 1h 79.18%, 3h 79.52%, 6h 79.45%, 12h 81.65%, 24h 80.41%.

The quantile candidate had the lower recent out-of-sample interval score
(0.038771 vs 0.040011) and was selected for 1,450 of the 1,465 walk-forward forecasts.
The volatility candidate was retained as an evaluated comparator and was selected for the
remaining 15 rows. Across the full ledger, including both latest-origin refreshes, the
counts are 1,455 quantile and 15 volatility forecasts. Because selection and calibration
both use only matured past outcomes, no future candle or future extreme enters a displayed
interval.

The newest refresh at `2026-11-27 05:00Z` appended five forecasts with no outcome rows;
the ledger now holds ten pending rows from the two latest-origin refreshes. The displayed
6h interval is `$60,797.85` to `$62,740.07` from a current price of `$61,615.90` (width
3.15%), using the calibrated `quantile` candidate; the 6h forecast ends at
`2026-11-27 11:00Z`. Pending rows are never scored as coverage misses.

### Limitations

- This estimates the future **trading range**, not an interval for the future close.
  Joint 80% coverage does not imply 80% coverage of either extreme alone.
- Conformal validity relies on exchangeability; overlapping 15-minute horizons create
  dependent scores, so the empirical coverage above is a sample diagnostic, not a
  distribution-free promise for every future market condition.
- High-volatility and trending regimes were under-covered (76.04% and 77-79%) while
  sideways and low-volatility regimes were over-covered. Regime flags are causal inputs,
  but they do not guarantee identical conditional coverage.
- The conformal correction is an order statistic of past scores and may be negative,
  which narrows an already conservative raw interval. It is not a hand-picked ATR
  multiplier.
- The subsystem uses its own EMA/ADX and realized-volatility regime labels; it does not
  depend on the stale production HMM bundle. No trade, signal, Expected Return or Trend
  Reversal output is changed.

---

## Trend reversal intelligence

A separate confirmation-only subsystem (`src/trend_reversal/`) that answers a different
question from expected return: **given the current causal trend, what is the calibrated
probability that a confirmed structural reversal replaces it within the next 1h, 3h, 6h,
12h or 24h?** It lives inside **Trend Intelligence** as sections **J–N**; there is no new
page, no automatic trade, and no change to existing signals, forecasts or risk settings.

### What counts as a reversal

- Trend state is mapped from the existing Trend Intelligence `BULL` / `BEAR` / `NEUTRAL`
  reading to `Bullish` / `Bearish` / `Sideways`. No second trend classifier is fitted.
- A reversal needs a causal break of structure (BOS) or change of character (CHoCH), an
  ATR-scaled noise band, sufficient displacement, and direction opposition to the origin
  trend. Nearby breaks are clustered into one event. Ordinary pullbacks are not labels.
- Outcomes are mutually exclusive **within a trend**: `continuation`, `to_bullish`,
  `to_bearish`. A Bullish origin can only continue or go Bearish; a Bearish origin can
  only continue or go Bullish; a Sideways origin can produce any of the three.
- Horizons are *forward bars*, never lookback: `1h/3h/6h/12h/24h` default to
  `4/12/24/48/96` fifteen-minute candles. The mapping and bar duration are configurable.
- The four directional reads (Bullish→Bearish, Bearish→Bullish, Sideways→Bullish,
  Sideways→Bearish) are answers to four **different conditional questions**. Only the row
  matching the ledger origin trend is marked active. They are never summed. The
  three-row table for that origin trend is the actual probability distribution.

### Features

All features are trailing and prefix-stable: RSI/MACD/ROC/StochRSI divergence and
deterioration, ADX and DI weakening, EMA20/50/200 deviation and crossover proximity, ATR,
Bollinger width and position, realised volatility at several windows plus volatility
regime and shock, OBV/MFI divergence, volume spikes and buy/sell pressure, distance to
confirmed swing levels (support/resistance) and their age, and causal BOS/CHoCH flags for
swing violations. A break that lacks displacement is not accepted, so failed breakouts do
not become reversal labels. Target columns and future outcomes never enter the feature
matrix.

### Models, calibration and metrics

Logistic regression, LightGBM, XGBoost and random forest are compared per trend and
horizon. Each fold uses a chronological expanding (or rolling) train window, a
validation slice for Platt calibration, and a purge/embargo gap before the forecast
origin. There is no shuffling and no future candle in a feature. Complexity is not
assumed to be better: the ranked table reports what actually happened out of sample.
LSTM/TCN models are intentionally omitted because nothing here justifies their cost.

Reported metrics include precision, recall, F1, ROC-AUC, PR-AUC, Brier score, expected
calibration error, false-positive rate, false-negative rate, average warning lead time and
reversal detection rate, plus multiclass log loss/Brier/ECE. Accuracy alone is never the
decision key. Single-class groups and immature outcomes report `N/A` rather than a
fabricated score.

### Immutable ledger

`outputs/trend_reversal/predictions.parquet` holds one row per out-of-sample origin,
model and horizon with timestamp, trend, direction, horizon bars, probability vector,
confidence, risk class, feature snapshot, config hash, refit provenance and experiment id.
`outputs/trend_reversal/outcomes.parquet` attaches the later outcome, confirmation
timestamp and lead time separately. Both ledgers are append-only: a repeated row with
identical content is skipped, conflicting content raises, and neither file is ever
rewritten. Experiment directories under `outputs/trend_reversal/experiments/<id>/` keep
the CSV/JSON replay bundle. Override the directory with `QUANTNET_TREND_REVERSAL_DIR`.

### The page (sections J–N)

| Section | Contents |
| --- | --- |
| J | Current causal trend, strength, expected direction, horizon, model confidence, risk class and the latest ledger snapshot |
| K | Four conditional transition reads with an `active` flag, plus the mutually exclusive probability set |
| L | Out-of-sample probability history for the selected horizon and model |
| M | Objective reversal points, predicted vs actual outcomes and false/missed warnings |
| N | Matured-only metrics, horizon view, reliability, coverage and failures |

Risk bands default to 0–20 Very Low, 20–40 Low, 40–60 Moderate, 60–80 High and 80–100
Very High. The page can adjust them for the current session; `config/default.yaml` is
never rewritten. The current trend is displayed separately from the ledger origin trend,
because a stored probability remains conditional on the origin that produced it even if
the causal trend has since moved. With an empty ledger, sections J–N show `N/A`,
`Unknown` and an explicit untrained message; no probability or performance number is
invented.

### Additive integration

- **Current regime**, **Volatility Forecast**: compact read-only latest-snapshot panels.
- **Walk-forward**: matured-only reversal validation summary.
- **Timeline**: an off-by-default **Trend Reversal overlay**. An origin is drawn only when
  its timestamp is at or before the queried bar; an outcome is drawn only once its
  separate outcome timestamp has matured. The overlay never refits or rewrites a row.

### Commands

```bash
# Bounded run on real futures candles; appends to the immutable ledgers.
python experiments/run_trend_reversal.py --data data/sincestart.parquet --bars 40000 --origins 200

# Restrict the model comparison.
python experiments/run_trend_reversal.py --models logistic_regression lightgbm

# Inspect the persisted ledger without running anything.
python experiments/run_trend_reversal.py --summary-only
```

Artifacts go to `outputs/trend_reversal/`. The CLI prints the per-model/horizon/trend
metrics, coverage and failures, and says explicitly when there are no matured rows.

### A measured example (real futures candles, not a market claim)

The bounded run above on the last 40,000 bars of `data/sincestart.parquet` with 200
origins completed 8 causal refits in 1,279 s. It wrote **3,880 predictions**, **3,880
matured outcomes** and **100 accepted reversal events**; the reversal detection rate was
**0.3800**. Rows carry the run hash `95ba6c1ee5de50c3` (the CLI's `--origins 200` cap is
part of the scored configuration), matching the experiment metadata.

At the primary 6h horizon, on 46 matured Bearish origins, LightGBM scored precision
1.000, recall 0.250, F1 0.400, ROC-AUC 0.845, PR-AUC 0.475, Brier 0.0609 and ECE 0.0453;
random forest scored 0.500 / 0.500 / 0.500 with ROC-AUC 0.792. On 111 Sideways origins,
LightGBM's ROC-AUC was 0.986 and PR-AUC 0.500, yet its recall at the configured 0.40
warning threshold was **0.000** — ranking ability and a warning decision are not the same
thing. No model was uniformly best, and most slices had zero precision or recall at that
threshold. These are measured out-of-sample diagnostics, not evidence of tradable edge
or profitability.

### Caveats

- This is a confirmation layer, not a signal generator. A high reversal probability is a
  calibrated conditional read, not a trade instruction.
- The labels are objective rule-based events, not ground truth about a latent regime.
  Different BOS/CHoCH thresholds will change what is counted as a reversal.
- Overlapping horizons shrink the effective sample; row counts are not independent
  observations. Small groups are reported with `N/A` discrimination metrics.
- With `labels.require_structure: true`, sparse samples can produce a single fitted class;
  the engine leaves the unexpressed probability and its metrics unstated instead of
  filling them in.
- Nothing here models fees, slippage, funding, position sizing or stops, and no
  profitability claim is made.

---

## Outputs

Written to `outputs/` (override with `--out-dir`):

| File | Contents |
| --- | --- |
| `current_regime.json` | Latest regime reading + QuantNet payload |
| `regime_predictions.csv` | Per-bar state, probability, label, key |
| `regime_profiles.csv` / `regime_statistics.csv` | Per-state statistics and labels |
| `transition_matrix.csv`, `most_common_transitions.csv` | Transition structure |
| `regime_durations.csv` | Spell lengths per regime |
| `holdout_predictions.csv` | Predictions on the held-out tail |
| `future_outcomes.csv` | Forward returns keyed by regime (evaluation only) |
| `model_comparison.csv` | Per-candidate log-likelihood, params, AIC/BIC, selection |
| `leakage_probe.csv` | Empirical no-lookahead self-audit |
| `data_quality_report.json` | Gaps, bad candles, coverage |
| `experiment_metadata.json` | Seed, versions, config, timings, preset |
| `walk_forward_predictions.csv`, `walk_forward_summary.csv` | OOS detail and summary |
| `figures/*.png` | Training figures |

Volatility forecasts are **not** written here: they live in their own append-only ledger
under `outputs/volatility_forecast/`, described in
[Volatility forecasting](#volatility-forecasting). That split is deliberate — the regime
outputs are regenerated by training, while the forecast ledger must survive retraining so a
past forecast cannot be quietly restated.

### Walk-forward validation artefacts

Written to `outputs/walk_forward/` (override with `--validation-dir`):

| File | Contents |
| --- | --- |
| `hmm_walk_forward_predictions.csv` | Every OOS bar: raw state, semantic regime, `p_state_*`, `p_bull`/`p_bear`/`p_sideways`/`p_low_vol`/`p_high_vol`, confidence, gap, plus forward outcomes |
| `hmm_walk_forward_report.json` | Forensic report, sections A-F, with a `coverage` verdict |
| `hmm_regime_statistics.csv` | Per-regime OOS counts, confidence, forward outcomes |
| `hmm_confidence_buckets.csv` | Forward outcomes by posterior-confidence bucket (calibration) |
| `hmm_transition_matrix.csv` / `hmm_transition_counts.csv` | Observed OOS semantic transitions |
| `hmm_transition_model_vs_observed.csv` | Model's anchored matrix vs the OOS empirical one |
| `hmm_persistence.csv` | `P(same regime at T+h \| regime at T)` per horizon |
| `hmm_duration_distribution.csv` | Spell lengths per regime, in bars/hours/days |
| `hmm_future_outcomes.csv` | Forward return/vol per regime and horizon |
| `hmm_baseline_comparison.csv` / `hmm_baseline_signals.csv` | HMM vs EMA-trend / ADX+DI / volatility / momentum, same bars, same window |
| `hmm_bootstrap_results.csv` | Moving-block bootstrap 95% intervals and `excludes_zero` |
| `hmm_leakage_test.csv` | Truncation audit: feature prefix stability, posterior non-repainting |
| `figures/01..13_*.png` | Price/regime background, posteriors, transition heatmap, forward outcome boxes, calibration, durations, baselines |

Report sections: **A** current identification, **B** persistence and duration,
**C** conditional future behaviour, **D** posterior calibration,
**E** leakage and non-repainting, **F** trading usefulness. There is deliberately
**no composite score** — averaging persistence, calibration and forward means into
one number hides exactly the trade-off a reader needs. No PnL, Sharpe or hit-rate is
published, because no cost model exists.

Model bundle in `models/`: `hmm_model.pkl` (HMM + scaler + config + metadata),
`feature_scaler.pkl`, `feature_config.yaml`, `regime_labelling.json`.

---

## How it works

### Pipeline

```
OHLCV
  -> validation / canonicalisation        (src/data_loader.py, src/validation.py)
  -> causal feature engineering           (src/features.py)
  -> training-slice-only scaling          (src/scaling.py)
  -> Gaussian HMM, multi-restart EM       (src/hmm_model.py)
  -> state profiling and labelling        (src/regime_interpreter.py)
  -> walk-forward OOS validation          (src/walk_forward.py)
  -> post-hoc validation tables/report    (src/wf_validation.py)
  -> evaluation / future outcomes         (src/evaluation.py)
  -> figures + exports                    (src/visualization.py, train.py)
```

### Features

All computed with `shift()` or `rolling()` on closed candles only:

- returns, log returns, cumulative return
- realized volatility over 4/16/48/96-bar windows
- ATR-normalised high/low range
- RSI, ADX, trend slope (OLS over a rolling window)
- volume z-score, close position within the bar range

State profile statistics (mean/median forward return, annualized volatility, trend
strength, average duration) are used to name states.

### The forward filter

`forward_filter` is a hand-written log-space forward recursion using the fitted
`startprob_`, `transmat_`, means and covariances. `forward_filter` is the single
source of truth; `OnlineRegimeFilter`, `forward_filter`, the streaming API and
walk-forward all use it. Chunked and carried-state evaluation match a single pass to
machine precision, which the tests assert.

### State alignment across refits

State index 2 in one fit has nothing to do with state index 2 in the next. After each
refit, walk-forward matches states to an anchored reference profile
(`align_states_by_profile`) so a label keeps its meaning across folds, and records
label changes in the diagnostics.

---

## Causality and leakage

This is the part the codebase is built around.

**Row semantics.** Row `T` is the candle that *closes* at `T`. Features for `T` may use
candles `<= T` — information genuinely available when `T` closed. If you must trade
strictly after `T` closes, set `features.bar_lag: 1` to delay the model input by one bar
(it is `None`/off by default).

**Filtered vs smoothed.** The filtered posterior is `P(z_T | y_1..y_T)` and is live-safe.
The smoothed posterior is `P(z_T | y_1..y_T)` conditioned on the *whole* series,
including the future, and is research-only. Both are available; only the filtered one is
the default, and smoothed columns are named `_RESEARCH_ONLY`.

**Scaling.** The scaler is fit on the training slice only. A future outlier cannot
widen the winsorization bounds, because the bounds are fixed at fit time.

**Walk-forward.** Each fold trains strictly before its out-of-sample block, refits the
scaler, and carries the previous fold's final posterior into the next fold. A per-fold
leakage check is recorded in the diagnostics and asserted in the tests.

**Self-audit.** `train.py` runs an empirical probe: for a sample of cut points, it
recomputes features using only data up to that cut and compares them against the
full-history features (`outputs/leakage_probe.csv`). Any mismatch fails the run unless
`--no-leakage-probe` is passed.

**Convergence.** Walk-forward performance is computed on filtered states only. Any
smoothed output is written to a separate research-only artifact.

---

## Configuration

Everything lives in `config/default.yaml`:

| Section | Purpose |
| --- | --- |
| `project` | Seed, project metadata |
| `data` | Path, column names, interval, validation rules |
| `timeframes` | Bar interval and session/annualisation factors |
| `features` | Enable flags, windows, `bar_lag`, HMM feature list |
| `scaling` | `standard` / `robust` / `minmax` / `none`, `winsorize_z` |
| `hmm` | `n_components`, `covariance_type`, `n_init`, `n_iter`, `tol`, `parallel_n_jobs`, sample guard |
| `interpretation` | Labelling thresholds and regime vocabulary |
| `detection` | Streaming buffer sizes, QuantNet thresholds |
| `walk_forward` | Window type, sizes, `retrain_every`, `align_states`, `warm_start` |
| `evaluation` | Forward horizons for outcome analysis |
| `volatility_forecast` | Horizon definitions, model settings, causal-HMM protocol, walk-forward schedule, metrics, artifact paths |
| `outputs` / `colors` | Export paths and figure colours |

Override from the CLI with `--set key.sub=value`, or point at another file with
`--config path/to/config.yaml`.

---

## Testing

```bash
python -m pytest -q                                # 702 tests, ~20 min
python -m pytest tests/test_volatility.py -q       # 58 tests, ~13 s
python -m pytest tests/test_app_volatility.py -q   # 12 tests, ~4 min
python -m pytest tests/test_trend_intelligence.py -q  # 62 tests, ~90 s
python -m pytest tests/test_app_trend.py -q        # 13 tests, ~2 min
python -m pytest tests/test_expected_return.py -q  # 41 tests, ~5 s
python -m pytest tests/test_app_expected_return.py -q  # 5 tests, ~40 s
python -m pytest tests/test_trend_reversal.py tests/test_app_trend_reversal.py -q  # 30 tests, ~2 min
```

The two `volatility` modules are the slow part of the suite because they run the real
Streamlit app in-process; the unit module alone (targets, leakage, models, walk-forward,
ledger, metrics) finishes in about 13 seconds.

| File | Covers |
| --- | --- |
| `tests/test_features.py` | Feature definitions, no-lookahead shift semantics, edge cases |
| `tests/test_no_leakage.py` | Causal filter, smoothed-uses-future, scaler bounds, train-only fitting |
| `tests/test_regime.py` | Stream/batch equivalence, carried state, labelling, alignment, metrics, warm starts, point-in-time queries |
| `tests/test_walk_forward.py` | Fold isolation, per-fold leakage checks, filter carry-over, alignment, config behaviour |
| `tests/test_uploads.py` | Uploaded CSV/Parquet equals on-disk load, column/timezone normalisation, loud failure on bad input |
| `tests/test_volatility.py` | Volatility config validation, target definition and bits, causal features, spacing refusal, every model's prediction contract (incl. the GARCH recursion against `arch`), chronological walk-forward, refit cadence, immature-horizon refusal to score, append-only ledger, `N/A` metric semantics, block-bootstrap significance, reporting helpers |
| `tests/test_app_volatility.py` | Headless `AppTest` runs of the **Volatility Forecast** page (sections A-H, horizon switching, run button writing the ledger, empty-ledger state) and the Timeline volatility overlay (off by default, ledger-sourced, separate forecast/realised series, latest-per-model snapshot, stale-ledger explanation, optional overlays) |
| `tests/test_trend_intelligence.py` | Trend indicator formulas, warm-up masking, bounds and prefix stability; missing data, zero volume, flat market, strong bull/bear and volatility spikes; strength/direction separation; category cut points; forward-only targets and a target leakage probe; prefix-stable features with no target columns; chronological walk-forward, training maturity, refit/forecast cadence, immature rows never scored, immutable ledger and separate outcomes, coverage honesty, API fields and reporting helpers including the strict `origin <= cutoff` and `outcome_timestamp <= cutoff` selectors; saved model bundle contents, predict-only refresh scope/idempotence/window refusal and untouched history |
| `tests/test_app_trend.py` | Headless `AppTest` runs of the **Trend Intelligence** page (sections A-I, populated and empty ledgers, strength/direction wording, forecast-not-history captions, calibration/coverage honesty, research-only trading diagnostics, run button, fast-refresh affordance when the ledger is stale, and a regression that keeps the staleness row reading the candle index instead of a table row number) and the Timeline trend overlay (off by default, ledger-sourced, causal forecast/realised separation, cutoff enforcement, empty-ledger explanation) |
| `tests/test_expected_return.py` | Expected-return config validation and hash, five-horizon catalogue, forward target definition and maturity masking, a target never reacting to bars past its own horizon, direction band, prefix-stable trailing features with no target columns, chronological walk-forward cadence, purged train/validation splits, forecast-end arithmetic, outcomes only for matured horizons, probability distribution, horizon-aligned sigma and interval ordering, provenance, immutable ledger and separate outcomes, artifact writing, causal `origin <= cutoff` and `outcome_timestamp <= cutoff` selectors, matured-only comparisons, coverage honesty, readiness, and the causal API including stale-snapshot reporting |
| `tests/test_app_expected_return.py` | Headless `AppTest` runs of the **Expected Return Forecast** page (empty-ledger state, sections A-H on a populated ledger, cutoff enforcement in the rendered tables) and the Timeline expected-return overlay (off by default, ledger-sourced, latest origin at or before the queried bar, immature maturities shown as pending) |
| `tests/test_expected_range.py` | Expected-range config and hash, canonical horizons, exclusive-origin/inclusive-maturity high-low targets, prefix-stable causal features, explicit invalid-data refusal, joint conformal scores and finite-sample correction, separate upper/lower/joint interval scores and PICP, immutable ledgers with separate outcomes, immature rows left unscored, chronological walk-forward with distinct maturity clocks and ledger-sourced price boundaries |
| `tests/test_app_expected_range.py` | Headless `AppTest` runs of the additive **EXPECTED PRICE RANGE** section on Price & regimes (empty ledger, all required metrics, horizon selector, ledger-matching prices, expansion/contraction/position/regime intelligence, explicit not-yet-validated warning) |
| `tests/test_trend_reversal.py` | Trend-reversal config and hash, forward horizon mapping and bar duration, causal prefix-stable features without target columns, opposing/clustered BOS/CHoCH events, mutually exclusive per-trend outcomes, forward-only confirmation, conditional directional reads that are never summed, current trend vs ledger origin trend, confidence semantics, chronological segments and purge/embargo bounds, replayable provenance, metric fields, immutable ledgers that hash text columns correctly, matured-only evaluation, artifacts and confirmation-only API |
| `tests/test_app_trend_reversal.py` | Headless `AppTest` runs of sections J–N in the **Trend Intelligence** page (untrained state, populated ledger, session-only risk bands, model/horizon controls, conditional reads and metrics tables) plus the additive compact/validation panels and the off-by-default Timeline reversal overlay |

The suite runs on deterministic synthetic fixtures and needs no trained model.

---

## Performance

Measured on 39,787 usable feature rows x 26 features on a laptop CPU:

| Step | Time |
| --- | --- |
| Cold EM, full covariance | ~40 s |
| Cold EM, diagonal covariance | ~16 s |
| Warm restart (same optimum) | ~0.2 s |
| End-to-end fast preset | ~100 s |

Candidate state counts are compared in parallel via `hmm.parallel_n_jobs` (joblib
`loky`). Start with `diag` covariance; it is dramatically cheaper and usually sufficient.

Volatility walk-forward on the same laptop, `experiments/run_volatility_forecast.py`
with all five enabled non-LSTM models and five horizons:

| Run | Forecasts | Time | Memory |
| --- | --- | --- | --- |
| 6,000 bars, 40 origins | 1,000 | 35 s wall (20 s engine) | — |
| 15,000 bars, 400 origins | 10,000 | 88 s wall (75 s engine) | 563 MB peak working set, 147 MB Python peak |

Cost is dominated by the `arch` fits and the burn-in HMM, not by forecast issuance: refitting
every 672 bars instead of every 24 is what keeps a 400-origin run under two minutes. Each
additional model adds its own fit per refit segment.

---

## Google Colab

For a longer, higher-quality run on a free Colab runtime:

```bash
!pip install -q -r requirements.txt
!python train.py --preset colab
```

`colab` uses 1 cold + 2 warm restarts and parallel candidate comparison, which is the
best quality-per-minute trade-off on free hardware. Set
`--set hmm.parallel_n_jobs=2` if RAM is tight.

Note that `colab` bounds the fold count for runtime, so it yields well under a day of
out-of-sample data and the report will mark the coverage as inadequate. For a longer
Colab run that still produces usable evidence, raise the bound:

```bash
!python train.py --preset colab --set walk_forward.max_folds=400 \
                 --set walk_forward.retrain_every=672
```

For a production run, use `--preset full` with real data and read
`outputs/model_comparison.csv` before trusting the selected state count.

---

## Limitations

- **The bundled dataset is synthetic.** `data/btcusdt_15m.csv` comes from a known
  regime process that plants genuine Bull/Bear drift, so the four regimes are
  recoverable by construction. That is a *pipeline* check, not evidence of
  real-market predictive power. Point `--data` at
  `data/BTCUSDT_binance-futures_15m.parquet` (real Binance USDT-margined futures,
  15m, 2019-09 to 2026-09) for anything you intend to draw a conclusion from —
  and expect the regimes to change, because a real market is much closer to a
  random walk than the generator's planted drift.
- **The default walk-forward schedule is a multi-day job.** 70% initial training,
  every bar scored, refit every 96 bars, no fold cap is ~74k OOS bars and ~770 EM
  fits on the bundled series. See [Runtime reality check](#runtime-reality-check).
- **A small out-of-sample sample proves nothing.** The report sets
  `coverage.adequate = false` below 90 days of OOS data and says so in
  `limitations`. The `fast` and `colab` presets deliberately fall below that: they
  exist to prove the code runs, not to produce a finding.
- **Volatility forecasts are variance forecasts, not directional calls.** `RV(t,h)` is a
  sum of squared returns over the next `h` bars. Nothing in the subsystem predicts the sign
  of a return, and nothing produces PnL, Sharpe, or a hit rate.
- **The realised target is a noisy proxy for latent variance.** `r²` on 15-minute bars is a
  very noisy estimate of the variance that generated it, so a model can have a lower QLIKE
  while its forecasts are no more informative about the *unobservable* variance. QLIKE is
  used because it is consistent for variance and less sensitive to that noise than
  squared-error losses, not because it makes the noise disappear.
- **Ranking and MAE can disagree, and QLIKE is the primary key.** In the example run GARCH
  has a lower 1h MAE than HAR-RV but a much worse QLIKE, because it under-forecasts after a
  volatility step and QLIKE penalises that asymmetry. Both numbers are shown; the ranking
  uses out-of-sample QLIKE only.
- **Overlapping forecast origins shrink the effective sample.** Origins are 24 bars apart
  while horizons reach 96 bars, so consecutive labels overlap. The block bootstrap uses a
  block length of at least the horizon for exactly that reason; sample counts in the tables
  are row counts, not independent observations.
- **The regime variant's edge on the bundled fixture is not a general result.** The fixture
  has strong volatility clustering and a sharp late-sample volatility rise. A different
  series can reverse the ranking, and the page will say so if it does.
- **The volatility HMM is fitted once by default.** `regime.refit_every_bars: null` fits on
  the burn-in window (about 1,300 usable bars after the feature warm-up) and filters
  forward. Over a long evaluation the regime columns get stale; set a refit cadence if
  that matters, and remember each refit is causal and writes probabilities only forward.
- **The optional LSTM is off by default** and PyTorch is not in `requirements.txt`. It is
  implemented and isolated (a failure only removes that model), but it has not been
  benchmarked here.
- Regime labels are descriptive, not predictive. The model tells you what the market
  *has been* doing; it does not forecast returns.
- `future_outcomes.csv` exists for evaluation only. Those forward returns are by
  definition unavailable to the filter and must not feed back into it.
- Full-covariance HMMs are parameter-hungry; with 15-minute data and dozens of features
  the sample-size guard will often fire. Prefer `diag`.
- No transaction costs, slippage, funding, or position sizing are modelled. This
  project classifies regimes; it is not a backtester. The **Classifier audit** page is
  the same: it grades labels against a transparent reference, and takes no positions.
- **The reference regime is a yardstick, not ground truth.** There is no correct answer
  to "what regime was the market in" that can be read off a price series, so
  `src/reference_regime.py` implements one defensible set of rules and calls it a
  *reference*. Disagreement with the HMM means the two read the tape differently; it does
  not establish which one is right. Its thresholds are judgement calls, deliberately
  exposed in the UI.
- **The classifier audit has not been shown to be a meaningful test.** Measured on the
  real-futures model's 5,000-bar out-of-sample holdout, kappa against the reference was
  ~0.07 against ~18% chance agreement, and forward returns after each HMM regime were
  close to indistinguishable. That is a weak result, reported rather than hidden. The
  page exists to make such results visible, not to imply the labels are validated.
- **Reversal probabilities are conditional reads, not additive forecasts.** The four
  directional rows answer four different trend-conditioned questions; only the row for
  the stored origin trend applies. The current causal trend is shown separately because
  a forecast remains conditional on the origin that produced it.
- **Reversal labels are rule-based, not discovered truth.** BOS/CHoCH, ATR noise bands and
  displacement thresholds define what the subsystem calls a reversal. That definition is
  deliberately objective and explainable, but it is still a judgement call, and no
  profitability claim follows from it.
- Nothing here is financial advice.

---

## Layout

```
config/default.yaml         All tunables
train.py                    Training entry point
detect.py                   Live regime detection CLI
app/streamlit_app.py        Dashboard, including the data downloader
src/
  data_loader.py            Loading, canonicalisation, quality report
  market_data.py            Binance public-API downloader (no key required)
  validation.py             OHLCV integrity and gap rules
  features.py               Causal feature engineering
  scaling.py                Train-only scaler, winsorization, leakage check
  hmm_model.py              Fitting, decoding, metrics, bundle
  regime_interpreter.py     Profiling, labelling, alignment
  reference_regime.py       Causal OHLCV reference regime for the classifier audit
  walk_forward.py           OOS validation
  wf_validation.py          Post-hoc validation tables and forensic report
  evaluation.py             Forward-outcome analysis
  visualization.py          Figures
  online_detector.py        Streaming detector and QuantNet payload
  volatility/               Volatility forecasting subsystem
    config.py               Validated settings, horizons, config hash
    targets.py              Log returns, spacing checks, cumulative RV target
    features.py             Trailing variance features, causal regime context
    regime.py               Burn-in HMM + forward filter (never smoothed)
    models.py               Historical, GARCH, GJR, HAR, HAR+regime, LSTM
    walk_forward.py         Chronological walk-forward, refit scheduling
    evaluation.py           QLIKE and friends, block bootstrap, ranking
    ledger.py               Append-only forecast/evaluation ledger
    artifacts.py            Experiment directories and CSV exports
    reporting.py            Ledger queries used by both pages
  trend_intelligence/       Trend-strength measurement and forecasting subsystem
    config.py               Validated settings, horizons, model order, config hash
    indicators.py           Causal trend indicators and warm-up masking
    classification.py       Score components, direction vote, category cut points
    targets.py              Forward-only future-behaviour targets
    features.py             Trailing feature matrix (base and HMM-context sets)
    regime.py               Independent burn-in HMM, filtered posteriors
    models.py               Markov baseline, LightGBM/XGBoost/CatBoost, optional TCN/LSTM
    walk_forward.py         Chronological engine, maturity bounds, ledger writes
    evaluation.py           Score/classification/calibration metrics, paired bootstrap
    diagnostics.py          Labelled research-only conditional trade diagnostics
    ledger.py               Immutable predictions + separately attached outcomes
    artifacts.py            Experiment directories and CSV/JSON exports
    reporting.py            Read-only views used by the Trend Intelligence page
    api.py                  Standardised read-only integration snapshot
  expected_return/          Forward log-return forecasting subsystem
    config.py               Validated settings, horizons, model order, config hash
    targets.py              Forward log-return target and direction labels (never features)
    features.py             Trailing momentum/trend/volatility/regime/volume/time matrix
    context.py              Causal HMM context wrapper shared by the engine
    regime.py               Burn-in HMM + forward filter (never smoothed)
    volatility.py           GARCH/HAR/trailing horizon-aligned sigma and probabilities
    models.py               Zero, Ridge, LightGBM, XGBoost, quantile, optional CatBoost
    walk_forward.py         Purged chronological engine, segments, ensembles, outcomes
    evaluation.py           Regression/direction/interval/pinball metrics, bootstrap, simulation
    ledger.py               Immutable forecasts + separately attached matured outcomes
    artifacts.py            Experiment directories and CSV/JSON exports
    reporting.py            Causal cutoff selectors and page views
    api.py                  Cutoff-aware latest-forecast API
  trend_reversal/         Confirmation-only structural reversal subsystem
    config.py               Validated settings, horizon/bar mapping, risk bands, config hash
    indicators.py           Causal BOS/CHoCH, swing, divergence and volatility primitives
    features.py             Trailing reversal feature matrix without target columns
    labels.py               Objective events, clustered duplicates, per-trend forward outcomes
    models.py               Logistic regression, LightGBM, XGBoost, random forest, calibration
    walk_forward.py         Chronological purge/embargo engine and immutable ledger writes
    evaluation.py           Discrimination, calibration, FPR/FNR and warning-lead metrics
    ledger.py               Immutable forecasts + separately attached outcomes
    artifacts.py            Experiment directories and CSV/JSON exports
    reporting.py            Current vs origin trend, conditional reads, page views
    api.py                  Read-only confirmation-only snapshot
experiments/run_volatility_forecast.py  Reproducible volatility experiment runner
experiments/run_trend_intelligence.py   Reproducible trend walk-forward runner
experiments/run_expected_return.py      Reproducible expected-return walk-forward runner
experiments/run_trend_reversal.py       Reproducible reversal walk-forward runner
scripts/make_sample_data.py Synthetic data generator
tests/                      Test suite
```
