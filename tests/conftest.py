"""Shared fixtures.

Tests build their own small synthetic OHLCV frames rather than reading
``data/btcusdt_15m.csv``, so the suite is self-contained, fast and deterministic.
The generator deliberately contains three regimes with different volatility and drift,
because a random walk makes every state look identical and would let a broken model
pass anyway.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import Config, load_config


REGIMES = (
    # (annual drift, annual vol, adx-like trend persistence)
    (0.35, 0.25, 0.94),
    (-0.30, 0.55, 0.90),
    (0.02, 0.08, 0.80),
)


def make_ohlcv(
    n: int = 2600,
    seed: int = 11,
    freq: str = "15min",
    start: str = "2024-01-01",
) -> pd.DataFrame:
    """A regime-switching OHLCV frame."""
    return make_ohlcv_with_truth(n=n, seed=seed, freq=freq, start=start)[0]


def make_ohlcv_with_truth(
    n: int = 2600,
    seed: int = 11,
    freq: str = "15min",
    start: str = "2024-01-01",
) -> tuple[pd.DataFrame, np.ndarray]:
    """``(ohlcv, latent_state)`` where ``latent_state[i]`` is the true regime of bar ``i``.

    The truth is returned separately rather than stashed in ``DataFrame.attrs``: pandas
    compares ``attrs`` with ``==`` on every concat/assign, which raises on ndarray
    values.
    """
    rng = np.random.default_rng(seed)
    bars_per_year = 365 * 24 * 4
    dt = 1.0 / bars_per_year

    states = np.empty(n, dtype=int)
    log_returns = np.empty(n, dtype=float)
    state = 0
    for i in range(n):
        if rng.random() > REGIMES[state][2]:
            state = int(rng.integers(0, len(REGIMES)))
        states[i] = state
        drift, vol, _ = REGIMES[state]
        log_returns[i] = (drift - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * rng.standard_normal()

    index = pd.date_range(start=start, periods=n, freq=freq, tz="UTC")
    close = 30_000.0 * np.exp(np.cumsum(log_returns))
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.standard_normal(n)) * 0.0015 + 0.0002
    high = np.maximum(open_, close) * (1 + spread)
    low = np.minimum(open_, close) * (1 - spread)
    volume = np.abs(rng.lognormal(mean=10.0, sigma=0.6, size=n))

    frame = pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        index=index,
    )
    frame.index.name = "timestamp"
    return frame, states


@pytest.fixture(scope="session")
def ohlcv() -> pd.DataFrame:
    return make_ohlcv()


@pytest.fixture(scope="session")
def base_cfg() -> Config:
    """Default config, trimmed so EM converges in a second or two."""
    cfg = load_config()
    cfg.set("hmm.n_init", 2)
    cfg.set("hmm.n_iter", 60)
    cfg.set("hmm.covariance_type", "diag")
    cfg.set("hmm.min_rows_per_parameter", 0)
    cfg.set("features.warmup_bars", 200)
    cfg.set("scaling.winsorize_z", None)
    return cfg


@pytest.fixture(scope="session")
def small_cfg(base_cfg: Config) -> Config:
    """A handful of features, so the fitted HMM has few parameters and fits fast."""
    cfg = Config(base_cfg.as_dict())
    cfg.set("features.include", ["log_return_15m", "realized_vol_1h", "rsi_scaled", "volume_zscore"])
    return cfg


@pytest.fixture(scope="session")
def features(ohlcv: pd.DataFrame, small_cfg: Config):
    from src.features import compute_features

    return compute_features(ohlcv, small_cfg)


@pytest.fixture(scope="session")
def fitted(features, small_cfg: Config):
    """(RegimeModel, scaled feature matrix) fitted on the synthetic fixture."""
    from src.hmm_model import RegimeModel, fit_gaussian_hmm
    from src.scaling import fit_scaler_on

    X = features.frame.loc[:, features.hmm_columns]
    scaler = fit_scaler_on(X, small_cfg)
    Xs = scaler.transform(X)
    hmm, diag = fit_gaussian_hmm(Xs, 3, small_cfg, verbose=False)
    model = RegimeModel(
        hmm=hmm,
        scaler=scaler,
        feature_names=list(features.hmm_columns),
        config=small_cfg.as_dict(),
        metadata=diag,
    )
    return model, Xs


# ---------------------------------------------------------------------------
# Walk-forward fixtures
#
# These live here rather than in test_walk_forward.py so the validation tests can
# assert against the *real* prediction schema without paying for a second fit.
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def wf_cfg(small_cfg: Config) -> Config:
    """A walk-forward config small enough to run in seconds during tests."""
    cfg = Config(small_cfg.as_dict())
    cfg.set("hmm.n_components", 2)
    cfg.set("hmm.covariance_type", "diag")
    cfg.set("hmm.n_iter", 25)
    # Walk-forward overrides hmm.n_iter from walk_forward.n_iter, so both must agree
    # or the replication in test_walk_forward would refit a different model.
    cfg.set("walk_forward.n_iter", 25)
    cfg.set("walk_forward.initial_train_size", 900)
    cfg.set("walk_forward.step", 100)
    cfg.set("walk_forward.retrain_every", 2)
    cfg.set("walk_forward.max_folds", 5)
    cfg.set("walk_forward.n_init", 1)
    cfg.set("walk_forward.minimum_train_bars", 0)
    cfg.set("regime.min_observations", 10)
    return cfg


@pytest.fixture(scope="session")
def wf_result(features, wf_cfg: Config, ohlcv: pd.DataFrame):
    from src.walk_forward import run_walk_forward

    frame = features.frame.loc[:, features.hmm_columns]
    return run_walk_forward(
        frame, wf_cfg, ohlcv=ohlcv.reindex(frame.index),
        n_components=2, verbose=False,
    )


@pytest.fixture(scope="session")
def wf_preds(wf_result) -> pd.DataFrame:
    return wf_result.predictions
