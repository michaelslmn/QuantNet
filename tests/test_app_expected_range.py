"""Headless UI tests for the EXPECTED PRICE RANGE section on Price & regimes.

The section is additive: these tests verify that the existing page still renders,
that every displayed number comes from the append-only ledger, and that an
unvalidated interval says so instead of claiming achieved coverage.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

streamlit = pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

from src.config import Config, load_config  # noqa: E402
from tests.conftest import make_ohlcv  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
PAGE = "Price & regimes"
ENV_VAR = "QUANTNET_EXPECTED_RANGE_DIR"


def _fixture_config() -> Config:
    cfg = Config(load_config().as_dict())
    for key, value in {
        "expected_range.enabled": True,
        "expected_range.data.min_history_bars": 200,
        "expected_range.models.quantile.enabled": False,
        "expected_range.models.volatility.enabled": True,
        "expected_range.walk_forward.initial_train_bars": 400,
        "expected_range.walk_forward.min_train_bars": 150,
        "expected_range.walk_forward.forecast_every_bars": 40,
        "expected_range.walk_forward.refit_every_bars": 250,
        "expected_range.walk_forward.max_origins": 4,
        "expected_range.calibration.min_samples": 2,
        "expected_range.evaluation.min_samples": 30,
    }.items():
        cfg.set(key, value)
    return cfg


@pytest.fixture(scope="module")
def app_data(tmp_path_factory) -> Path:
    frame = make_ohlcv(n=2600, seed=31)
    path = tmp_path_factory.mktemp("expected_range_app_data") / "candles.csv"
    frame.to_csv(path, index_label="timestamp")
    return path


@pytest.fixture(scope="module")
def populated_dir(tmp_path_factory) -> Path:
    from src.expected_range.config import settings_from_config
    from src.expected_range.walk_forward import run_walk_forward

    directory = tmp_path_factory.mktemp("expected_range_app_ledger")
    previous = os.environ.get(ENV_VAR)
    os.environ[ENV_VAR] = str(directory)
    try:
        cfg = _fixture_config()
        settings = settings_from_config(cfg)
        frame = make_ohlcv(n=1200, seed=33)
        result = run_walk_forward(
            frame,
            cfg=cfg,
            settings=settings,
            experiment_id="pytest-expected-range-app",
            write_ledger=True,
            write_artifacts=True,
            max_origins=4,
        )
        assert len(result.predictions) > 10
        assert len(result.outcomes) >= 10
    finally:
        if previous is None:
            os.environ.pop(ENV_VAR, None)
        else:
            os.environ[ENV_VAR] = previous
    return directory


@pytest.fixture()
def ledger_env(populated_dir):
    previous = os.environ.get(ENV_VAR)
    os.environ[ENV_VAR] = str(populated_dir)
    streamlit.cache_data.clear()
    streamlit.cache_resource.clear()
    try:
        yield populated_dir
    finally:
        if previous is None:
            os.environ.pop(ENV_VAR, None)
        else:
            os.environ[ENV_VAR] = previous


def _open_page(directory: Path, data_path: Path) -> AppTest:
    previous = os.environ.get(ENV_VAR)
    os.environ[ENV_VAR] = str(directory)
    streamlit.cache_data.clear()
    streamlit.cache_resource.clear()
    try:
        at = AppTest.from_file(str(APP), default_timeout=900).run()
        assert not at.exception, at.exception
        data_input = next(
            widget for widget in at.sidebar.text_input if "OHLCV" in widget.label
        )
        data_input.set_value(str(data_path)).run()
        assert not at.exception, at.exception
        at.sidebar.radio[0].set_value(PAGE).run()
        assert not at.exception, at.exception
    finally:
        if previous is None:
            os.environ.pop(ENV_VAR, None)
        else:
            os.environ[ENV_VAR] = previous
    return at


def _control(at: AppTest, collection: str, label: str):
    for widget in getattr(at, collection):
        if (widget.label or "") == label:
            return widget
    raise AssertionError(
        f"no {collection} labelled {label!r}; saw "
        f"{[w.label for w in getattr(at, collection)]}"
    )


def _labels(at: AppTest, collection: str) -> list[str]:
    return [str(item.label) for item in getattr(at, collection)]


def test_empty_ledger_is_reported_without_invented_metrics(tmp_path, app_data):
    at = _open_page(tmp_path / "empty_range", app_data)
    assert at.header[0].value == "Price and regimes"
    assert "EXPECTED PRICE RANGE" in [item.value for item in at.subheader]
    assert any("No expected price range forecast" in item.value for item in at.info)
    assert "Run expected price range" in [exp.label for exp in at.expander]
    assert "Current price" not in _labels(at, "metric")


def test_populated_ledger_renders_all_required_ledger_metrics(ledger_env, app_data):
    at = _open_page(ledger_env, app_data)
    assert "EXPECTED PRICE RANGE" in [item.value for item in at.subheader]
    labels = _labels(at, "metric")
    for expected in (
        "Current price",
        "Expected high",
        "Expected low",
        "Expected range",
        "Range width",
        "Confidence level",
        "Forecast horizon",
        "Interpretation",
        "Range expansion",
        "Range contraction",
        "Price position",
        "Regime adjustment",
        "PICP (joint)",
        "PICP upper / lower",
        "MPIW",
        "Coverage deviation",
    ):
        assert expected in labels, labels
    assert _control(at, "selectbox", "Forecast horizon").value == "6h"
    assert "24 candles / 6h" in [
        str(item.value) for item in at.metric if item.label == "Forecast horizon"
    ]


def test_values_match_the_ledger_and_unvalidated_status_is_explicit(
    ledger_env, app_data
):
    at = _open_page(ledger_env, app_data)
    predictions = pd.read_parquet(ledger_env / "predictions.parquet")
    row = (
        predictions.loc[predictions["horizon_label"] == "6h"]
        .sort_values("timestamp")
        .iloc[-1]
    )
    metrics = {item.label: str(item.value) for item in at.metric}
    assert metrics["Current price"] == f"${float(row['btc_price']):,.2f}"
    assert metrics["Expected high"] == f"${float(row['expected_high']):,.2f}"
    assert metrics["Expected low"] == f"${float(row['expected_low']):,.2f}"
    assert metrics["Confidence level"] == "80% target"
    assert any("not yet validated" in item.value.lower() for item in at.warning)
    captions = "\n".join(str(item.value) for item in at.caption)
    assert "provenance" not in captions.lower() or "research only" in captions.lower()
    assert "expected high-low interval" in captions.lower()
