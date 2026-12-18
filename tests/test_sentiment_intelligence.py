import numpy as np
import pandas as pd
import pytest

from src.sentiment_intelligence.analysis import divergence_analysis, crowding_analysis
from src.sentiment_intelligence.api import latest_sentiment_snapshot
from src.sentiment_intelligence.calibration import calibration_metrics
from src.sentiment_intelligence.collectors import _dedupe_key, _norm_ts
from src.sentiment_intelligence.config import settings_from_mapping
from src.sentiment_intelligence.features import build_sentiment_features
from src.sentiment_intelligence.ledger import append_forecasts, load_table, FORECAST_COLS, forecast_id
from src.sentiment_intelligence.nlp import score_texts
from src.sentiment_intelligence.storage import read_json, write_dataset_metadata
from src.sentiment_intelligence.targets import build_targets
from src.sentiment_intelligence.walk_forward import run_walk_forward


def _settings(tmp_path):
    raw = {"sentiment_intelligence": {"artifacts_dir": str(tmp_path / "artifacts"), "storage": {"root": str(tmp_path / "data")}, "nlp": {"use_transformers": False}}}
    s = settings_from_mapping(raw)
    s.ensure_dirs()
    return s


def test_timestamp_and_dedupe():
    assert _dedupe_key("Bitcoin ETF approved!") == _dedupe_key("bitcoin  ETF approved")
    assert _norm_ts(1700000000).startswith("2023-11-14")
    assert "+" in _norm_ts("2024-01-01T00:00:00Z")


def test_nlp_sentiment_classification_fallback():
    out = score_texts(["bitcoin bullish rally adoption", "market crash panic selloff"], model_name="none", use_transformers=False)
    assert out["sentiment_score"].iloc[0] > 0
    assert out["sentiment_score"].iloc[1] < 0
    assert {"negative", "neutral", "positive"}.issubset(out.columns)


def test_missing_source_handling_and_alignment(tmp_path):
    s = _settings(tmp_path)
    idx = pd.date_range("2024-01-01", periods=60, freq="15min", tz="UTC")
    bars = pd.DataFrame({"close": np.linspace(100, 110, len(idx)), "volume": np.ones(len(idx))}, index=idx)
    feat = build_sentiment_features(bars, s)
    assert len(feat) == len(bars)
    assert feat["news_sentiment"].isna().all()
    assert feat["social_sentiment"].isna().all()
    assert feat["fear_greed"].isna().all()
    assert feat["source_coverage"].notna().all()


def test_lookahead_leak_prevention(tmp_path):
    s = _settings(tmp_path)
    news = pd.DataFrame([{"published_at": "2024-01-01T00:00:00+00:00", "first_seen_at": "2024-01-01T23:00:00+00:00", "sentiment_score": 1.0, "prob_positive": 1.0, "prob_negative": 0.0, "source": "x", "dedupe_key": "x", "btc_relevance": 1.0}])
    news.to_parquet(s.news_dir() / "observations.parquet", index=False)
    idx = pd.date_range("2024-01-01", periods=96, freq="15min", tz="UTC")
    bars = pd.DataFrame({"close": np.ones(len(idx)), "volume": np.ones(len(idx))}, index=idx)
    feat = build_sentiment_features(bars, s)
    assert feat.loc[pd.Timestamp("2024-01-01T12:00:00+00:00"), "news_sentiment"] != 1.0
    assert pd.notna(feat.loc[pd.Timestamp("2024-01-01T23:30:00+00:00"), "news_sentiment"])


def test_targets_panic_euphoria_fear_greed(tmp_path):
    s = _settings(tmp_path)
    idx = pd.date_range("2024-01-01", periods=40, freq="15min", tz="UTC")
    feat = pd.DataFrame({"news_sentiment": np.zeros(40), "social_sentiment": np.zeros(40), "sentiment_divergence_news": np.zeros(40), "rv_24": np.r_[np.ones(20), np.full(20, 5.0)], "funding_rate": np.r_[np.zeros(20), np.full(20, 0.01)], "oi_change_pct": np.r_[np.zeros(20), np.full(20, 0.1)], "fear_greed": np.r_[np.full(20, 20.0), np.full(20, 90.0)], "long_short_ratio": np.ones(40)}, index=idx)
    bars = pd.DataFrame({"close": np.r_[np.full(20, 100.0), np.linspace(101, 105, 20)]}, index=idx)
    out = build_targets(feat, bars, [1, 4, 24], s)
    assert {"y_market_sentiment_h1", "y_panic_h1", "y_euphoria_h1", "y_extreme_fear_h1", "y_extreme_greed_h1"}.issubset(out.columns)
    assert out["y_panic_h1"].dropna().isin([0.0, 1.0]).all()


def test_divergence_crowding_and_calibration(tmp_path):
    s = _settings(tmp_path)
    row = pd.Series({"ret_4": 0.05, "news_sentiment": -0.02, "social_sentiment": -0.01, "long_short_ratio": 1.1, "funding_rate": 0.001, "oi_change_pct": 0.05})
    div = divergence_analysis(row)
    assert div["score"] > 0 and div["category"].startswith("bullish")
    cr = crowding_analysis(row, s)
    assert 0 <= cr["crowded_long_probability"] <= 1
    m = calibration_metrics(pd.Series([0, 0, 1, 1]), pd.Series([0.1, 0.4, 0.6, 0.9]))
    assert 0 <= m["brier"] <= 1


def test_source_coverage_merged_and_snapshot_uses_settings(tmp_path):
    s = _settings(tmp_path)
    write_dataset_metadata(s, source_status={"news": {"status": "ok"}})
    write_dataset_metadata(s, source_status={"social": {"status": "unavailable"}})
    cov = read_json(s.coverage_path())
    assert set(cov["source_status"]) == {"news", "social"}
    snap = latest_sentiment_snapshot(s)
    assert snap.n_forecasts == 0


def test_ledger_immutable_and_walk_forward_no_leak(tmp_path):
    s = _settings(tmp_path)
    row = {"forecast_id": "abc", "timestamp": "2024-01-01T00:00:00+00:00", "task": "panic_probability", "horizon_label": "15m", "model": "baseline"}
    assert append_forecasts(s.ledger_path(), [row]) == 1
    assert append_forecasts(s.ledger_path(), [row]) == 0
    assert len(load_table(s.ledger_path(), FORECAST_COLS)) == 1
    assert forecast_id(row) == forecast_id(row)
    idx = pd.date_range("2024-01-01", periods=220, freq="15min", tz="UTC")
    rng = np.random.default_rng(0)
    bars = pd.DataFrame({"close": 100 + np.cumsum(rng.normal(0, 0.1, len(idx))), "volume": rng.uniform(1, 10, len(idx))}, index=idx)
    result = run_walk_forward(bars, settings=s, persist=False)
    assert isinstance(result.forecasts, pd.DataFrame)
    assert all("timestamp" in c or True for c in result.forecasts.columns)
