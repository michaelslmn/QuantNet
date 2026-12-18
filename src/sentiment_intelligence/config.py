"""Configuration for Market Sentiment & Behavioural Intelligence."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from ..config import Config, load_config


class SentimentConfigError(ValueError):
    """Invalid sentiment_intelligence config."""


@dataclass(frozen=True)
class Horizon:
    label: str
    bars: int  # 15m bars


DEFAULT_HORIZONS: Tuple[Horizon, ...] = (
    Horizon("15m", 1),
    Horizon("1h", 4),
    Horizon("6h", 24),
)

TASKS: Tuple[str, ...] = (
    "market_sentiment",      # bullish/bearish/neutral
    "fear_greed",            # index value regression + extreme probs
    "news_sentiment",        # future aggregate news sentiment
    "social_sentiment",      # future crowd sentiment
    "sentiment_divergence",  # divergence/reversal risk
    "crowd_positioning",     # crowded long/short
    "panic_probability",     # panic event
    "euphoria_probability",  # euphoria event
)

MODEL_ORDER: Tuple[str, ...] = ("baseline", "logistic", "ridge", "random_forest", "lightgbm")


@dataclass
class SentimentIntelligenceSettings:
    enabled: bool
    symbol: str
    timeframe: str
    bar_minutes: int
    primary_horizon: str
    horizons: Tuple[Horizon, ...]
    collectors: Dict[str, Any]
    nlp: Dict[str, Any]
    features: Dict[str, Any]
    targets: Dict[str, Any]
    score: Dict[str, Any]
    models: Dict[str, Dict[str, Any]]
    enabled_models: Tuple[str, ...]
    walk_forward: Dict[str, Any]
    evaluation: Dict[str, Any]
    storage: Dict[str, Any]
    runtime: Dict[str, Any]
    artifacts_dir: Path
    ledger_file: str
    outcomes_file: str
    experiments_subdir: str
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def horizon_bars(self) -> Dict[str, int]:
        return {h.label: h.bars for h in self.horizons}

    @property
    def horizon_labels(self) -> Tuple[str, ...]:
        return tuple(h.label for h in self.horizons)

    def storage_root(self) -> Path:
        root = Path(self.storage.get("root", "data/sentiment"))
        if not root.is_absolute():
            root = (Path.cwd() / root).resolve()
        return root

    def news_dir(self) -> Path:
        return self.storage_root() / str(self.storage.get("news_dir", "news"))
    def social_dir(self) -> Path:
        return self.storage_root() / str(self.storage.get("social_dir", "social"))
    def fear_greed_dir(self) -> Path:
        return self.storage_root() / str(self.storage.get("fear_greed_dir", "fear_greed"))
    def derivatives_dir(self) -> Path:
        return self.storage_root() / str(self.storage.get("derivatives_dir", "derivatives"))
    def features_dir(self) -> Path:
        return self.storage_root() / str(self.storage.get("features_dir", "features"))
    def metadata_path(self) -> Path:
        return self.storage_root() / str(self.storage.get("metadata_file", "metadata.json"))
    def coverage_path(self) -> Path:
        return self.storage_root() / str(self.storage.get("coverage_file", "coverage.json"))

    def ledger_path(self) -> Path:
        return self.artifacts_dir / self.ledger_file
    def outcomes_path(self) -> Path:
        return self.artifacts_dir / self.outcomes_file
    def experiments_dir(self) -> Path:
        return self.artifacts_dir / self.experiments_subdir

    def ensure_dirs(self) -> None:
        for p in [self.storage_root(), self.news_dir(), self.social_dir(), self.fear_greed_dir(), self.derivatives_dir(), self.features_dir(), self.artifacts_dir, self.experiments_dir()]:
            p.mkdir(parents=True, exist_ok=True)

    def config_hash(self) -> str:
        payload = {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "bar_minutes": self.bar_minutes,
            "primary_horizon": self.primary_horizon,
            "horizons": self.horizon_bars,
            "collectors": self.collectors,
            "nlp": {k: v for k, v in self.nlp.items() if k not in ("api_keys",)},
            "features": self.features,
            "targets": self.targets,
            "score": self.score,
            "models": {k: self.models.get(k, {}) for k in self.enabled_models},
            "walk_forward": self.walk_forward,
            "evaluation": self.evaluation,
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _mapping(value: Any, name: str) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise SentimentConfigError(f"sentiment_intelligence.{name} must be a mapping")
    return dict(value)


def _as_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not float(value).is_integer():
        raise SentimentConfigError(f"sentiment_intelligence.{name} must be an integer")
    out = int(value)
    if minimum is not None and out < minimum:
        raise SentimentConfigError(f"sentiment_intelligence.{name} must be >= {minimum}")
    return out


def _as_float(value: Any, name: str, *, minimum: float | None = None, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SentimentConfigError(f"sentiment_intelligence.{name} must be numeric")
    out = float(value)
    if minimum is not None and out < minimum:
        raise SentimentConfigError(f"sentiment_intelligence.{name} must be >= {minimum}")
    if maximum is not None and out > maximum:
        raise SentimentConfigError(f"sentiment_intelligence.{name} must be <= {maximum}")
    return out


def _as_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "1", "yes", "false", "0", "no"}:
        return value.strip().lower() in {"true", "1", "yes"}
    raise SentimentConfigError(f"sentiment_intelligence.{name} must be boolean")


def _parse_horizons(raw: Any) -> Tuple[Horizon, ...]:
    if raw is None:
        return DEFAULT_HORIZONS
    if not isinstance(raw, Mapping) or not raw:
        raise SentimentConfigError("sentiment_intelligence.horizons must be a non-empty mapping")
    out = []
    seen = set()
    for label, bars in raw.items():
        lbl = str(label).strip()
        b = _as_int(bars, f"horizons.{lbl}", minimum=1)
        if lbl in seen:
            raise SentimentConfigError(f"duplicate horizon label {lbl!r}")
        seen.add(lbl)
        out.append(Horizon(lbl, b))
    return tuple(out)


def settings_from_mapping(raw: Mapping[str, Any], *, base_dir: Path | None = None) -> SentimentIntelligenceSettings:
    if "sentiment_intelligence" in raw and isinstance(raw.get("sentiment_intelligence"), Mapping):
        root = _mapping(raw.get("sentiment_intelligence"), "sentiment_intelligence")
    else:
        root = _mapping(raw, "sentiment_intelligence")
    enabled = _as_bool(root.get("enabled", True), "enabled")
    symbol = str(root.get("symbol", "BTCUSDT")).upper()
    timeframe = str(root.get("timeframe", "15m"))
    bar_minutes = _as_int(root.get("bar_minutes", 15), "bar_minutes", minimum=1)
    horizons = _parse_horizons(root.get("horizons"))
    primary = str(root.get("primary_horizon", "6h"))
    if primary not in {h.label for h in horizons}:
        raise SentimentConfigError("primary_horizon must exist in horizons")

    collectors = _mapping(root.get("collectors"), "collectors")
    collectors.setdefault("news", {"enabled": True, "sources": {
        "cryptopanic": {"enabled": False, "base_url": "https://cryptopanic.com/api/v1/posts/", "auth_token_env": "CRYPTOPANIC_API_TOKEN"},
        "coindesk_rss": {"enabled": True, "url": "https://www.coindesk.com/arc/outboundfeeds/rss/"},
        "cointelegraph_rss": {"enabled": True, "url": "https://cointelegraph.com/rss"},
    }})
    collectors.setdefault("social", {"enabled": True, "sources": {
        "reddit": {"enabled": True, "mode": "public_json", "subs": ["Bitcoin", "CryptoCurrency", "btc"], "base_url": "https://www.reddit.com"},
        "x": {"enabled": False, "bearer_token_env": "X_BEARER_TOKEN", "query": "bitcoin OR btc"},
    }})
    collectors.setdefault("fear_greed", {"enabled": True, "base_url": "https://api.alternative.me/fng/", "limit": 0})
    collectors.setdefault("derivatives", {"enabled": True, "rest_base_url": "https://fapi.binance.com", "proxy_url_template": "", "symbol": symbol})
    collectors.setdefault("stale_after_s", {"news": 3600, "social": 1800, "fear_greed": 43200, "derivatives": 900})

    nlp = _mapping(root.get("nlp"), "nlp")
    nlp.setdefault("news_model", "ProsusAI/finbert")
    nlp.setdefault("social_model", "cardiffnlp/twitter-roberta-base-sentiment-latest")
    nlp.setdefault("use_transformers", True)
    nlp.setdefault("max_text_chars", 512)
    nlp.setdefault("batch_size", 16)

    features = _mapping(root.get("features"), "features")
    features.setdefault("lookback_hours", [1, 6, 24, 72])
    features.setdefault("dedupe_window_hours", 72)
    features.setdefault("min_source_coverage", 0.0)
    features.setdefault("freshness_half_life_hours", 6.0)

    targets = _mapping(root.get("targets"), "targets")
    targets.setdefault("panic_return_threshold", -0.01)
    targets.setdefault("panic_vol_zscore_threshold", 2.0)
    targets.setdefault("euphoria_return_threshold", 0.01)
    targets.setdefault("euphoria_funding_zscore_threshold", 1.5)
    targets.setdefault("extreme_fear_threshold", 25)
    targets.setdefault("extreme_greed_threshold", 75)
    targets.setdefault("crowded_funding_zscore", 1.5)
    targets.setdefault("crowded_oi_change_pct", 0.03)

    score = _mapping(root.get("score"), "score")
    score.setdefault("weights", {"news": 0.30, "social": 0.20, "fear_greed": 0.20, "derivatives": 0.15, "price_action": 0.15})

    models = _mapping(root.get("models"), "models")
    for name in ["baseline", "logistic", "ridge", "random_forest", "lightgbm"]:
        models.setdefault(name, {"enabled": True})
    models.setdefault("lstm", {"enabled": False})
    models.setdefault("gru", {"enabled": False})

    enabled_models = tuple(m for m in MODEL_ORDER if bool(models.get(m, {}).get("enabled", False)))
    if not enabled_models:
        enabled_models = ("baseline",)

    walk_forward = _mapping(root.get("walk_forward"), "walk_forward")
    walk_forward.setdefault("initial_train_rows", 500)
    walk_forward.setdefault("min_train_rows", 200)
    walk_forward.setdefault("train_window", "expanding")
    walk_forward.setdefault("max_train_rows", None)
    walk_forward.setdefault("forecast_every_rows", 4)
    walk_forward.setdefault("refit_every_rows", 16)
    walk_forward.setdefault("max_origins", 200)
    walk_forward.setdefault("embargo_rows", None)

    evaluation = _mapping(root.get("evaluation"), "evaluation")
    evaluation.setdefault("min_samples", 30)

    storage = _mapping(root.get("storage"), "storage")
    storage.setdefault("root", "data/sentiment")
    storage.setdefault("news_dir", "news")
    storage.setdefault("social_dir", "social")
    storage.setdefault("fear_greed_dir", "fear_greed")
    storage.setdefault("derivatives_dir", "derivatives")
    storage.setdefault("features_dir", "features")
    storage.setdefault("metadata_file", "metadata.json")
    storage.setdefault("coverage_file", "coverage.json")

    runtime = _mapping(root.get("runtime"), "runtime")
    runtime.setdefault("on_model_failure", "continue")

    base = base_dir or Path.cwd()
    artifacts_dir_raw = str(root.get("artifacts_dir", "outputs/sentiment_intelligence"))
    artifacts_dir = Path(artifacts_dir_raw)
    if not artifacts_dir.is_absolute():
        artifacts_dir = (base / artifacts_dir).resolve()

    return SentimentIntelligenceSettings(
        enabled=enabled,
        symbol=symbol,
        timeframe=timeframe,
        bar_minutes=bar_minutes,
        primary_horizon=primary,
        horizons=horizons,
        collectors=collectors,
        nlp=nlp,
        features=features,
        targets=targets,
        score=score,
        models={k: dict(v) if isinstance(v, Mapping) else {"enabled": bool(v)} for k, v in models.items()},
        enabled_models=enabled_models,
        walk_forward=walk_forward,
        evaluation=evaluation,
        storage=storage,
        runtime=runtime,
        artifacts_dir=artifacts_dir,
        ledger_file=str(root.get("ledger_file", "forecasts.parquet")),
        outcomes_file=str(root.get("outcomes_file", "outcomes.parquet")),
        experiments_subdir=str(root.get("experiments_subdir", "experiments")),
        raw=dict(root),
    )


def settings_from_config(cfg: Config | None = None) -> SentimentIntelligenceSettings:
    cfg = cfg or load_config()
    try:
        sent = cfg.get("sentiment_intelligence", {})
    except Exception:
        raw = getattr(cfg, "raw", None)
        sent = raw.get("sentiment_intelligence", {}) if isinstance(raw, Mapping) else {}
    if not isinstance(sent, Mapping):
        sent = {}
    return settings_from_mapping({"sentiment_intelligence": sent})
