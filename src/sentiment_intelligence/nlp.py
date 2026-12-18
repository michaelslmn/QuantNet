"""NLP sentiment scoring with FinBERT/transformer support and safe fallback."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

POS_WORDS = ("bullish", "moon", "rally", "surge", "gain", "upside", "breakout", "adoption", "approve", "approval", "inflow", "strong", "record")
NEG_WORDS = ("bearish", "crash", "plunge", "drop", "fear", "panic", "selloff", "liquidation", "hack", "fraud", "lawsuit", "ban", "outflow", "weak", "risk")
MODEL_CACHE: Dict[Tuple[str, str], Any] = {}


def _lexicon(text: str) -> Dict[str, float]:
    t = (text or "").lower()
    pos = sum(t.count(w) for w in POS_WORDS)
    neg = sum(t.count(w) for w in NEG_WORDS)
    s = pos - neg
    if s > 0:
        probs = np.array([0.15, 0.15, 0.70])  # neg, neu, pos
    elif s < 0:
        probs = np.array([0.70, 0.15, 0.15])
    else:
        probs = np.array([0.15, 0.70, 0.15])
    return {"negative": float(probs[0]), "neutral": float(probs[1]), "positive": float(probs[2]), "model": "lexicon"}


def load_classifier(model_name: str, task: str = "sentiment"):
    key = (model_name, task)
    if key in MODEL_CACHE:
        return MODEL_CACHE[key]
    try:
        from transformers import pipeline  # type: ignore
        clf = pipeline("sentiment-analysis", model=model_name, truncation=True)
        MODEL_CACHE[key] = clf
        return clf
    except Exception:
        MODEL_CACHE[key] = None
        return None


def _map_label(label: str, model_name: str) -> str:
    l = label.lower()
    if model_name.startswith("ProsusAI/finbert"):
        return {"positive": "positive", "neutral": "neutral", "negative": "negative"}.get(l, "neutral")
    if "roberta" in model_name.lower():
        # cardiff labels: LABEL_0 negative, LABEL_1 neutral, LABEL_2 positive
        if "0" in l or "neg" in l:
            return "negative"
        if "2" in l or "pos" in l:
            return "positive"
        return "neutral"
    if "pos" in l:
        return "positive"
    if "neg" in l:
        return "negative"
    return "neutral"


def score_texts(texts: List[str], *, model_name: str, use_transformers: bool = True, batch_size: int = 16, max_chars: int = 512) -> pd.DataFrame:
    texts = [str(t or "")[:max_chars] for t in texts]
    clf = load_classifier(model_name) if use_transformers else None
    if clf is None:
        rows = [_lexicon(t) for t in texts]
        out = pd.DataFrame(rows)
        out["sentiment_score"] = out["positive"] - out["negative"]
        out["confidence"] = out[["negative", "neutral", "positive"]].max(axis=1)
        return out
    probs: List[Dict[str, float]] = []
    for i in range(0, len(texts), max(1, batch_size)):
        batch = texts[i:i + max(1, batch_size)]
        try:
            results = clf(batch)
        except Exception:
            results = [None] * len(batch)
        for r in results:
            if not isinstance(r, dict):
                probs.append(_lexicon(""))
                continue
            label = _map_label(str(r.get("label", "")), model_name)
            conf = float(r.get("score", 0.0))
            p = {"negative": 0.0, "neutral": 0.0, "positive": 0.0}
            p[label] = conf
            # share remainder evenly as uncertainty
            for k in p:
                if k != label:
                    p[k] = (1.0 - conf) / 2.0
            p["model"] = model_name
            probs.append(p)
    out = pd.DataFrame(probs)
    out["sentiment_score"] = out["positive"] - out["negative"]
    out["confidence"] = out[["negative", "neutral", "positive"]].max(axis=1)
    return out
