"""
btc_hmm_regime
==============

Production-grade BTC/USDT market regime detection with Hidden Markov Models.

Design principles enforced throughout this package:

1. **No lookahead.** Every feature at bar ``T`` is a function of bars ``<= T`` only.
2. **Reproducibility.** ``SEED = 42`` is applied wherever the dependency supports it.
3. **Online / filtered detection.** The regime reported for bar ``T`` is always the
   *filtered* (forward-only) posterior. Smoothed posteriors are produced separately
   and are explicitly labelled as research-only.
4. **Semantics are inferred, never assumed.** HMM state indices are arbitrary; labels
   such as "Bull Trend" are derived from measured state statistics by transparent rules.
"""

from __future__ import annotations

__version__ = "1.0.0"

SEED = 42

__all__ = ["SEED", "__version__"]
