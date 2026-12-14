"""Shared container for causal regime context used by expected-return models.

The container is defined by the trend-intelligence subsystem; this module
re-exports it so the expected-return engine depends on a stable local name
without duplicating the dataclass or its causality notes.
"""

from __future__ import annotations

from ..trend_intelligence.context import TrendRegimeContext as RegimeContext

__all__ = ["RegimeContext"]
