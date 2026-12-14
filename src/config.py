"""
Configuration loading / merging / CLI override utilities.

The whole project is driven by a single nested YAML dictionary. This module
provides:

* :func:`load_config`      - read the YAML file and apply sane defaults
* :func:`deep_merge`       - recursive dict merge (used for CLI overrides)
* :func:`apply_overrides`  - turn ``--key.sub=value`` CLI pairs into nested dicts
* :class Config`           - dotted-path accessor with attribute access
* :func:`dump_config`      - persist the effective config next to the model
"""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Optional, Sequence

import yaml

# --------------------------------------------------------------------------------------
# Repo paths
# --------------------------------------------------------------------------------------
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"


# --------------------------------------------------------------------------------------
# Merge helpers
# --------------------------------------------------------------------------------------
def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``.

    Mappings are merged key-by-key; every other type (including lists) is replaced
    wholesale, which is the behaviour we want for e.g. ``candidate_states``.
    """
    out: Dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if key in out and isinstance(out[key], MutableMapping) and isinstance(value, Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _coerce_scalar(text: str) -> Any:
    """Coerce a CLI string into a python scalar (bool/int/float/null/list/str)."""
    lowered = text.strip().lower()
    if lowered in {"true", "yes", "on"}:
        return True
    if lowered in {"false", "no", "off"}:
        return False
    if lowered in {"null", "none", ""}:
        return None
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        pass
    # A bare comma list is not valid JSON, so it falls through to the raw string
    # above. For a list-valued key such as `hmm.candidate_states=4,5` that string
    # is then iterated character by character, so every candidate fails with
    # "'<' not supported between int and str". Coerce when *every* part is a
    # number; a path like `data.path=a,b.csv` keeps its commas.
    parts = [p.strip() for p in text.split(",")]
    if len(parts) > 1 and all(p and re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", p) for p in parts):
        return [float(p) if ("." in p or "e" in p.lower()) else int(p) for p in parts]
    return text


def apply_overrides(overrides: Optional[Iterable[str]]) -> Dict[str, Any]:
    """Convert ``["hmm.covariance_type=diag", "data.path=x.csv"]`` into a nested dict."""
    nested: Dict[str, Any] = {}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Malformed override {item!r}; expected key=value")
        key, _, raw = item.partition("=")
        key = key.strip()
        if not key:
            raise ValueError(f"Malformed override {item!r}; empty key")
        cursor: Dict[str, Any] = nested
        parts = key.split(".")
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
            if not isinstance(cursor, dict):  # pragma: no cover - user error path
                raise ValueError(f"Conflicting override path in {item!r}")
        cursor[parts[-1]] = _coerce_scalar(raw)
    return nested


# --------------------------------------------------------------------------------------
# Config object
# --------------------------------------------------------------------------------------
_MISSING = object()


class Config:
    """Read-only-ish view over the nested configuration dictionary."""

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Any]):
        self._data = copy.deepcopy(dict(data))

    # -- access ----------------------------------------------------------------
    def get(self, dotted: str, default: Any = None) -> Any:
        cursor: Any = self._data
        for part in dotted.split("."):
            if isinstance(cursor, Mapping) and part in cursor:
                cursor = cursor[part]
            else:
                return default
        return copy.deepcopy(cursor) if isinstance(cursor, (dict, list)) else cursor

    def require(self, dotted: str) -> Any:
        value = self.get(dotted, _MISSING)
        if value is _MISSING:
            raise KeyError(f"Missing required configuration key: {dotted!r}")
        return value

    def section(self, dotted: str) -> Dict[str, Any]:
        value = self.get(dotted, {})
        if not isinstance(value, dict):
            raise TypeError(f"Configuration key {dotted!r} is not a mapping")
        return value

    def set(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        cursor = self._data
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = value

    # -- dunder ----------------------------------------------------------------
    def __getitem__(self, dotted: str) -> Any:
        return self.require(dotted)

    def __contains__(self, dotted: str) -> bool:
        return self.get(dotted, _MISSING) is not _MISSING

    def as_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self._data)

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"Config(keys={sorted(self._data)})"


# --------------------------------------------------------------------------------------
# Load / save
# --------------------------------------------------------------------------------------
def _ensure_exists(path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p


def resolve_path(path: str | os.PathLike[str]) -> Path:
    """Resolve a (possibly relative) path against the project root."""
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def load_config(
    path: Optional[str | os.PathLike[str]] = None,
    overrides: Optional[Sequence[str]] = None,
) -> Config:
    """Load ``config/default.yaml`` (or ``path``) and apply CLI overrides."""
    cfg_path = _ensure_exists(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Configuration root must be a mapping, got {type(raw)!r}")

    data = deep_merge(raw, apply_overrides(overrides))
    return Config(data)


def dump_config(config: Config | Mapping[str, Any], path: str | os.PathLike[str]) -> Path:
    """Write the effective configuration to ``path`` (YAML)."""
    out = resolve_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = config.as_dict() if isinstance(config, Config) else dict(config)
    with open(out, "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, default_flow_style=False)
    return out
