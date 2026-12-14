"""
Matplotlib figures used by ``train.py`` and re-usable from notebooks.

Every function returns ``(figure, axes)`` and optionally writes to disk. Colours come
from the configurable ``colors`` section so Bull is green, Bear is red, Sideways is
grey and High Volatility is orange by default.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")  # headless: train.py and Streamlit both render off-screen

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from .config import Config, resolve_path

#: Fallback palette used when the config is unavailable.
DEFAULT_COLORS: Dict[str, str] = {
    "BULL": "#00A65A",
    "BEAR": "#D7263D",
    "SIDEWAYS": "#8A8F98",
    "HIGH_VOL": "#F39C12",
    "LOW_VOL": "#2E86C1",
    "default": "#4B5563",
}

RESEARCH_WATERMARK = "SMOOTHED - RESEARCH ONLY"
LIVE_WATERMARK = "FILTERED - LIVE SAFE"


def load_colors(cfg: Optional[Config] = None) -> Dict[str, str]:
    if cfg is None:
        return dict(DEFAULT_COLORS)
    section = cfg.get("colors", {}) or {}
    merged = dict(DEFAULT_COLORS)
    merged.update({str(k).upper(): str(v) for k, v in section.items()})
    return merged


def regime_color_map(
    labels: Mapping[int, str],
    keys: Optional[Mapping[int, str]] = None,
    colors: Optional[Mapping[str, str]] = None,
) -> Dict[int, str]:
    """Map each state index to a colour via its regime key."""
    palette = dict(colors or DEFAULT_COLORS)
    out: Dict[int, str] = {}
    for state, label in labels.items():
        key = (keys or {}).get(state)
        if key is None:
            key = next((k for k in palette if k.lower() in str(label).lower()), None)
        out[int(state)] = palette.get(str(key).upper() if key else "default",
                                      palette.get("default", DEFAULT_COLORS["default"]))
    return out


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 140,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _save(fig: plt.Figure, path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    target = resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target)
    plt.close(fig)
    return str(target)


def _shade_regimes(ax: plt.Axes, index: pd.DatetimeIndex, states: np.ndarray,
                   color_map: Mapping[int, str], alpha: float = 0.16) -> None:
    """Translucent background bands, one per contiguous regime spell."""
    if len(states) == 0 or len(index) != len(states):
        return
    start = 0
    for i in range(1, len(states) + 1):
        if i == len(states) or states[i] != states[start]:
            state = int(states[start])
            ax.axvspan(index[start], index[min(i, len(index) - 1)],
                       color=color_map.get(state, DEFAULT_COLORS["default"]),
                       alpha=alpha, linewidth=0, zorder=0)
            start = i


# ======================================================================================
def plot_price_with_regimes(
    close: pd.Series,
    states: np.ndarray,
    *,
    labels: Optional[Mapping[int, str]] = None,
    keys: Optional[Mapping[int, str]] = None,
    colors: Optional[Mapping[str, str]] = None,
    title: str = "BTC/USDT with detected regimes",
    subtitle: str = "",
    show_shaded_price: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    apply_style()
    palette = colors or DEFAULT_COLORS
    cmap = regime_color_map(labels or {}, keys, palette)

    common = close.index.intersection(pd.DatetimeIndex(states_index(states, close)))
    fig, ax = plt.subplots(figsize=(15, 5.5))

    series = close.astype("float64")
    if show_shaded_price:
        _shade_regimes(ax, series.index, states, cmap)
    ax.plot(series.index, series.to_numpy(), color="#111827", linewidth=0.9, zorder=3)

    handles = [Patch(facecolor=cmap.get(s, DEFAULT_COLORS["default"]),
                     label=f"{labels.get(s, f'State {s}')}")
               for s in sorted(set(int(x) for x in np.asarray(states).ravel()))]
    if handles:
        ax.legend(handles=handles, loc="upper left", ncols=min(4, len(handles)), fontsize=8)

    ax.set_title(title + (f"\n{subtitle}" if subtitle else ""), loc="left")
    ax.set_ylabel("USDT")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    _save(fig, save_path)
    return fig


def states_index(states: np.ndarray, close: pd.Series) -> pd.DatetimeIndex:
    """Placeholder index; the caller normally passes an aligned series."""
    return close.index[: len(states)]


def _state_for_column(col: Any, labels: Optional[Mapping[int, str]] = None) -> Optional[int]:
    """Recover the state index a probability column belongs to.

    Columns arrive either as ``p_state_3`` or already renamed to a human label such as
    ``"Bull Trend"``. Parsing the trailing integer only works for the former, so fall
    back to a reverse lookup on the label; return ``None`` when the column cannot be
    attributed to a state (it then gets the neutral default colour).
    """
    if isinstance(col, (int, np.integer)) and not isinstance(col, bool):
        return int(col)
    if isinstance(col, str):
        tail = col.rsplit("_", 1)[-1]
        if tail.lstrip("-").isdigit():
            return int(tail)
        if labels:
            for state, label in labels.items():
                if str(label) == col:
                    return int(state)
    return None


def plot_regime_probabilities(
    index: pd.DatetimeIndex,
    probabilities: pd.DataFrame,
    *,
    labels: Optional[Mapping[int, str]] = None,
    keys: Optional[Mapping[int, str]] = None,
    colors: Optional[Mapping[str, str]] = None,
    title: str = "Regime posteriors",
    watermark: str = LIVE_WATERMARK,
    save_path: Optional[str] = None,
) -> plt.Figure:
    apply_style()
    palette = colors or DEFAULT_COLORS
    cmap = regime_color_map(labels or {}, keys, palette)
    fig, axes = plt.subplots(len(probabilities.columns), 1, figsize=(15, 2.0 * len(probabilities.columns)),
                             sharex=True, squeeze=False)
    for ax, col in zip(axes[:, 0], probabilities.columns):
        state = _state_for_column(col, labels)
        color = (cmap.get(state, DEFAULT_COLORS["default"])
                 if state is not None else DEFAULT_COLORS["default"])
        label = (labels or {}).get(state, str(col)) if state is not None else str(col)
        values = pd.to_numeric(probabilities[col], errors="coerce").to_numpy(dtype="float64")
        ax.fill_between(index, 0, values, color=color, alpha=0.30, linewidth=0)
        ax.plot(index, values, color=color, linewidth=1.1)
        ax.set_ylim(0, 1.02)
        ax.set_ylabel(label.split(" ")[0][:9], rotation=0, ha="right", va="center", fontsize=8)
        ax.text(0.995, 0.92, f"{label}", transform=ax.transAxes, ha="right", va="top",
                fontsize=8, color=color, fontweight="bold")
    axes[-1, 0].set_title(f"{title}  [{watermark}]", loc="left")
    axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    _save(fig, save_path)
    return fig


def plot_transition_matrix(
    matrix: pd.DataFrame,
    *,
    title: str = "Regime transition matrix  P(next | current)",
    save_path: Optional[str] = None,
    annotate: bool = True,
) -> plt.Figure:
    apply_style()
    values = matrix.to_numpy(dtype="float64")
    fig, ax = plt.subplots(figsize=(1.05 * len(matrix) + 3.2, 1.05 * len(matrix) + 2.4))
    im = ax.imshow(np.ma.masked_invalid(values), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_yticks(range(len(matrix.index)))
    ax.set_xticklabels([str(c)[:22] for c in matrix.columns], rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels([str(i)[:22] for i in matrix.index], fontsize=8)
    if annotate:
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                v = values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if v > 0.55 else "#111827")
    ax.set_xlabel("next state")
    ax.set_ylabel("current state")
    ax.set_title(title, loc="left")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="probability")
    _save(fig, save_path)
    return fig


def plot_duration_distribution(
    durations: pd.DataFrame,
    *,
    labels: Optional[Mapping[int, str]] = None,
    keys: Optional[Mapping[int, str]] = None,
    colors: Optional[Mapping[str, str]] = None,
    max_bars: int = 400,
    save_path: Optional[str] = None,
) -> plt.Figure:
    apply_style()
    palette = colors or DEFAULT_COLORS
    cmap = regime_color_map(labels or {}, keys, palette)
    regimes = list(dict.fromkeys(durations["regime"].tolist()))
    fig, ax = plt.subplots(figsize=(12, 5))
    rows = len(regimes)
    cols = 1 if rows <= 3 else 2
    grid = (rows + cols - 1) // cols
    fig.set_size_inches(6.5 * cols, 2.9 * grid)
    axes = fig.subplots(grid, cols, squeeze=False).ravel()

    for ax, regime in zip(axes, regimes):
        subset = durations.loc[durations["regime"] == regime, "duration_bars"].astype(float)
        subset = subset[subset <= max_bars]
        if subset.empty:
            ax.text(0.5, 0.5, "no spells", ha="center", va="center", transform=ax.transAxes)
            continue
        state = int(durations.loc[durations["regime"] == regime, "state"].iloc[0])
        color = cmap.get(state, DEFAULT_COLORS["default"])
        ax.hist(subset, bins=min(50, max(5, int(subset.nunique()))), color=color,
                alpha=0.85, edgecolor="white", linewidth=0.4)
        mean = subset.mean()
        ax.axvline(mean, color="#111827", linestyle="--", linewidth=1.2,
                   label=f"mean = {mean:.1f} bars ({mean * 0.25:.1f} h)")
        ax.axvline(subset.median(), color="#111827", linestyle=":", linewidth=1.2,
                   label=f"median = {subset.median():.0f} bars")
        ax.set_title(f"{regime}  (n={len(subset):,} spells)", loc="left", color=color)
        ax.set_xlabel("spell length (15m bars)")
        ax.set_ylabel("count")
        ax.legend(fontsize=7)
    for ax in axes[len(regimes):]:
        ax.axis("off")
    fig.suptitle("Regime duration distribution", x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, save_path)
    return fig


def plot_model_comparison(
    table: pd.DataFrame,
    *,
    save_path: Optional[str] = None,
) -> plt.Figure:
    apply_style()
    table = table.dropna(subset=["bic"]).sort_values("n_components")
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    ks = table["n_components"].to_numpy(dtype=float)

    for ax, column, title in (
        (axes[0], "bic", "BIC (lower = better parsimony)"),
        (axes[1], "aic", "AIC (lower = better fit)"),
        (axes[2], "min_occupancy", "Minimum state occupancy"),
        (axes[3], "min_avg_duration", "Shortest average state duration (bars)"),
    ):
        values = pd.to_numeric(table[column], errors="coerce").to_numpy(dtype=float)
        colors = ["#D7263D" if not np.isfinite(v) else "#2E86C1" for v in values]
        bars = ax.bar(ks, values, color=colors, width=0.6)
        for rect, v in zip(bars, values):
            if np.isfinite(v):
                ax.annotate(f"{v:,.3g}", (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                            ha="center", va="bottom", fontsize=8)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xticks(ks)
        ax.set_xlabel("number of states")
        if column == "min_occupancy":
            ax.axhline(0.02, color="#8A8F98", linestyle="--", linewidth=1)
            ax.set_ylim(0, max(0.05, np.nanmax(values) * 1.2) if np.isfinite(values).any() else 0.05)
        if column == "min_avg_duration":
            ax.axhline(4, color="#8A8F98", linestyle="--", linewidth=1)
    axes[0].invert_yaxis() if False else None
    fig.suptitle("HMM state-count comparison  (all candidates, no cherry-picking)",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, save_path)
    return fig


def plot_walk_forward(
    predictions: pd.DataFrame,
    *,
    colors: Optional[Mapping[str, str]] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    apply_style()
    palette = colors or DEFAULT_COLORS
    key_to_color = {k: v for k, v in palette.items() if k != "default"}
    states = predictions["filtered_state"].to_numpy(dtype="int64")
    keys = predictions["regime_key"].tolist() if "regime_key" in predictions else ["SIDEWAYS"] * len(states)
    # Key the colour map by STATE ID, not by enumeration order: _shade_regimes looks
    # colours up with the state id, so an enumerate() key would mis-colour every band.
    state_labels, state_keys = {}, {}
    for state, key in zip(states, keys):
        if int(state) not in state_keys:
            state_keys[int(state)] = str(key)
            if "regime_label" in predictions:
                match = predictions.loc[predictions["filtered_state"] == state, "regime_label"]
                if not match.empty:
                    state_labels[int(state)] = str(match.iloc[0])
    cmap = regime_color_map(state_labels, state_keys, palette)

    index = pd.DatetimeIndex(predictions["timestamp"])
    fig, axes = plt.subplots(2, 1, figsize=(15, 7), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    ax_price, ax_state = axes

    if "close" in predictions.columns:
        ax_price.plot(index, predictions["close"].to_numpy(dtype="float64"),
                     color="#111827", linewidth=0.9, zorder=3)
    _shade_regimes(ax_price, index, states, cmap)
    close_values = predictions["close"].to_numpy(dtype="float64") if "close" in predictions else None
    if close_values is not None:
        for label, color in dict.fromkeys(zip(keys, [cmap.get(int(s), DEFAULT_COLORS["default"])
                                                     for s in states])).items():
            mask = np.array([k == label for k in keys], dtype=bool)
            if not mask.any():
                continue
            # Mark the transition points themselves; interpolating onto a regular grid
            # would invent prices for bars that do not exist.
            ax_price.plot(index[mask], close_values[mask], linestyle="none", marker="o",
                          markersize=3, color=color, label=str(label))
    handles, lbls = ax_price.get_legend_handles_labels()
    if handles:
        ax_price.legend(handles, lbls, loc="upper left", ncols=4, fontsize=8)
    ax_price.set_ylabel("USDT")
    ax_price.set_title("Walk-forward out-of-sample regimes  [FILTERED - LIVE SAFE]", loc="left")

    step = max(1, len(index) // 4000)
    ax_state.step(index, states[::step], where="mid", color="#2E86C1", linewidth=0.8)
    ax_state.set_yticks(sorted(set(int(s) for s in states)))
    ax_state.set_yticklabels([
        predictions.loc[predictions["filtered_state"] == s, "regime_label"].iloc[0][:26]
        if (predictions["filtered_state"] == s).any() else str(s)
        for s in sorted(set(int(s) for s in states))
    ], fontsize=7)
    ax_state.set_ylabel("regime")
    if "confidence" in predictions.columns:
        twin = ax_state.twinx()
        twin.plot(index, predictions["confidence"].to_numpy(dtype="float64"),
                  color="#8A8F98", linewidth=0.6, alpha=0.7)
        twin.set_ylabel("confidence", fontsize=8)
        twin.grid(False)
    if "retrained" in predictions.columns:
        rets = index[predictions["retrained"].to_numpy(dtype=bool)]
        for ts in rets:
            ax_state.axvline(ts, color="#F39C12", linewidth=0.5, alpha=0.6)
    ax_state.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    _save(fig, save_path)
    return fig


def plot_state_profiles(
    stats: pd.DataFrame,
    *,
    colors: Optional[Mapping[str, str]] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Small-multiples bar chart of the per-state statistics behind each label."""
    apply_style()
    palette = colors or DEFAULT_COLORS
    cmap = regime_color_map(
        {int(r["state"]): str(r["label"]) for _, r in stats.iterrows()},
        {int(r["state"]): str(r["regime_key"]) for _, r in stats.iterrows()},
        palette,
    )
    metrics = [
        ("mean_return", "mean 15m return", True),
        ("annualized_vol", "annualized vol", False),
        ("adx", "ADX", False),
        ("rsi", "RSI", False),
        ("trend_slope", "EMA20 slope", True),
        ("close_position_in_range", "close pos in range", False),
        ("avg_duration", "avg duration (bars)", False),
        ("pct_obs", "share of bars", False),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(17, 6.4))
    for ax, (col, title, signed) in zip(axes.ravel(), metrics):
        if col not in stats.columns:
            ax.axis("off")
            continue
        values = pd.to_numeric(stats[col], errors="coerce").to_numpy(dtype="float64")
        bar_colors = [cmap.get(int(r["state"]), DEFAULT_COLORS["default"])
                      for _, r in stats.iterrows()]
        bars = ax.bar(range(len(values)), values, color=bar_colors, width=0.68)
        if signed:
            ax.axhline(0, color="#111827", linewidth=0.8)
        for rect, v in zip(bars, values):
            if np.isfinite(v):
                ax.annotate(f"{v:,.3g}", (rect.get_x() + rect.get_width() / 2, v),
                            ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels([f"S{int(s)}" for s in stats["state"]], fontsize=8)
        ax.set_title(title, loc="left", fontsize=10)
    fig.suptitle("Discovered state profiles (measured statistics, not assumed labels)",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, save_path)
    return fig


def plot_dq_report_text(report_text: str, save_path: Optional[str] = None) -> Optional[plt.Figure]:
    """Render the DQ report as an image so it can be embedded in a dashboard."""
    apply_style()
    fig = plt.figure(figsize=(11, 12))
    fig.text(0.02, 0.97, report_text, family="monospace", fontsize=7.5, va="top")
    return _save(fig, save_path)


# ======================================================================================
# Walk-forward validation figures
# ======================================================================================
def _semantic_color(regime: str, palette: Mapping[str, str]) -> str:
    """Colour a *semantic* regime name (BULL / LOW_VOL / ...) from the palette."""
    key = str(regime).upper()
    for candidate, color in palette.items():
        if candidate != "default" and candidate in key:
            return color
    return palette.get("default", DEFAULT_COLORS["default"])


def _semantic_palette(regimes: Sequence[str], palette: Mapping[str, str]) -> Dict[str, str]:
    return {str(r): _semantic_color(str(r), palette) for r in regimes}


def _wf_index(frame: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(frame["timestamp"])


def _wf_regime_column(frame: pd.DataFrame) -> str:
    for candidate in ("semantic_regime", "regime", "regime_key", "regime_label"):
        if candidate in frame.columns:
            return candidate
    raise KeyError("no regime column found in the prediction frame")


def plot_wf_price_with_regimes(
    predictions: pd.DataFrame,
    *,
    colors: Optional[Mapping[str, str]] = None,
    title: str = "Walk-forward regimes on price",
    subtitle: str = "",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Price with a shaded band per *semantic* regime (no state-index decoding).

    Folds are marked, so the reader can see where a refit happened and check that
    the bands do not jump because of a renumbering rather than a market change.
    """
    apply_style()
    palette = colors or DEFAULT_COLORS
    if predictions.empty or "close" not in predictions.columns:
        fig, ax = plt.subplots(figsize=(15, 5.5))
        ax.text(0.5, 0.5, "no out-of-sample bars with a close series", ha="center")
        return _save(fig, save_path) or fig

    regime_col = _wf_regime_column(predictions)
    index = _wf_index(predictions)
    regimes = predictions[regime_col].to_numpy(dtype=object)
    cmap = _semantic_palette(sorted({str(r) for r in regimes}), palette)

    fig, ax = plt.subplots(figsize=(15, 5.5))
    _shade_regimes_series(ax, index, regimes, cmap)
    ax.plot(index, predictions["close"].to_numpy(dtype="float64"), color="#111827",
            linewidth=0.9, zorder=3)
    handles = [Patch(facecolor=color, label=str(regime))
               for regime, color in cmap.items()]
    if handles:
        ax.legend(handles=handles, loc="upper left", ncols=min(5, len(handles)), fontsize=8)
    if "retrained" in predictions.columns:
        retrained = index[predictions["retrained"].to_numpy(dtype=bool)]
        for ts in retrained:
            ax.axvline(ts, color="#F39C12", linewidth=0.5, alpha=0.5)
        if len(retrained):
            ax.plot([], [], color="#F39C12", linewidth=1, label="model refit")
            ax.legend(loc="upper left", ncols=min(5, len(handles) + 1), fontsize=8)
    ax.set_ylabel("USDT")
    ax.set_title(title + (f"\n{subtitle}" if subtitle else ""), loc="left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    _save(fig, save_path)
    return fig


def _shade_regimes_series(
    ax: plt.Axes,
    index: pd.DatetimeIndex,
    regimes: np.ndarray,
    color_map: Mapping[str, str],
    alpha: float = 0.16,
) -> None:
    """Translucent bands for a *semantic* regime sequence (str values, not state ids)."""
    if len(index) != len(regimes) or len(regimes) == 0:
        return
    seq = np.asarray(regimes, dtype=object).ravel()
    start = 0
    for i in range(1, len(seq) + 1):
        if i == len(seq) or seq[i] != seq[start]:
            color = color_map.get(str(seq[start]), DEFAULT_COLORS["default"])
            ax.axvspan(index[start], index[min(i, len(index) - 1)], color=color,
                       alpha=alpha, linewidth=0, zorder=0)
            start = i


def plot_wf_semantic_probabilities(
    predictions: pd.DataFrame,
    *,
    colors: Optional[Mapping[str, str]] = None,
    title: str = "Semantic regime posterior mass",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Stacked ``p_bull`` / ``p_bear`` / ``p_sideways`` / ``p_low_vol`` posteriors.

    Unlike the per-state view this is comparable across refits: the mass belongs to
    the regime, not to an arbitrary index that a refit may have renumbered.
    """
    apply_style()
    palette = colors or DEFAULT_COLORS
    p_cols = [c for c in ("p_bull", "p_bear", "p_sideways", "p_low_vol", "p_high_vol")
              if c in predictions.columns]
    if predictions.empty or not p_cols:
        fig, ax = plt.subplots(figsize=(15, 4))
        ax.text(0.5, 0.5, "no semantic posterior columns", ha="center")
        return _save(fig, save_path) or fig

    index = _wf_index(predictions)
    fig, ax = plt.subplots(figsize=(15, 4.2))
    bottom = np.zeros(len(predictions))
    for col in p_cols:
        values = pd.to_numeric(predictions[col], errors="coerce").fillna(0.0).to_numpy(dtype="float64")
        regime = col.split("_", 1)[1].upper()
        ax.fill_between(index, bottom, bottom + values, color=_semantic_color(regime, palette),
                        alpha=0.75, linewidth=0, label=regime)
        bottom = bottom + values
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("P(regime)")
    ax.legend(loc="upper left", ncols=min(5, len(p_cols)), fontsize=8)
    ax.set_title(f"{title}  [{LIVE_WATERMARK}]", loc="left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    _save(fig, save_path)
    return fig


def plot_single_probability(
    predictions: pd.DataFrame,
    column: str,
    *,
    colors: Optional[Mapping[str, str]] = None,
    title: Optional[str] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """One regime's posterior through time, with a reference line at 0.5."""
    apply_style()
    palette = colors or DEFAULT_COLORS
    if predictions.empty or column not in predictions.columns:
        fig, ax = plt.subplots(figsize=(15, 3.2))
        ax.text(0.5, 0.5, f"column {column!r} not present", ha="center")
        return _save(fig, save_path) or fig

    regime = column.split("_", 1)[1].upper() if column.startswith("p_") else column.upper()
    color = _semantic_color(regime, palette)
    index = _wf_index(predictions)
    values = pd.to_numeric(predictions[column], errors="coerce").to_numpy(dtype="float64")

    fig, ax = plt.subplots(figsize=(15, 3.2))
    ax.fill_between(index, 0, np.nan_to_num(values), color=color, alpha=0.30, linewidth=0)
    ax.plot(index, values, color=color, linewidth=1.0)
    ax.axhline(0.5, color="#6B7280", linewidth=0.7, linestyle="--")
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel(f"P({regime})")
    ax.set_title(title or f"P({regime}) - filtered posterior  [{LIVE_WATERMARK}]", loc="left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    _save(fig, save_path)
    return fig


def plot_forward_metric_by_regime(
    predictions: pd.DataFrame,
    column: str,
    *,
    colors: Optional[Mapping[str, str]] = None,
    ylabel: str = "",
    title: Optional[str] = None,
    log_scale: bool = False,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Box plot of a *forward* metric per regime.

    A box, not a mean, because the distribution is the point: a regime whose mean
    forward return looks fine but whose 5th percentile is far negative is not the
    same bet as one with a tight spread.
    """
    apply_style()
    palette = colors or DEFAULT_COLORS
    fig, ax = plt.subplots(figsize=(9, 5))
    if predictions.empty or column not in predictions.columns:
        ax.text(0.5, 0.5, f"column {column!r} not present", ha="center")
        return _save(fig, save_path) or fig

    regime_col = _wf_regime_column(predictions)
    regimes = [r for r in _SEMANTIC_DISPLAY_ORDER
               if (predictions[regime_col] == r).any()]
    regimes += [str(r) for r in sorted({str(x) for x in predictions[regime_col]})
                if str(r) not in regimes]
    data, labels, colors_used = [], [], []
    for regime in regimes:
        values = pd.to_numeric(
            predictions.loc[predictions[regime_col] == regime, column], errors="coerce"
        ).dropna().to_numpy(dtype="float64")
        if values.size:
            data.append(values)
            labels.append(f"{regime}\nn={values.size:,}")
            colors_used.append(_semantic_color(regime, palette))
    if not data:
        ax.text(0.5, 0.5, f"no finite values in {column!r}", ha="center")
        return _save(fig, save_path) or fig

    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False,
                    medianprops={"color": "#111827", "linewidth": 1.2})
    for patch, color in zip(bp["boxes"], colors_used):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    for i, values in enumerate(data, start=1):
        mean = float(values.mean())
        ax.scatter([i], [mean], color="#111827", s=22, zorder=5, label="mean" if i == 1 else None)
    if data[0].size > 2:
        ax.legend(loc="upper right", fontsize=8)
    if log_scale:
        ax.set_yscale("log")
    ax.axhline(0, color="#6B7280", linewidth=0.7, linestyle="--")
    ax.set_ylabel(ylabel or column)
    ax.set_title(title or f"{column} by regime  (out-of-sample, post-hoc)", loc="left")
    _save(fig, save_path)
    return fig


#: Display order for regime axes: directional first, then volatility, then neutral.
_SEMANTIC_DISPLAY_ORDER: Sequence[str] = ("BULL", "BEAR", "HIGH_VOL", "LOW_VOL", "SIDEWAYS")


def plot_confidence_distribution(
    predictions: pd.DataFrame,
    *,
    buckets: Optional[Sequence[Tuple[float, float]]] = None,
    colors: Optional[Mapping[str, str]] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Histogram of the filtered top-1 posterior with the bucket edges overlaid."""
    apply_style()
    palette = colors or DEFAULT_COLORS
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    if predictions.empty or "confidence" not in predictions.columns:
        for ax in axes:
            ax.text(0.5, 0.5, "no out-of-sample bars", ha="center")
        return _save(fig, save_path) or fig

    conf = pd.to_numeric(predictions["confidence"], errors="coerce").dropna()
    ax = axes[0]
    ax.hist(conf, bins=50, color=_semantic_color("BULL", palette), alpha=0.75, edgecolor="white")
    for lo, hi in (buckets or CONFIDENCE_BUCKET_EDGES):
        ax.axvline(lo, color="#6B7280", linewidth=0.6, linestyle="--", alpha=0.7)
    ax.set_xlabel("filtered top-1 posterior")
    ax.set_ylabel("bars")
    ax.set_title("Confidence distribution", loc="left")

    ax = axes[1]
    if "confidence_gap" in predictions.columns:
        gap = pd.to_numeric(predictions["confidence_gap"], errors="coerce").dropna()
        ax.hist(gap, bins=50, color=_semantic_color("SIDEWAYS", palette), alpha=0.75, edgecolor="white")
    ax.set_xlabel("confidence gap (top1 - top2)")
    ax.set_ylabel("bars")
    ax.set_title("Ambiguity (low gap = close call)", loc="left")
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_confidence_bucket_outcomes(
    buckets: pd.DataFrame,
    *,
    colors: Optional[Mapping[str, str]] = None,
    horizon: str = "6h",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Forward outcome per confidence bucket - the calibration figure."""
    apply_style()
    palette = colors or DEFAULT_COLORS
    fig, ax = plt.subplots(figsize=(9, 4.6))
    if buckets is None or buckets.empty:
        ax.text(0.5, 0.5, "no confidence buckets", ha="center")
        return _save(fig, save_path) or fig

    ret_col = next((c for c in ("mean_forward_return", f"mean_forward_return_{horizon}")
                    if c in buckets.columns), None)
    n_col = "n_bars" if "n_bars" in buckets.columns else None
    if ret_col is None or n_col is None:
        ax.text(0.5, 0.5, "confidence table lacks n_bars / mean forward return", ha="center")
        return _save(fig, save_path) or fig

    means = pd.to_numeric(buckets[ret_col], errors="coerce")
    counts = pd.to_numeric(buckets[n_col], errors="coerce").fillna(0)
    x = np.arange(len(buckets))
    bars = ax.bar(x, means.fillna(0.0),
                  color=[_semantic_color("BULL", palette) if v >= 0 else _semantic_color("BEAR", palette)
                         for v in means.fillna(0.0)], alpha=0.8, width=0.7)
    for rect, value, n in zip(bars, means.fillna(0.0), counts):
        if np.isfinite(value):
            ax.annotate(f"{value:+.2%}\nn={int(n):,}", (rect.get_x() + rect.get_width() / 2, value),
                        ha="center", va="bottom" if value >= 0 else "top", fontsize=7)
    ax.axhline(0, color="#111827", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in buckets["bucket"]], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(f"mean forward {horizon} return")
    ax.set_title("Calibration: forward outcome by confidence bucket  (out-of-sample)", loc="left")
    _save(fig, save_path)
    return fig


#: Bucket edges mirrored from ``src.wf_validation.CONFIDENCE_BUCKETS`` so the
#: visualization module stays importable on its own.
CONFIDENCE_BUCKET_EDGES: Sequence[Tuple[float, float]] = (
    (0.50, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 0.90),
    (0.90, 0.95), (0.95, 0.99), (0.99, 0.999), (0.999, 1.0001),
)


def plot_duration_histogram_by_regime(
    durations: pd.DataFrame,
    *,
    colors: Optional[Mapping[str, str]] = None,
    minutes_per_bar: float = 15.0,
    max_bars: int = 200,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Spell-length histogram per regime, with a log-spelled x axis."""
    apply_style()
    palette = colors or DEFAULT_COLORS
    fig, ax = plt.subplots(figsize=(10, 4.6))
    if durations is None or durations.empty or "mean_duration_bars" not in durations.columns:
        ax.text(0.5, 0.5, "no duration rows", ha="center")
        return _save(fig, save_path) or fig

    sub = durations[durations["semantic_regime"] != "ALL"] if "semantic_regime" in durations else durations
    if sub.empty:
        sub = durations
    x = np.arange(len(sub))
    bars = ax.bar(x, pd.to_numeric(sub["mean_duration_bars"], errors="coerce"),
                  yerr=pd.to_numeric(sub.get("median_duration_bars", sub["mean_duration_bars"]),
                                     errors="coerce"),
                  color=[_semantic_color(str(r), palette) for r in sub["semantic_regime"]],
                  alpha=0.75, capsize=4, width=0.7)
    for rect, hours in zip(bars, pd.to_numeric(sub["mean_duration_hours"], errors="coerce")
                           if "mean_duration_hours" in sub else [np.nan] * len(sub)):
        if np.isfinite(hours):
            ax.annotate(f"{hours:.1f} h", (rect.get_x() + rect.get_width() / 2,
                                           rect.get_height()), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([str(r) for r in sub["semantic_regime"]], fontsize=8)
    ax.set_ylabel("mean spell length (bars, median overlaid)")
    ax.set_ylim(0, max_bars)
    ax.set_title("Regime duration (out-of-sample)", loc="left")
    _save(fig, save_path)
    return fig


def plot_baseline_comparison(
    baselines: pd.DataFrame,
    *,
    colors: Optional[Mapping[str, str]] = None,
    horizon: str = "6h",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Mean forward return per class, one bar group per model."""
    apply_style()
    fig, ax = plt.subplots(figsize=(11, 4.8))
    # The baseline table names its column by the horizon *label* (``24bars``), while
    # callers naturally pass ``6h``. Try both rather than rendering a placeholder.
    ret_col = next(
        (c for c in (f"mean_return_{horizon}", f"mean_forward_return_{horizon}",
                     "mean_return_24bars", "mean_forward_return_24bars",
                     "mean_forward_return")
         if c in (baselines.columns if baselines is not None else [])),
        None,
    )
    if baselines is None or baselines.empty or ret_col is None:
        have = sorted(baselines.columns) if baselines is not None and not baselines.empty else []
        ax.text(0.5, 0.5, "baseline table has no mean forward return column\n"
                          f"available: {have[:8]}", ha="center", fontsize=8)
        return _save(fig, save_path) or fig

    models = list(dict.fromkeys(baselines["model"].astype(str)))
    # Grouped layout keyed on the row's own model/class, so a model with three
    # classes cannot shift another model's bars.
    slots = [f"{m}\n{c}" for m, c in zip(baselines["model"].astype(str),
                                        baselines["class"].astype(str))]
    unique_slots = list(dict.fromkeys(slots))
    slot_pos = {s: i for i, s in enumerate(unique_slots)}
    n_models = max(1, len(models))
    width = 0.8 / n_models
    for i, model in enumerate(models):
        mask = (baselines["model"].astype(str) == model).to_numpy()
        pos = [slot_pos[s] for s, keep in zip(slots, mask) if keep]
        means = pd.to_numeric(baselines.loc[mask, ret_col], errors="coerce")
        ax.bar([p - 0.4 + width * (i + 0.5) for p in pos],
               means.fillna(0.0).to_numpy(), width=width,
               label=model, alpha=0.85)
    ax.axhline(0, color="#111827", linewidth=0.8)
    ax.set_xticks(range(len(unique_slots)))
    ax.set_xticklabels(unique_slots, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel(f"mean forward {horizon} return")
    ax.legend(fontsize=8)
    ax.set_title("HMM vs transparent baselines, identical forward window", loc="left")
    _save(fig, save_path)
    return fig

