"""QuantNet regime dashboard for the BTC/USDT Gaussian HMM detector.

Run with::

    streamlit run app/streamlit_app.py

The app never refits a model: it loads the artefacts produced by ``train.py``. The one
exception to being read-only is the *Download data* page, which writes fresh candles to a
local file and nothing else. If the model bundle is missing it tells you the exact
command to produce one instead of crashing, so the dashboard is usable as soon as
training has been run once.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.auth import (  # noqa: E402
    ROLE_LABELS,
    ROLE_PERMISSIONS,
    authenticate,
    clear_session_user,
    has_permission,
    sample_user_rows,
    set_session_user,
    user_from_session,
    User,
    ROLE_ADMIN,
)
from src.config import Config, load_config  # noqa: E402
from src.data_loader import load_ohlcv, load_ohlcv_bytes  # noqa: E402
from src.online_detector import RegimeDetector  # noqa: E402
from src.signals import compute_signals  # noqa: E402
from src.hsmm import (  # noqa: E402
    HSMM,
    HSMMConfig,
    NonHomogeneousHSMM,
    NHSMMConfig,
    PersistenceEvaluator,
    WalkForwardConfig,
    compute_persistence_targets,
    evaluate_persistence,
)

st.set_page_config(page_title="QuantNet Regime Detector", page_icon="~", layout="wide")

#: Full, unambiguous timestamp rendering for chart axes and hover tooltips.
TS_AXIS_FMT = "%Y-%m-%d %H:%M"
TS_TIP_FMT = "%Y-%m-%d %H:%M:%S"

# Streamlit ships `white-space: nowrap; text-overflow: ellipsis` on metric values AND
# dataframe cells, so any wide value is silently clipped mid-string ("2025-02-20 1...").
# Several metrics and table cells here legitimately hold long text (regime labels, ISO
# timestamps, fold descriptions, full dates), and a truncated number is worse than no
# number. Let all text wrap instead of ellipsizing.
# Selectors cover both the current and legacy test-id/class names across Streamlit versions.
_ST_METRIC_CSS = """
<style>
/* Metric value, label, delta */
div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] > div,
div[data-testid="stMetricLabel"],
div[data-testid="stMetricDelta"],
.stMetricValue,
.stMetricLabel,
.stMetricDelta {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    word-break: break-word !important;
    overflow-wrap: anywhere !important;
}
/* Dataframe: headers AND cells */
div[data-testid="stDataFrame"] div[role="columnheader"],
div[data-testid="stDataFrame"] div[role="gridcell"],
div[data-testid="stDataFrame"] div[data-testid="stCell"] {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    word-break: break-word !important;
    overflow-wrap: anywhere !important;
}
</style>
"""


def fmt_ts(value: Any, *, with_tz: bool = True) -> str:
    """Render a timestamp as a complete, readable, unambiguous UTC string.

    Payloads carry ISO strings like ``2025-02-20 15:45:00+00:00``. Showing that raw
    wastes width on the redundant offset and still leaves the timezone implicit, while
    shortening it to ``15:45`` loses the date. This keeps the full date *and* time and
    labels the zone explicitly.
    """
    if value is None or value == "":
        return "?"
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError):
        return str(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.strftime(TS_TIP_FMT) + (" UTC" if with_tz else "")


def _inject_metric_css() -> None:
    """Emit the metric CSS exactly once.

    Streamlit re-runs the whole script on every interaction, so this is guarded to
    avoid piling up duplicate <style> blocks in the DOM. ``st.html`` is preferred
    because it injects raw markup verbatim; ``st.markdown`` relies on the HTML
    sanitiser passing ``<style>`` through, which is not guaranteed.
    """
    key = "_hmm_metric_css_injected"
    if st.session_state.get(key):
        return
    st.session_state[key] = True
    if hasattr(st, "html"):
        st.html(_ST_METRIC_CSS)
    else:  # pragma: no cover - Streamlit < 1.33
        st.markdown(_ST_METRIC_CSS, unsafe_allow_html=True)


_inject_metric_css()


def time_line_chart(
    data: Optional[pd.DataFrame], *, height: int = 380, y_title: str = ""
) -> None:
    """Line chart whose axis *and* hover tooltip always show the complete timestamp.

    ``st.line_chart`` abbreviates the datetime hover label, so a bar shows up as
    something like ``2026-09-22 0...`` instead of the full date. Pinning the format
    fixes that. The x-axis stays *temporal* rather than being cast to strings, which
    matters here: an ordinal axis would space missing candles evenly and hide the gaps
    the timeline page explicitly reports.
    """
    if data is None or data.empty:
        return
    frame = data.copy()
    frame.index = pd.to_datetime(frame.index, utc=True)
    long = frame.reset_index(names="timestamp").melt(
        id_vars="timestamp", var_name="series", value_name="value"
    )
    chart = (
        alt.Chart(long)
        .mark_line()
        .encode(
            x=alt.X(
                "timestamp:T",
                title=None,
                axis=alt.Axis(
                    format=TS_AXIS_FMT,
                    labelLimit=500,
                    labelOverlap="greedy",
                    labelFlush=False,
                    labelFlushOffset=0,
                ),
            ),
            y=alt.Y("value:Q", title=y_title or None, scale=alt.Scale(zero=False)),            color=alt.Color("series:N", title=None),
            tooltip=[
                alt.Tooltip("timestamp:T", title="timestamp", format=TS_TIP_FMT),
                alt.Tooltip("series:N", title=None),
                alt.Tooltip("value:Q", title=None, format="%.4f"),
            ],
        )
        .properties(height=height)
    )
    st.altair_chart(chart, width="stretch")


# ======================================================================================
# Cached loaders
# ======================================================================================
@st.cache_resource(show_spinner=False)
def get_config() -> Config:
    return load_config()


@st.cache_resource(show_spinner="Loading model bundle...")
def get_detector(model_path: str, data_path: Optional[str]) -> Optional[RegimeDetector]:
    try:
        return RegimeDetector.load(model_path=model_path)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def read_csv(path: str) -> Optional[pd.DataFrame]:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return pd.read_csv(p)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def read_json(path: str) -> Optional[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def show_json(obj: Any) -> None:
    """Render arbitrary JSON-ish data safely.

    ``st.json`` delegates to pandas' ``to_json``/``json(default=...)`` for anything it
    cannot ``json.dumps`` directly, and pandas 3 removed the ``default`` keyword, so a
    payload containing a Timestamp or numpy scalar raises ``JsonMixin.json() got an
    unexpected keyword argument 'default'``. Serialising here keeps the dashboard
    working regardless of the pandas version.
    """
    st.json(json.dumps(obj, indent=2, default=str))


DATASET_MANIFEST_PATH = ROOT / "data" / "dataset_manifest.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_dataset_manifest(path: str | Path | None = None) -> Optional[Dict[str, Any]]:
    p = Path(path) if path is not None else Path(DATASET_MANIFEST_PATH)
    if not p.exists():
        return None
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _manifest_for_data_path(
    manifest: Optional[Dict[str, Any]], data_path: str
) -> Optional[Dict[str, Any]]:
    if not manifest:
        return None
    manifest_file = str(manifest.get("file", "")).replace("\\", "/").strip()
    if not manifest_file:
        return None
    target = Path(data_path)
    target_posix = target.as_posix()
    target_name = target.name
    manifest_name = Path(manifest_file).name

    # Exact/relative match (normal case: repo data/sincestart.parquet).
    if target_posix == manifest_file or target_posix.endswith("/" + manifest_file):
        return manifest
    try:
        if target.resolve().relative_to(ROOT).as_posix() == manifest_file:
            return manifest
    except Exception:
        pass

    return None


def dataset_signature(data_path: str, manifest: Optional[Dict[str, Any]]) -> str:
    """Change key for the cached loader. Includes manifest checksum when applicable."""
    p = Path(data_path)
    if not p.exists():
        return f"missing:{data_path}"
    stat = p.stat()
    applicable = _manifest_for_data_path(manifest, data_path)
    manifest_sha = str((applicable or {}).get("sha256", ""))
    manifest_version = str((applicable or {}).get("version", ""))
    return "|".join(
        [
            str(p),
            str(stat.st_size),
            str(stat.st_mtime_ns),
            manifest_sha,
            manifest_version,
        ]
    )


def refresh_dataset_manifest_for_path(data_path: str | Path) -> Optional[Dict[str, Any]]:
    """Refresh manifest when a local download updates the canonical dataset file."""
    path = Path(data_path)
    manifest = read_dataset_manifest()
    applies = _manifest_for_data_path(manifest, str(path)) is not None
    try:
        default_name = Path(str(get_config().get("data.path", "data/sincestart.parquet"))).name
    except Exception:
        default_name = "sincestart.parquet"
    if not applies and path.name != default_name:
        return manifest
    try:
        from scripts.dataset_manifest import build_manifest, validate_dataset, write_manifest

        stats = validate_dataset(path, str((manifest or {}).get("timeframe", "15m")))
        updated = build_manifest(
            path,
            stats,
            symbol=str((manifest or {}).get("dataset", "BTCUSDT")),
            timeframe=str((manifest or {}).get("timeframe", "15m")),
        )
        write_manifest(updated, DATASET_MANIFEST_PATH)
        return updated
    except Exception:
        return manifest


def verify_dataset_against_manifest(
    data_path: str, manifest: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    """Return status details; raises on checksum mismatch when manifest applies."""
    p = Path(data_path)
    applicable = _manifest_for_data_path(manifest, data_path)
    actual_sha = _sha256_file(p) if p.exists() else None
    status: Dict[str, Any] = {
        "manifest_present": manifest is not None,
        "manifest_applies": applicable is not None,
        "actual_sha256": actual_sha,
        "expected_sha256": (applicable or {}).get("sha256"),
        "version": (applicable or {}).get("version"),
        "latest_candle": (applicable or {}).get("latest_candle")
        or (applicable or {}).get("latest_completed_candle"),
        "rows_manifest": (applicable or {}).get("rows"),
        "updated_at": (applicable or {}).get("updated_at"),
        "checksum_ok": None,
        "manifest_refreshed": False,
    }
    if applicable is not None:
        expected = str(applicable.get("sha256") or "")
        if not expected:
            raise ValueError("Dataset manifest is missing sha256.")
        status["checksum_ok"] = actual_sha == expected
        if actual_sha != expected:
            # Self-heal: if parquet is valid (e.g. local in-app download updated the file
            # but manifest was not refreshed), regenerate manifest from actual bytes.
            refreshed = None
            try:
                from scripts.dataset_manifest import build_manifest, validate_dataset, write_manifest

                stats = validate_dataset(p, str(applicable.get("timeframe", "15m")))
                refreshed = build_manifest(
                    p,
                    stats,
                    symbol=str(applicable.get("dataset", "BTCUSDT")),
                    timeframe=str(applicable.get("timeframe", "15m")),
                )
                write_manifest(refreshed, DATASET_MANIFEST_PATH)
            except Exception:
                refreshed = None
            if refreshed and refreshed.get("sha256") == actual_sha:
                status.update(
                    {
                        "checksum_ok": True,
                        "manifest_refreshed": True,
                        "expected_sha256": refreshed.get("sha256"),
                        "version": refreshed.get("version"),
                        "latest_candle": refreshed.get("latest_candle"),
                        "rows_manifest": refreshed.get("rows"),
                        "updated_at": refreshed.get("updated_at"),
                    }
                )
                return status
            raise ValueError(
                "Dataset checksum mismatch: manifest does not match the Parquet file on disk. "
                f"Expected {expected}, got {actual_sha}. Refusing to load stale/corrupt data."
            )
    return status


@st.cache_data(show_spinner="Loading data...")
def load_dataset(
    data_path: str,
    upload_bytes: Optional[bytes],
    upload_name: str,
    dataset_signature: str = "",
) -> Optional[pd.DataFrame]:
    """Return the active OHLCV frame, preferring an upload over the configured path.

    ``dataset_signature`` is computed outside this cache (manifest SHA + file stat) so a
    GitHub Actions data refresh invalidates the cached frame without a manual cache clear.
    """
    cfg = get_config()
    if upload_bytes:
        frame, _ = load_ohlcv_bytes(upload_bytes, upload_name, cfg)
        return frame
    p = Path(data_path)
    if not p.exists():
        return None
    manifest = read_dataset_manifest()
    verify_dataset_against_manifest(str(p), manifest)
    # Re-read manifest in case verification refreshed it to match valid local bytes.
    manifest = read_dataset_manifest() or manifest
    frame, _ = load_ohlcv(str(p), cfg)
    if frame is None or frame.empty:
        raise ValueError(f"Loaded dataset is empty: {p}")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("Loaded dataset index must be a DatetimeIndex.")
    if not frame.index.is_monotonic_increasing:
        raise ValueError("Loaded dataset timestamps must be chronologically ordered.")
    if frame.index.has_duplicates:
        raise ValueError("Loaded dataset contains duplicate timestamps.")
    return frame


@st.cache_data(show_spinner="Validating upload...")
def validate_upload(upload_bytes: bytes, upload_name: str) -> Optional[str]:
    """Return an error string if the upload is unusable, else ``None``."""
    try:
        load_ohlcv_bytes(upload_bytes, upload_name, get_config())
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def _dataset_status_context(data_path: str, data: Optional[pd.DataFrame]) -> Dict[str, Any]:
    manifest = read_dataset_manifest()
    applicable = _manifest_for_data_path(manifest, data_path)
    actual_sha = _sha256_file(Path(data_path)) if Path(data_path).exists() else None
    expected = str((applicable or {}).get("sha256") or "")
    checksum_ok = (actual_sha == expected) if (applicable and expected and actual_sha) else None
    latest_loaded = None
    if data is not None and not data.empty:
        latest_loaded = pd.Timestamp(data.index[-1])
        if latest_loaded.tzinfo is None:
            latest_loaded = latest_loaded.tz_localize("UTC")
        else:
            latest_loaded = latest_loaded.tz_convert("UTC")
    latest_manifest = (applicable or {}).get("latest_candle") or (applicable or {}).get("latest_completed_candle")
    return {
        "dataset": (applicable or {}).get("dataset", "BTCUSDT"),
        "timeframe": (applicable or {}).get("timeframe", "15m"),
        "latest_candle": str(latest_loaded) if latest_loaded is not None else latest_manifest,
        "updated_at": (applicable or {}).get("updated_at"),
        "rows": int(len(data)) if data is not None else (applicable or {}).get("rows"),
        "version": (applicable or {}).get("version"),
        "checksum_ok": checksum_ok,
        "checksum_status": (
            "verified" if checksum_ok is True else "mismatch" if checksum_ok is False else "not verified"
        ),
        "manifest_present": manifest is not None,
        "manifest_applies": applicable is not None,
        "signature": dataset_signature(data_path, manifest),
    }


@st.fragment(run_every=timedelta(minutes=5))
def _auto_refresh_dataset_status() -> None:
    """Lightweight check: rerun only when the manifest/file signature changes."""
    manifest = read_dataset_manifest()
    manifest_sig = json.dumps(manifest, sort_keys=True, default=str) if manifest else "no-manifest"
    last = st.session_state.get("_dataset_manifest_signature")
    if last is None:
        st.session_state["_dataset_manifest_signature"] = manifest_sig
        return
    if manifest_sig != last:
        st.session_state["_dataset_manifest_signature"] = manifest_sig
        st.rerun()


def data_tail(ctx: Dict[str, Any], n: int = 0) -> Optional[pd.DataFrame]:
    """The active frame, optionally truncated to the last ``n`` candles."""
    frame = ctx.get("data")
    if frame is None or frame.empty:
        return None
    return frame.tail(n) if n and n > 0 else frame


def out_path(cfg: Config, key: str, default_name: str) -> str:
    value = cfg.get(f"outputs.{key}")
    if not value:
        value = f"outputs/{default_name}"
    p = Path(str(value))
    return str(p if p.is_absolute() else ROOT / p)


# ======================================================================================
# Chrome
# ======================================================================================
def _auth_enabled() -> bool:
    """Global sign-in switch (default on; disable only for trusted local use)."""
    return bool(get_config().get("auth.enabled", True))


def _read_only_deployment() -> bool:
    """Vercel serves a stateless dashboard: no uploads, downloads or ledger writes."""
    return bool(os.environ.get("VERCEL") or os.environ.get("QUANTNET_READ_ONLY"))


def _st_secret(*names: str) -> str:
    """Read the first configured Streamlit secret without failing on local runs."""
    try:
        secrets = st.secrets
    except Exception:
        return ""
    for name in names:
        try:
            value = secrets.get(name, "")
        except Exception:
            try:
                value = secrets[name]
            except Exception:
                continue
        if value:
            return str(value).strip()
    return ""


def _apply_proxy_secrets() -> None:
    """Mirror proxy secrets into the environment that ``requests`` reads."""
    for name in (
        "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy",
        "ALL_PROXY", "all_proxy",
    ):
        value = _st_secret(name)
        if value:
            os.environ[name.upper()] = value
            os.environ[name.lower()] = value


def _futures_base_url_default() -> str:
    return (
        _st_secret("BINANCE_FUTURES_BASE_URL", "QUANTNET_BINANCE_FUTURES_BASE_URL")
        or "https://fapi.binance.com"
    )


DEFAULT_BINANCE_PROXY_TEMPLATE = "https://quantnet-fapi-relay.vercel.app/api/fetch?url={urlencoded}"


def _proxy_template_default() -> str:
    return (
        _st_secret("BINANCE_PROXY_URL_TEMPLATE", "QUANTNET_BINANCE_PROXY_URL_TEMPLATE")
        or os.getenv("BINANCE_PROXY_URL_TEMPLATE", "").strip()
        or DEFAULT_BINANCE_PROXY_TEMPLATE
    )


def render_login() -> bool:
    """Render the sign-in screen; return True when the session is authenticated."""
    if not _auth_enabled():
        if user_from_session(st.session_state) is None:
            set_session_user(
                st.session_state,
                User(username="local", role=ROLE_ADMIN, display_name="Local User"),
            )
        return True
    if user_from_session(st.session_state) is not None:
        return True

    st.title("QuantNet sign in")
    st.caption(
        "Demo users: **admin / admin123** (administrator), "
        "**analyst / analyst123** (analyst), **viewer / viewer123** (viewer)."
    )
    with st.form("quantnet_login", clear_on_submit=False):
        username = st.text_input("Username", autocomplete="username")
        password = st.text_input("Password", type="password", autocomplete="current-password")
        submitted = st.form_submit_button("Sign in", type="primary")

    if submitted:
        user = authenticate(username, password)
        if user is None:
            st.error("Invalid username or password.")
            return False
        set_session_user(st.session_state, user)
        st.rerun()
    return False


def _render_sidebar_auth(user: Optional[User]) -> None:
    """Show the active identity and sign-out control in the sidebar."""
    if user is None:
        return
    st.sidebar.markdown(
        f"**Signed in as** {user.display_name}  \n"
        f"Role: `{user.role}` ({ROLE_LABELS.get(user.role, user.role)})"
    )
    if st.sidebar.button("Sign out", key="quantnet_sign_out"):
        clear_session_user(st.session_state)
        st.rerun()


def _resolve_model_path(model_path: str) -> str:
    """Return an existing model bundle path, with safe fallbacks for hosted deploys."""
    p = Path(model_path)
    if not p.is_absolute():
        p = ROOT / p
    if p.exists():
        return str(p)

    candidates = [
        ROOT / "models" / "hmm_model.pkl",
        ROOT / "models" / "hmm_regime.pkl",
        ROOT / "models" / "regime_model.pkl",
    ]
    models_dir = ROOT / "models"
    if models_dir.exists():
        candidates.extend(sorted(models_dir.glob("*.pkl")))
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return str(p)


def sidebar(user: Optional[User] = None) -> Dict[str, Any]:
    cfg = get_config()
    st.sidebar.title("Regime detector")
    _render_sidebar_auth(user)

    can_upload = has_permission(user, "upload_data") and not _read_only_deployment()
    if not can_upload:
        st.session_state.pop("active_data_override", None)

    configured_model_path = str(cfg.get("outputs.model_path", "models/hmm_model.pkl"))
    model_path = _resolve_model_path(
        st.sidebar.text_input("Model bundle", value=configured_model_path)
    )

    _default_data = str(cfg.get("data.path", "data/btcusdt_15m.csv"))
    if not Path(_default_data).is_absolute():
        _default_data = str(ROOT / _default_data)
    if not Path(_default_data).exists():
        for _candidate in ("data/sincestart.parquet", "data/BTCUSDT_binance-futures_15m.parquet"):
            _p = ROOT / _candidate
            if _p.exists():
                _default_data = str(_p)
                break
    data_path = st.sidebar.text_input(
        "OHLCV data (for the live reading)", value=_default_data
    )
    if not Path(data_path).is_absolute():
        data_path = str(ROOT / data_path)

    st.sidebar.caption(
        "Read-only apart from the download page. Artefacts come from `train.py`; "
        "regenerate them there."
    )

    # ---- data source: an uploaded file, else the configured path -------------
    upload = (
        st.sidebar.file_uploader(
            "Upload OHLCV (CSV / Parquet)",
            type=["csv", "parquet"],
            help="Optional. A .csv or .parquet file with a timestamp column and "
                 "open/high/low/close/volume. Column names are case-insensitive and "
                 "millisecond or microsecond epochs are detected automatically. "
                 "Uploading overrides the path below until you remove the file.",
        )
        if can_upload
        else None
    )

    data: Optional[pd.DataFrame] = None
    data_label = Path(data_path).name
    upload_error: Optional[str] = None

    # An amended file supersedes both the upload and the configured path until the user
    # says otherwise: that is the point of amending, seeing the result immediately.
    override = st.session_state.get("active_data_override") if can_upload else None
    if override:
        data_path = str(override)
        st.sidebar.success(f"Amended data in use: `{Path(data_path).name}`")
        if st.sidebar.button("Stop using the amended file"):
            st.session_state.pop("active_data_override", None)
            st.rerun()

    manifest = read_dataset_manifest()
    signature = dataset_signature(data_path, manifest)

    if override:
        try:
            data = load_dataset(data_path, None, "", signature)
            data_label = f"{Path(data_path).name} (amended)"
        except Exception as exc:
            st.sidebar.error(f"Could not read the amended file `{data_path}`: {exc}")
    elif upload is not None:
        blob = upload.getvalue()
        upload_error = validate_upload(blob, upload.name)
        if upload_error is None:
            data = load_dataset(data_path, blob, upload.name, "upload")
            data_label = f"{upload.name} (uploaded, {len(blob) / 1_048_576:.1f} MB)"
        else:
            st.sidebar.error(f"Upload rejected - {upload_error}")

    if data is None and not override:
        try:
            data = load_dataset(data_path, None, "", signature)
            data_label = f"{data_path} (path)"
        except Exception as exc:
            st.sidebar.error(f"Could not read `{data_path}`: {exc}")

    status = _dataset_status_context(data_path, data)
    if data is not None and not data.empty:
        st.sidebar.caption(
            f"**Active data:** {data_label}\n\n"
            f"{len(data):,} candles | {fmt_ts(data.index[0], with_tz=False)} -> "
            f"{fmt_ts(data.index[-1], with_tz=False)} UTC"
        )
        if upload is None:
            st.sidebar.caption("Upload a file above to analyse different data.")

    with st.sidebar.expander("Dataset status", expanded=False):
        st.caption(f"Dataset: {status.get('dataset', 'BTCUSDT')}")
        st.caption(f"Timeframe: {status.get('timeframe', '15m')}")
        st.caption(f"Latest completed candle: {status.get('latest_candle') or 'unknown'}")
        st.caption(f"Last dataset update (UTC): {status.get('updated_at') or 'unknown'}")
        st.caption(f"Total rows: {status.get('rows') if status.get('rows') is not None else 'unknown'}")
        st.caption(f"Dataset version: {status.get('version') or 'unversioned'}")
        st.caption(f"Checksum verification: {status.get('checksum_status')}")
        if status.get("manifest_present") and not status.get("manifest_applies"):
            st.caption("Manifest present but does not target the active data path.")

    return {
        "cfg": cfg,
        "model_path": model_path,
        "data_path": data_path,
        "data": data,
        "data_label": data_label,
        "upload_error": upload_error,
        "read_only_deployment": _read_only_deployment(),
        "auth_user": user,
        "auth_role": user.role if user else None,
        "auth_permissions": user.permissions if user else frozenset(),
        "can_view": has_permission(user, "view"),
        "can_run_models": has_permission(user, "run_models"),
        "can_upload_data": can_upload,
        "can_download_data": has_permission(user, "download_data"),
        "can_manage_users": has_permission(user, "manage_users"),
    }


def require_artifacts(ctx: Dict[str, Any]) -> bool:
    """Show a helpful setup panel instead of an exception when nothing is trained."""
    if Path(ctx["model_path"]).exists():
        return True
    st.error("No trained model found.")
    st.code("streamlit run app/streamlit_app.py\n", language="bash")
    st.markdown(
        "**Produce a model first.** Fastest option (a few minutes):\n\n"
        "```bash\n"
        "python scripts/make_sample_data.py        # only if you have no BTC/USDT data\n"
        "python train.py --data data/btcusdt_15m.csv --preset fast --no-walk-forward\n"
        "```\n\n"
        "Full quality run (see README for runtime expectations):\n\n"
        "```bash\n"
        "python train.py --data data/btcusdt_15m.csv\n"
        "```"
    )
    st.info(f"Expected model bundle: `{ctx['model_path']}`")
    models_dir = ROOT / "models"
    found = sorted(p.name for p in models_dir.glob("*.pkl")) if models_dir.exists() else []
    st.caption(f"Models dir exists: {models_dir.exists()} | .pkl files found: {found or 'none'}")
    return False


# ======================================================================================
# Pages
# ======================================================================================
def page_current(ctx: Dict[str, Any]) -> None:
    st.header("Current regime")
    detector = get_detector(ctx["model_path"], ctx["data_path"])
    if detector is None:
        st.error("The model bundle exists but could not be loaded.")
        return

    ohlcv = data_tail(ctx, n=4000)
    if ohlcv is None or ohlcv.empty:
        st.warning(
            "No usable OHLCV data, so there is no live reading to show. "
            "Upload a CSV/Parquet file in the sidebar, or fix the data path."
        )
        return

    try:
        payload = detector.detect_current_regime(ohlcv)
    except Exception as exc:
        st.error(f"Detection failed: {exc}")
        return

    # The payload keys are `regime` / `regime_probability`; reading `regime_label` /
    # `probability` here silently rendered "?" and "nan%" on this headline page.
    label = payload.get("regime", "?")
    key = payload.get("regime_key", "?")
    prob = float(payload.get("regime_probability", float("nan")))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Regime", str(label))
    c2.metric("QuantNet key", str(key))
    c3.metric("Posterior", f"{prob:.1%}")
    c4.metric("As of", fmt_ts(payload.get("timestamp")))

    st.caption(f"posterior_type = {payload.get('posterior_type')} | "
               f"scope = {payload.get('signal_scope')} | "
               f"bars used = {payload.get('history_bars_used')}")

    probs = payload.get("state_probabilities") or {}
    if isinstance(probs, dict) and probs:
        st.subheader("State probabilities")
        labels = detector.model.regime_labels
        rows = []
        for state, p in sorted(probs.items(), key=lambda kv: -float(kv[1])):
            s = int(state) if str(state).isdigit() else state
            rows.append({
                "state": s,
                "label": labels.get(int(s), "?") if str(s).lstrip("-").isdigit() else "?",
                "posterior": float(p),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    with st.expander("Raw QuantNet payload"):
        show_json(payload)

    _vol_compact_panel(ctx, key_prefix="vol_current")
    _er_compact_panel(
        ctx,
        title="Expected return (companion ledger, research only)",
        key_prefix="er_current",
    )
    _trev_compact_panel(
        ctx,
        title="Trend reversal (confirmation only, research only)",
        key_prefix="trev_current",
    )


@st.cache_resource(show_spinner=False)
def expected_range_settings() -> Any:
    from src.expected_range.config import settings_from_config

    return settings_from_config(get_config())


@st.cache_data(show_spinner="Loading expected price range ledger...")
def _expected_range_ledger(ledger_sig: tuple, outcomes_sig: tuple) -> Dict[str, pd.DataFrame]:
    from src.expected_range.reporting import load_ledger

    return load_ledger(expected_range_settings())


def expected_range_bundle() -> Dict[str, pd.DataFrame]:
    settings = expected_range_settings()
    return _expected_range_ledger(
        _file_signature(settings.ledger_path()),
        _file_signature(settings.outcomes_path()),
    )


def _price(value: Any) -> str:
    try:
        return f"${float(value):,.2f}"
    except (TypeError, ValueError):
        return "N/A"


def _pct(value: Any, digits: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    return "N/A" if not np.isfinite(number) else f"{number * 100:.{digits}f}%"


def _number(value: Any, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    return "N/A" if not np.isfinite(number) else f"{number:.{digits}f}"


def _expected_range_chart(
    history: Optional[pd.DataFrame], row: pd.Series, *, color: str, bar_minutes: int
) -> None:
    """Historical price movement plus the projected, shaded high-low interval."""
    if history is None or history.empty:
        st.info("No candles are loaded for the historical price view.")
        return
    origin = pd.Timestamp(row["timestamp"])
    if origin.tzinfo is None:
        origin = origin.tz_localize("UTC")
    else:
        origin = origin.tz_convert("UTC")
    end = pd.Timestamp(row["forecast_end"])
    if end.tzinfo is None:
        end = end.tz_localize("UTC")
    else:
        end = end.tz_convert("UTC")
    past = history.loc[history.index <= origin].tail(240)
    if past.empty:
        st.info("The loaded candles start after this forecast origin; history cannot be shown.")
        return

    line = pd.DataFrame(
        {
            "timestamp": past.index,
            "close": past["close"].astype("float64").to_numpy(),
        }
    )
    current = float(row["btc_price"])
    high_price = float(row["expected_high"])
    low_price = float(row["expected_low"])
    median_price = float(row["expected_median"])
    band = pd.DataFrame(
        {
            "timestamp": [origin, end],
            "lower": [low_price, low_price],
            "upper": [high_price, high_price],
        }
    )
    markers = pd.DataFrame(
        [
            {"timestamp": origin, "value": current, "boundary": "Price at origin"},
            {"timestamp": end, "value": high_price, "boundary": "Expected high"},
            {"timestamp": end, "value": low_price, "boundary": "Expected low"},
            {"timestamp": end, "value": median_price, "boundary": "Forecast median"},
        ]
    )
    scale = alt.Scale(
        domain=["Price at origin", "Expected high", "Expected low", "Forecast median"],
        range=["#6B7280", "#2E7D32", "#C62828", color],
    )
    price_line = (
        alt.Chart(line)
        .mark_line(color="#9CA3AF", strokeWidth=1.6)
        .encode(
            x=alt.X("timestamp:T", title=None, axis=alt.Axis(format=TS_AXIS_FMT)),
            y=alt.Y("close:Q", title="Price (USDT)", scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("timestamp:T", title="timestamp", format=TS_TIP_FMT),
                alt.Tooltip("close:Q", title="close", format=",.2f"),
            ],
        )
    )
    shaded = (
        alt.Chart(band)
        .mark_area(opacity=0.16, color=color)
        .encode(
            x=alt.X("timestamp:T", title=None, axis=alt.Axis(format=TS_AXIS_FMT)),
            y=alt.Y("lower:Q", title="Price (USDT)", scale=alt.Scale(zero=False)),
            y2="upper:Q",
        )
    )
    rules = (
        alt.Chart(markers)
        .mark_rule(size=2, strokeDash=[4, 3])
        .encode(
            x="timestamp:T",
            y="value:Q",
            color=alt.Color("boundary:N", scale=scale, title=None),
            tooltip=[
                alt.Tooltip("boundary:N", title="level"),
                alt.Tooltip("value:Q", title="price", format=",.2f"),
            ],
        )
    )
    points = (
        alt.Chart(markers)
        .mark_circle(size=54)
        .encode(
            x="timestamp:T",
            y="value:Q",
            color=alt.Color("boundary:N", scale=scale, title=None),
        )
    )
    chart = alt.layer(price_line, shaded, rules, points).properties(height=360)
    st.altair_chart(chart, width="stretch")
    st.caption(
        f"The shaded band is the expected high-low interval from {fmt_ts(origin)} to "
        f"{fmt_ts(end)} ({int(row['horizon_bars'])} candles, "
        f"{float(row['horizon_bars']) * bar_minutes / 60.0:g}h). It is an estimated range, "
        "not a guaranteed boundary."
    )


def _expected_range_run_panel(ctx: Dict[str, Any], settings: Any) -> None:
    frame = ctx.get("data")
    with st.expander("Run expected price range", expanded=False):
        if frame is None or getattr(frame, "empty", True):
            st.warning("Load candles in the sidebar to run a range forecast.")
            return
        action = st.radio(
            "Action",
            ["Forecast at latest closed bar", "Walk-forward validation"],
            key="erange_action",
        )
        forecast_every = st.number_input(
            "Forecast every N bars",
            min_value=1,
            max_value=672,
            value=int(settings.walk_forward["forecast_every_bars"]),
            key="erange_forecast_every",
        )
        max_origins = st.number_input(
            "Maximum origins",
            min_value=10,
            max_value=2000,
            value=int(settings.walk_forward["max_origins"]),
            key="erange_max_origins",
        )
        if not st.button("Run expected price range", key="erange_run"):
            return
        try:
            from dataclasses import replace

            from src.expected_range.walk_forward import forecast_latest, run_walk_forward

            overrides = dict(settings.walk_forward)
            overrides["forecast_every_bars"] = int(forecast_every)
            overrides["max_origins"] = int(max_origins)
            run_settings = replace(settings, walk_forward=overrides)
            progress = st.progress(0.0, text="Starting...")

            def on_progress(message: str) -> None:
                progress.progress(0.5, text=str(message)[:180])

            if action.startswith("Forecast"):
                result = forecast_latest(
                    frame, settings=run_settings, progress=on_progress
                )
                summary = "Latest-candle forecast written to the append-only ledger."
            else:
                result = run_walk_forward(
                    frame, settings=run_settings, progress=on_progress
                )
                summary = f"Walk-forward validation wrote {result.n_predictions:,} forecasts."
            progress.progress(1.0, text="Complete")
            st.success(f"{summary} Experiment `{result.experiment_id}`.")
            st.cache_data.clear()
            st.rerun()
        except Exception as exc:  # noqa: BLE001 - surface the engine error, do not fake a result
            st.error(f"Expected price range run failed: {type(exc).__name__}: {exc}")


def _render_expected_price_range(ctx: Dict[str, Any]) -> None:
    """Additive section on Price & regimes. Never changes an existing signal."""
    st.subheader("EXPECTED PRICE RANGE")
    settings = expected_range_settings()
    bundle = expected_range_bundle()
    predictions = bundle.get("predictions", pd.DataFrame())
    joined = bundle.get("joined", pd.DataFrame())

    if predictions is None or predictions.empty:
        st.info(
            "No expected price range forecast is stored yet. Use **Run expected price range** "
            "below, or run `experiments/run_expected_range.py`."
        )
        _expected_range_run_panel(ctx, settings)
        return

    frame = predictions.copy()
    frame["_stamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["_stamp"])
    available = [h.label for h in settings.horizons if h.label in set(frame["horizon_label"])]
    if not available:
        st.info("The ledger has no rows for the configured horizons.")
        _expected_range_run_panel(ctx, settings)
        return
    default = settings.primary_horizon if settings.primary_horizon in available else available[0]
    horizon = st.selectbox(
        "Forecast horizon", available, index=available.index(default), key="erange_horizon"
    )
    subset = frame.loc[frame["horizon_label"] == horizon].sort_values("_stamp")
    row = subset.iloc[-1]
    details = describe_expected_range(row)
    horizon_bars = int(row["horizon_bars"])
    horizon_hours = float(horizon_bars) * float(settings.bar_minutes) / 60.0
    median = details["expected_median"]
    current = details["current_price"]
    if median > current * 1.0005:
        interpretation, color = "Bullish skew", "#2E7D32"
    elif median < current * 0.9995:
        interpretation, color = "Bearish skew", "#C62828"
    else:
        interpretation, color = "Neutral", "#6B7280"

    m1, m2, m3, m4 = st.columns(4, border=True)
    m1.metric("Current price", _price(current))
    m2.metric("Expected high", _price(details["expected_high"]))
    m3.metric("Expected low", _price(details["expected_low"]))
    m4.metric("Expected range", _price(details["expected_high"] - details["expected_low"]))
    m5, m6, m7, m8 = st.columns(4, border=True)
    m5.metric("Range width", _pct(details["range_width_pct"]))
    m6.metric("Confidence level", f"{details['confidence_pct']:.0f}% target")
    m7.metric("Forecast horizon", f"{horizon_bars} candles / {horizon_hours:g}h")
    m8.metric("Interpretation", interpretation)

    st.caption(
        f"Origin {fmt_ts(row['timestamp'])} · method `{row['selected_method']}` · "
        f"model `{row['model_version']}` · "
        f"{'conformal-calibrated' if details['calibrated'] else 'not yet calibrated'} · "
        f"research only"
    )
    history = data_tail(ctx, n=6000)
    from src.expected_range.reporting import staleness_note

    stale = staleness_note(predictions, history.index, horizon)
    if stale:
        st.warning(stale + " Refresh the ledger before treating the interval as current.")
    _expected_range_chart(history, row, color=color, bar_minutes=int(settings.bar_minutes))

    st.markdown("**Additional intelligence**")
    i1, i2, i3, i4 = st.columns(4, border=True)
    history_frame = history if history is not None and not history.empty else None
    trailing_range = np.nan
    if history_frame is not None:
        past = history_frame.loc[: pd.Timestamp(row["timestamp"])].tail(
            int(settings.features["range_windows"][0])
        )
        if not past.empty:
            trailing_range = float(((past["high"] - past["low"]) / past["close"]).median())
    ratio = (
        float(details["range_width_pct"]) / trailing_range
        if np.isfinite(trailing_range) and trailing_range > 0
        else np.nan
    )
    previous = previous_expected_range(predictions, row)
    prev_width = _safe_float_price(previous.get("range_width_pct")) if previous is not None else np.nan
    contraction = (
        (1.0 - float(details["range_width_pct"]) / prev_width)
        if np.isfinite(prev_width) and prev_width > 0
        else np.nan
    )
    expansion_state = (
        "N/A"
        if not np.isfinite(ratio)
        else "Expanding" if ratio > 1.15 else "Contracting" if ratio < 0.85 else "Stable"
    )
    i1.metric("Range expansion", expansion_state, f"{ratio:.2f}x recent" if np.isfinite(ratio) else None)
    i2.metric(
        "Range contraction",
        "Detected" if np.isfinite(contraction) and contraction > 0.05 else "No",
        f"{contraction * 100:.1f}% vs prior" if np.isfinite(contraction) else None,
    )
    span = details["expected_high"] - details["expected_low"]
    position = (
        (current - details["expected_low"]) / span if span > 0 else np.nan
    )
    i3.metric("Price position", f"{position:.2f}" if np.isfinite(position) else "N/A")
    i4.metric(
        "Regime adjustment",
        f"{row['market_regime']} / {row['vol_regime']}",
        f"target {float(row['target_coverage']) * 100:.0f}%",
    )
    st.caption(
        "Range expansion compares the forecast width with the median realized high-low "
        "range of recent closed candles. Price position is normalized to 0 at the expected "
        "low and 1 at the expected high; values outside [0, 1] mean spot is outside the band. "
        "Regime flags are causal model inputs, so no single volatility assumption is applied "
        "to bull, bear, sideways and high-volatility states."
    )
    width_history = subset.tail(30)[["_stamp", "range_width_pct"]].copy()
    width_history["range_width_pct"] = width_history["range_width_pct"] * 100.0
    width_history = width_history.set_index("_stamp").rename(
        columns={"range_width_pct": "Forecast range width (%)"}
    )
    if len(width_history) > 1:
        time_line_chart(width_history, height=200, y_title="Width (%)")

    st.markdown("**Historical validation (strictly out-of-sample)**")
    summary = expected_range_summary(joined, settings)
    if int(summary.get("n", 0)) < int(settings.evaluation["min_samples"]):
        st.warning(
            "This interval is **not yet validated**: only "
            f"{int(summary.get('n', 0))} matured out-of-sample observation(s) are stored "
            f"(minimum {settings.evaluation['min_samples']}). Do not treat the displayed "
            "confidence level as achieved coverage."
        )
    v1, v2, v3, v4 = st.columns(4, border=True)
    v1.metric("PICP (joint)", _pct(summary.get("picp_joint")))
    v2.metric("PICP upper / lower", f"{_pct(summary.get('picp_upper'), 1)} / {_pct(summary.get('picp_lower'), 1)}")
    v3.metric("MPIW", _pct(summary.get("mpiw_pct")))
    v4.metric("Coverage deviation", _pct(summary.get("coverage_deviation")))
    st.caption(
        f"Matured observations: {int(summary.get('n', 0)):,}. "
        f"Achieved joint coverage on conformal-calibrated rows: "
        f"{_pct(summary.get('picp_joint_calibrated'))}. "
        f"Mean interval score: {_number(summary.get('mean_interval_score'), 6)}. "
        f"Target confidence: {float(summary.get('target_coverage', settings.target_coverage)) * 100:.0f}%."
    )
    tables = expected_range_validation_tables(joined, settings)
    for title, key in (
        ("Coverage by market regime", "by_regime"),
        ("Coverage by volatility regime", "by_vol_regime"),
        ("Coverage by horizon", "by_horizon"),
        ("Candidate comparison", "by_method"),
    ):
        table = tables.get(key)
        if table is not None and not table.empty:
            st.markdown(f"**{title}**")
            st.dataframe(table, width="stretch", hide_index=True)
    _expected_range_run_panel(ctx, settings)


def _safe_float_price(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if np.isfinite(number) else float("nan")


def describe_expected_range(row: pd.Series) -> Dict[str, Any]:
    from src.expected_range.reporting import describe_row

    return describe_row(row)


def previous_expected_range(
    predictions: pd.DataFrame, row: pd.Series
) -> Optional[pd.Series]:
    from src.expected_range.reporting import previous_prediction

    return previous_prediction(predictions, row)


def expected_range_summary(joined: pd.DataFrame, settings: Any) -> Dict[str, Any]:
    from src.expected_range.reporting import validation_summary

    return validation_summary(joined, settings)


def expected_range_validation_tables(joined: pd.DataFrame, settings: Any) -> Dict[str, pd.DataFrame]:
    from src.expected_range.reporting import validation_bundle

    return validation_bundle(joined, settings)


def page_price(ctx: Dict[str, Any]) -> None:
    st.header("Price and regimes")
    preds = read_csv(out_path(ctx["cfg"], "predictions_csv", "regime_predictions.csv"))
    if preds is None or preds.empty:
        st.warning("`outputs/regime_predictions.csv` not found. Run `train.py` first.")
        _render_expected_price_range(ctx)
        return

    if "timestamp" in preds.columns:
        preds["timestamp"] = pd.to_datetime(preds["timestamp"], utc=True, errors="coerce")
        preds = preds.sort_values("timestamp")

    label_col = "regime_label" if "regime_label" in preds.columns else "regime_key"
    win = st.slider("Last N bars", 200, min(20000, max(200, len(preds))),
                    min(3000, len(preds)), step=100)
    view = preds.tail(win)

    fig_cols = st.columns([3, 2])
    with fig_cols[0]:
        price_col = "close" if "close" in view.columns else None
        if price_col is not None:
            time_line_chart(
                view.set_index("timestamp")[[price_col]], height=380, y_title=price_col
            )
        else:
            st.info("No `close` column in the predictions export; showing the probability series.")
    with fig_cols[1]:
        prob_cols = [c for c in view.columns if c.startswith("p_state_")]
        if prob_cols:
            time_line_chart(view.set_index("timestamp")[prob_cols], height=380)

    st.subheader("Regime mix")
    counts = view[label_col].value_counts()
    st.bar_chart(counts.rename("bars").to_frame())

    _render_expected_price_range(ctx)


@st.cache_data(show_spinner="Loading HMM labels...")
def load_hmm_labels(path: str) -> Optional[pd.DataFrame]:
    """Regime labels indexed by timestamp, or ``None`` if the file is unusable.

    Optional throughout: the detectors run off the candles alone, so a missing or
    mismatched prediction file degrades the page to "no HMM column" rather than failing it.
    """
    frame = read_csv(path)
    if frame is None or frame.empty or "timestamp" not in frame.columns:
        return None
    if "regime_key" not in frame.columns:
        return None
    out = frame[["timestamp", "regime_key"]].copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    out = out.dropna(subset=["timestamp"]).set_index("timestamp")
    out.index.name = None
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="last")]
    return out.sort_index()


def _known_fields(
    params_cls: type, config_block: Optional[Dict[str, Any]]
) -> tuple[Dict[str, Any], List[str]]:
    """Split a config block into constructor fields and keys the class does not accept.

    An unrecognised key is dropped rather than passed through, because forwarding it would
    raise ``TypeError`` and take the whole page down. It is also *reported* rather than
    dropped in silence: a typo'd key means the reader believes a setting is in effect when it
    is not, which is exactly the kind of quiet wrong number this project keeps guarding
    against.
    """
    import dataclasses

    block = dict(config_block or {})
    names = {f.name for f in dataclasses.fields(params_cls)}
    known = {k: v for k, v in block.items() if k in names}
    return known, sorted(set(block) - names)


@st.cache_data(show_spinner="Running change detectors...")
def run_change_detection(
    ohlcv: pd.DataFrame,
    input_name: str,
    agreement_window_bars: int,
    min_separation_bars: int,
    hmm_tolerance_bars: int,
    vol_window: int,
    cusum_h: float,
    cusum_k: float,
    cusum_cooldown: int,
    bocpd_threshold: float,
    bocpd_expected_run: float,
    require_direction_agreement: bool,
    center_window: Optional[int],
    hmm: Optional[pd.DataFrame],
    base_cfg: Optional[Dict[str, Any]] = None,
    cusum_reset_factor: float = 0.0,
    cusum_mode: str = "two_sided",
    cusum_min_observations: Optional[int] = None,
    bocpd_max_run_length: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Run both detectors and the confirmation engine over the active candles.

    Cached because the engine's own scale/prior fitting is pure and deterministic: the same
    candles and the same settings always give the same readings, so re-running on every
    Streamlit interaction would burn CPU to reproduce a result already on screen.

    Parameters are passed explicitly rather than read from the config inside, so the cache
    key covers every input that can change the answer. Reading config from inside would let
    a config edit silently return a stale cached frame.

    ``base_cfg`` is the whole ``change_detection`` config section, and the sliders override
    only the handful of fields they actually expose. Forwarding the rest matters: dropping
    them would silently reset ``fit_scale``, ``scale_prefix_window``, ``mode``,
    ``min_observations``, ``prior_prefix_window``, ``max_run_length`` and the rest back to
    their dataclass defaults, so the page would be reporting numbers produced by a different
    model than the one the config describes.
    """
    from src.change_detection import (
        BOCPDParams,
        CUSUMParams,
        ChangeDetectionEngine,
        EngineParams,
        prepare_inputs,
    )

    base_cfg = dict(base_cfg or {})

    try:
        prepared = prepare_inputs(ohlcv, vol_window=int(vol_window))
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}

    min_observations = int(base_cfg.get("min_observations", 96))
    cusum_fields, cusum_ignored = _known_fields(CUSUMParams, base_cfg.get("cusum"))
    min_obs = int(cusum_min_observations if cusum_min_observations is not None else min_observations)
    cusum_fields.update(
        h=float(cusum_h),
        k=float(cusum_k),
        cooldown_bars=int(cusum_cooldown),
        min_observations=min_obs,
        input_name=input_name,
        reset_factor=float(cusum_reset_factor or 0.0),
        mode=str(cusum_mode or cusum_fields.get("mode", "two_sided")),
    )
    cusum_ui = (base_cfg.get("cusum_ui") or {})
    for key, val in cusum_ui.items():
        if val is not None:
            cusum_fields[key] = val
    bocpd_fields, bocpd_ignored = _known_fields(BOCPDParams, base_cfg.get("bocpd"))
    bocpd_fields.update(
        change_threshold=float(bocpd_threshold),
        min_observations=min_observations,
        input_name=input_name,
    )
    if bocpd_max_run_length is not None:
        bocpd_fields["max_run_length"] = int(bocpd_max_run_length)
    if bocpd_expected_run:
        # `expected_run_length` wins over `hazard` inside BOCPDParams, and it is the legible
        # unit to expose; both are sent so the config's `hazard` is not silently discarded.
        bocpd_fields["expected_run_length"] = float(bocpd_expected_run)

    # Pass through any additional BOCPD fields the UI may expose (timeline page), so
    # session overrides do not silently drop legitimate parameters.
    for key in ("max_run_length", "prior_alpha", "prior_beta", "prior_mu",
                "prior_kappa", "prior_var", "prior_strength", "prior_prefix_window",
                "fit_prior", "hazard", "hazard_mode", "max_hazard"):
        if base_cfg.get("bocpd", {}).get(key) is not None:
            bocpd_fields.setdefault(key, base_cfg["bocpd"][key])
    bocpd_ui = (base_cfg.get("bocpd_ui") or {})  # allow UI to inject session overrides
    for key, val in bocpd_ui.items():
        if val is not None:
            bocpd_fields[key] = val

    # realized_vol is non-negative, so its CUSUM accumulator ramps without bound unless a
    # trailing mean is removed first. The config carries the measured 512; the slider only
    # overrides it.
    overrides: Dict[str, Any] = {
        name: dict((block or {}))
        for name, block in (base_cfg.get("input_overrides") or {}).items()
    }
    if input_name == "realized_vol" and center_window:
        overrides.setdefault(input_name, {}).setdefault("cusum", {})["center_window"] = int(
            center_window
        )

    try:
        params = EngineParams(
            input_name=input_name,
            cusum=CUSUMParams(**cusum_fields),
            bocpd=BOCPDParams(**bocpd_fields),
            agreement_window_bars=int(agreement_window_bars),
            min_separation_bars=int(min_separation_bars),
            hmm_transition_tolerance_bars=int(hmm_tolerance_bars),
            require_direction_agreement=bool(require_direction_agreement),
            input_overrides=overrides,
        )
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}

    # HMM labels are trimmed to the candles actually being scanned. The engine deliberately
    # refuses a prediction file that is not exactly co-indexed with the input -- an
    # approximate join would misalign regime labels by a bar -- so the caller has to bring
    # the labels down to the same window. The holdout is only 5,000 bars of a 247,000-bar
    # series, so this is the normal case, not an edge case.
    overlap_note = ""
    labels = hmm
    if labels is not None:
        labels = labels.reindex(prepared.frame.index)
        shared = int(labels["regime_key"].notna().sum())
        if shared == 0:
            labels = None
            overlap_note = (
                "HMM labels share no timestamps with these candles, so the regime column is "
                "omitted. The model was probably trained on a different series."
            )
        else:
            labels = labels.dropna()
            overlap_note = (
                f"HMM labels cover {shared:,} of {len(prepared.frame):,} bars in this "
                f"window ({100.0 * shared / len(prepared.frame):.0f}%); the rest are "
                "unlabelled. That is expected -- the holdout file spans only part of this "
                "series."
            )

    try:
        engine = ChangeDetectionEngine(params)
        results = engine.run(inputs=prepared, hmm=labels)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}

    return {
        "online": results["online"],
        "evaluation": results["evaluation"],
        # The engine keeps the prepared inputs in its own frame rather than merging them into
        # `online`, because the detector columns are not inputs. The page still has to show
        # what the detectors saw, so it is returned separately.
        "inputs": results["inputs"],
        "events": engine.events(results),
        "warmup_bars": int(prepared.warmup_bars),
        "overlap_note": overlap_note,
        "ignored_config_keys": [f"{name}.{key}" for name, keys in
                                (("cusum", cusum_ignored), ("bocpd", bocpd_ignored))
                                for key in keys],
    }


@st.cache_data(show_spinner="Running PELT change-point segmentation...")
def run_pelt_detection(
    frame: pd.DataFrame,
    inputs: pd.DataFrame,
    online: pd.DataFrame,
    warmup_bars: int,
    mode: str,
    feature: Tuple[str, ...],
    cost_model: str,
    penalty: float,
    min_size: int,
    jump: int,
    window_length: int,
    eval_frequency: int,
    confirmation_tolerance_bars: int,
    confirmation_min_evals: int,
    scale_prefix_window: int,
    matching_window_bars: int,
    seed: int,
) -> Optional[Dict[str, Any]]:
    """Run PELT (offline or causal trailing-window) over the analysed slice.

    The signal is the prepared inputs from the change-detection run (``inputs``), trimmed to
    the bars after feature warm-up, so the page presents one detector's view of the *same*
    series the page already shows. ``online`` is the engine's full frame (features not used,
    but its CUSUM/BOCPD firing flags are the raw per-detector alarms), and the CUSUM/BOCPD
    event positions are re-based onto the PELT slice's origin so ``bar_index`` distances are
    comparable in the comparison table.

    Cached on every parameter, so a slider change is a cache miss and the work happens once.
    The run itself is deliberately *not* triggered on every interaction: it is started by the
    explicit **Run PELT** button on the page.
    """
    try:
        from src.change_detection import PELTDetector, PELTParams

        params = PELTParams(
            cost_model=str(cost_model),
            penalty=float(penalty),
            min_size=int(min_size),
            jump=int(jump),
            window_length=int(window_length),
            eval_frequency=int(eval_frequency),
            confirmation_tolerance_bars=int(confirmation_tolerance_bars),
            confirmation_min_evals=int(confirmation_min_evals),
            feature=tuple(feature),
            scale_prefix_window=int(scale_prefix_window),
            matching_window_bars=int(matching_window_bars),
            seed=int(seed),
        )
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}

    features = list(params.feature)
    missing = [c for c in features if c not in inputs.columns]
    if missing:
        return {"error": f"PELT feature(s) {missing} were not prepared by this dataset"}
    origin = int(warmup_bars)
    signal = inputs[features].iloc[origin:]
    if len(signal) < 2 * params.min_size + 1:
        return {
            "error": (
                f"PELT needs at least {2 * params.min_size + 1} bars after warm-up "
                f"({origin} bars) to form one two-segment segmentation; only {len(signal)} "
                "remain. Shorten min_size or scan more candles."
            )
        }

    # Raw per-detector alarms, re-based onto the PELT slice so distances mean the same thing
    # for all three detectors. The confirmed events are a shared verdict, not a per-detector
    # alarm, so matching uses the raw flags exactly like the page's own per-detector table.
    cusum_rel = np.flatnonzero(
        online["cusum_detected"].to_numpy(dtype=bool)
    ) - origin
    bocpd_rel = np.flatnonzero(
        online["bocpd_detected"].to_numpy(dtype=bool)
    ) - origin
    cusum_events = pd.DataFrame({"bar_index": cusum_rel[cusum_rel >= 0].astype(int)})
    bocpd_events = pd.DataFrame({"bar_index": bocpd_rel[bocpd_rel >= 0].astype(int)})

    hmm_regime = None
    if "hmm_regime" in online.columns and online["hmm_regime"].notna().any():
        hmm_regime = online["hmm_regime"]

    detector = PELTDetector(params)
    try:
        if mode == "offline":
            result = detector.offline(
                signal, hmm_regime=hmm_regime,
                cusum_events=cusum_events, bocpd_events=bocpd_events,
            )
            pelt_events = result.breakpoints
            diagnostic_events = pelt_events
            n_evaluations = None
        else:
            result = detector.causal(
                signal, hmm_regime=hmm_regime,
                cusum_events=cusum_events, bocpd_events=bocpd_events,
            )
            pelt_events = result.events
            diagnostic_events = pelt_events
            n_evaluations = int(result.n_evaluations)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}

    # The causal event tracker calls its column ``status`` while the offline breakpoint
    # frame calls it ``event_status``; unify on ``event_status`` so the page (charts,
    # tables, CSV export) only ever deals with one name.
    if pelt_events is not None and "event_status" not in pelt_events.columns and "status" in pelt_events.columns:
        pelt_events = pelt_events.assign(
            event_status=pelt_events["status"].map(lambda s: str(s).lower())
        )

    try:
        from src.change_detection import compare_with_cusum_bocpd

        comparison = compare_with_cusum_bocpd(
            pelt_events, cusum_events, bocpd_events,
            window_bars=params.matching_window_bars,
            span_bars=max(len(signal), 1),
        )
    except Exception as exc:
        comparison = {"error": f"{type(exc).__name__}: {exc}"}

    return {
        "mode": mode,
        "params": {
            "cost_model": params.cost_model,
            "penalty": float(params.penalty),
            "min_size": int(params.min_size),
            "jump": int(params.jump),
            "window_length": int(params.window_length),
            "eval_frequency": int(params.eval_frequency),
            "confirmation_tolerance_bars": int(params.confirmation_tolerance_bars),
            "confirmation_min_evals": int(params.confirmation_min_evals),
            "feature": params.feature_name,
            "matching_window_bars": int(params.matching_window_bars),
            "seed": int(params.seed),
        },
        "segments": result.segments,
        "evaluations": result.evaluations if mode == "causal" else None,
        "events": pelt_events,
        "n_evaluations": n_evaluations,
        "n_evaluated_bars": int(result.n_evaluated_bars),
        "runtime_ms": float(result.runtime_ms),
        "signal_start_index": origin,
        "comparison": comparison,
    }


def change_detectors_at(
    ctx: Dict[str, Any],
    ohlcv: pd.DataFrame,
    pos: int,
    resolved: pd.Timestamp,
    *,
    cusum_values: Optional[Dict[str, Any]] = None,
    bocpd_threshold: Optional[float] = None,
    matching_window: Optional[int] = None,
) -> Dict[str, Any]:
    """Both change detectors' point-in-time verdicts at bar ``pos``.

    The slice happens *before* anything is computed: ``ohlcv.iloc[:pos + 1]`` discards every
    candle after the requested time, then the detectors run over what remains. Running the
    detectors over the full window and reading bar ``pos`` would happen to give the same
    answer for these two causal detectors, but it would still compute on the future, which is
    exactly what this page promises not to do -- so the truncate-then-run order is the point,
    not an implementation detail.

    The keyword-only overrides are the Timeline's *session* controls: a CUSUM preset, a
    BOCPD threshold, or a matching window picked in the sidebar for this visit. Anything the
    caller does not pass falls back to the config, so with no overrides this is exactly the
    configured model. They are never written back to ``config/default.yaml``.

    Returns ``{"error": ...}`` on failure so the caller can report it without the page dying.
    """
    cd = ctx["cfg"].get("change_detection") or {}
    engine_cfg = dict(cd.get("engine") or {})
    cusum_cfg = dict(cd.get("cusum") or {})
    bocpd_cfg = dict(cd.get("bocpd") or {})
    config_center = (
        ((cd.get("input_overrides") or {}).get("realized_vol") or {}).get("cusum") or {}
    ).get("center_window")

    # Effective session values: preset/session first, config as the fallback.
    eff_h = float(cusum_values["h"]) if cusum_values else float(cusum_cfg.get("h", 5.0))
    eff_k = float(cusum_values["k"]) if cusum_values else float(cusum_cfg.get("k", 1.25))
    eff_cooldown = (
        int(cusum_values["cooldown_bars"])
        if cusum_values
        else int(cusum_cfg.get("cooldown_bars", 12))
    )
    eff_reset = (
        float(cusum_values["reset_factor"])
        if cusum_values
        else float(cusum_cfg.get("reset_factor") or 0.0)
    )
    eff_threshold = (
        float(bocpd_threshold)
        if bocpd_threshold is not None
        else float(bocpd_cfg.get("change_threshold", 0.05))
    )
    eff_window = (
        int(matching_window)
        if matching_window
        else int(engine_cfg.get("agreement_window_bars", 8))
    )

    # The config's declared input, not the change page's selector: this page answers "what do
    # the detectors think under the configured model", and silently swapping inputs would make
    # the two pages report on different detectors.
    input_name = str(cd.get("input_name") or "log_return_1")
    prefix = ohlcv.iloc[: pos + 1]
    if len(prefix) < 512:
        # The CUSUM needs its feature warm-up and the BOCPD needs its 256-bar prior prefix;
        # below that there is simply no scored bar to report, and saying "clear" would be a
        # claim about a detector that never ran.
        return {"error": "too_little_history", "bars_before": len(prefix)}

    payload = run_change_detection(
        prefix,
        input_name,
        eff_window,
        int(engine_cfg.get("min_separation_bars", 12)),
        int(engine_cfg.get("hmm_transition_tolerance_bars", 4)),
        int(cd.get("vol_window") or 96),
        eff_h,
        eff_k,
        eff_cooldown,
        eff_threshold,
        float(bocpd_cfg.get("expected_run_length") or 100.0),
        bool(engine_cfg.get("require_direction_agreement", True)),
        float(config_center) if config_center else None,
        None,  # HMM labels are the Timeline's own subject and are shown separately
        cd,
        cusum_reset_factor=eff_reset,
    )
    if payload is None:
        return {"error": "no_result"}
    if "error" in payload:
        return {"error": payload["error"]}

    from src.change_detection import ChangeStatus

    online = payload["online"]
    warmup = int(payload["warmup_bars"])
    scored = online.iloc[warmup:]
    if scored.empty:
        return {"error": "all_bars_warmup", "warmup_bars": warmup}

    row = scored.iloc[-1]
    events = payload["events"]
    # `engine.events()` returns an empty frame when nothing was confirmed; if it lacks the
    # column entirely the comparisons below would raise, so treat both as "no events".
    if not isinstance(events, pd.DataFrame) or "timestamp" not in events.columns:
        events = pd.DataFrame(columns=["timestamp", "direction", "cusum_score"])
    before = events[events["timestamp"] <= resolved] if len(events) else events
    last_confirmed = before.iloc[-1] if len(before) else None
    after = events[events["timestamp"] > resolved] if len(events) else events

    return {
        "online": online,
        "scored": scored,
        "warmup_bars": warmup,
        "input_name": input_name,
        "cusum_h": eff_h,
        "cusum_k": eff_k,
        "cusum_cooldown": eff_cooldown,
        "cusum_reset_factor": eff_reset,
        "bocpd_threshold": eff_threshold,
        "agreement_window": eff_window,
        "cusum_fire": bool(row.get("cusum_detected", False)),
        "bocpd_fire": bool(row.get("bocpd_detected", False)),
        "status_label": str(row.get("change_status_label", "none")),
        "direction": str(row.get("change_direction", "none")),
        "cusum_score": float(row.get("cusum_change_score", np.nan)),
        "bocpd_prob": float(row.get("bocpd_change_probability", np.nan)),
        "cusum_positive": float(row.get("cusum_positive", np.nan)),
        "cusum_negative": float(row.get("cusum_negative", np.nan)),
        "bocpd_run_length": float(row.get("bocpd_expected_run_length", np.nan)),
        "input_value": float(row.get("input_value", np.nan)),
        "confirmed_before": last_confirmed,
        "confirmed_after": after,
        "total_confirmed": int(
            (scored["change_status"].astype(int) == int(ChangeStatus.CONFIRMED_CHANGE)).sum()
        ),
        "bars_scored": len(scored),
        # The engine's own debounced event log plus the prepared inputs the detectors read;
        # the Timeline's comparison workspace and per-detector input table are built from them.
        "engine_events": events,
        "inputs": payload.get("inputs"),
    }


# Cached because the walk is the Timeline's most expensive read: ~193 PELT fits
# at the default 10k history, ~65s. Streamlit re-runs it on *every* interaction
# otherwise, even when the slice and the session controls did not change. The
# cache key covers the frame, the queried bar and every parameter that changes
# the walk, so a changed slice or setting recomputes; config/default.yaml is
# never touched either way.
@st.cache_data(show_spinner="Running PELT at that bar...")
def pelt_at_timeline(
    ohlcv: pd.DataFrame,
    pos: int,
    *,
    cost_model: str,
    penalty: float,
    min_size: int,
    window_length: int,
    eval_frequency: int,
    feature: str = "standardized_return",
) -> Dict[str, Any]:
    """PELT's causal walk over the truncated prefix, read at bar ``pos``.

    Runs the same trailing-window walk as the Change detection page, but on the Timeline's
    truncated prefix so the reading is causal. Returns the walk's state at the queried bar:
    the most recent event, the current live candidate, and the segmentation.
    """
    from src.change_detection import PELTDetector, PELTParams
    from src.change_detection.features import prepare_inputs

    prefix = ohlcv.iloc[: pos + 1]
    if len(prefix) < 512:
        return {"error": "too_little_history", "bars_before": len(prefix)}

    prepared = prepare_inputs(prefix, vol_window=96, inputs=(feature,))
    inputs = prepared.frame
    warmup = int(prepared.warmup_bars)
    signal = inputs[feature].iloc[warmup:].to_frame()

    params = PELTParams(
        feature=(feature,), cost_model=cost_model, penalty=float(penalty),
        min_size=int(min_size), jump=5, window_length=int(window_length),
        eval_frequency=int(eval_frequency), matching_window_bars=8,
    )
    result = PELTDetector(params).causal(signal)

    events = result.events
    live = result.evaluations.iloc[-1] if len(result.evaluations) else None

    return {
        "error": None,
        "events": events,
        "evaluations": result.evaluations,
        "segments": result.segments,
        "live_candidate_index": (
            int(live["live_candidate_index"]) if live is not None and pd.notna(live["live_candidate_index"]) else None
        ),
        "live_candidate_timestamp": (
            signal.index[int(live["live_candidate_index"])]
            if live is not None and pd.notna(live["live_candidate_index"]) else None
        ),
        "detection_delay_bars": (
            int(live["detection_delay_bars"]) if live is not None and pd.notna(live["detection_delay_bars"]) else None
        ),
        "n_events": len(events),
        "n_evaluations": int(result.n_evaluations),
        "warmup_bars": warmup,
        "bars_scored": len(signal),
        "runtime_ms": float(result.runtime_ms),
        "cost_model": cost_model,
        "penalty": float(penalty),
        "min_size": int(min_size),
        "window_length": int(window_length),
        "eval_frequency": int(eval_frequency),
    }


def _detector_chart(
    frame: pd.DataFrame,
    value_columns: List[str],
    *,
    height: int = 300,
    y_title: str = "",
    rules: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Multi-series line chart, one y scale per series, with optional threshold rules.

    The scales are deliberately resolved to ``independent``: detector statistics live at very
    different magnitudes (a change probability in 0..1 beside a CUSUM accumulator in single
    digits), and sharing one axis would flatten the probability trace into the baseline. The
    cost is that two lines on the same chart are not directly comparable in height -- each
    series' own scale is labelled in the tooltip, and the threshold rules are drawn against
    the axis they belong to.
    """
    if frame is None or frame.empty:
        return
    long = (
        frame[value_columns]
        .reset_index(names="timestamp")
        .melt(id_vars="timestamp", var_name="series", value_name="value")
    )
    base = (
        alt.Chart(long)
        .mark_line()
        .encode(
            x=alt.X("timestamp:T", title=None, axis=alt.Axis(format=TS_AXIS_FMT)),
            y=alt.Y("value:Q", title=y_title or None, scale=alt.Scale(zero=False)),
            color=alt.Color("series:N", title=None),
            tooltip=[
                alt.Tooltip("timestamp:T", title="timestamp", format=TS_TIP_FMT),
                alt.Tooltip("series:N", title=None),
                alt.Tooltip("value:Q", title=None, format="%.5f"),
            ],
        )
    )
    layers = [base]
    for rule in rules or []:
        layers.append(
            alt.Chart(pd.DataFrame([{"y": rule["y"]}])).mark_rule(
                color=rule.get("color", "red"), strokeDash=[4, 3], opacity=0.7
            ).encode(y=alt.datum(rule["y"], type="quantitative"))
        )
    st.altair_chart(alt.layer(*layers).resolve_scale(y="independent").properties(height=height),
                    width="stretch")


_PELT_STATUS_SCALE = alt.Scale(
    domain=["historical", "provisional", "confirmed"],
    range=["#8A8F98", "#F39C12", "#00A65A"],
)


def _pelt_marker_chart(
    series: pd.Series,
    markers: pd.DataFrame,
    *,
    y_title: str,
    tooltip_cols: Sequence[str],
) -> alt.LayerChart:
    """Line chart with PELT breakpoint markers coloured by their event status.

    Markers sit on the value of the line at the breakpoint bar. Tooltips separate the
    estimated breakpoint (when the structure changed) from the detection time (when a
    window existed that revealed it) for causal runs.
    """
    frame = series.to_frame(name="value")
    frame.index = pd.to_datetime(frame.index, utc=True)
    long = frame.reset_index(names="timestamp")
    base = (
        alt.Chart(long)
        .mark_line()
        .encode(
            x=alt.X("timestamp:T", title=None, axis=alt.Axis(format=TS_AXIS_FMT)),
            y=alt.Y("value:Q", title=y_title or None, scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("timestamp:T", title="timestamp", format=TS_TIP_FMT),
                alt.Tooltip("value:Q", title=y_title or "value", format="%.4f"),
            ],
        )
    )
    pts = (
        alt.Chart(markers)
        .mark_point(filled=True, size=90)
        .encode(
            x=alt.X("timestamp:T", title=None),
            y=alt.Y("value:Q", title=None),
            color=alt.Color("event_status:N", title=None, scale=_PELT_STATUS_SCALE),
            tooltip=_pelt_marker_tooltip(tooltip_cols),
        )
    )
    return alt.layer(base, pts).properties(height=320)


def _pelt_marker_tooltip(cols: Sequence[str]) -> List[alt.Tooltip]:
    """Tooltip fields for a PELT marker, with the breakpoint/detection split legible."""
    tip: List[alt.Tooltip] = [
        alt.Tooltip("timestamp:T", title="estimated breakpoint", format=TS_TIP_FMT),
        alt.Tooltip("value:Q", title="value", format="%.4f"),
        alt.Tooltip("event_status:N", title="status"),
    ]
    named = {
        "detection_timestamp": ("T", "detection time"),
        "first_estimated_timestamp": ("T", "first estimated"),
        "detection_delay_bars": ("Q", "detection delay (bars)"),
    }
    for col in cols:
        if col in ("timestamp", "value", "event_status"):
            continue
        if col in named:
            typ, title = named[col]
            tip.append(
                alt.Tooltip(f"{col}:{typ}", title=title, format=TS_TIP_FMT if typ == "T" else ".0f")
            )
    return tip


def _pelt_feature_chart(frame: pd.DataFrame, markers: pd.DataFrame) -> None:
    """The feature(s) PELT segmented, with vertical rule marks at breakpoint timestamps."""
    if frame is None or frame.empty:
        return
    view = frame.copy()
    view.index = pd.to_datetime(view.index, utc=True)
    long = view.reset_index(names="timestamp").melt(
        id_vars="timestamp", var_name="series", value_name="value"
    )
    base = (
        alt.Chart(long)
        .mark_line()
        .encode(
            x=alt.X("timestamp:T", title=None, axis=alt.Axis(format=TS_AXIS_FMT)),
            y=alt.Y("value:Q", title=None, scale=alt.Scale(zero=False)),
            color=alt.Color("series:N", title=None),
            tooltip=[
                alt.Tooltip("timestamp:T", title="timestamp", format=TS_TIP_FMT),
                alt.Tooltip("series:N", title=None),
                alt.Tooltip("value:Q", title=None, format="%.5f"),
            ],
        )
    )
    rules = (
        alt.Chart(markers[["timestamp", "event_status"]])
        .mark_rule(opacity=0.6)
        .encode(
            x=alt.X("timestamp:T", title=None),
            color=alt.Color(
                "event_status:N", title=None,
                legend=alt.Legend(orient="bottom", title="status"),
            ),
            tooltip=[
                alt.Tooltip("timestamp:T", title="estimated breakpoint", format=TS_TIP_FMT),
                alt.Tooltip("event_status:N", title="status"),
            ],
        )
    )
    st.altair_chart(alt.layer(base, rules).properties(height=300), width="stretch")


def page_change_detection(ctx: Dict[str, Any]) -> None:
    st.header("Regime change detection")
    st.caption(
        "Two independent detectors watch a single prepared input and have to **agree, close "
        "together in time, and point the same way** before anything is called a confirmed "
        "change. Either one firing alone stays provisional."
    )
    st.info(
        "**This is not a backtest.** No position is opened, no capital is at risk, and no "
        "PnL is calculated. NOT MEASURED - this project has no trading layer."
    )
    st.warning(
        "**These detectors are not yet validated on BTC/USDT.** They are calibrated on "
        "synthetic scenarios with known change points. Event counts on real data below show "
        "what the detectors do on this tape, not that they are right about it. Do not read "
        "a quiet detector as a healthy one."
    )

    # Read once, wide enough for the largest window the slider offers. Reading 4,000 here and
    # then allowing an 8,000-bar scan would silently cap the request at 4,000, so the control
    # would be lying about the window the reader is looking at.
    ohlcv = data_tail(ctx, n=8000)
    if ohlcv is None or ohlcv.empty:
        st.warning(
            "No usable OHLCV data. Upload a CSV/Parquet file in the sidebar, or fix the "
            "data path."
        )
        return

    cfg = ctx["cfg"]
    cd = cfg.get("change_detection") or {}
    cusum_cfg = dict(cd.get("cusum") or {})
    bocpd_cfg = dict(cd.get("bocpd") or {})
    engine_cfg = dict(cd.get("engine") or {})
    # realized_vol's centering is an input override in the config, not a top-level CUSUM
    # field, so it is read from where the config actually puts it.
    config_center = (
        ((cd.get("input_overrides") or {}).get("realized_vol") or {}).get("cusum") or {}
    ).get("center_window")

    st.sidebar.subheader("Change detection")
    st.sidebar.caption(
        "Defaults come from `config/default.yaml`. Every control here is live -- changing one "
        "re-runs both detectors, so treat what you see as a response to these settings, not "
        "as a settled measurement."
    )
    from src.change_detection import INPUT_NAMES as _INPUT_NAMES

    input_name = st.sidebar.selectbox(
        "Detector input", list(_INPUT_NAMES), index=0,
        help="log_return_1: raw log returns. realized_vol: rolling absolute return, "
             "non-negative. standardized_return: returns divided by their own realized "
             "volatility, so it is the only one already on a unit scale.",
    )
    bars = st.sidebar.slider("Candles to scan", 500, 8000, 3000, step=500)
    vol_window = st.sidebar.select_slider(
        "Volatility window (bars)", [48, 96, 192, 384, 768], value=96,
        help="Length of the rolling window behind realized_vol and standardized_return. "
             "Longer is smoother and slower; the settings in config/default.yaml assume 96.",
    )

    with st.sidebar.expander("CUSUM"):
        cusum_h = st.slider("Threshold h", 1.0, 20.0, float(cusum_cfg.get("h", 5.0)), 0.5)
        cusum_k = st.slider("Slack k", 0.1, 6.0, float(cusum_cfg.get("k", 1.25)), 0.25)
        cusum_cooldown = st.slider(
            "Cooldown (bars)", 0, 240, int(cusum_cfg.get("cooldown_bars", 12)), 1,
            help="Bars after an alarm during which further alarms are suppressed.",
        )
    with st.sidebar.expander("BOCPD"):
        bocpd_threshold = st.slider(
            "Change probability threshold", 0.01, 0.50,
            float(bocpd_cfg.get("change_threshold", 0.05)), 0.01,
        )
        bocpd_expected_run = st.slider(
            "Expected run length (bars)", 20.0, 1000.0,
            float(bocpd_cfg.get("expected_run_length") or 100.0), 10.0,
            help="The hazard is the reciprocal of this. A longer expected run means fewer, "
                 "more deliberate changes.",
        )
    with st.sidebar.expander("Confirmation"):
        agreement_window = st.slider(
            "Agreement window (bars)", 1, 400,
            max(int(engine_cfg.get("agreement_window_bars", 8)), 1), 1,
            help="How far apart the two detectors' alarms may be and still count as the "
                 "same change. The config default is 8, which is tight: CUSUM and BOCPD "
                 "often differ by tens of bars on the same shift, so a small window here "
                 "suppresses most confirmations.",
        )
        min_separation = st.slider(
            "Minimum spacing (bars)", 0, 240,
            int(engine_cfg.get("min_separation_bars", 12)), 1,
            help="Debounce. Two alarms closer than this are one event.",
        )
        hmm_tolerance = st.slider(
            "HMM match tolerance (bars)", 0, 48,
            int(engine_cfg.get("hmm_transition_tolerance_bars", 4)), 1,
        )
        require_direction = st.checkbox(
            "Require agreeing direction", value=bool(engine_cfg.get("require_direction_agreement", True)),
            help="Off reports the CUSUM side without checking the recent level moved that "
                 "way.",
        )
        center_window = None
        if input_name == "realized_vol":
            st.sidebar.caption(
                "realized_vol is non-negative, so it needs a trailing mean removed or its "
                "CUSUM accumulator ramps forever. A window far longer than the noise scale "
                "works; a short one absorbs the shift you are looking for."
            )
            center_window = st.slider(
                "Center window (bars)", 96, 2048, int(config_center or 512), 64,
                help="Trailing bars used for the mean subtraction. Measured: 512 works, 96 "
                     "does not.",
            )

    # ---- PELT settings ------------------------------------------------------
    # PELT is a *batch* segmenter, so unlike the two online detectors it is not run on every
    # sidebar tick: its controls configure a run that the button in the body starts.
    pelt_cfg = dict(cd.get("pelt") or {})
    pelt_scale_prefix = int(pelt_cfg.get("scale_prefix_window", 256))
    with st.sidebar.expander("PELT (third detector)"):
        pelt_mode = st.radio(
            "Mode",
            ["causal", "offline"],
            index=0 if str(pelt_cfg.get("mode", "causal")) != "offline" else 1,
            help="offline segments the whole interval at once (retrospective only -- "
                 "breakpoints can depend on later bars). causal walks one trailing window "
                 "at a time and only ever uses bars up to the evaluation timestamp.",
        )
        pelt_feature = st.selectbox(
            "Input(s)",
            ["standardized_return", "log_return_1", "realized_vol",
             "standardized_return + realized_vol"],
            index=0,
            help="The multivariate combination is scaled by a causal warm-up-then-frozen "
                 "estimate so no column dominates the segment cost.",
        )
        pelt_cost = st.selectbox(
            "Cost model", ["l2", "l1", "rbf"],
            index=["l2", "l1", "rbf"].index(str(pelt_cfg.get("cost_model", "l2"))),
            help="l1 is robust to outliers; l2 is the classic mean-shift metric; rbf is "
                 "nonlinear and can see distributional changes a mean test would miss.",
        )
        pelt_penalty = st.slider(
            "Penalty", 1.0, 500.0, float(pelt_cfg.get("penalty", 20.0)), 1.0,
            help="Cost of adding a segment, in the units of the chosen input. Higher = fewer "
                 "breakpoints. Meaningful relative to the input's scale, so it is recorded "
                 "with every event.",
        )
        pelt_min_size = st.slider(
            "min_size (bars)", 12, 2000, int(pelt_cfg.get("min_size", 96)), 12,
            help="Smallest allowed segment. Guards against implausibly short runs.",
        )
        pelt_jump = st.slider(
            "jump", 1, 200, int(pelt_cfg.get("jump", 5)), 1,
            help="Candidate breakpoint grid spacing. jump > 1 is an approximation to the "
                 "full search.",
        )
        if pelt_mode == "causal":
            pelt_window = st.slider(
                "Trailing window (bars)", 192, 8192,
                int(pelt_cfg.get("window_length", 768)), 96,
            )
            st.caption(
                f"{pelt_window} bars ~= {pelt_window / 4:,.0f} h = {pelt_window / 96:.1f} "
                "days at 15m."
            )
            pelt_eval_freq = st.slider(
                "Evaluate every N bars", 12, 1536,
                int(pelt_cfg.get("eval_frequency", 48)), 12,
                help="A fresh PELT per bar is needlessly expensive; this spaces evaluations.",
            )
            pelt_conf_tol = st.slider(
                "Confirmation tolerance (bars)", 0, 96,
                int(pelt_cfg.get("confirmation_tolerance_bars", 8)), 1,
                help="How far the most recent breakpoint may move between evaluations and "
                     "still count as the same event.",
            )
            pelt_conf_min = st.slider(
                "Confirmations required", 1, 12,
                int(pelt_cfg.get("confirmation_min_evals", 3)), 1,
                help="Consecutive reaffirmations within the tolerance needed to promote an "
                     "event from provisional to confirmed.",
            )
        else:
            pelt_window = int(pelt_cfg.get("window_length", 768))
            pelt_eval_freq = int(pelt_cfg.get("eval_frequency", 48))
            pelt_conf_tol = int(pelt_cfg.get("confirmation_tolerance_bars", 8))
            pelt_conf_min = int(pelt_cfg.get("confirmation_min_evals", 3))
        pelt_match_window = st.slider(
            "Match window vs CUSUM/BOCPD (bars)", 0, 96,
            int(pelt_cfg.get("matching_window_bars", 8)), 1,
            help="Window used for one-to-one pairing of PELT breakpoints with CUSUM/BOCPD "
                 "alarms in the comparison table.",
        )

    # HMM labels are a bonus column, never a requirement. Preferred source is the active
    # model's own prediction file, so the labels belong to the model on screen.
    hmm_sources = _audit_sources()
    hmm_labels = None
    if hmm_sources:
        # The selectbox returns the chosen *option*, not its position, so the label is
        # mapped back to a path rather than indexed. `"none"` is a literal option value
        # because a selectbox cannot otherwise express "no labels".
        path_by_label = {label: path for path, label in hmm_sources}
        choice = st.sidebar.selectbox(
            "HMM labels (optional)", ["none"] + list(path_by_label)
        )
        if choice != "none":
            hmm_labels = load_hmm_labels(path_by_label[choice])

    frame = ohlcv.tail(int(bars))
    payload = run_change_detection(
        frame,
        input_name,
        agreement_window,
        min_separation,
        hmm_tolerance,
        int(vol_window),
        float(cusum_h),
        float(cusum_k),
        int(cusum_cooldown),
        float(bocpd_threshold),
        float(bocpd_expected_run),
        bool(require_direction),
        center_window,
        hmm_labels,
        cd,
    )
    if payload is None:
        st.error("The change detectors did not return a result.")
        return
    if "error" in payload:
        st.error(f"Change detection failed: {payload['error']}")
        st.caption(
            "A raw-price rejection here means the input is a price level rather than a "
            "change measure; CUSUM and BOCPD cannot see structure in a non-stationary series."
        )
        return

    online = payload["online"]
    inputs = payload["inputs"]
    events = payload["events"]
    warmup = int(payload["warmup_bars"])
    overlap_note = str(payload.get("overlap_note") or "")
    if overlap_note:
        st.caption(overlap_note)
    ignored = list(payload.get("ignored_config_keys") or [])
    if ignored:
        st.warning(
            "These `config/default.yaml` keys are not parameters of the class they sit "
            f"under, so they are **not** in effect: `{', '.join(ignored)}`. Either the key is "
            "a typo or the class needs a field for it."
        )

    st.caption(
        f"`{ctx['data_label']}` - {len(frame):,} candles, "
        f"{fmt_ts(frame.index[0], with_tz=False)} to {fmt_ts(frame.index[-1], with_tz=False)} UTC "
        f"| warm-up {warmup} bars | input `{input_name}`"
    )
    if warmup:
        st.caption(
            f"The first {warmup} bars are feature warm-up and the next "
            f"{int(bocpd_cfg.get('prior_prefix_window', 256))} fit the BOCPD prior, so those "
            "readings are not comparable with the rest and are excluded from every count "
            "below."
        )

    # ---- headline ------------------------------------------------------------
    online_ = online.iloc[warmup:] if warmup else online
    confirmed = int((online_["change_status"].astype(int) == 3).sum())
    possible = int((online_["change_status"].astype(int) == 2).sum())
    shock = int((online_["change_status"].astype(int) == 1).sum())
    n_events = len(events)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Confirmed changes", f"{confirmed:,}")
    c2.metric("Provisional", f"{possible:,}")
    c3.metric("Statistical shocks", f"{shock:,}")
    c4.metric("Bars scored", f"{len(online_):,}")

    if confirmed == 0:
        st.warning(
            "No confirmed changes in this window. With an agreement window of "
            f"{agreement_window} bars the two detectors have to fire within that distance of "
            "each other; widen it if you expected some. **Silence is not evidence of "
            "stability** -- it can equally mean the detectors disagree."
        )

    # ---- what each detector thinks ---------------------------------------------
    # The confirmed count answers "what did we conclude", which is a joint verdict. The
    # question that actually diagnoses a disagreement is "what did each detector think on its
    # own", so each verdict is reported here in its own right, with its own threshold and its
    # own last-fired time. CUSUM and BOCPD fail differently -- one is a bounded-statistic
    # test that keeps re-arming, the other a posterior that decays -- so a single combined
    # number hides which of the two is driving the window.
    st.subheader("What each detector thinks")
    st.caption(
        "Two independent verdicts, shown separately. Neither one is the answer on its own: "
        "they are different tests of the same question, and a confirmed change requires both."
    )

    cusum_flag = online_["cusum_detected"].to_numpy(dtype=bool)
    bocpd_flag = online_["bocpd_detected"].to_numpy(dtype=bool)
    cusum_score_now = float(online_["cusum_change_score"].iloc[-1])
    bocpd_prob_now = float(online_["bocpd_change_probability"].iloc[-1])

    def _bars_since(flags: np.ndarray) -> Optional[int]:
        """Bars since this detector last fired, or None if it never has in this window."""
        hits = np.flatnonzero(flags)
        if hits.size == 0:
            return None
        return int(len(flags) - 1 - hits[-1])

    cusum_ago = _bars_since(cusum_flag)
    bocpd_ago = _bars_since(bocpd_flag)
    c_since = "never in this window" if cusum_ago is None else f"{cusum_ago} bars ago"
    b_since = "never in this window" if bocpd_ago is None else f"{bocpd_ago} bars ago"

    v1, v2 = st.columns(2)
    with v1:
        st.markdown("**CUSUM**")
        c_now = cusum_flag[-1]
        st.metric("CUSUM verdict at latest bar", "CHANGE" if c_now else "clear")
        st.write(
            f"- Score **{cusum_score_now:.2f}** vs threshold h = **{cusum_h:g}** "
            f"({'above' if cusum_score_now > cusum_h else 'below'})\n"
            f"- Positive accumulator **{float(online_['cusum_positive'].iloc[-1]):.2f}**, "
            f"negative **{float(online_['cusum_negative'].iloc[-1]):.2f}** "
            "(the larger one is what gets tested against h)\n"
            f"- Last fired: **{c_since}**\n"
            f"- Fired on **{int(cusum_flag.sum()):,}** of {len(online_):,} bars"
        )
    with v2:
        st.markdown("**BOCPD**")
        b_now = bocpd_flag[-1]
        st.metric("BOCPD verdict at latest bar", "CHANGE" if b_now else "clear")
        st.write(
            f"- P(change) **{bocpd_prob_now:.3f}** vs threshold "
            f"**{bocpd_threshold:.2f}** "
            f"({'above' if bocpd_prob_now > bocpd_threshold else 'below'})\n"
            f"- Expected run length **{float(online_['bocpd_expected_run_length'].iloc[-1]):.0f}** "
            "bars; this falls when BOCPD believes a change just happened\n"
            f"- Last fired: **{b_since}**\n"
            f"- Fired on **{int(bocpd_flag.sum()):,}** of {len(online_):,} bars"
        )

    if c_now != b_now:
        st.warning(
            "**The two detectors currently disagree.** CUSUM is "
            f"{'above' if c_now else 'below'} its threshold while BOCPD is "
            f"{'above' if b_now else 'below'} its own. Nothing is confirmed while they "
            "differ, which is the intended behaviour -- one detector insisting is not a "
            "change. What the page calls *provisional* is exactly this state."
        )
    elif not (cusum_flag.any() or bocpd_flag.any()):
        st.info(
            "Neither detector has fired anywhere in this window. Bars were still scored -- "
            "the absence of alarms is a property of these thresholds on this tape, not a "
            "measurement that nothing happened. **A quiet detector is not a stable market.**"
        )

    # Verdict strip: one row per detector, so a disagreement is a visible gap rather than
    # something to be inferred by comparing two differently-scaled line charts.
    verdict_long = (
        online_[["cusum_detected", "bocpd_detected"]]
        .rename(columns={"cusum_detected": "CUSUM", "bocpd_detected": "BOCPD"})
        .reset_index(names="timestamp")
        .melt(id_vars="timestamp", var_name="detector", value_name="fired")
    )
    verdict_long["verdict"] = np.where(
        verdict_long["fired"].to_numpy(dtype=bool), "CHANGE", "clear"
    )
    strip = (
        alt.Chart(verdict_long)
        .mark_rect()
        .encode(
            x=alt.X("timestamp:T", title=None, axis=alt.Axis(format=TS_AXIS_FMT)),
            y=alt.Y("detector:N", title=None),
            color=alt.Color(
                "verdict:N", title=None,
                scale=alt.Scale(domain=["clear", "CHANGE"], range=["#e8eaed", "#d93025"]),
            ),
            tooltip=[
                alt.Tooltip("timestamp:T", title="timestamp", format=TS_TIP_FMT),
                alt.Tooltip("detector:N", title=None),
                alt.Tooltip("verdict:N", title=None),
            ],
        )
        .properties(height=90)
    )
    st.altair_chart(strip, width="stretch")
    st.caption(
        "Each row is one detector's verdict on every bar. Red means that detector thinks a "
        "change is happening on that bar. A bar red in one row and grey in the other is a "
        "disagreement, and those are the bars behind the *provisional* count."
    )

    # Agreement breakdown, so "how often do they actually agree" is a number rather than
    # something counted by eye off the strip.
    both = int((cusum_flag & bocpd_flag).sum())
    only_c = int((cusum_flag & ~bocpd_flag).sum())
    only_b = int((~cusum_flag & bocpd_flag).sum())
    neither = int((~cusum_flag & ~bocpd_flag).sum())
    total_bars = max(len(online_), 1)
    disagree = only_c + only_b
    st.write(
        f"**CUSUM and BOCPD disagreed on {disagree:,} of {total_bars:,} bars "
        f"({disagree / total_bars:.1%}).** Over the whole window, CUSUM fired on "
        f"{int(cusum_flag.sum()):,} bars and BOCPD on {int(bocpd_flag.sum()):,}. "
        "The last-bar verdict above is usually `clear` for both at once simply because the "
        "end of a window is a quiet place; the disagreement count, not the final bar, is the "
        "useful measure of how well the two tests agree on this data."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {"combination": "both fired (same bar)", "bars": both,
                 "share": f"{both / total_bars:.1%}"},
                {"combination": "CUSUM only", "bars": only_c,
                 "share": f"{only_c / total_bars:.1%}"},
                {"combination": "BOCPD only", "bars": only_b,
                 "share": f"{only_b / total_bars:.1%}"},
                {"combination": "neither fired", "bars": neither,
                 "share": f"{neither / total_bars:.1%}"},
            ]
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Bars where both fired *on the same bar* are not the confirmed count. Confirmation also "
        "requires the two to land within the agreement window, agree on direction, and survive "
        "the minimum spacing -- which is why this row can be larger or smaller than "
        f"`Confirmed changes` above. NOT MEASURED - this project has no trading layer."
    )

    # ---- the input itself ----------------------------------------------------
    st.subheader("Detector input")
    st.caption(
        "What the detectors actually see. `realized_vol` is non-negative, so its level is "
        "not comparable with the two return series."
    )
    # The engine deliberately does not merge the prepared inputs into `online` -- detector
    # statistics are not inputs -- so the chart reads them from their own frame.
    prepared_cols = [c for c in ("log_return_1", "realized_vol", "standardized_return")
                     if c in inputs.columns]
    if prepared_cols:
        time_line_chart(inputs[prepared_cols].iloc[warmup:], y_title="value")
    active_input = inputs[input_name] if input_name in inputs.columns else None
    if active_input is not None:
        st.caption(
            f"Active input `{input_name}` over the scored window: mean "
            f"{float(active_input.iloc[warmup:].mean()):+.6f}, standard deviation "
            f"{float(active_input.iloc[warmup:].std()):.6f}."
        )

    # ---- CUSUM ---------------------------------------------------------------
    st.subheader("CUSUM")
    st.caption(
        f"Two accumulators on the standardized input. An alarm needs the larger one above "
        f"**h = {cusum_h:g}**, having first drifted past **k = {cusum_k:g}** per bar. "
        "Values below the threshold are the accumulator resetting, not missing data."
    )
    _detector_chart(
        online[["cusum_positive", "cusum_negative"]].iloc[warmup:],
        ["cusum_positive", "cusum_negative"],
        y_title="accumulator",
        rules=[{"y": float(cusum_h), "color": "red"}],
    )

    # ---- BOCPD ---------------------------------------------------------------
    st.subheader("BOCPD")
    st.caption(
        f"Bayesian online changepoint detection. The trace is the posterior probability "
        f"that a change occurred on that bar, against a threshold of "
        f"**{bocpd_threshold:.2f}**. An expected run length of "
        f"{bocpd_expected_run:g} bars is a prior belief that changes are rare."
    )
    _detector_chart(
        online[["bocpd_change_probability"]].iloc[warmup:],
        ["bocpd_change_probability"],
        y_title="P(change)",
        rules=[{"y": float(bocpd_threshold), "color": "red"}],
    )
    if "bocpd_expected_run_length" in online.columns:
        st.caption(
            f"Expected run length, rising between changes and collapsing at one. "
            f"Currently {float(online['bocpd_expected_run_length'].iloc[-1]):.0f} bars."
        )
        _detector_chart(
            online[["bocpd_expected_run_length"]].iloc[warmup:],
            ["bocpd_expected_run_length"],
            y_title="bars",
            height=200,
        )

    # ---- status ladder -------------------------------------------------------
    st.subheader("Status ladder")
    st.caption(
        "Each bar carries exactly one status. **Shock** means one statistic is extreme; "
        "**possible** means exactly one detector fired; **confirmed** means both fired, in "
        "step, pointing the same way."
    )
    labels = {0: "none", 1: "statistical shock", 2: "possible change", 3: "confirmed change"}
    counts = (
        online_["change_status"].astype(int).value_counts().reindex(list(labels), fill_value=0)
    )
    st.bar_chart(pd.DataFrame({"bars": counts}))

    # ---- events --------------------------------------------------------------
    st.subheader("Confirmed events")
    if n_events == 0:
        st.info("No confirmed events to show.")
    else:
        cols = [c for c in ("timestamp", "direction", "cusum_score",
                            "bocpd_change_probability", "confirmation_lag_bars",
                            "hmm_transition", "hmm_transition_matched",
                            "matched_offset_bars")
                if c in events.columns]
        table = events[cols].copy()
        if "timestamp" in table.columns:
            table["timestamp"] = table["timestamp"].map(lambda t: fmt_ts(t))
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption(
            f"{n_events} event(s) over {len(online_):,} bars, i.e. one per "
            f"{len(online_) / max(n_events, 1):,.0f} bars on average. "
            "`confirmation_lag_bars` is how long BOCPD took to corroborate CUSUM."
        )
        ups = int((events["direction"] == "positive").sum())
        downs = int((events["direction"] == "negative").sum())
        undirected = int((events["direction"] == "none").sum())
        st.caption(
            f"Direction: {ups} up, {downs} down, {undirected} unassigned. "
            + (
                "Unassigned means the two detectors corroborated a change but the recent "
                "level did not move the way CUSUM claimed."
                if undirected
                else "Every event has a direction."
            )
        )

        st.download_button(
            "Download events (CSV)",
            events.to_csv(index=False).encode("utf-8"),
            file_name="change_events.csv",
            mime="text/csv",
        )

    # ---- detector-by-detector detections --------------------------------------
    # Confirmed events answer "what did we conclude". Comparing the two detectors needs the
    # raw firing times per detector instead, so this table lists every bar where either
    # detector fired or a status was assigned, with a column per detector. Reading down it
    # shows directly whether CUSUM and BOCPD tend to fire on the same dates or only rarely.
    st.subheader("Detector-by-detector detections")
    st.caption(
        "Every bar in this window where either detector fired or a status was assigned, "
        "one row per bar, so the dates and times can be compared across the two detectors "
        "and against what was confirmed. CUSUM and BOCPD fire on different bars by design; "
        "looking at how far apart they are is how the agreement window is judged."
    )
    cusum_flag_ = online_["cusum_detected"].to_numpy(dtype=bool)
    bocpd_flag_ = online_["bocpd_detected"].to_numpy(dtype=bool)
    status_int = online_["change_status"].astype(int).to_numpy(dtype=int)
    activity = cusum_flag_ | bocpd_flag_ | (status_int > 0)
    if not activity.any():
        st.info("No bar in this window is flagged by either detector.")
    else:
        detail = pd.DataFrame(
            {
                "timestamp": online_.index[activity],
                "CUSUM fired": np.where(cusum_flag_[activity], "yes", "no"),
                "BOCPD fired": np.where(bocpd_flag_[activity], "yes", "no"),
                "status": online_["change_status_label"].to_numpy()[activity],
                "direction": online_["change_direction"].to_numpy()[activity],
            }
        )
        # Most windows flag only a handful of bars; when it is longer than the page should
        # show, the visible rows are the most recent, which is what is actionable.
        max_rows = 500
        visible = detail
        if len(visible) > max_rows:
            visible = detail.iloc[-max_rows:]
        st.dataframe(visible, hide_index=True, width="stretch")
        how_many = len(detail)
        st.caption(
            f"{how_many:,} flagged bar(s) in {len(online_):,} scored. "
            + (
                f"Only the last {max_rows:,} are shown; " if how_many > max_rows else ""
            )
            + "`yes` in both columns but *not* confirmed means the two fired on the same "
            "bar but failed the direction or spacing requirement."
        )
        st.download_button(
            "Download detector detections (CSV)",
            detail.to_csv(index=False).encode("utf-8"),
            file_name="detector_detections.csv",
            mime="text/csv",
        )

    # ---- latest change --------------------------------------------------------
    # The "Inspect one bar" block below defaults to the final bar, which is usually a quiet
    # one: the detectors read calm, so Status/Direction come back `none` and the page looks
    # empty even when the window contains confirmed changes. Someone opening this page wants
    # to know what the detectors most recently flagged, so that is answered directly here,
    # before the per-bar inspector, rather than being left to infer from a dropdown.
    st.subheader("Latest change")
    st.caption(
        "The most recent detection in this window, which is usually *not* the last bar -- the "
        "end of a window is typically quiet. Readings are the values at the event bar itself."
    )
    last_scored_ts = online_.index[-1]
    latest = events.iloc[-1] if len(events) else None
    if latest is None:
        st.info(
            "No confirmed change anywhere in this window. The last bar read "
            f"`{online_.iloc[-1].get('change_status_label', '?')}`, and no bar after warm-up "
            f"was confirmed. Bars are still scored up to {fmt_ts(last_scored_ts, with_tz=False)} "
            "UTC. Widen the agreement window or lengthen the scan if you expected one; **a "
            "quiet detector is not the same as a stable market.**"
        )
    else:
        bars_ago = int((last_scored_ts - latest["timestamp"]).total_seconds() // 900)
        lag = int(latest.get("confirmation_lag_bars") or 0)
        direction = str(latest.get("direction") or "none")
        # Is anything still open right now? A provisional alarm near the end of the window is
        # different from a settled quiet, and conflating them is the original bug.
        open_now = int((online_["change_status"].astype(int) == 2).sum())
        unsettled = (
            f" **{open_now:,} provisional alarm(s) are still unresolved** at the end of the "
            "window." if open_now else " No provisional alarms are outstanding."
        )
        l1, l2, l3, l4 = st.columns(4)
        l1.metric("Last confirmed change", fmt_ts(latest["timestamp"], with_tz=False))
        l2.metric("Bars before window end", f"{bars_ago:,}")
        l3.metric("Direction", direction)
        l4.metric("Confirmation lag (bars)", f"{lag}")
        st.write(
            f"- CUSUM score at that bar: **{float(latest.get('cusum_score', float('nan'))):.2f}** "
            f"against h = {cusum_h:g}\n"
            f"- P(change) at that bar: **{float(latest.get('bocpd_change_probability', float('nan'))):.3f}** "
            f"against {bocpd_threshold:.2f}\n"
            f"- HMM transition within {hmm_tolerance} bars: "
            f"**{'yes' if bool(latest.get('hmm_transition_matched')) else 'no'}**"
            + (f" (offset {int(latest.get('matched_offset_bars') or 0):+d} bars)"
               if bool(latest.get("hmm_transition_matched")) else "")
            + "\n\n" + unsettled
        )
        st.caption(
            "Agreement between the two detectors and proximity to an HMM transition are "
            "**consistency** measures, not accuracy. They say the detectors are not "
            "contradicting each other, not that either is right. NOT MEASURED - this project "
            "has no trading layer."
        )

    # ---- one bar -------------------------------------------------------------
    st.subheader("Inspect one bar")
    st.caption(
        "Both detector readings and the status assigned to that bar. Defaults to the last bar "
        "in the window, which is not necessarily where anything was detected -- see **Latest "
        "change** above."
    )
    if len(online_) == 0:
        return
    has_hmm_column = "hmm_regime" in online.columns
    if has_hmm_column:
        labelled = int(online_["hmm_regime"].notna().sum())
        st.caption(
            f"HMM labels are attached for {labelled:,} of {len(online_):,} bars in this "
            "window, and the regime at the selected bar is shown below when one exists. "
            "**Not MEASURED** - no accuracy for this pairing has been measured."
        )
    else:
        st.caption("No HMM labels are attached to this window.")
    pick = st.selectbox(
        "Timestamp (UTC)", online_.index, index=len(online_.index) - 1,
        format_func=lambda t: fmt_ts(t, with_tz=False),
    )
    row = online_.loc[pick]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Status (at bar)", str(row.get("change_status_label", "?")))
    s2.metric("Direction (at bar)", str(row.get("change_direction", "?")))
    s3.metric("CUSUM score", f"{float(row.get('cusum_change_score', float('nan'))):.2f}")
    s4.metric("P(change)", f"{float(row.get('bocpd_change_probability', float('nan'))):.3f}")
    regime_at_bar = row.get("hmm_regime") if has_hmm_column else None
    regime_text = (
        "not labelled at this bar"
        if regime_at_bar is None or pd.isna(regime_at_bar)
        else str(regime_at_bar)
    )
    st.write(
        f"- Input value: **{float(row.get('input_value', float('nan'))):+.6f}**\n"
        f"- Positive accumulator: **{float(row.get('cusum_positive', float('nan'))):.3f}**\n"
        f"- Negative accumulator: **{float(row.get('cusum_negative', float('nan'))):.3f}**\n"
        f"- Expected run length: **{float(row.get('bocpd_expected_run_length', float('nan'))):.0f} bars**\n"
        + (f"- HMM regime: **{regime_text}**\n" if has_hmm_column else "")
    )

    with st.expander("How these readings are produced"):
        st.markdown(
            "- **Inputs** - `log_return_1` is the raw log return; `realized_vol` the rolling "
            "mean of absolute returns; `standardized_return` the return divided by that "
            "volatility. Only the first and last are centred, which is why `realized_vol` is "
            "the one input that needs a trailing mean removed.\n"
            "- **CUSUM** - the scale is fitted from the leading bars and then **frozen**. A "
            "trailing scale grows toward a new regime and cancels the very excursion being "
            "measured, which costs hundreds of bars of delay.\n"
            "- **BOCPD** - the prior is fitted from a leading prefix for the same reason. The "
            "textbook prior assumes a unit-scale series; on `log_return_1`, with a standard "
            "deviation near 0.016, it is wrong by two orders of magnitude and the detector "
            "never fires.\n"
            "- **Confirmation** - an event needs both detectors within the agreement window, "
            "anchored on the *earlier* alarm so the timestamp marks where the evidence "
            "started, not where confirmation arrived.\n\n"
            "Every column on this page is causal: the reading on bar *t* uses bars up to *t* "
            "and nothing after it. Re-running on a truncated series reproduces the earlier "
            "readings exactly."
        )

    # ---- PELT ----------------------------------------------------------------
    # The third detector is kept as its own section at the bottom so the page's two online
    # verdicts do not morph into a three-way one: PELT answers a different question and is
    # run on demand, not on every tick.
    st.subheader("PELT change-point segmentation (third detector)")
    st.caption(
        "**A deliberately different question.** Where CUSUM and BOCPD ask *\"has the series "
        "changed just before now?\"*, PELT (ruptures) asks *\"where should this history be cut "
        "into homogeneous segments?\"* -- an exact batch segmentation. `min_size` bars is the "
        "shortest segment allowed; `penalty` is the cost of one extra breakpoint in the "
        "input's units. Both matter: the same penalty means different things on different "
        "inputs, which is why every event below records the values that produced it."
    )
    if pelt_mode == "offline":
        st.warning(
            "**Offline mode is retrospective.** Breakpoints near the start of the window can "
            "depend on bars later in it, so none of these are real-time alerts. Treat them as "
            "a segmentation of the past, not as detections that would have existed when they "
            "happened."
        )
    feature_tuple = (
        ("standardized_return", "realized_vol")
        if pelt_feature == "standardized_return + realized_vol"
        else (pelt_feature,)
    )
    pelt_sig = (
        len(frame), int(warmup), pelt_mode, feature_tuple, pelt_cost,
        round(float(pelt_penalty), 4), int(pelt_min_size), int(pelt_jump),
        int(pelt_window), int(pelt_eval_freq), int(pelt_conf_tol),
        int(pelt_conf_min), int(pelt_match_window),
    )
    run_pelt = st.button("Run PELT", type="primary")
    if run_pelt:
        payload = run_pelt_detection(
            frame, inputs, online, int(warmup), pelt_mode, feature_tuple,
            pelt_cost, float(pelt_penalty), int(pelt_min_size), int(pelt_jump),
            int(pelt_window), int(pelt_eval_freq), int(pelt_conf_tol),
            int(pelt_conf_min), pelt_scale_prefix, int(pelt_match_window), 42,
        )
        st.session_state["pelt_payload"] = payload
        st.session_state["pelt_signature"] = pelt_sig
    payload = st.session_state.get("pelt_payload")
    stale = (
        payload is not None
        and not run_pelt
        and st.session_state.get("pelt_signature") != pelt_sig
    )
    if payload is None:
        st.info(
            "Press **Run PELT** to segment this window. Running is a deliberate one-off "
            "action rather than part of the live sidebar: PELT is a batch method, and "
            "re-running it on every slider tick would burn CPU to repeat a result nothing "
            "changed. Settings below it come from `config/default.yaml`'s `change_detection."
            "pelt` block."
        )
        return
    if "error" in payload:
        st.error(f"PELT failed: {payload['error']}")
        st.caption(
            "The most common cause is a non-finite feature (NaN/Inf) surviving past warm-up, "
            "or too few bars after warm-up for `min_size + 1` window to form a two-segment "
            "segmentation. The detector refuses to convert invalid observations into "
            "valid-looking breakpoints."
        )
        return
    if stale:
        st.warning(
            "Settings changed since the last run; the results below are from the previous "
            "configuration. Press **Run PELT** to update them."
        )
    if payload["mode"] == "causal":
        st.caption(
            "**Causal mode.** Each trailing window sees only bars up to its evaluation "
            "timestamp. `estimated breakpoint` is *where* the structure changed inside the "
            "window; `detection` is *when* a window existed that revealed it; the difference "
            "is the detection delay in bars. Earlier evaluations are never rewritten."
        )

    params = payload["params"]
    segments = payload.get("segments")
    pelt_events = payload["events"]
    n_eval_bars = int(payload["n_evaluated_bars"])
    runtime = float(payload["runtime_ms"])
    n_events = len(pelt_events)

    # ---- diagnostics ---------------------------------------------------------
    if segments is not None and len(segments):
        median_segment_len = float(np.median(segments["length_bars"].to_numpy(dtype=float)))
    else:
        median_segment_len = float("nan")
    per1000 = 1000.0 * n_events / max(n_eval_bars, 1)
    if pelt_mode == "causal":
        delay = pelt_events["detection_delay_bars"].to_numpy(dtype=float) if len(pelt_events) else np.array([])
        delay = delay[np.isfinite(delay)]
        median_delay = float(np.median(delay)) if delay.size else float("nan")
        provisional = int((pelt_events["status"] == "provisional").sum()) if len(pelt_events) else 0
        confirmed_c = int((pelt_events["status"] == "confirmed").sum()) if len(pelt_events) else 0
        stability = float(payload["comparison"]["per_detector"].iloc[0].get("stability") or float("nan"))
    else:
        median_delay = float("nan")
        provisional = 0
        confirmed_c = 0
        stability = float("nan")

    st.markdown("**Diagnostics**")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric(
        "Breakpoints / events",
        f"{n_events:,}" + (f" per {per1000:.1f}k bars" if n_events or per1000 else ""),
        help="Offline: breakpoints in the whole-window segmentation. Causal: tracked events "
             "after deduplicating across evaluations.",
    )
    d2.metric("Median segment length", "—" if pd.isna(median_segment_len) else f"{median_segment_len:,.0f} bars")
    d3.metric("Runtime", f"{runtime:,.0f} ms")
    d4.metric("Evaluated bars", f"{n_eval_bars:,}")
    if pelt_mode == "causal":
        e1, e2, e3 = st.columns(3)
        e1.metric("Provisional events", f"{provisional:,}")
        e2.metric("Confirmed events", f"{confirmed_c:,}")
        e3.metric(
            "Median detection delay",
            "—" if pd.isna(median_delay) else f"{median_delay:,.0f} bars",
            help="Estimated breakpoint time vs detection time across tracked events.",
        )
        st.caption(
            f"Stability (share of events whose estimate never moved beyond the tolerance): "
            f"{stability:.0%}" if pd.notna(stability) else "Stability is not available here."
        )

    # ---- price + markers -----------------------------------------------------
    st.markdown("**Price with PELT breakpoints**")
    st.caption(
        "Markers sit on the close of the breakpoint bar. Offline breakpoints are all "
        "`historical`; causal markers are `provisional` until the tracker has reaffirmed "
        "them. Tooltips distinguish the estimated breakpoint time from the detection time."
    )
    price_source = frame.index
    price_series = pd.Series(frame["close"].to_numpy(dtype=float), index=frame.index)
    marker_cols = ["timestamp", "event_status"]
    if pelt_mode == "causal":
        marker_cols += ["detection_timestamp", "detection_delay_bars", "first_estimated_timestamp"]
    markers = pelt_events[["timestamp", "event_status"]].copy()
    markers["value"] = markers["timestamp"].map(price_series)
    markers = markers.dropna(subset=["value"])
    if not markers.empty:
        chart = _pelt_marker_chart(
            price_series.iloc[int(warmup) if warmup else 0:],
            markers, y_title="close",
            tooltip_cols=marker_cols,
        )
        st.altair_chart(chart, width="stretch")
    else:
        st.info("No breakpoints to mark on the price chart.")

    # ---- the feature the detector actually saw -------------------------------
    st.markdown("**Detector input (what PELT segmented)**")
    feats = list(feature_tuple)
    if all(c in inputs.columns for c in feats):
        signal_view = inputs[feats].iloc[int(warmup) if warmup else 0:]
        signal_view.index = pd.to_datetime(signal_view.index, utc=True)
        # Cap the multivariate frame to what the page can realistically show
        if len(feats) == 2:
            st.caption("Multivariate mode: both columns are center-and-scaled by the causal "
                       "prefix before segmentation, so their units are comparable.")
        _pelt_feature_chart(signal_view, markers)
        if signal_view.shape[0] and len(pelt_events):
            st.caption(f"Breakpoints map onto {len(pelt_events):,} marker(s) on the same "
                       "timestamps as the price chart.")

    # ---- segmentation / events table -----------------------------------------
    st.markdown("**Segmentation**")
    if segments is not None and len(segments):
        seg_view = segments.copy()
        if "start_timestamp" in seg_view.columns:
            seg_view["start_timestamp"] = seg_view["start_timestamp"].map(lambda t: fmt_ts(t))
        if "end_timestamp" in seg_view.columns:
            seg_view["end_timestamp"] = seg_view["end_timestamp"].map(lambda t: fmt_ts(t))
        for col in ("mean", "std", "min", "max"):
            if col in seg_view.columns:
                seg_view[col] = seg_view[col].map(
                    lambda v: f"{v:+.4g}" if isinstance(v, (int, float)) and pd.notna(v)
                    else v
                )
        st.dataframe(seg_view, hide_index=True, width="stretch")
        st.caption(
            "Segment statistics on the input actually segmented (beware: for the multivariate "
            "combination these are the scaled columns, not raw feature units)."
        )
    else:
        st.info("No segments to show.")

    st.markdown("**PELT events**")
    if len(pelt_events) == 0:
        st.info("No PELT events to show.")
    else:
        ev_view = pelt_events.copy()
        timed = [c for c in ("timestamp", "detection_timestamp", "first_estimated_timestamp",
                             "latest_estimated_timestamp") if c in ev_view.columns]
        for c in timed:
            ev_view[c] = ev_view[c].map(lambda t: fmt_ts(t) if pd.notna(t) else "—")
        st.dataframe(ev_view, hide_index=True, width="stretch")
        st.download_button(
            "Download PELT events (CSV)",
            pelt_events.to_csv(index=False).encode("utf-8"),
            file_name=f"pelt_{pelt_mode}_events.csv",
            mime="text/csv",
        )

    # ---- comparison with CUSUM / BOCPD ---------------------------------------
    st.markdown("**PELT vs CUSUM vs BOCPD**")
    comparison = payload.get("comparison") or {}
    if isinstance(comparison, dict) and "per_detector" in comparison:
        comp_table = comparison["per_detector"].copy()
        if "detection_delay_median_bars" in comp_table.columns:
            comp_table["detection_delay_median_bars"] = comp_table[
                "detection_delay_median_bars"
            ].map(lambda v: "—" if pd.isna(v) else f"{v:,.0f} bars")
        if "stability" in comp_table.columns:
            comp_table["stability"] = comp_table["stability"].map(
                lambda v: "—" if pd.isna(v) else f"{v:.0%}"
            )
        st.dataframe(comp_table, hide_index=True, width="stretch")
        cls = comparison["classifications"]
        if len(cls):
            class_counts = cls["agreement"].value_counts().rename("events").to_frame()
            st.write(
                "One PELT event is *matched* when a CUSUM or BOCPD alarm fell within "
                f"**{pelt_match_window} bars** of it (one-to-one, so a cluster cannot inflate "
                "the count): "
                + ", ".join(
                    f"**{k}** {int(v)}"
                    for k, v in class_counts["events"].items()
                )
                + "."
            )
        st.caption(
            "Agreement is a **consistency** measure, not accuracy: it says the detectors are "
            "not contradicting each other on this tape. Precision/recall against labelled "
            "change times exists only in the synthetic battery, never inferred from how often "
            "detectors agree. `detection_delay_median_bars` for CUSUM/BOCPD is not measured "
            "here. NOT MEASURED - this project has no trading layer."
        )
    elif isinstance(comparison, dict) and "error" in comparison:
        st.warning(f"Comparison unavailable: {comparison['error']}")

    # ---- causal appendix -----------------------------------------------------
    if pelt_mode == "causal" and payload.get("evaluations") is not None:
        evals = payload["evaluations"]
        with st.expander("Every evaluation (append-only history)"):
            st.caption(
                f"{len(evals):,} evaluations. Each row is one trailing window's segmentation, "
                "kept exactly as it was produced and never rewritten by later windows."
            )
            st.dataframe(evals, hide_index=True, width="stretch")
            st.download_button(
                "Download evaluations (CSV)",
                evals.to_csv(index=False).encode("utf-8"),
                file_name="pelt_causal_evaluations.csv",
                mime="text/csv",
            )


def page_transitions(ctx: Dict[str, Any]) -> None:
    st.header("Transition matrix")
    tm = read_csv(out_path(ctx["cfg"], "transition_matrix_csv", "transition_matrix.csv"))
    if tm is None or tm.empty:
        st.warning("`outputs/transition_matrix.csv` not found. Run `train.py` first.")
        return
    st.caption("P(next regime | current regime). Descriptive, not causal.")
    num = tm.select_dtypes("number")
    st.dataframe(num.style.format("{:.3f}"), width="stretch")

    if num.shape[0] == num.shape[1] and num.shape[0] > 1:
        try:
            import altair as alt
            long = num.reset_index().melt(id_vars=num.index.name or "index",
                                           var_name="next", value_name="p")
            first = num.index.name or "index"
            long = long.rename(columns={first: "current"})
            chart = alt.Chart(long).mark_rect().encode(
                x=alt.X("next:N", title="next state"),
                y=alt.Y("current:N", title="current state"),
                color=alt.Color("p:Q", scale=alt.Scale(scheme="viridis")),
                tooltip=["current", "next", alt.Tooltip("p:Q", format=".3f")],
            ).properties(height=380, width=380)
            st.altair_chart(chart)
        except Exception:
            pass


def page_durations(ctx: Dict[str, Any]) -> None:
    st.header("Regime durations")
    stats = read_csv(out_path(ctx["cfg"], "statistics_csv", "regime_statistics.csv"))
    if stats is None or stats.empty:
        st.warning("`outputs/regime_statistics.csv` not found. Run `train.py` first.")
        return
    dur_cols = [c for c in ("regime", "n_spells", "avg_duration", "median_duration",
                            "min_duration", "max_duration", "pct_of_bars") if c in stats.columns]
    st.dataframe(stats[dur_cols], hide_index=True, width="stretch")

    if "avg_duration" in stats.columns and "regime" in stats.columns:
        st.bar_chart(stats.set_index("regime")[["avg_duration", "median_duration"]])


def page_walk_forward(ctx: Dict[str, Any]) -> None:
    st.header("Walk-forward validation")
    wf = read_csv(out_path(ctx["cfg"], "walk_forward_csv", "walk_forward_predictions.csv"))
    summary = read_csv(out_path(ctx["cfg"], "walk_forward_summary_csv", "walk_forward_summary.csv"))
    if summary is None and wf is None:
        st.info(
            "No regime walk-forward artefacts found. Run `train.py` without "
            "`--no-walk-forward` to populate this section. The expected-return "
            "validation below reads its own ledger and is independent of it."
        )
    else:
        if summary is not None and not summary.empty:
            st.subheader("Out-of-sample behaviour by regime (filtered states only)")
            st.dataframe(summary, hide_index=True, width="stretch")
        if wf is not None and not wf.empty and "regime_label" in wf.columns:
            st.subheader("Out-of-sample regime mix")
            st.bar_chart(wf["regime_label"].value_counts().rename("bars").to_frame())

    st.divider()
    _er_validation_panel(ctx)
    _trev_validation_panel(ctx)


@st.cache_data(show_spinner="Filtering history...")
def filter_series(
    model_path: str, frame: pd.DataFrame, include_smoothed: bool
) -> Optional[pd.DataFrame]:
    """Filtered regime series for a frame, computed once and cached.

    Filtering the whole series is what makes the point-in-time query honest: the
    filtered posterior is prefix-stable, so reading a bar from this frame is
    identical to what the live filter would have reported at that moment.
    """
    detector = get_detector(model_path, "")
    if detector is None:
        return None
    try:
        return detector.detect(frame, include_smoothed=include_smoothed)
    except Exception:
        return None


@st.cache_data(show_spinner="Fitting duration models up to that bar...")
def timeline_persistence_at(
    ohlcv: pd.DataFrame,
    model_path: str,
    n_bars: int,
    duration_distribution: str,
    max_duration_bars: int,
    horizons: tuple,
    train_window: int,
    cd_args: tuple,
) -> Dict[str, Any]:
    """HSMM and NH persistence forecasts at the last bar of ``ohlcv.iloc[:n_bars]``.

    Causal by construction: the prefix is cut *before* regime detection, feature build,
    detector run, and model fit, so nothing after the queried bar exists anywhere in the
    computation. The feature recipe mirrors :func:`compute_persistence_bundle`, but the
    model is fitted once on the trailing ``train_window`` bars ending at the queried bar
    rather than walked forward -- this is one reading at one bar, not an evaluation, so
    there is nothing to walk over.

    Returns ``{"error": ...}`` on failure so the page can report it without dying.
    """
    from src.change_detection import prepare_inputs

    (
        input_name,
        agreement_bars,
        min_sep_bars,
        hmm_tol_bars,
        vol_window,
        cusum_h,
        cusum_k,
        cusum_cooldown,
        bocpd_thr,
        bocpd_expected,
        require_dir,
        center_window,
        base_cfg,
    ) = cd_args

    prefix = ohlcv.iloc[:n_bars]
    try:
        base_detector = RegimeDetector.load(model_path=model_path)
        detector = RegimeDetector(
            base_detector.model, base_detector.cfg, history_bars=len(prefix)
        )
        regimes_df = detector.detect(prefix)
    except Exception as exc:
        return {"error": f"Regime series failed: {type(exc).__name__}: {exc}"}
    if regimes_df is None or regimes_df.empty:
        return {"error": "The HMM produced no usable regime rows for this prefix."}

    frame = pd.DataFrame(index=regimes_df.index)
    frame["regime"] = regimes_df["regime_key"].astype(str)
    frame["hmm_confidence"] = regimes_df["confidence"].astype(float)
    try:
        prep = prepare_inputs(prefix, vol_window=int(vol_window))
        frame["standardized_return"] = prep.frame["standardized_return"].reindex(frame.index)
        frame["realized_vol"] = prep.frame["realized_vol"].reindex(frame.index)
        fb = detector.build_features(prefix)
        frame["momentum"] = fb.frame["roc"].reindex(frame.index)
        frame["trend_strength"] = fb.frame["adx"].reindex(frame.index)
    except Exception as exc:
        return {"error": f"Feature build failed: {type(exc).__name__}: {exc}"}

    # Change-detection covariates for the NH variant. Optional: if the detectors cannot
    # run here the reading degrades to the NH base covariates with a note.
    cpd_note = ""
    try:
        res = run_change_detection(
            prefix, input_name, agreement_bars, min_sep_bars, hmm_tol_bars, vol_window,
            cusum_h, cusum_k, cusum_cooldown, bocpd_thr, bocpd_expected, require_dir,
            center_window, None, base_cfg,
        )
    except Exception as exc:
        res = {"error": f"{type(exc).__name__}: {exc}"}
    cpd_ok = isinstance(res, dict) and not res.get("error")
    if cpd_ok:
        frame["cusum_score"] = res["online"]["cusum_change_score"].reindex(frame.index)
        frame["bocpd_probability"] = (
            res["online"]["bocpd_change_probability"].reindex(frame.index)
        )
    else:
        cpd_note = (
            "Change-detection covariates are unavailable for this prefix, so the NH "
            "reading uses its base covariates only."
        )

    # Regime age: causal run-length of the current regime (bars since the last switch).
    regimes0 = frame["regime"].tolist()
    ages = np.ones(len(regimes0), dtype=int)
    for i in range(1, len(regimes0)):
        ages[i] = ages[i - 1] + 1 if regimes0[i] == regimes0[i - 1] else 1
    frame["regime_age_bars"] = ages

    required = [
        "regime", "hmm_confidence", "standardized_return", "realized_vol",
        "momentum", "trend_strength", "regime_age_bars",
    ]
    if cpd_ok:
        required += ["cusum_score", "bocpd_probability"]
    frame = frame.dropna(subset=required).copy()
    if len(frame) < 600:
        return {
            "error": (
                f"Only {len(frame)} usable bars after feature warm-up; at least 600 are "
                "needed to fit the duration models."
            )
        }

    regimes_list = frame["regime"].tolist()
    n = len(regimes_list)
    horizons = [int(h) for h in horizons]
    tw = max(int(train_window), 100)
    lo = max(0, n - tw)
    train = regimes_list[lo:]

    hsmm_cfg = HSMMConfig(
        duration_distribution=str(duration_distribution),
        max_duration_bars=int(max_duration_bars),
    )
    try:
        hsmm = HSMM(config=hsmm_cfg).fit(train)
        h_out = hsmm.predict_persistence(regimes_list, idx=n - 1, horizons=horizons)
        remaining = hsmm.predict_remaining_duration(regimes_list)
        nxt = {
            k: float(v)
            for k, v in hsmm.predict_next_regime(regimes_list).items()
            if k.startswith("hsmm_next_")
        }
    except Exception as exc:
        return {"error": f"HSMM fit failed: {type(exc).__name__}: {exc}"}

    core_feats = {
        name: frame[name].to_numpy(float)
        for name in (
            "standardized_return", "realized_vol", "momentum",
            "trend_strength", "hmm_confidence",
        )
    }
    extra = ("cusum_score", "bocpd_probability") if cpd_ok else ()
    feats = dict(core_feats)
    for col in extra:
        feats[col] = frame[col].to_numpy(float)
    try:
        nh = NonHomogeneousHSMM(config=NHSMMConfig(
            max_duration_bars=int(max_duration_bars),
            covariates=PERSISTENCE_BASE_COVARIATES + extra,
        )).fit(train, {k: v[lo:] for k, v in feats.items()}, hsmm=hsmm)
        n_out = nh.predict_persistence(
            regimes_list, idx=n - 1, horizons=horizons, features=feats
        )
        nh_rem = nh.predict_remaining_duration(regimes_list, features=feats)
        nh_nxt = {
            k: float(v)
            for k, v in nh.predict_next_regime(regimes_list, features=feats).items()
            if k.startswith("nhsmm_next_")
        }
    except Exception as exc:
        return {"error": f"NH fit failed: {type(exc).__name__}: {exc}"}

    # Naive baseline: exact-target persistence over the same trailing window. Bars near
    # the prefix end have no future left to build the target from, so they drop out.
    naive: Dict[str, float] = {}
    try:
        targets = compute_persistence_targets(regimes_list, horizons)
        for k in horizons:
            col = targets[f"y_{k}"].iloc[lo:].to_numpy(float)
            col = col[np.isfinite(col)]
            naive[str(k)] = float(col.mean()) if col.size else float("nan")
    except Exception:
        naive = {str(k): float("nan") for k in horizons}

    inputs_at_bar = {name: float(frame[name].iloc[-1]) for name in feats}
    inputs_at_bar["regime_age_bars"] = int(frame["regime_age_bars"].iloc[-1])
    inputs_at_bar["regime"] = str(regimes_list[-1])
    return {
        "ok": True,
        "n_bars": n,
        "regime": regimes_list[-1],
        "age": int(frame["regime_age_bars"].iloc[-1]),
        "hmm_confidence": float(frame["hmm_confidence"].iloc[-1]),
        "hsmm": {str(k): float(h_out.get(f"hsmm_survival_{k}", np.nan)) for k in horizons},
        "nhsmm": {str(k): float(n_out.get(f"nhsmm_survival_{k}", np.nan)) for k in horizons},
        "nh_variant": "NH +both" if cpd_ok else "NH base (no CPD)",
        "naive": naive,
        "horizons": horizons,
        "remaining": remaining,
        "remaining_nh": nh_rem,
        "next_regimes": nxt,
        "next_regimes_nh": nh_nxt,
        "cpd_note": cpd_note,
        "inputs_at_bar": inputs_at_bar,
        "model_at_bar": {
            "duration_distribution": str(duration_distribution),
            "max_duration_bars": int(max_duration_bars),
            "train_window": tw,
            "fitted_bars": len(train),
        },
    }


# ======================================================================================
# Volatility forecast: shared state and Timeline overlay
# ======================================================================================
# Everything the UI shows about a *past* forecast comes from the durable ledger.  The
# ledger records what the process knew at the origin (config hash, model version,
# training window, regime probabilities); rebuilding that row with today's parameters
# would silently fabricate a different history.  The only computations below are
# read-only views over those rows plus trailing realised volatility from the candles.
VOL_MODEL_COLORS = [
    "#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#FF9DA6",
]


def _file_signature(path: Any) -> tuple:
    """(path, mtime_ns, size) -- a cache key that changes when a ledger is appended to."""
    p = Path(str(path))
    if not p.exists():
        return (str(p), 0, 0)
    try:
        info = p.stat()
        return (str(p), int(info.st_mtime_ns), int(info.st_size))
    except OSError:
        return (str(p), 0, 0)


@st.cache_resource(show_spinner=False)
def volatility_settings() -> Any:
    from src.volatility.config import settings_from_config

    return settings_from_config(get_config())


@st.cache_data(show_spinner="Loading the volatility forecast ledger...")
def volatility_ledger(ledger_sig: tuple, evaluations_sig: tuple) -> Dict[str, pd.DataFrame]:
    # The signature arguments are the cache key; the loader itself is parameter-free.
    from src.volatility.reporting import load_bundle

    return load_bundle(volatility_settings())


def volatility_bundle() -> Dict[str, pd.DataFrame]:
    settings = volatility_settings()
    return volatility_ledger(
        _file_signature(settings.ledger_path()),
        _file_signature(settings.evaluations_path()),
    )


@st.cache_data(show_spinner=False)
def volatility_experiment_list(directory_sig: tuple) -> List[Dict[str, Any]]:
    from src.volatility.artifacts import list_experiments

    return list_experiments(volatility_settings())


def volatility_experiments() -> List[Dict[str, Any]]:
    return volatility_experiment_list(_file_signature(volatility_settings().experiments_dir()))


@st.cache_data(show_spinner="Computing out-of-sample metrics from the ledger...")
def volatility_ledger_metrics(
    ledger_sig: tuple, evaluations_sig: tuple, experiment_id: str
) -> Dict[str, pd.DataFrame]:
    """Recompute the metric tables from persisted, matured ledger rows.

    A cache keyed by the ledger signature means appending a new experiment invalidates
    it automatically.  ``experiment_id=""`` pools every experiment, which the page warns
    about because repeated runs would otherwise count the same origin twice.
    """
    from src.volatility.evaluation import (
        calibration_bins,
        calibration_fit,
        grouped_metrics,
        metrics_by_horizon,
        paired_comparison,
        rank_models,
    )
    from src.volatility.ledger import load_evaluations, load_forecasts
    from src.volatility.reporting import merge_forecasts_evaluations

    settings = volatility_settings()
    joined = merge_forecasts_evaluations(
        load_forecasts(settings.ledger_path()), load_evaluations(settings.evaluations_path())
    )
    if experiment_id and not joined.empty and "experiment_id" in joined.columns:
        joined = joined.loc[joined["experiment_id"] == experiment_id].copy()
    empty = {
        "joined": joined,
        "metrics": pd.DataFrame(),
        "comparisons": pd.DataFrame(),
        "ranking": pd.DataFrame(),
        "by_regime": pd.DataFrame(),
        "by_volatility_level": pd.DataFrame(),
        "by_period": pd.DataFrame(),
        "calibration": pd.DataFrame(),
        "calibration_summary": {"n": 0, "reason": "no ledger rows"},
    }
    if joined.empty:
        return empty
    metrics = metrics_by_horizon(joined, settings)
    comparisons = paired_comparison(joined, "historical", settings)
    from src.volatility.evaluation import regime_classification_metrics
    reg_cls = {}
    if joined is not None and not joined.empty and "realized_vol_regime_class" in joined.columns:
        reg_cls = regime_classification_metrics(
            joined.get("realized_vol_regime_class"),
            joined.get("vol_regime_class"),
            settings.regime_classification.get("classes", ["LOW", "MEDIUM", "HIGH", "EXTREME"]),
        )
        if isinstance(reg_cls.get("confusion"), pd.DataFrame):
            reg_cls["confusion"] = reg_cls["confusion"].reset_index().rename(columns={"index":"actual"}).to_dict("records")
    return {
        "joined": joined,
        "metrics": metrics,
        "comparisons": comparisons,
        "ranking": rank_models(metrics, comparisons, settings),
        "by_regime": grouped_metrics(joined, settings, "regime_label"),
        "by_volatility_level": grouped_metrics(joined, settings, "volatility_level"),
        "by_period": grouped_metrics(joined, settings, "chronological_period"),
        "calibration": calibration_bins(joined, settings),
        "calibration_summary": calibration_fit(joined),
        "regime_classification": reg_cls,
    }


def _opt_float(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _fmt_pct(value: Any, digits: int = 2) -> str:
    """Format a fraction as a percentage, or ``N/A`` when it is undefined."""
    out = _opt_float(value)
    return "N/A" if out is None else f"{out * 100.0:.{digits}f}%"


def _fmt_num(value: Any, digits: int = 4) -> str:
    out = _opt_float(value)
    return "N/A" if out is None else f"{out:.{digits}f}"


def _fmt_price_moves(
    frame: Optional[pd.DataFrame],
    origins: Sequence[Any],
    vol_fractions: Sequence[Any],
) -> List[str]:
    """Format the one-sigma h-bar move in quote currency at the forecast origin.

    ``h-bar vol`` is a fraction of price (e.g. 0.0186 = 1.86%), so multiplying by the
    close at that forecast's origin gives the dollar move the reader would trade
    against.  Returns ``N/A`` when either the origin price or volatility is unavailable;
    no current/future price is substituted for a historical origin.
    """
    origins_list = list(origins)
    vols_list = list(vol_fractions)
    n = min(len(origins_list), len(vols_list))
    if n == 0:
        return []
    if frame is None or frame.empty or "close" not in frame.columns:
        return ["N/A"] * n
    close = pd.to_numeric(frame["close"], errors="coerce")
    idx = pd.DatetimeIndex(pd.to_datetime(close.index, utc=True))
    if not idx.is_monotonic_increasing:
        order = np.argsort(idx.asi8)
        idx = idx[order]
        close = close.iloc[order]
    prices = close.to_numpy(dtype=float)
    out: List[str] = []
    for origin, vol in zip(origins_list[:n], vols_list[:n]):
        width = _opt_float(vol)
        if width is None:
            out.append("N/A")
            continue
        try:
            ts = pd.Timestamp(origin)
            if pd.isna(ts):
                out.append("N/A")
                continue
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            else:
                ts = ts.tz_convert("UTC")
            pos = int(idx.searchsorted(ts, side="right")) - 1
        except Exception:  # noqa: BLE001 - display fallback
            out.append("N/A")
            continue
        if pos < 0 or pos >= len(prices) or not np.isfinite(prices[pos]):
            out.append("N/A")
            continue
        out.append(f"${prices[pos] * width:,.2f}")
    if len(out) < n:
        out.extend(["N/A"] * (n - len(out)))
    return out


def _fmt_ts_short(value: Any) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "N/A"
    # A bare integer is a row position, not a timestamp: ``pd.Timestamp(0)``
    # silently means 1970-01-01, which is far worse than showing "N/A".
    if isinstance(value, (bool, int, float, np.integer, np.floating)):
        return "N/A"
    try:
        ts = pd.Timestamp(value)
    except (TypeError, ValueError):
        return "N/A"
    if pd.isna(ts):
        return "N/A"
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.strftime(TS_TIP_FMT)


def _vol_model_options(frame: pd.DataFrame) -> List[str]:
    if frame is None or frame.empty or "model_id" not in frame:
        return []
    return list(dict.fromkeys(str(m) for m in frame["model_id"].dropna()))


def _vol_experiment_ids(joined: pd.DataFrame) -> List[str]:
    """Experiment ids, most recently generated first."""
    if joined is None or joined.empty or "experiment_id" not in joined:
        return []
    order = (
        joined.groupby("experiment_id")["forecast_generation_timestamp"]
        .max()
        .sort_values(ascending=False)
    )
    return [str(value) for value in order.index]


def _vol_ledger_frame(joined: pd.DataFrame, experiment_id: str) -> pd.DataFrame:
    if joined is None or joined.empty:
        return pd.DataFrame()
    if experiment_id and "experiment_id" in joined.columns:
        return joined.loc[joined["experiment_id"] == experiment_id].copy()
    return joined.copy()


def volatility_overlay(
    ctx: Dict[str, Any],
    ohlcv: pd.DataFrame,
    regime_series: pd.DataFrame,
    cutoff: Any,
    *,
    cus_events: Optional[pd.DataFrame] = None,
    boc_events: Optional[pd.DataFrame] = None,
    pelt_events: Optional[pd.DataFrame] = None,
) -> None:
    """Optional ledger-backed volatility layer for the Timeline page.

    Off by default so the point-in-time regime page behaves exactly as before unless a
    reader asks for it.  When on, forecasts are selected with ``origin <= cutoff`` --
    the same causality rule as the rest of the page -- and they are drawn as markers at
    their origin, never as realised values.
    """
    from src.volatility.config import model_label, settings_are_enabled
    from src.volatility.reporting import (
        current_overview,
        forecast_points,
        forecast_realized_pairs,
        forecasts_at_or_before,
        horizon_catalog,
        realised_vol_frame,
    )

    st.divider()
    st.subheader("Volatility overlay")
    enabled = st.checkbox(
        "Enable volatility overlay",
        value=False,
        key="tl_vol_overlay_enabled",
        help="Plots realised volatility and persisted forecasts from the forecast ledger. "
             "It never refits a model or rewrites a stored forecast.",
    )
    if not enabled:
        st.caption(
            "Off by default. Enable it to overlay trailing realised volatility, persisted "
            "forecast origins, matured outcomes and optional regime/change-event markers."
        )
        return

    settings = volatility_settings()
    if not settings_are_enabled(settings):
        st.info(
            "Volatility forecasting is disabled in your config "
            "(`volatility_forecast.enabled: false`), so there is nothing to overlay."
        )
        return
    bundle = volatility_bundle()
    joined = bundle.get("joined", pd.DataFrame())
    if joined is None or joined.empty:
        st.info(
            "The forecast ledger is empty, so there is no persisted forecast to overlay. "
            "Run a forecast on the **Volatility Forecast** page (section E). The overlay "
            "deliberately does not recompute one with the current parameters."
        )
        return

    cutoff_ts = pd.Timestamp(cutoff)
    if cutoff_ts.tzinfo is None:
        cutoff_ts = cutoff_ts.tz_localize("UTC")
    view = ohlcv.loc[:cutoff_ts]
    if view.empty:
        st.warning("No candles at or before the queried time, so the overlay has no x-axis.")
        return

    catalog = horizon_catalog(settings)
    labels = list(catalog)
    horizon_default = settings.primary_horizon if settings.primary_horizon in labels else labels[0]
    c1, c2, c3 = st.columns([1.2, 2.2, 1.1])
    horizon_label = c1.selectbox(
        "Overlay horizon",
        labels,
        index=labels.index(horizon_default),
        format_func=lambda value: f"{value} ({catalog[value]} bars)",
        key="tl_vol_horizon",
    )
    causal = forecasts_at_or_before(joined, cutoff_ts)
    causal_h = causal.loc[causal["horizon_label"] == horizon_label]
    available_models = _vol_model_options(causal_h)
    if not available_models:
        st.info(
            f"The ledger has no forecast at or before this time for the {horizon_label} "
            "horizon. Go later in the series or run a forecast first."
        )
        return
    default_models = [m for m in ("historical", "har_rv") if m in available_models]
    selected_models = c2.multiselect(
        "Models",
        available_models,
        default=default_models or available_models[:2],
        format_func=model_label,
        key="tl_vol_models",
        help="Each marker is the forecast issued at that origin. Colours identify models.",
    )
    window_options = [500, 1000, 2000, 5000, 10000]
    bars_shown = c3.selectbox("Bars shown", window_options, index=2, key="tl_vol_bars")

    t1, t2, t3, t4 = st.columns(4)
    show_realised = t1.checkbox("Realised volatility", value=True, key="tl_vol_show_realised")
    show_forecasts = t2.checkbox("Forecast origins", value=True, key="tl_vol_show_forecasts")
    show_outcomes = t3.checkbox("Matured outcomes", value=True, key="tl_vol_show_outcomes")
    show_expansion = t4.checkbox(
        "Expansion / contraction", value=False, key="tl_vol_show_expansion"
    )
    e1, e2, e3, e4 = st.columns(4)
    show_regimes = e1.checkbox("HMM regimes", value=False, key="tl_vol_show_regimes")
    show_cusum = e2.checkbox("CUSUM events", value=False, key="tl_vol_show_cusum")
    show_bocpd = e3.checkbox("BOCPD events", value=False, key="tl_vol_show_bocpd")
    show_pelt = e4.checkbox("PELT events", value=False, key="tl_vol_show_pelt")

    realised = realised_vol_frame(view, settings)
    tail = realised.tail(int(bars_shown)).copy()
    if tail.empty:
        st.warning("Not enough history to compute trailing realised volatility yet.")
        return
    tail["timestamp"] = tail.index
    tail["realized_vol_pct"] = tail["realized_vol_annualized"] * 100.0
    tail["vol_percentile"] = tail["realized_vol_pct"].rank(pct=True) * 100.0
    if regime_series is not None and not regime_series.empty and "regime_label" in regime_series:
        tail["regime"] = regime_series["regime_label"].reindex(tail.index)
    else:
        tail["regime"] = np.nan

    f1, f2 = st.columns([2.2, 2.8])
    regime_choices = sorted(str(v) for v in tail["regime"].dropna().unique())
    chosen_regimes = f1.multiselect(
        "Regime filter",
        regime_choices,
        default=regime_choices,
        key="tl_vol_regime_filter",
        help="Filters the drawn realised series by the HMM regime at that bar. "
             "Display-only: it never changes a forecast.",
    )
    qlo, qhi = f2.slider(
        "Volatility percentile filter (display only)",
        0,
        100,
        (0, 100),
        step=5,
        key="tl_vol_quantile_filter",
        help="Percentile of trailing realised volatility inside the displayed window.",
    )
    mask = pd.Series(True, index=tail.index)
    if regime_choices and chosen_regimes:
        mask &= tail["regime"].isin(chosen_regimes)
    mask &= tail["vol_percentile"].between(float(qlo), float(qhi))
    tail["plot_realized"] = tail["realized_vol_pct"].where(mask)

    lo = tail.index[0]
    hi = tail.index[-1]
    horizon_bars = int(catalog[horizon_label])
    points_by_model: List[pd.DataFrame] = []
    for model_id in selected_models:
        model_frame = causal_h.loc[causal_h["model_id"] == model_id]
        if model_frame.empty:
            continue
        # Repeated runs append a new experiment; show only the model's most recent
        # experiment at or before the cutoff so the same origin is not plotted twice.
        generation = (
            model_frame.dropna(subset=["experiment_id"])
            .groupby("experiment_id")["forecast_generation_timestamp"]
            .max()
        )
        if generation.empty:
            continue
        experiment_used = str(generation.sort_values(ascending=False).index[0])
        pts = forecast_points(
            model_frame.loc[model_frame["experiment_id"] == experiment_used],
            model_id=model_id,
            horizon_label=horizon_label,
            cutoff=cutoff_ts,
            bar_minutes=settings.bar_minutes,
        )
        if pts.empty:
            continue
        pts = pts.loc[(pts["maturity_timestamp"] >= lo) | (pts["origin_timestamp"] >= lo)]
        if pts.empty:
            continue
        pts = pts.copy()
        pts["model"] = model_label(model_id)
        pts["model_id_plot"] = model_id
        pts["forecast_vol_pct"] = pts["forecast_volatility_annualized"] * 100.0
        pts["realized_vol_pct"] = (
            pd.to_numeric(pts["realized_volatility_annualized"], errors="coerce") * 100.0
        )
        points_by_model.append(pts)
    points = pd.concat(points_by_model, ignore_index=True) if points_by_model else pd.DataFrame()

    # A forecast that matured before the window starts is still a real forecast, but it is
    # not on screen.  Reporting "N/A / 0 (0)" without saying why reads like "there is no
    # forecast", which is the one thing this overlay must never imply.  Say what happened
    # and what to do about it.
    stale_note: Optional[str] = None
    if points.empty:
        newest_any = (
            pd.to_datetime(causal_h["origin_timestamp"], utc=True).max()
            if not causal_h.empty
            else None
        )
        parts: List[str] = []
        if newest_any is not None and pd.notna(newest_any):
            parts.append(
                f"The newest stored forecast for {horizon_label} at or before this time "
                f"originates {_fmt_ts_short(newest_any)}, but the displayed window starts "
                f"at {_fmt_ts_short(lo)}."
            )
            if pd.Timestamp(newest_any) < pd.Timestamp(lo):
                parts.append(
                    "The forecast ledger is older than the candles in this window — it was "
                    "built on an earlier slice, or at an earlier bar."
                )
        parts.append(
            "Widen **Bars shown**, move the time earlier, or issue a new forecast at the "
            "latest closed bar on the **Volatility Forecast** page. The overlay never "
            "invents a forecast to fill the gap."
        )
        stale_note = " ".join(parts)
        st.warning(f"Nothing to overlay in this window. {stale_note}")

    regime_at_cutoff = tail["regime"].dropna()
    last_realised = _opt_float(tail["realized_vol_pct"].iloc[-1])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Realised volatility (annualised)",
        "N/A" if last_realised is None else f"{last_realised:.2f}%",
        help=f"Trailing {settings.realized_vol_window}-bar realised volatility, "
             f"scaled by sqrt({settings.annualization_bars:,.0f}) bars per year.",
    )
    m2.metric("Regime at the cutoff", str(regime_at_cutoff.iloc[-1]) if not regime_at_cutoff.empty else "N/A")
    latest_origin = points["origin_timestamp"].max() if not points.empty else None
    m3.metric(
        "Latest forecast origin",
        _fmt_ts_short(latest_origin) if latest_origin is not None else "none in window",
        help=None if latest_origin is not None else "Forecasts exist in the ledger but none fall inside the displayed window; see the warning above.",
    )
    immature = int((~points["is_matured"]).sum()) if not points.empty else 0
    m4.metric(
        "Forecast rows (immature)",
        f"{len(points):,} ({immature})",
        help="Rows drawn in this window and how many of them have no matured outcome yet.",
    )

    # ---- snapshot: newest reading per selected model -------------------------
    # Mirrors section A of the Volatility Forecast page, but measured against the queried
    # time rather than the last candle, because this page is a point-in-time view.  It is
    # deliberately independent of the drawn window: the newest forecast available at this
    # moment is the reading a reader wants, even when it predates the chart's first bar.
    snapshot_frames: List[pd.DataFrame] = []
    for model_id in selected_models:
        model_frame = causal_h.loc[causal_h["model_id"] == model_id]
        if model_frame.empty:
            continue
        generations = (
            model_frame.dropna(subset=["experiment_id"])
            .groupby("experiment_id")["forecast_generation_timestamp"]
            .max()
        )
        if generations.empty:
            continue
        # Same rule as the chart: one experiment per model, the most recently generated.
        snapshot_frames.append(
            model_frame.loc[
                model_frame["experiment_id"]
                == str(generations.sort_values(ascending=False).index[0])
            ]
        )
    overview = (
        current_overview(pd.concat(snapshot_frames, ignore_index=True), horizon_label)
        if snapshot_frames
        else pd.DataFrame()
    )
    if not overview.empty:
        age_hours = [
            (cutoff_ts - pd.Timestamp(origin)) / pd.Timedelta(hours=1)
            for origin in overview["origin"]
        ]
        st.markdown("**Latest forecast per selected model (at or before the cutoff)**")
        st.dataframe(
            pd.DataFrame(
                {
                    "model": overview["model"],
                    "origin (UTC)": overview["origin"].map(_fmt_ts_short),
                    "forecast vol (ann.)": overview["forecast_vol_annualized"].map(_fmt_pct),
                    "h-bar vol": overview["forecast_vol"].map(lambda value: _fmt_pct(value, 3)),
                    "h-bar move ($)": _fmt_price_moves(
                        ohlcv, overview["origin"], overview["forecast_vol"]
                    ),
                    "realised vol (ann.)": overview["realized_vol_annualized"].map(_fmt_pct),
                    "regime at origin": overview["regime"].fillna("—"),
                    "origin age (h)": [
                        f"{value:,.1f}" if np.isfinite(value) else "N/A" for value in age_hours
                    ],
                    "outcome": overview["outcome_status"].fillna("immature"),
                    "version": overview["model_version"],
                    "config": overview["config_hash"].astype(str).str.slice(0, 8),
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "One row per selected model, read from the ledger exactly as issued — nothing "
            "is recomputed here. `h-bar move ($)` is the one-sigma expected move at the "
            "forecast origin's close (h-bar vol × close then), e.g. 1.8% on a $50,000 bar "
            "is about $900. `realised vol` is the matured outcome of that forecast, "
            "not current volatility, so it is N/A until the horizon matures."
        )
        if pd.Timestamp(overview["origin"].max()) < pd.Timestamp(lo):
            st.caption(
                f"These origins precede the drawn window, which starts {_fmt_ts_short(lo)}. "
                "They are still the latest reading available at this time; widen "
                "**Bars shown** to see them on the chart."
            )

    model_names = list(dict.fromkeys(points["model"])) if not points.empty else []
    model_color_scale = alt.Scale(
        domain=model_names,
        range=[VOL_MODEL_COLORS[i % len(VOL_MODEL_COLORS)] for i in range(len(model_names))],
    )
    layers: List[alt.Chart] = []
    if show_regimes and not tail["regime"].dropna().empty:
        regime_frame = tail.loc[tail["regime"].notna(), ["timestamp", "regime"]].copy()
        segments: List[Dict[str, Any]] = []
        start_ts = regime_frame["timestamp"].iloc[0]
        previous = str(regime_frame["regime"].iloc[0])
        for ts, label in zip(regime_frame["timestamp"].iloc[1:], regime_frame["regime"].iloc[1:]):
            label = str(label)
            if label != previous:
                segments.append({"start": start_ts, "end": ts, "regime": previous})
                start_ts, previous = ts, label
        segments.append(
            {
                "start": start_ts,
                "end": regime_frame["timestamp"].iloc[-1] + pd.Timedelta(minutes=settings.bar_minutes),
                "regime": previous,
            }
        )
        regime_df = pd.DataFrame(segments)
        ymax = max(float(np.nanmax(tail["realized_vol_pct"])) if tail["realized_vol_pct"].notna().any() else 1.0, 1e-9)
        layers.append(
            alt.Chart(regime_df)
            .mark_rect(opacity=0.10)
            .encode(
                x=alt.X("start:T", title=None),
                x2="end:T",
                y=alt.Y("y0:Q", title=None),
                y2="y1:Q",
                fill=alt.Color(
                    "regime:N",
                    title="HMM regime",
                    legend=alt.Legend(orient="top"),
                ),
            )
            .transform_calculate(y0="0", y1=str(ymax))
        )

    if show_realised:
        realised_chart = alt.Chart(tail).mark_line(
            color="#4C78A8", strokeWidth=2.2, opacity=0.9
        ).encode(
            x=alt.X(
                "timestamp:T",
                title=None,
                axis=alt.Axis(format=TS_AXIS_FMT, labelOverlap="greedy"),
            ),
            y=alt.Y(
                "plot_realized:Q",
                title="annualised volatility (%)",
                scale=alt.Scale(zero=False),
            ),
            tooltip=[
                alt.Tooltip("timestamp:T", title="bar", format=TS_TIP_FMT),
                alt.Tooltip("realized_vol_pct:Q", title="realised vol (%)", format=".3f"),
                alt.Tooltip("regime:N", title="regime"),
                alt.Tooltip("vol_percentile:Q", title="percentile", format=".0f"),
            ],
        )
        layers.append(realised_chart)

    if show_forecasts and not points.empty:
        forecast_layer = alt.Chart(points).mark_point(
            filled=True, size=95, shape="circle", opacity=0.9
        ).encode(
            x=alt.X("origin_timestamp:T", title=None),
            y=alt.Y("forecast_vol_pct:Q", scale=alt.Scale(zero=False)),
            color=alt.Color("model:N", title="model", scale=model_color_scale, legend=alt.Legend(orient="top")),
            tooltip=[
                alt.Tooltip("model:N", title="model"),
                alt.Tooltip("origin_timestamp:T", title="origin", format=TS_TIP_FMT),
                alt.Tooltip("maturity_timestamp:T", title="matures", format=TS_TIP_FMT),
                alt.Tooltip("forecast_vol_pct:Q", title="forecast vol (% ann.)", format=".3f"),
                alt.Tooltip("forecast_volatility:Q", title="h-bar vol (fraction)", format=".5f"),
                alt.Tooltip("horizon_label:N", title="horizon"),
                alt.Tooltip("status:N", title="status"),
            ],
        )
        layers.append(forecast_layer)

    if show_outcomes and not points.empty:
        matured = points.loc[points["realized_vol_pct"].notna()].copy()
        if not matured.empty:
            matured["outcome_timestamp"] = pd.to_datetime(matured["outcome_end"], utc=True)
            matured = matured.loc[matured["outcome_timestamp"].notna()]
        if not matured.empty:
            layers.append(
                alt.Chart(matured)
                .mark_point(filled=False, size=120, shape="diamond", strokeWidth=1.6)
                .encode(
                    x=alt.X("outcome_timestamp:T", title=None),
                    y=alt.Y("realized_vol_pct:Q", scale=alt.Scale(zero=False)),
                    color=alt.Color("model:N", scale=model_color_scale, legend=None),
                    tooltip=[
                        alt.Tooltip("model:N", title="forecast model"),
                        alt.Tooltip("origin_timestamp:T", title="forecast origin", format=TS_TIP_FMT),
                        alt.Tooltip("outcome_timestamp:T", title="realised at", format=TS_TIP_FMT),
                        alt.Tooltip("realized_vol_pct:Q", title="realised vol (% ann.)", format=".3f"),
                        alt.Tooltip("qlike_loss:Q", title="QLIKE", format=".4f"),
                    ],
                )
            )

    event_layers = (
        ("CUSUM", cus_events, "#E45756", [5, 3]),
        ("BOCPD", boc_events, "#B279A2", [2, 2]),
        ("PELT", pelt_events, "#54A24B", [7, 3]),
    )
    show_flags = (show_cusum, show_bocpd, show_pelt)
    for (name, frame_events, colour, dash), shown in zip(event_layers, show_flags):
        if not shown or frame_events is None or frame_events.empty or "timestamp" not in frame_events:
            continue
        events = frame_events.copy()
        events["plot_timestamp"] = pd.to_datetime(events["timestamp"], utc=True, errors="coerce")
        events = events.loc[(events["plot_timestamp"] >= lo) & (events["plot_timestamp"] <= hi)]
        if events.empty:
            continue
        layers.append(
            alt.Chart(events)
            .mark_rule(color=colour, strokeDash=dash, opacity=0.75)
            .encode(
                x=alt.X("plot_timestamp:T", title=None),
                tooltip=[
                    alt.Tooltip("plot_timestamp:T", title=f"{name} event", format=TS_TIP_FMT),
                ],
            )
        )

    if layers:
        st.altair_chart(
            alt.layer(*layers)
            .properties(height=420)
            .resolve_scale(color="independent"),
            width="stretch",
        )
        st.caption(
            "Circles are forecasts drawn at their **origin** (what was known then); hollow "
            "diamonds are **realised** outcomes at maturity. The two are never the same "
            "observation. No prediction interval is drawn because these models do not "
            "produce calibrated ones."
        )

    if show_expansion:
        st.markdown("**Expansion / contraction**")
        expansion = tail[["expansion_ratio"]].rename(
            columns={"expansion_ratio": "short / long trailing variance"}
        )
        time_line_chart(expansion, height=190, y_title="ratio")
        st.caption(
            "Ratio of the shortest HAR window to the longest. Above 1 means recent variance "
            "is above its 24h baseline (expansion); below 1 is contraction."
        )

    if show_outcomes and not points.empty:
        pair_frames: List[pd.DataFrame] = []
        for model_id in selected_models:
            model_frame = causal_h.loc[causal_h["model_id"] == model_id]
            if model_frame.empty:
                continue
            generation = (
                model_frame.dropna(subset=["experiment_id"])
                .groupby("experiment_id")["forecast_generation_timestamp"]
                .max()
            )
            if generation.empty:
                continue
            experiment_used = str(generation.sort_values(ascending=False).index[0])
            pair_frames.append(
                forecast_realized_pairs(
                    model_frame.loc[model_frame["experiment_id"] == experiment_used],
                    model_id=model_id,
                    horizon_label=horizon_label,
                )
            )
        pairs = pd.concat(pair_frames, ignore_index=True) if pair_frames else pd.DataFrame()
        if not pairs.empty:
            pairs = pairs.loc[
                (pd.to_datetime(pairs["origin_timestamp"], utc=True) >= lo)
                & (pd.to_datetime(pairs["outcome_end"], utc=True) <= hi)
            ].copy()
        if not pairs.empty:
            pairs["model"] = pairs["model_id"].map(model_label)
            pairs["forecast_pct"] = (pairs["forecast_volatility_annualized"] * 100.0)
            pairs["realized_pct"] = (pairs["realized_volatility_annualized"] * 100.0)
            lo_edge = float(
                np.nanmin([pairs["forecast_pct"].min(), pairs["realized_pct"].min()])
            )
            hi_edge = float(
                np.nanmax([pairs["forecast_pct"].max(), pairs["realized_pct"].max()])
            )
            if not np.isfinite(lo_edge) or not np.isfinite(hi_edge) or hi_edge <= lo_edge:
                hi_edge = lo_edge + 1.0
            guide = pd.DataFrame({"x": [lo_edge, hi_edge], "y": [lo_edge, hi_edge]})
            scatter = (
                alt.Chart(pairs)
                .mark_circle(size=55, opacity=0.7)
                .encode(
                    x=alt.X("forecast_pct:Q", title="forecast annualised vol (%)",
                            scale=alt.Scale(domain=[lo_edge, hi_edge], zero=False)),
                    y=alt.Y("realized_pct:Q", title="realised annualised vol (%)",
                            scale=alt.Scale(domain=[lo_edge, hi_edge], zero=False)),
                    color=alt.Color("model:N", title="model"),
                    tooltip=[
                        alt.Tooltip("model:N", title="model"),
                        alt.Tooltip("origin_timestamp:T", title="origin", format=TS_TIP_FMT),
                        alt.Tooltip("forecast_pct:Q", title="forecast (%)", format=".3f"),
                        alt.Tooltip("realized_pct:Q", title="realised (%)", format=".3f"),
                        alt.Tooltip("qlike_loss:Q", title="QLIKE", format=".4f"),
                    ],
                )
            )
            guide_chart = alt.Chart(guide).mark_line(
                color="#888888", strokeDash=[4, 4]
            ).encode(x="x:Q", y="y:Q")
            st.markdown("**Forecast vs realised (matured pairs)**")
            st.altair_chart(
                alt.layer(scatter, guide_chart)
                .properties(width=430, height=430)
                .resolve_scale(x="shared", y="shared"),
                width="content",
            )
            st.caption("The dashed line is 1:1. Points far from it are miscalibrated, "
                       "not necessarily wrong about direction -- no direction is forecast.")

    if not points.empty:
        recent = points.sort_values("origin_timestamp").tail(12).copy()
        table = pd.DataFrame(
            {
                "origin (UTC)": recent["origin_timestamp"].map(_fmt_ts_short),
                "model": recent["model"],
                "matures (UTC)": recent["maturity_timestamp"].map(_fmt_ts_short),
                "forecast vol (ann.)": recent["forecast_volatility_annualized"].map(_fmt_pct),
                "realised vol (ann.)": recent["realized_volatility_annualized"].map(_fmt_pct),
                "QLIKE": recent["qlike_loss"].map(lambda value: _fmt_num(value, 4)),
                "status": recent["outcome_status"].fillna("immature"),
            }
        )
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button(
            "Download the forecasts shown (CSV)",
            data=points.drop(columns=["model_id_plot"], errors="ignore").to_csv(index=False).encode("utf-8"),
            file_name=f"timeline_forecasts_{horizon_label}.csv",
            mime="text/csv",
            key="tl_vol_download",
        )


def trend_overlay(ctx: Dict[str, Any], ohlcv: pd.DataFrame, cutoff: Any) -> None:
    """Optional ledger-backed Trend Intelligence layer for the Timeline page.

    Off by default so the point-in-time regime page behaves exactly as before unless a
    reader asks for it.  Two different clocks are enforced:

    * a forecast is drawn only when its **origin** is at or before the queried bar;
    * a realised score is drawn only when its **outcome timestamp** is also at or
      before that bar.

    The causal score line is recomputed from the candle prefix, never read from the
    ledger's future columns.  Nothing here refits a model or rewrites a forecast.
    """
    from src.trend_intelligence.config import (
        horizon_catalog,
        model_label,
        settings_are_enabled,
    )
    from src.trend_intelligence.reporting import (
        forecasts_at_or_before,
        outcomes_at_or_before,
        probability_sums,
        staleness,
        trend_history,
    )

    st.divider()
    st.subheader("Trend Intelligence overlay")
    enabled = st.checkbox(
        "Enable trend overlay",
        value=False,
        key="tl_trend_overlay_enabled",
        help="Plots the causal trend-strength score and persisted trend forecasts. "
             "It reads the immutable trend ledger and never refits a model or rewrites "
             "a stored forecast.",
    )
    if not enabled:
        st.caption(
            "Off by default. Enable it to overlay the causal trend-strength score, the "
            "persisted forecast issued at or before the queried bar, and realised scores "
            "once they had matured by that bar."
        )
        return

    settings = trend_settings()
    if not settings_are_enabled(settings):
        st.info(
            "Trend intelligence is disabled in your config "
            "(`trend_intelligence.enabled: false`), so there is nothing to overlay."
        )
        return

    bundle = trend_ledger_frames()
    predictions = bundle.get("predictions", pd.DataFrame())
    outcomes = bundle.get("outcomes", pd.DataFrame())
    if (predictions is None or predictions.empty) and (
        outcomes is None or outcomes.empty
    ):
        st.info(
            "The trend ledger is empty, so there is no persisted forecast to overlay. "
            "Run a walk-forward evaluation on the **Trend Intelligence** page. The "
            "overlay deliberately does not recompute one with the current parameters."
        )
        return

    cutoff_ts = pd.Timestamp(cutoff)
    cutoff_ts = (
        cutoff_ts.tz_localize("UTC")
        if cutoff_ts.tzinfo is None
        else cutoff_ts.tz_convert("UTC")
    )
    view = ohlcv.loc[:cutoff_ts]
    if view.empty:
        st.warning("No candles at or before the queried time, so the overlay has no x-axis.")
        return

    causal = forecasts_at_or_before(predictions, cutoff_ts)
    if causal.empty:
        st.info(
            "No trend forecast was issued at or before the queried time. The overlay "
            "never draws a forecast from after the cutoff, because that would be "
            "look-ahead. Move the time later or issue a forecast at an earlier bar."
        )
        return

    catalog = horizon_catalog(settings)
    labels = list(catalog)
    default_horizon = (
        settings.primary_horizon if settings.primary_horizon in labels else labels[0]
    )
    c1, c2, c3 = st.columns([1.2, 2.2, 1.1])
    horizon_label = c1.selectbox(
        "Overlay horizon",
        labels,
        index=labels.index(default_horizon),
        format_func=lambda value: f"{value} ({catalog[value]} bars)",
        key="tl_trend_horizon",
    )
    causal_h = causal.loc[causal["horizon_label"] == horizon_label]
    if causal_h.empty:
        st.info(
            f"The ledger has no forecast at or before this time for the {horizon_label} "
            "horizon. Go later in the series or run a walk-forward first."
        )
        return

    available_models = sorted(str(m) for m in causal_h["model"].dropna().unique())
    if not available_models:
        st.info("The causal forecast rows have no model label to select.")
        return
    default_model = next(
        (m for m in ("lightgbm_regime", "lightgbm") if m in available_models),
        available_models[0],
    )
    model_id = c2.selectbox(
        "Model",
        available_models,
        index=available_models.index(default_model),
        format_func=model_label,
        key="tl_trend_model",
    )
    window_options = [250, 500, 1000, 2000, 5000, 10000]
    bars_shown = c3.selectbox(
        "Bars shown", window_options, index=2, key="tl_trend_bars"
    )

    selected = causal_h.loc[causal_h["model"] == model_id].copy()
    if selected.empty:
        st.info(
            f"No {horizon_label} forecast for {model_label(model_id)} at or before "
            "this time."
        )
        return

    # Repeated runs append a new experiment.  Show only the model's most recently
    # generated experiment at or before the cutoff so the same origin is not drawn
    # twice with two different answers.
    experiment_used = ""
    if "experiment_id" in selected.columns and "created_at" in selected.columns:
        created = pd.to_datetime(selected["created_at"], utc=True, errors="coerce")
        order = (
            selected.assign(_created=created)
            .groupby("experiment_id")["_created"]
            .max()
            .sort_values(ascending=False)
        )
        if not order.empty:
            experiment_used = str(order.index[0])
            selected = selected.loc[
                selected["experiment_id"] == experiment_used
            ].copy()
    selected = selected.sort_values("timestamp")

    metadata = (
        read_json(str(settings.experiments_dir() / experiment_used / "metadata.json"))
        if experiment_used
        else None
    )
    thresholds = _trend_thresholds(settings, metadata)

    if len(view) < 60:
        st.warning(
            f"Only {len(view):,} candles are at or before the queried bar. The trend "
            "indicators need a longer warm-up, so the causal score line may be empty."
        )
    # Only the displayed window plus a warm-up margin is needed.  This mirrors the
    # Trend Intelligence page and keeps the overlay cheap on a 20k-bar timeline;
    # every retained bar is still at or before the cutoff.
    warmup_bars = max(200, int(settings.walk_forward.get("warmup_bars", 512)))
    prefix = view.tail(int(bars_shown) + warmup_bars + 50).copy()
    try:
        history = trend_history(
            prefix, settings, thresholds=thresholds, tail=int(bars_shown)
        )
    except (KeyError, TypeError, ValueError) as exc:
        st.warning(f"The causal trend score could not be computed from this prefix: {exc}")
        return
    if history.empty:
        st.warning("Not enough candles in this window to compute a trend score yet.")
        return
    history["timestamp"] = pd.to_datetime(history["timestamp"], utc=True)
    window_start = history["timestamp"].iloc[0]

    forecasts = selected.loc[
        pd.to_datetime(selected["timestamp"], utc=True) >= window_start
    ].copy()
    if not forecasts.empty:
        forecasts["plot_timestamp"] = pd.to_datetime(forecasts["timestamp"], utc=True)
        forecasts["forecast_end"] = pd.to_datetime(
            forecasts["forecast_end"], utc=True, errors="coerce"
        )

    realised = outcomes_at_or_before(outcomes, cutoff_ts)
    if not realised.empty and "prediction_id" in realised.columns:
        realised = realised.loc[
            realised["prediction_id"].isin(selected["prediction_id"])
        ].copy()
    if not realised.empty:
        realised["plot_timestamp"] = pd.to_datetime(
            realised["outcome_timestamp"], utc=True, errors="coerce"
        )
        realised = realised.loc[
            realised["plot_timestamp"].notna()
            & (realised["plot_timestamp"] >= window_start)
        ].copy()

    last_forecast = selected.iloc[-1]
    current = history.iloc[-1]
    current_score = _opt_float(current.get("trend_score"))
    current_category = str(current.get("trend_category") or "N/A")
    current_direction = str(current.get("trend_direction") or "N/A")
    predicted_score = _opt_float(last_forecast.get("predicted_score"))
    realised_count = 0 if realised.empty else int(len(realised))
    forecast_ids = (
        set(forecasts["prediction_id"]) if not forecasts.empty else set()
    )
    realised_ids = (
        set(realised["prediction_id"]) if not realised.empty else set()
    )
    immature_count = max(len(forecast_ids) - len(forecast_ids & realised_ids), 0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Causal trend strength",
        "N/A" if current_score is None else f"{current_score:.1f}",
        help=f"Recomputed from candles at or before the queried bar: "
             f"{current_direction} / {current_category}.",
    )
    m2.metric(
        "Latest forecast origin",
        _fmt_ts_short(last_forecast.get("timestamp")),
        help="The newest forecast issued at or before the queried bar.",
    )
    m3.metric(
        f"Forecast score ({horizon_label})",
        "N/A" if predicted_score is None else f"{predicted_score:.1f}",
        help="What the model expected at the forecast's maturity. It is not a "
             "realised value.",
    )
    m4.metric(
        "Matured outcomes shown",
        f"{realised_count:,} ({immature_count} immature)",
        help="Realised scores whose outcome timestamp is at or before the queried bar, "
             "and forecast rows in this window still waiting for their outcome.",
    )

    stale = staleness(
        last_forecast.get("timestamp"), view.index[-1], settings.bar_minutes
    )
    if stale.get("stale"):
        st.caption(f"Ledger/reality check: {stale.get('note', 'stale')}.")

    st.markdown("**Latest forecast snapshot (at or before the cutoff)**")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "origin (UTC)": _fmt_ts_short(last_forecast.get("timestamp")),
                    "matures (UTC)": _fmt_ts_short(last_forecast.get("forecast_end")),
                    "forecast score": _fmt_num(predicted_score, 1),
                    "interval": (
                        f"{_fmt_num(last_forecast.get('interval_low'), 1)} - "
                        f"{_fmt_num(last_forecast.get('interval_high'), 1)}"
                    ),
                    "direction": str(last_forecast.get("predicted_direction") or "N/A"),
                    "category": str(last_forecast.get("predicted_category") or "N/A"),
                    "uncertainty": _fmt_num(last_forecast.get("forecast_uncertainty"), 2),
                    "model": model_label(model_id),
                    "experiment": experiment_used or "N/A",
                }
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Read from the immutable ledger exactly as issued. `forecast score` is a future "
        "quantity; `matures` is when its outcome becomes knowable, not when it was known."
    )

    st.markdown("**Probability sets for that forecast**")
    prob_table = _trend_probability_display(last_forecast)
    st.dataframe(prob_table, hide_index=True, width="stretch")
    sums = probability_sums(last_forecast)
    st.caption(
        "The strength-change and direction-outcome sets are mutually exclusive within "
        "themselves and are deliberately kept separate. "
        f"Sums: strength {_fmt_num(sums.get('strength'), 3)}, direction outcome "
        f"{_fmt_num(sums.get('direction_outcome'), 3)}, future direction "
        f"{_fmt_num(sums.get('future_direction'), 3)}."
    )

    # ---- chart: causal score, forecast origins, matured outcomes --------------
    layers: List[alt.Chart] = []
    score_chart = alt.Chart(history).mark_line(
        color="#4C78A8", strokeWidth=2.2, opacity=0.9
    ).encode(
        x=alt.X(
            "timestamp:T",
            title=None,
            axis=alt.Axis(format=TS_AXIS_FMT, labelOverlap="greedy"),
        ),
        y=alt.Y(
            "trend_score:Q",
            title="trend strength (0-100)",
            scale=alt.Scale(domain=[0, 100], clamp=True),
        ),
        tooltip=[
            alt.Tooltip("timestamp:T", title="bar", format=TS_TIP_FMT),
            alt.Tooltip("trend_score:Q", title="causal score", format=".1f"),
            alt.Tooltip("trend_direction:N", title="direction"),
            alt.Tooltip("trend_category:N", title="category"),
            alt.Tooltip("trend_label:N", title="label"),
        ],
    )
    layers.append(score_chart)

    if len(thresholds) == 4:
        cuts = pd.DataFrame({"cut": [float(value) for value in thresholds]})
        layers.append(
            alt.Chart(cuts)
            .mark_rule(color="#9A9A9A", strokeDash=[4, 4], opacity=0.6)
            .encode(
                y=alt.Y("cut:Q"),
                tooltip=[alt.Tooltip("cut:Q", title="category cut", format=".1f")],
            )
        )

    if not forecasts.empty:
        layers.append(
            alt.Chart(forecasts)
            .mark_point(filled=True, size=95, shape="circle", opacity=0.9)
            .encode(
                x=alt.X("plot_timestamp:T", title=None),
                y=alt.Y("predicted_score:Q"),
                color=alt.Color(
                    "predicted_direction:N",
                    title="forecast direction",
                    legend=alt.Legend(orient="top"),
                ),
                tooltip=[
                    alt.Tooltip("plot_timestamp:T", title="origin", format=TS_TIP_FMT),
                    alt.Tooltip("forecast_end:T", title="matures", format=TS_TIP_FMT),
                    alt.Tooltip("predicted_score:Q", title="forecast score", format=".1f"),
                    alt.Tooltip("predicted_direction:N", title="direction"),
                    alt.Tooltip("predicted_category:N", title="category"),
                    alt.Tooltip("forecast_uncertainty:Q", title="uncertainty", format=".2f"),
                ],
            )
        )

    if not realised.empty:
        realised_frame = realised.copy()
        realised_frame["model"] = model_label(model_id)
        layers.append(
            alt.Chart(realised_frame)
            .mark_point(
                filled=False, size=120, shape="diamond", strokeWidth=1.6, color="#E45756"
            )
            .encode(
                x=alt.X("plot_timestamp:T", title=None),
                y=alt.Y("actual_score:Q"),
                tooltip=[
                    alt.Tooltip("plot_timestamp:T", title="realised at", format=TS_TIP_FMT),
                    alt.Tooltip("actual_score:Q", title="realised score", format=".1f"),
                    alt.Tooltip("actual_direction:N", title="actual direction"),
                    alt.Tooltip("actual_category:N", title="actual category"),
                ],
            )
        )

    st.altair_chart(
        alt.layer(*layers)
        .properties(height=420)
        .resolve_scale(color="independent"),
        width="stretch",
    )
    st.caption(
        "The blue line is the **causal score** recomputed from candles up to the queried "
        "bar. Circles are **forecasts drawn at their origin** (what was known then); red "
        "hollow diamonds are **realised** scores at maturity, and only when that maturity "
        "is also at or before the queried bar. The two are never the same observation."
    )

    if not forecasts.empty:
        recent = forecasts.sort_values("plot_timestamp").tail(12).copy()
        actual_by_id = (
            realised.set_index("prediction_id")
            if not realised.empty and "prediction_id" in realised.columns
            else pd.DataFrame()
        )
        rows: List[Dict[str, Any]] = []
        for _, row in recent.iloc[::-1].iterrows():
            prediction_id = row.get("prediction_id")
            outcome = (
                actual_by_id.loc[prediction_id]
                if not actual_by_id.empty and prediction_id in actual_by_id.index
                else None
            )
            realised_score = None if outcome is None else outcome.get("actual_score")
            rows.append(
                {
                    "origin (UTC)": _fmt_ts_short(row.get("timestamp")),
                    "matures (UTC)": _fmt_ts_short(row.get("forecast_end")),
                    "forecast score": _fmt_num(row.get("predicted_score"), 1),
                    "realised score": (
                        "pending" if outcome is None else _fmt_num(realised_score, 1)
                    ),
                    "forecast category": str(row.get("predicted_category") or "N/A"),
                    "realised category": (
                        "—" if outcome is None
                        else str(outcome.get("actual_category") or "N/A")
                    ),
                    "status": "immature" if outcome is None else "matured",
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(
            "`pending` means the outcome had not matured by the queried bar, so it is "
            "unknown at this point in time -- not zero and not the forecast."
        )
        st.download_button(
            "Download the forecasts shown (CSV)",
            data=(forecasts if not forecasts.empty else selected)
            .to_csv(index=False)
            .encode("utf-8"),
            file_name=f"timeline_trend_{horizon_label}.csv",
            mime="text/csv",
            key="tl_trend_download",
        )


def expected_return_overlay(
    ctx: Dict[str, Any], ohlcv: pd.DataFrame, cutoff: Any
) -> None:
    """Optional ledger-backed Expected Return layer for the Timeline page.

    Like the trend overlay it is off by default and read-only.  A forecast is
    drawn only when its **origin** is at or before the queried bar, and a
    realised return only when its **outcome timestamp** is also at or before
    that bar.  Nothing is refitted, and no forecast row is edited here.
    """
    from src.expected_return.config import (
        horizon_catalog,
        model_label,
        settings_are_enabled,
    )
    from src.expected_return.reporting import forecasts_at_or_before, outcomes_at_or_before

    st.divider()
    st.subheader("Expected Return overlay")
    enabled = st.checkbox(
        "Enable expected-return overlay",
        value=False,
        key="tl_er_overlay_enabled",
        help="Plots persisted expected-return forecasts and the returns that had "
             "actually matured by the queried bar. It never refits a model or "
             "rewrites a stored forecast.",
    )
    if not enabled:
        st.caption(
            "Off by default. Enable it to overlay the expected log return issued at "
            "or before the queried bar and the realised return once its horizon had "
            "matured by that same bar."
        )
        return

    settings = expected_return_settings()
    if not settings_are_enabled(settings):
        st.info(
            "Expected-return forecasting is disabled in your config "
            "(`expected_return.enabled: false`), so there is nothing to overlay."
        )
        return

    bundle = expected_return_frames()
    predictions = bundle.get("predictions", pd.DataFrame())
    outcomes = bundle.get("outcomes", pd.DataFrame())
    if predictions is None or predictions.empty:
        st.info(
            "The expected-return ledger is empty, so there is no persisted forecast "
            "to overlay. Run a walk-forward on the **Expected Return Forecast** page. "
            "The overlay deliberately does not recompute one with the current "
            "parameters."
        )
        return

    cutoff_ts = pd.Timestamp(cutoff)
    cutoff_ts = (
        cutoff_ts.tz_localize("UTC")
        if cutoff_ts.tzinfo is None
        else cutoff_ts.tz_convert("UTC")
    )
    view = ohlcv.loc[:cutoff_ts]
    if view.empty:
        st.warning("No candles at or before the queried time, so the overlay has no x-axis.")
        return

    causal = forecasts_at_or_before(predictions, cutoff_ts)
    if causal.empty:
        st.info(
            "No expected-return forecast was issued at or before the queried time. "
            "The overlay never draws a forecast from after the cutoff, because that "
            "would be look-ahead. Move the time later or issue a forecast at an "
            "earlier bar."
        )
        return

    catalog = horizon_catalog(settings)
    labels = list(catalog)
    default_horizon = (
        settings.primary_horizon if settings.primary_horizon in labels else labels[0]
    )
    c1, c2, c3 = st.columns([1.2, 2.2, 1.1])
    horizon_label = c1.selectbox(
        "Overlay horizon",
        labels,
        index=labels.index(default_horizon),
        format_func=lambda value: f"{value} ({catalog[value]} bars)",
        key="tl_er_horizon",
    )
    causal_h = causal.loc[causal["horizon_label"] == horizon_label]
    if causal_h.empty:
        st.info(
            f"The ledger has no forecast at or before this time for the {horizon_label} "
            "horizon. Go later in the series or run a walk-forward first."
        )
        return

    available_models = sorted(str(m) for m in causal_h["model"].dropna().unique())
    if not available_models:
        st.info("The causal forecast rows have no model label to select.")
        return
    default_model = next(
        (m for m in ("lightgbm", "ridge", "ensemble_equal", "zero") if m in available_models),
        available_models[0],
    )
    model_id = c2.selectbox(
        "Model",
        available_models,
        index=available_models.index(default_model),
        format_func=model_label,
        key="tl_er_model",
    )
    window_options = [100, 250, 500, 1000, 2000]
    rows_shown = c3.selectbox(
        "Forecasts shown", window_options, index=2, key="tl_er_window"
    )

    selected = causal_h.loc[causal_h["model"] == model_id].copy()
    if selected.empty:
        st.info(
            f"No {horizon_label} forecast for {model_label(model_id)} at or before "
            "this time."
        )
        return

    # Repeated runs append a new experiment. Show only the model's most recently
    # generated experiment at or before the cutoff so the same origin is never
    # drawn twice with two different answers.
    experiment_used = ""
    if "experiment_id" in selected.columns and "created_at" in selected.columns:
        created = pd.to_datetime(selected["created_at"], utc=True, errors="coerce")
        order = (
            selected.assign(_created=created)
            .groupby("experiment_id")["_created"]
            .max()
            .sort_values(ascending=False)
        )
        if not order.empty:
            experiment_used = str(order.index[0])
            selected = selected.loc[
                selected["experiment_id"] == experiment_used
            ].copy()
    selected = selected.sort_values("timestamp").tail(int(rows_shown)).copy()

    selected["plot_timestamp"] = pd.to_datetime(selected["timestamp"], utc=True)
    selected["predicted_pct"] = (
        pd.to_numeric(selected["predicted_simple_return"], errors="coerce") * 100.0
    )
    selected["low_pct"] = pd.to_numeric(selected["interval_low"], errors="coerce") * 100.0
    selected["high_pct"] = pd.to_numeric(selected["interval_high"], errors="coerce") * 100.0

    realised = outcomes_at_or_before(outcomes, cutoff_ts)
    if not realised.empty and "prediction_id" in realised.columns:
        realised = realised.loc[
            realised["prediction_id"].isin(selected["prediction_id"])
        ].copy()
    if not realised.empty:
        realised["plot_timestamp"] = pd.to_datetime(
            realised["outcome_timestamp"], utc=True, errors="coerce"
        )
        realised["actual_pct"] = (
            pd.to_numeric(realised["actual_simple_return"], errors="coerce") * 100.0
        )
        realised = realised.loc[realised["plot_timestamp"].notna()].copy()

    last_forecast = selected.iloc[-1]
    predicted_pct = _opt_float(last_forecast.get("predicted_simple_return"))
    realised_count = 0 if realised.empty else int(len(realised))
    forecast_ids = set(selected["prediction_id"])
    realised_ids = set(realised["prediction_id"]) if not realised.empty else set()
    immature_count = max(len(forecast_ids) - len(forecast_ids & realised_ids), 0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        f"Expected return ({horizon_label})",
        _er_pct(predicted_pct, 3),
        help="Simple return implied by the stored log-return forecast: exp(x) - 1.",
    )
    m2.metric(
        "Latest forecast origin",
        _fmt_ts_short(last_forecast.get("timestamp")),
        help="The newest forecast issued at or before the queried bar.",
    )
    m3.metric(
        "Direction / P(up)",
        f"{last_forecast.get('predicted_direction') or 'N/A'} / "
        f"{_fmt_num(last_forecast.get('prob_up'), 3)}",
        help="Direction uses the configured neutral band around zero.",
    )
    m4.metric(
        "Matured outcomes shown",
        f"{realised_count:,} ({immature_count} immature)",
        help="Realised returns whose outcome timestamp is at or before the queried "
             "bar, plus forecast rows in this window still waiting for their outcome.",
    )

    st.markdown("**Latest forecast snapshot (at or before the cutoff)**")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "origin (UTC)": _fmt_ts_short(last_forecast.get("timestamp")),
                    "matures (UTC)": _fmt_ts_short(last_forecast.get("forecast_end")),
                    "expected return": _er_pct(predicted_pct, 3),
                    "80% interval": (
                        f"{_er_pct(last_forecast.get('interval_low'), 3)} - "
                        f"{_er_pct(last_forecast.get('interval_high'), 3)}"
                    ),
                    "direction": str(last_forecast.get("predicted_direction") or "N/A"),
                    "P(up)": _fmt_num(last_forecast.get("prob_up"), 3),
                    "sigma (horizon)": _er_pct(
                        last_forecast.get("forecast_uncertainty"), 3
                    ),
                    "sigma method": str(last_forecast.get("sigma_method") or "N/A"),
                    "model": model_label(model_id),
                    "experiment": experiment_used or "N/A",
                }
            ]
        ),
        hide_index=True,
        width="stretch",
        column_config={
            "80% interval": st.column_config.TextColumn(
                "80% interval", width="large"
            ),
            "origin (UTC)": st.column_config.TextColumn(
                "origin (UTC)", width="small"
            ),
            "matures (UTC)": st.column_config.TextColumn(
                "matures (UTC)", width="small"
            ),
        },
    )
    st.caption(
        "Read from the immutable ledger exactly as issued. The interval and sigma are "
        "for the full horizon: a 6h forecast is paired with a 6h log-return sigma, "
        "never a per-bar or annualised one."
    )

    # ---- chart: forecast origins and realised returns -------------------------
    layers: List[alt.Chart] = []
    band_source = selected.dropna(subset=["low_pct", "high_pct"])
    if not band_source.empty:
        layers.append(
            alt.Chart(band_source)
            .mark_area(opacity=0.16, color="#4C78A8")
            .encode(
                x=alt.X(
                    "plot_timestamp:T",
                    title=None,
                    axis=alt.Axis(format=TS_AXIS_FMT, labelOverlap="greedy"),
                ),
                y=alt.Y("low_pct:Q", title="return (%)"),
                y2=alt.Y2("high_pct:Q"),
            )
        )
    layers.append(
        alt.Chart(selected)
        .mark_line(color="#4C78A8", strokeWidth=2.0)
        .encode(
            x=alt.X("plot_timestamp:T", title=None),
            y=alt.Y("predicted_pct:Q", title="return (%)"),
            tooltip=[
                alt.Tooltip("plot_timestamp:T", title="origin", format=TS_TIP_FMT),
                alt.Tooltip("forecast_end:T", title="matures", format=TS_TIP_FMT),
                alt.Tooltip("predicted_pct:Q", title="expected %", format=".4f"),
                alt.Tooltip("predicted_direction:N", title="direction"),
                alt.Tooltip("prob_up:Q", title="P(up)", format=".3f"),
                alt.Tooltip("forecast_uncertainty:Q", title="sigma", format=".5f"),
            ],
        )
    )
    if not realised.empty:
        layers.append(
            alt.Chart(realised)
            .mark_point(
                filled=False, size=70, shape="diamond", strokeWidth=1.4, color="#E45756"
            )
            .encode(
                x=alt.X("plot_timestamp:T", title=None),
                y=alt.Y("actual_pct:Q"),
                tooltip=[
                    alt.Tooltip("plot_timestamp:T", title="realised at", format=TS_TIP_FMT),
                    alt.Tooltip("actual_pct:Q", title="actual %", format=".4f"),
                    alt.Tooltip("actual_direction:N", title="actual direction"),
                ],
            )
        )
    st.altair_chart(
        alt.layer(*layers)
        .properties(height=340)
        .resolve_scale(color="independent"),
        width="stretch",
    )
    st.caption(
        "The blue line is the **forecast issued at its origin**; the shaded band is "
        "its stored 80% interval. Red hollow diamonds are **realised** simple returns "
        "at maturity, and only when that maturity is also at or before the queried bar. "
        "A forecast whose outcome has not matured by the cutoff stays pending."
    )

    recent = selected.sort_values("plot_timestamp").tail(12).copy()
    actual_by_id = (
        realised.set_index("prediction_id")
        if not realised.empty and "prediction_id" in realised.columns
        else pd.DataFrame()
    )
    rows: List[Dict[str, Any]] = []
    for _, row in recent.iloc[::-1].iterrows():
        prediction_id = row.get("prediction_id")
        outcome = (
            actual_by_id.loc[prediction_id]
            if not actual_by_id.empty and prediction_id in actual_by_id.index
            else None
        )
        rows.append(
            {
                "origin (UTC)": _fmt_ts_short(row.get("timestamp")),
                "matures (UTC)": _fmt_ts_short(row.get("forecast_end")),
                "expected return": _er_pct(row.get("predicted_simple_return"), 3),
                "direction": str(row.get("predicted_direction") or "N/A"),
                "P(up)": _fmt_num(row.get("prob_up"), 3),
                "realised return": (
                    "pending"
                    if outcome is None
                    else _er_pct(outcome.get("actual_simple_return"), 3)
                ),
                "status": "immature" if outcome is None else "matured",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "`pending` means the outcome had not matured by the queried bar, so it is "
        "unknown at this point in time -- not zero and not the forecast."
    )
    st.download_button(
        "Download the forecasts shown (CSV)",
        data=selected.to_csv(index=False).encode("utf-8"),
        file_name=f"timeline_expected_return_{horizon_label}.csv",
        mime="text/csv",
        key="tl_er_download",
    )


def trend_reversal_overlay(
    ctx: Dict[str, Any], ohlcv: pd.DataFrame, cutoff: Any
) -> None:
    """Optional ledger-backed Trend Reversal layer for the Timeline page.

    Off by default and read-only. A forecast is drawn only when its **origin** is
    at or before the queried bar; an outcome is drawn only when its **outcome
    timestamp** is also at or before that bar. Nothing is refitted here.
    """
    from src.trend_reversal.config import settings_are_enabled

    st.divider()
    st.subheader("Trend Reversal overlay")
    enabled = st.checkbox(
        "Enable reversal overlay",
        value=False,
        key="tl_trev_overlay_enabled",
        help="Plots persisted confirmation-only reversal probabilities. Origins and "
             "outcome timestamps are checked separately against the queried bar.",
    )
    if not enabled:
        st.caption(
            "Off by default. Enable it to inspect the reversal probability issued at or "
            "before the queried bar and outcomes only once their horizon had matured."
        )
        return
    settings = trend_reversal_settings()
    if not settings_are_enabled(settings):
        st.info("Trend reversal is disabled in `config/default.yaml`; the overlay is empty.")
        return
    bundle = trend_reversal_frames()
    predictions = bundle.get("predictions", pd.DataFrame())
    if predictions is None or predictions.empty:
        st.info("No reversal ledger exists yet, so there is nothing to overlay.")
        return
    query = pd.Timestamp(cutoff)
    if query.tzinfo is None:
        query = query.tz_localize("UTC")
    else:
        query = query.tz_convert("UTC")
    causal = predictions.loc[
        pd.to_datetime(predictions["timestamp"], utc=True, errors="coerce") <= query
    ].copy()
    if causal.empty:
        st.info("No reversal forecast origin had occurred by this bar.")
        return
    models = _trev_model_choices(causal)
    model = models[0] if models else None
    horizon_label = settings.primary_horizon
    selected = causal.loc[
        (causal["model"].astype(str) == str(model))
        & (causal["horizon_label"].astype(str) == horizon_label)
    ].sort_values("timestamp")
    if selected.empty:
        st.info(f"No {horizon_label} reversal forecasts at or before this bar.")
        return
    selected["plot_timestamp"] = pd.to_datetime(selected["timestamp"], utc=True)
    selected["prob"] = pd.to_numeric(selected["prob_reversal"], errors="coerce")

    outcomes = bundle.get("outcomes", pd.DataFrame())
    matured = pd.DataFrame()
    if outcomes is not None and not outcomes.empty:
        outcomes = outcomes.copy()
        outcomes["outcome_timestamp"] = pd.to_datetime(
            outcomes["outcome_timestamp"], utc=True, errors="coerce"
        )
        matured = outcomes.loc[
            (outcomes["outcome_timestamp"] <= query)
            & outcomes["matured"].fillna(False).astype(bool)
        ].merge(
            selected[["prediction_id", "prob", "plot_timestamp"]],
            on="prediction_id",
            how="inner",
        )

    layers: List[alt.Chart] = []
    plot = selected.dropna(subset=["prob"]).tail(400)
    if not plot.empty:
        layers.append(
            alt.Chart(plot)
            .mark_line(color="#4C78A8", strokeWidth=2.0)
            .encode(
                x=alt.X("plot_timestamp:T", title=None),
                y=alt.Y("prob:Q", title="P(confirmed reversal)", scale=alt.Scale(domain=[0, 1])),
                tooltip=[
                    alt.Tooltip("plot_timestamp:T", title="origin", format=TS_TIP_FMT),
                    alt.Tooltip("forecast_end:T", title="matures", format=TS_TIP_FMT),
                    alt.Tooltip("prob:Q", title="P(reversal)", format=".3f"),
                    alt.Tooltip("trend:N", title="trend"),
                    alt.Tooltip("stage:N", title="stage"),
                ],
            )
        )
    if not matured.empty:
        matured = matured.dropna(subset=["prob"])
        if not matured.empty:
            layers.append(
                alt.Chart(matured)
                .mark_point(filled=False, size=80, shape="diamond", color="#E45756")
                .encode(
                    x=alt.X("plot_timestamp:T", title=None),
                    y=alt.Y("prob:Q", title=None),
                    tooltip=[
                        alt.Tooltip("outcome_timestamp:T", title="matured", format=TS_TIP_FMT),
                        alt.Tooltip("prob:Q", title="P(reversal)", format=".3f"),
                        alt.Tooltip("actual_outcome:N", title="actual"),
                    ],
                )
            )
    if layers:
        st.altair_chart(
            alt.layer(*layers).properties(height=320).resolve_scale(color="independent"),
            width="stretch",
        )

    status_by_id = (
        matured.set_index("prediction_id") if not matured.empty else pd.DataFrame()
    )
    rows: List[Dict[str, Any]] = []
    for _, row in selected.sort_values("plot_timestamp").tail(12).iloc[::-1].iterrows():
        status = (
            "matured"
            if status_by_id is not None
            and not status_by_id.empty
            and row.get("prediction_id") in status_by_id.index
            else "pending"
        )
        rows.append(
            {
                "origin (UTC)": _fmt_ts_short(row.get("timestamp")),
                "matures (UTC)": _fmt_ts_short(row.get("forecast_end")),
                "trend": str(row.get("trend")),
                "expected direction": str(row.get("expected_direction")),
                "P(reversal)": _trev_pct(row.get("prob_reversal"), 2),
                "risk": str(row.get("risk_class")),
                "status": status,
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "`pending` means the outcome timestamp had not yet been reached at this bar; "
        "it is unknown, not zero. Reversal points are structural events only, and this "
        "overlay never changes a stored forecast."
    )
    st.download_button(
        "Download the reversal forecasts shown (CSV)",
        data=selected.to_csv(index=False).encode("utf-8"),
        file_name=f"timeline_trend_reversal_{horizon_label}.csv",
        mime="text/csv",
        key="tl_trev_download",
    )


def page_timeline(ctx: Dict[str, Any]) -> None:
    st.header("Timeline: regime at a point in time")
    st.caption(
        "Enter any date and time to see the regime the detector reported at that bar. "
        "The reading is causal: candles after the requested time are discarded before "
        "anything is computed, so this is not a look-ahead."
    )

    # Event frames are populated deeper in the page only when the detectors can run at
    # the queried bar.  They are initialised here so the optional volatility overlay can
    # always be called, even when that section reports an error or no event.
    cus_events = pd.DataFrame()
    boc_events = pd.DataFrame()
    pelt_events_df = pd.DataFrame()

    n_history = st.sidebar.select_slider(
        "Timeline history (candles)", options=[2000, 5000, 10000, 20000, 40000],
        value=10000,
    )
    include_smoothed = st.sidebar.checkbox(
        "Include smoothed (research-only)", value=False,
        help="Smoothed posteriors use bars after the requested time. Shown for "
             "comparison only and never used as a signal.",
    )

    # ---- detector session controls (sidebar, session-only) -------------------
    # These override what the detectors read *for this visit only*. They are never written
    # back to config/default.yaml; the save button below stores them in the artifact
    # directory instead. Defaults are the config's own values, so the page reports the
    # configured model until a preset is deliberately chosen.
    from src.change_detection.analysis import CUSUM_PRESETS, resolve_cusum_preset

    cd_cfg_s = ctx["cfg"].get("change_detection") or {}
    cusum_cfg_s = dict(cd_cfg_s.get("cusum") or {})
    bocpd_cfg_s = dict(cd_cfg_s.get("bocpd") or {})
    config_cusum = {
        "k": float(cusum_cfg_s.get("k", 1.25)),
        "h": float(cusum_cfg_s.get("h", 5.0)),
        "cooldown_bars": int(cusum_cfg_s.get("cooldown_bars", 12)),
        "reset_factor": float(cusum_cfg_s.get("reset_factor") or 0.0),
    }
    st.sidebar.subheader("Change detectors (session)")
    preset_label = st.sidebar.selectbox(
        "CUSUM preset",
        ["CUSTOM (from config)", "STRICT", "MEDIUM", "SENSITIVE"],
        index=0,
        help="STRICT/MEDIUM/SENSITIVE are fixed sensitivity ladders (strictest first; "
             "each trades false alarms for detection delay). CUSTOM starts from the "
             "config's own values, adjustable below.",
    )
    preset_key = preset_label.split(" ")[0]
    if preset_key == "CUSTOM":
        cusum_values = dict(config_cusum)
        with st.sidebar.expander("CUSUM (custom)", expanded=True):
            cusum_values["h"] = float(
                st.slider("h (decision threshold)", 1.0, 10.0, cusum_values["h"], 0.25)
            )
            cusum_values["k"] = float(
                st.slider("k (slack)", 0.1, 3.0, cusum_values["k"], 0.05)
            )
            cusum_values["cooldown_bars"] = int(
                st.slider("Cooldown (bars)", 0, 24, cusum_values["cooldown_bars"], 1)
            )
            cusum_values["reset_factor"] = float(
                st.slider("Reset factor (fraction of h kept)", 0.0, 1.0,
                          cusum_values["reset_factor"], 0.1)
            )
    else:
        cusum_values = dict(CUSUM_PRESETS[preset_key])
    bocpd_thr_ui = st.sidebar.slider(
        "BOCPD P(change) threshold",
        min_value=0.01, max_value=0.20,
        value=float(np.clip(round(float(bocpd_cfg_s.get("change_threshold", 0.05)), 2),
                            0.01, 0.20)),
        step=0.01,
        help="Posterior probability of change needed to alarm. Lower = more sensitive, "
             "more false alarms. The config default is 0.05; the range stops at 0.20 "
             "because beyond it the detector stops firing on real shifts.",
    )
    match_ui = st.sidebar.slider(
        "CUSUM ↔ BOCPD matching window (bars)",
        min_value=1, max_value=64,
        value=int((cd_cfg_s.get("engine") or {}).get("agreement_window_bars", 8)),
        step=1,
        help="Two alarms this close together are one event when classifying them as "
             "confirmed by both. 8 bars = 2 h at 15-minute candles.",
    )
    pelt_cfg_s = dict(cd_cfg_s.get("pelt") or {})
    pelt_cost_s = st.sidebar.selectbox(
        "PELT cost model", ["l2", "l1", "rbf"],
        index=["l2", "l1", "rbf"].index(str(pelt_cfg_s.get("cost_model", "l2"))),
        help="l2 is the classic mean-shift metric; l1 is robust to outliers; rbf is "
             "nonlinear and can see distributional changes a mean test would miss.",
    )
    pelt_penalty_s = float(st.sidebar.slider(
        "PELT penalty", 1.0, 500.0,
        float(pelt_cfg_s.get("penalty", 20.0)), 1.0,
        help="Cost of adding a segment, in the units of the chosen input. Higher = fewer "
             "breakpoints. Meaningful relative to the input's scale, so it is recorded "
             "with every event.",
    ))
    pelt_min_size_s = int(st.sidebar.slider(
        "PELT min_size (bars)", 12, 2000,
        int(pelt_cfg_s.get("min_size", 96)), 12,
        help="Smallest allowed segment. Guards against implausibly short runs.",
    ))
    pelt_window_s = int(st.sidebar.slider(
        "PELT trailing window (bars)", 192, 8192,
        int(pelt_cfg_s.get("window_length", 768)), 96,
        help="How many bars back the causal walk looks at each evaluation.",
    ))
    pelt_eval_freq_s = int(st.sidebar.slider(
        "PELT evaluate every N bars", 12, 1536,
        int(pelt_cfg_s.get("eval_frequency", 48)), 12,
        help="How often the causal walk runs a fresh segmentation.",
    ))

    ohlcv = data_tail(ctx, n=n_history)
    if ohlcv is None or ohlcv.empty:
        st.warning(
            "No usable OHLCV data, so there is no timeline to query. "
            "Upload a CSV/Parquet file in the sidebar, or fix the data path."
        )
        return

    series = filter_series(ctx["model_path"], ohlcv, include_smoothed)
    if series is None or series.empty:
        st.error(
            "Could not build a regime timeline from this model and data. "
            "The model needs enough history for feature warm-up; try a longer "
            "history or a different file."
        )
        return

    # ---- the query control ---------------------------------------------------
    lo = ohlcv.index[0].to_pydatetime()
    hi = ohlcv.index[-1].to_pydatetime()
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        stamp = st.datetime_input(
            "Date and time (UTC)", value=hi, min_value=lo, max_value=hi,
            step=pd.Timedelta(minutes=15),
        )
    with c2:
        st.metric("First bar", fmt_ts(lo, with_tz=False))
    with c3:
        st.metric("Last bar", fmt_ts(hi, with_tz=False))

    st.caption(
        "Quick picks: "
        + " | ".join(
            f"[{label}](?t={_as_epoch(ohlcv.index[-1] - pd.Timedelta(**delta))})"
            for label, delta in (
                ("-1h", {"hours": 1}), ("-6h", {"hours": 6}),
                ("-24h", {"hours": 24}), ("-7d", {"days": 7}),
            )
        )
    )

    requested = _resolve_query_time(stamp)
    if requested is None:
        return

    try:
        detector = get_detector(ctx["model_path"], ctx["data_path"])
        payload = detector.regime_at(
            ohlcv, requested, include_smoothed=include_smoothed
        )
    except ValueError as exc:
        st.warning(str(exc))
        return
    except Exception as exc:  # pragma: no cover - defensive
        st.error(f"Point-in-time lookup failed: {exc}")
        return

    # ---- the answer ----------------------------------------------------------
    resolved = pd.Timestamp(payload["timestamp"])
    if not payload["exact_bar"]:
        st.info(
            f"You asked for {fmt_ts(requested)}, which is not a candle. Showing the "
            f"most recent bar that had closed by then: {fmt_ts(resolved)} "
            f"({payload['offset_minutes']:.0f} min earlier)."
        )
    if payload.get("preceded_by_gap"):
        st.warning(
            "The bar before this one is missing from the data, so this reading sits "
            "next to a gap in the series."
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Regime", str(payload["regime"]))
    m2.metric("QuantNet key", str(payload["regime_key"]))
    m3.metric("Posterior", f"{float(payload['regime_probability']):.2%}")
    m4.metric("Close", "-" if payload.get("price") is None else f"{payload['price']:,.2f}")

    st.caption(
        f"bar = {fmt_ts(resolved)} | posterior_type = {payload['posterior_type']} | "
        f"state = {payload['regime_state']} | bars filtered = {payload['n_bars_filtered']:,} | "
        f"runner-up = {payload.get('second_most_likely')} "
        f"({float(payload.get('second_most_likely_probability') or 0.0):.2%})"
    )
    if payload.get("ambiguous"):
        st.warning(
            f"Low separation between the top two regimes "
            f"(gap {float(payload['confidence_gap']):.2%}). Treat this bar as a transition."
        )

    # ---- what the change detectors think at that bar --------------------------
    # The regime above is one detector's answer. The CUSUM and BOCPD are two more, and they
    # are asked the same point-in-time question: with only the candles up to this bar, is a
    # change happening? Answering them here rather than sending the reader to another page is
    # what makes them comparable -- both readings are cut at the same timestamp.
    st.subheader("Change detectors at that bar")
    st.caption(
        "Cut to the same timestamp as the regime above: candles after "
        f"{fmt_ts(resolved, with_tz=False)} UTC are discarded before either statistic is "
        "computed, so neither has seen the future. These are independent tests of the same "
        "question, and a change is only *confirmed* when both agree. | session: "
        f"CUSUM preset {preset_key}, h = {cusum_values['h']:g}, k = {cusum_values['k']:g}, "
        f"cooldown = {cusum_values['cooldown_bars']}, "
        f"BOCPD threshold = {bocpd_thr_ui:.2f}, "
        f"matching window = {match_ui} bars (session-only; config/default.yaml untouched)."
    )
    # Position must come from the OHLCV index, not the regime `series`: `detect()` returns a
    # filtered window covering only the tail of the frame, so a position derived from it
    # would slice the candles at the wrong bar (observed as "Only 320 candles precede" for a
    # timestamp ~8,500 bars in).
    pos = int(ohlcv.index.searchsorted(resolved, side="right")) - 1
    if pos < 0:
        pos = 0
    cd_read = change_detectors_at(
        ctx, ohlcv, pos, resolved,
        cusum_values=cusum_values,
        bocpd_threshold=bocpd_thr_ui,
        matching_window=match_ui,
    )
    pelt_read = pelt_at_timeline(
        ohlcv, pos,
        cost_model=pelt_cost_s,
        penalty=pelt_penalty_s,
        min_size=pelt_min_size_s,
        window_length=pelt_window_s,
        eval_frequency=pelt_eval_freq_s,
        feature=str(cd_cfg_s.get("input_name") or "log_return_1"),
    )
    if cd_read.get("error"):
        if cd_read["error"] == "too_little_history":
            st.warning(
                f"Only {cd_read['bars_before']:,} candles precede that timestamp, which is "
                "less than the feature warm-up plus the 256-bar prior prefix. The detectors "
                "cannot produce a reading that early -- go later in the series."
            )
        else:
            st.warning(f"Could not read the change detectors at that bar: {cd_read['error']}")
    else:
        # Third column first, then the two verdicts, so the eye reads "two tests, one result"
        # rather than two results and an unrelated number.
        cd1, cd2, cd3 = st.columns(3)
        cd1.metric(
            "CUSUM", "CHANGE" if cd_read["cusum_fire"] else "clear",
            help=f"score {cd_read['cusum_score']:.2f} against h = {cd_read['cusum_h']:g}",
        )
        cd2.metric(
            "BOCPD", "CHANGE" if cd_read["bocpd_fire"] else "clear",
            help=f"P(change) {cd_read['bocpd_prob']:.3f} against "
                 f"{cd_read['bocpd_threshold']:.2f}",
        )
        cd3.metric("Joint status", cd_read["status_label"].replace("_", " "))

        if not pelt_read.get("error"):
            st.markdown("**PELT (causal walk)**")
            st.caption(
                "PELT is a batch method, not an incremental one. The causal walk re-segments a "
                "trailing window every "
                f"{pelt_eval_freq_s} bars; the reading below is the walk's state at the queried "
                "bar. Breakpoints near the window's start depend on bars after them, so they "
                "are retrospective within the window -- not real-time alerts."
            )
            p1, p2, p3, p4 = st.columns(4)
            if pelt_read["n_events"]:
                last_ev = pelt_read["events"].iloc[-1]
                p1.metric(
                    "PELT events", f"{pelt_read['n_events']}",
                    help=f"last at bar {int(last_ev['latest_estimated_index']) + pelt_read['warmup_bars']:,} "
                         f"({last_ev['status']})",
                )
            else:
                p1.metric("PELT events", "0")
            if pelt_read["live_candidate_index"] is not None:
                p2.metric(
                    "Live candidate",
                    f"bar {pelt_read['live_candidate_index'] + pelt_read['warmup_bars']:,}",
                    help=(
                        f"estimated breakpoint at {fmt_ts(pelt_read['live_candidate_timestamp'], with_tz=False)} UTC; "
                        f"detection delay {pelt_read['detection_delay_bars']} bars"
                        if pelt_read["detection_delay_bars"] is not None
                        else f"estimated breakpoint at {fmt_ts(pelt_read['live_candidate_timestamp'], with_tz=False)} UTC"
                    ),
                )
            else:
                p2.metric("Live candidate", "none")
            p3.metric("Evaluations", f"{pelt_read['n_evaluations']:,}")
            p4.metric("Runtime", f"{pelt_read['runtime_ms']:,.0f} ms")

            with st.expander("PELT events in this prefix"):
                ev = pelt_read["events"].copy()
                if len(ev):
                    ev["bar_index"] = ev["latest_estimated_index"] + pelt_read["warmup_bars"]
                    ev["timestamp"] = ev["latest_estimated_timestamp"]
                    ev = ev[["bar_index", "timestamp", "status", "streak",
                             "detection_delay_bars", "cost_model", "penalty", "min_size"]]
                    st.dataframe(ev, hide_index=True, width="stretch")
                else:
                    st.info("No PELT events in this prefix.")
        elif pelt_read["error"] == "too_little_history":
            pass
        else:
            st.warning(f"PELT could not run at that bar: {pelt_read['error']}")

        if cd_read["cusum_fire"] != cd_read["bocpd_fire"]:
            which = "CUSUM" if cd_read["cusum_fire"] else "BOCPD"
            st.warning(
                f"**The two detectors disagree at this bar.** {which} says a change is "
                "happening and the other does not, so the joint status stays "
                f"`{cd_read['status_label'].replace('_', ' ')}`. A single detector insisting "
                "is not a change -- this is the same state the Change detection page counts "
                "as *provisional*."
            )

        st.write(
            f"- **CUSUM** score **{cd_read['cusum_score']:.2f}** vs h = "
            f"{cd_read['cusum_h']:g} | positive accumulator "
            f"**{cd_read['cusum_positive']:.3f}**, negative "
            f"**{cd_read['cusum_negative']:.3f}** (the larger is what is tested)\n"
            f"- **BOCPD** P(change) **{cd_read['bocpd_prob']:.3f}** vs "
            f"{cd_read['bocpd_threshold']:g} | expected run length "
            f"**{cd_read['bocpd_run_length']:.0f}** bars\n"
            f"- **Input** `{cd_read['input_name']}` = "
            f"**{cd_read['input_value']:+.6f}** | **Direction** "
            f"{cd_read['direction'].replace('_', ' ')}"
        )

        confirmed_before = cd_read["confirmed_before"]
        if confirmed_before is not None:
            lag = (resolved - confirmed_before["timestamp"])
            bars_before = int(
                lag / pd.Timedelta(minutes=15)
            ) if resolved > confirmed_before["timestamp"] else 0
            st.write(
                f"- **Most recent confirmed change at or before this bar:** "
                f"{fmt_ts(confirmed_before['timestamp'], with_tz=False)} UTC, "
                f"{bars_before:,} bars earlier, direction "
                f"{str(confirmed_before.get('direction', 'none')).replace('_', ' ')}"
            )
        else:
            st.write(
                "- **Most recent confirmed change at or before this bar:** none in "
                f"{cd_read['bars_scored']:,} scored bars."
            )
        upcoming = cd_read["confirmed_after"]
        if len(upcoming):
            st.info(
                f"**{len(upcoming):,} confirmed change(s) happen after this bar**, the "
                f"first at {fmt_ts(upcoming['timestamp'].iloc[0], with_tz=False)} UTC. "
                "That is future information -- the readings above are correct for what was "
                "knowable at the requested time, so do not let this line leak into any "
                "judgement of them."
            )
        st.caption(
            f"bars scored = {cd_read['bars_scored']:,} | warm-up = "
            f"{cd_read['warmup_bars']} bars | confirmed in this prefix = "
            f"{cd_read['total_confirmed']:,}. NOT MEASURED - this project has no trading "
            "layer."
        )

    # ---- the duration models asked the same point-in-time question ----------
    # HMM above, CUSUM/BOCPD beside it, and the persistence models here: five views
    # of one bar, all cut at the same timestamp. The fit uses only bars up to the
    # queried bar, so this is a forecast the live system could have made. This section
    # runs even when the change detectors could not: the NH covariates degrade to the
    # base set with a note instead of taking the reading down with them.
    st.subheader("Duration models at that bar")
    st.caption(
        "P(still in this regime) k bars ahead, from the HSMM duration law and the "
        "non-homogeneous variant, fitted on the trailing training window ending at "
        "this bar. The naive column is the train-window base rate: how often the "
        "regime actually persisted over the same window. All values are causal."
    )
    hsmm_block_s = ctx["cfg"].get("hsmm") or {}
    dur_dist_s = str(hsmm_block_s.get("duration_distribution") or "negative_binomial")
    max_dur_s = int(hsmm_block_s.get("max_duration_bars") or 288)
    horizons_s = tuple(
        int(h) for h in (hsmm_block_s.get("horizons") or [1, 4, 8, 12, 24, 48, 96])
    )
    train_s = 2000  # the persistence page's default window; one fit, not a walk
    engine_s = dict(cd_cfg_s.get("engine") or {})
    config_center_s = (
        ((cd_cfg_s.get("input_overrides") or {}).get("realized_vol") or {}).get("cusum")
        or {}
    ).get("center_window")
    cd_args_s = (
        str(cd_cfg_s.get("input_name") or "log_return_1"),
        int(engine_s.get("agreement_window_bars", 8)),
        int(engine_s.get("min_separation_bars", 12)),
        int(engine_s.get("hmm_transition_tolerance_bars", 4)),
        int(cd_cfg_s.get("vol_window") or 96),
        float(cusum_values["h"]),
        float(cusum_values["k"]),
        int(cusum_values["cooldown_bars"]),
        float(bocpd_thr_ui),
        float((cd_cfg_s.get("bocpd") or {}).get("expected_run_length") or 100.0),
        bool(engine_s.get("require_direction_agreement", True)),
        float(config_center_s) if config_center_s else None,
        cd_cfg_s,
    )
    pers = timeline_persistence_at(
        ohlcv, ctx["model_path"], pos + 1,
        dur_dist_s, max_dur_s, horizons_s, train_s, cd_args_s,
    )
    if pers.get("error"):
        st.warning(f"Could not fit the duration models at that bar: {pers['error']}")
    else:
        rem_h = pers["remaining"]
        rem_nh = pers.get("remaining_nh") or {}
        next_h = pers["next_regimes"]
        next_nh = pers.get("next_regimes_nh") or {}

        # Latest reading: the header numbers the persistence page prints for its newest
        # bar, reported here at the queried bar.
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Current regime", str(pers["regime"]))
        c2.metric("Regime age", f"{pers['age']:,} bars")
        c3.metric(
            "E[remaining]",
            f"{float(rem_h['hsmm_expected_remaining_bars']):.1f} bars",
            help="HSMM expected remaining duration of the current regime run.",
        )
        c4.metric(
            "Median remaining",
            f"{float(rem_h['hsmm_median_remaining_bars']):.1f} bars",
        )
        c5, c6, c7, c8 = st.columns(4)
        c5.metric("HMM confidence", f"{pers['hmm_confidence']:.1%}")
        surv_6h = pers["hsmm"].get("24")
        if surv_6h is not None and np.isfinite(surv_6h):
            c6.metric("P(survive 6h)", f"{float(surv_6h):.1%}")
        end_24h = pers["hsmm"].get("96")
        if end_24h is not None and np.isfinite(end_24h):
            c7.metric("P(end within 24h)", f"{1.0 - float(end_24h):.1%}")
        c8.metric("Bars fitted", f"{pers['model_at_bar']['fitted_bars']:,}")

        # Survival probabilities by horizon, with hour labels and the end-within-horizon
        # probability, mirroring the persistence page's survival table.
        st.subheader("Probability the current regime survives")
        rows = []
        for k in pers["horizons"]:
            label = f"{k} bars" + (
                f" ({PERSISTENCE_END_BEFORE[k]})" if k in PERSISTENCE_END_BEFORE else ""
            )
            hsmm_v = float(pers["hsmm"][str(k)]) if str(k) in pers["hsmm"] else None
            row: Dict[str, Any] = {
                "horizon": label,
                "HSMM": hsmm_v,
                pers["nh_variant"]: float(pers["nhsmm"].get(str(k), np.nan)),
                "naive train base rate": float(pers["naive"].get(str(k), np.nan)),
                "HMM confidence (proxy)": float(pers["hmm_confidence"]),
            }
            if k in PERSISTENCE_END_BEFORE and hsmm_v is not None:
                row["P(end within horizon) - HSMM"] = 1.0 - hsmm_v
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(
            "Survival probabilities are conditional on the regime having already lasted "
            "as long as it has at this bar: older regimes are expected to end sooner."
        )

        # Survival curve: how the HSMM's read decays with the horizon, with the HMM's own
        # confidence as a flat reference line.
        chart_rows: list = []
        for k in pers["horizons"]:
            for model_name, d in (
                ("HSMM", pers["hsmm"]),
                (pers["nh_variant"], pers["nhsmm"]),
                ("naive train base rate", pers["naive"]),
            ):
                v = d.get(str(k))
                if v is not None and np.isfinite(v):
                    chart_rows.append(
                        {"horizon (bars)": int(k), "model": model_name,
                         "P(still in regime)": float(v)}
                    )
            chart_rows.append(
                {"horizon (bars)": int(k), "model": "HMM confidence",
                 "P(still in regime)": float(pers["hmm_confidence"])}
            )
        surv_chart = None
        if chart_rows:
            chart_df = pd.DataFrame(chart_rows)
            surv_chart = (
                alt.Chart(chart_df)
                .mark_line(point=True)
                .encode(
                    x=alt.X("horizon (bars):Q", title="Horizon (bars)"),
                    y=alt.Y(
                        "P(still in regime):Q",
                        title="P(still in regime)",
                        scale=alt.Scale(domain=[0.0, 1.0]),
                    ),
                    color=alt.Color("model:N", title="Model"),
                    tooltip=[
                        "model",
                        "horizon (bars)",
                        alt.Tooltip("P(still in regime):Q", format=".3f"),
                    ],
                )
                .properties(height=300)
            )
            st.altair_chart(surv_chart, width="stretch")

        left, right = st.columns(2)
        with left:
            st.subheader("Expected remaining duration")
            rem_rows = [{
                "model": "HSMM",
                "expected bars": float(rem_h.get("hsmm_expected_remaining_bars", np.nan)),
                "median bars": float(rem_h.get("hsmm_median_remaining_bars", np.nan)),
            }]
            if rem_nh:
                rem_rows.append({
                    "model": pers["nh_variant"],
                    "expected bars": float(rem_nh.get("nhsmm_expected_remaining_bars", np.nan)),
                    "median bars": float(rem_nh.get("nhsmm_median_remaining_bars", np.nan)),
                })
            st.dataframe(pd.DataFrame(rem_rows), hide_index=True, width="stretch")

        with right:
            st.subheader("Next-regime probabilities")
            nxt_rows = []
            for state in PERSISTENCE_STATES:
                row: Dict[str, Any] = {"next regime": state}
                if next_h:
                    row["HSMM"] = float(next_h.get(f"hsmm_next_{state.lower()}_prob", np.nan))
                if next_nh:
                    row[pers["nh_variant"]] = float(
                        next_nh.get(f"nhsmm_next_{state.lower()}_prob", np.nan)
                    )
                nxt_rows.append(row)
            st.dataframe(pd.DataFrame(nxt_rows), hide_index=True, width="stretch")

        st.caption(
            f"duration law = {pers['model_at_bar']['duration_distribution']} "
            f"(max {pers['model_at_bar']['max_duration_bars']} bars) | fitted on the "
            f"last {pers['model_at_bar']['fitted_bars']:,} bars of the prefix | "
            f"NH variant = {pers['nh_variant']}"
            + (f" | {pers['cpd_note']}" if pers["cpd_note"] else "")
        )

        with st.expander("Per-detector inputs at this bar"):
            inputs_now = pers["inputs_at_bar"]
            det_rows = [{
                "detector": "HMM",
                "reads": "filtered regime posterior over this prefix",
                "value at bar": (
                    f"{inputs_now['regime']} ({pers['hmm_confidence']:.1%} confidence)"
                ),
            }]
            if not cd_read.get("error"):
                det_rows += [
                    {
                        "detector": "CUSUM",
                        "reads": (
                            f"input `{cd_read['input_name']}` "
                            f"(session h = {cd_read['cusum_h']:g}, "
                            f"k = {cd_read['cusum_k']:g})"
                        ),
                        "value at bar": f"{cd_read['input_value']:+.6f}",
                    },
                    {
                        "detector": "BOCPD",
                        "reads": (
                            f"input `{cd_read['input_name']}` "
                            f"(threshold {cd_read['bocpd_threshold']:.2f})"
                        ),
                        "value at bar": f"{cd_read['input_value']:+.6f}",
                    },
                ]
            if not pelt_read.get("error"):
                det_rows.append({
                    "detector": "PELT",
                    "reads": (
                        f"input `{cd_cfg_s.get('input_name') or 'log_return_1'}` "
                        f"(cost {pelt_cost_s}, penalty {pelt_penalty_s:g}, "
                        f"min_size {pelt_min_size_s})"
                    ),
                    "value at bar": (
                        f"{pelt_read['n_events']} events, "
                        f"{pelt_read['n_evaluations']} evaluations"
                    ),
                })
            det_rows += [
                {
                    "detector": "HSMM",
                    "reads": (
                        "regime sequence only "
                        f"(age {inputs_now['regime_age_bars']:,} bars, "
                        f"{dur_dist_s} durations)"
                    ),
                    "value at bar": inputs_now["regime"],
                },
                {
                    "detector": pers["nh_variant"],
                    "reads": (
                        "core covariates (return, vol, momentum, trend, HMM "
                        "confidence, regime age)"
                        + (
                            " + CUSUM/BOCPD scores"
                            if pers["nh_variant"].endswith("+both")
                            else ""
                        )
                    ),
                    "value at bar": ", ".join(
                        f"{name} {inputs_now[name]:+.4f}"
                        for name in ("standardized_return", "realized_vol",
                                     "momentum", "trend_strength")
                        if name in inputs_now
                    ),
                },
            ]
            st.dataframe(pd.DataFrame(det_rows), hide_index=True, width="stretch")

    if cd_read.get("error"):
        st.caption(
            "The change detectors produced no reading at this bar, so this prefix has "
            "no events to compare."
        )
    else:
        # ---- every change event in this prefix, compared ---------------------
        # One workspace for the whole truncated prefix: events extracted, paired within
        # the matching window, classified, summarised on cards, filtered, downloadable,
        # and saveable as five artifact files -- without ever touching config/default.yaml.
        st.subheader("Change events in this prefix")
        st.caption(
            "CUSUM and BOCPD alarms over the same truncated prefix, debounced into "
            "events and paired within the session matching window. "
            "CONFIRMED_BY_BOTH = paired and corroborated; NEAR_MATCH = paired but the "
            "direction is indeterminate; *_ONLY = unpaired; NO_MATCH = the bar carried "
            "no event. Bars scored only, so warm-up bars are not counted as silence."
        )
        from src.change_detection.analysis import (
            CLASSIFICATION_LABELS,
            MARKER_SHAPES,
            classify_timeline,
            extract_events,
            match_events,
            summary_cards,
            write_timeline_artifacts,
        )

        min_sep_s = int(engine_s.get("min_separation_bars", 12))
        scored_s = cd_read["scored"]
        cus_events = extract_events(
            scored_s, detector="cusum", min_separation_bars=min_sep_s
        )
        boc_events = extract_events(
            scored_s, detector="bocpd", min_separation_bars=min_sep_s
        )
        comparison = match_events(
            cus_events, boc_events,
            window_bars=int(cd_read["agreement_window"]),
            require_direction_agreement=bool(
                engine_s.get("require_direction_agreement", True)
            ),
        )
        cards = summary_cards(cus_events, boc_events, comparison)

        r1 = st.columns(4)
        r1[0].metric("CUSUM events", int(cards["cusum_events"]))
        r1[1].metric("BOCPD events", int(cards["bocpd_events"]))
        r1[2].metric("Confirmed by both", int(cards["confirmed_by_both"]))
        r1[3].metric(
            "Agreement rate",
            f"{float(cards['agreement_rate']):.1%}",
            help="confirmed / max(CUSUM events, BOCPD events). 0 when neither fired: "
                 "agreement about nothing is not agreement.",
        )
        r2 = st.columns(4)
        r2[0].metric("CUSUM only", int(cards["cusum_only"]))
        r2[1].metric("BOCPD only", int(cards["bocpd_only"]))
        r2[2].metric("Near match", int(cards["near_match"]))
        med_diff = float(cards["median_detection_diff_bars"])
        r2[3].metric(
            "Median detection diff",
            "—" if not np.isfinite(med_diff) else f"{med_diff:.1f} bars",
        )

        f1, f2 = st.columns(2)
        with f1:
            class_filter = st.multiselect(
                "Classification",
                list(CLASSIFICATION_LABELS),
                default=list(CLASSIFICATION_LABELS),
                key="tl_class_filter",
            )
        with f2:
            dir_options = (
                sorted({str(d) for d in comparison["direction"].dropna().unique()})
                if len(comparison)
                else ["none"]
            )
            dir_filter = st.multiselect(
                "Direction", dir_options, default=dir_options, key="tl_dir_filter"
            )
        if len(comparison):
            filtered = comparison[
                comparison["classification"].isin(class_filter)
                & comparison["direction"].isin(dir_filter)
            ].copy()
        else:
            filtered = comparison

        # Exhaustive bar labels: the five classifications partition every scored bar.
        bar_labels = classify_timeline(
            scored_s.index, comparison,
            event_bars={
                "CUSUM": cus_events["bar_index"].astype(int).tolist(),
                "BOCPD": boc_events["bar_index"].astype(int).tolist(),
            },
        )
        coverage = " | ".join(
            f"{label} {int(count):,}"
            for label, count in bar_labels.value_counts().items()
        )
        st.caption(f"bar coverage over {len(bar_labels):,} scored bars: {coverage}")

        def _fmt_ts_cols(frame: pd.DataFrame) -> pd.DataFrame:
            out = frame.copy()
            for col in ("anchor", "cusum_timestamp", "bocpd_timestamp"):
                if col in out.columns:
                    out[col] = pd.to_datetime(out[col], errors="coerce").dt.strftime(
                        TS_TIP_FMT
                    )
            for col in ("lag_bars", "cusum_score", "bocpd_probability"):
                if col in out.columns:
                    out[col] = pd.to_numeric(out[col], errors="coerce").round(4)
            return out

        def _csv_bytes(frame: pd.DataFrame) -> bytes:
            return frame.to_csv(index=False).encode("utf-8")

        tab_cmp, tab_cus, tab_boc, tab_pelt = st.tabs(
            ["Comparison", "CUSUM events", "BOCPD events", "PELT events"]
        )
        with tab_cmp:
            st.dataframe(_fmt_ts_cols(filtered), hide_index=True, width="stretch")
            st.download_button(
                "Download comparison.csv",
                data=_csv_bytes(filtered),
                file_name="comparison.csv",
                mime="text/csv",
                key="tl_dl_comparison",
            )
        with tab_cus:
            st.dataframe(_fmt_ts_cols(cus_events), hide_index=True, width="stretch")
            st.download_button(
                "Download cusum_events.csv",
                data=_csv_bytes(cus_events),
                file_name="cusum_events.csv",
                mime="text/csv",
                key="tl_dl_cusum",
            )
        with tab_boc:
            st.dataframe(_fmt_ts_cols(boc_events), hide_index=True, width="stretch")
            st.download_button(
                "Download bocpd_events.csv",
                data=_csv_bytes(boc_events),
                file_name="bocpd_events.csv",
                mime="text/csv",
                key="tl_dl_bocpd",
            )
        with tab_pelt:
            if not pelt_read.get("error") and pelt_read["n_events"]:
                ev = pelt_read["events"].copy()
                ev["bar_index"] = ev["latest_estimated_index"] + pelt_read["warmup_bars"]
                ev["timestamp"] = ev["latest_estimated_timestamp"]
                ev = ev[["bar_index", "timestamp", "status", "streak",
                         "detection_delay_bars", "cost_model", "penalty", "min_size"]]
                st.dataframe(ev, hide_index=True, width="stretch")
                st.download_button(
                    "Download pelt_events.csv",
                    data=_csv_bytes(ev),
                    file_name="pelt_events.csv",
                    mime="text/csv",
                    key="tl_dl_pelt",
                )
            else:
                st.info("No PELT events in this prefix.")

        # Marker chart: one shape per source (triangle CUSUM, circle BOCPD, star HMM),
        # so the three detectors' timing can be read off a single axis.
        marks: List[Dict[str, Any]] = []
        for ev_frame, source in ((cus_events, "CUSUM"), (boc_events, "BOCPD")):
            for _, ev in ev_frame.iterrows():
                marks.append({
                    "timestamp": ev["timestamp"],
                    "source": source,
                    "detail": f"score {float(ev['score']):.3f}, "
                              f"direction {ev['direction']}",
                })
        if not pelt_read.get("error") and pelt_read["n_events"]:
            for _, ev in pelt_read["events"].iterrows():
                marks.append({
                    "timestamp": ev["latest_estimated_timestamp"],
                    "source": "PELT",
                    "detail": f"bar {int(ev['latest_estimated_index']) + pelt_read['warmup_bars']:,}, "
                              f"{ev['status']}",
                })
        reg_slice = series.loc[series.index <= resolved, "regime_key"].dropna()
        if len(reg_slice) > 1:
            switches = reg_slice.ne(reg_slice.shift()).to_numpy()
            for ts in reg_slice.index[switches][1:]:
                marks.append({
                    "timestamp": ts,
                    "source": "HMM",
                    "detail": "regime switch",
                })
        if marks:
            marks_df = pd.DataFrame(marks)
            marker_chart = (
                alt.Chart(marks_df)
                .mark_point(size=160, filled=True, opacity=0.9)
                .encode(
                    x=alt.X(
                        "timestamp:T", title=None,
                        axis=alt.Axis(format=TS_AXIS_FMT),
                    ),
                    shape=alt.Shape(
                        "source:N",
                        scale=alt.Scale(
                            domain=["CUSUM", "BOCPD", "PELT", "HMM"],
                            range=[
                                MARKER_SHAPES["CUSUM"],
                                MARKER_SHAPES["BOCPD"],
                                MARKER_SHAPES.get("PELT", "diamond"),
                                MARKER_SHAPES["HMM"],
                            ],
                        ),
                        legend=alt.Legend(title=None),
                    ),
                    color=alt.Color(
                        "source:N",
                        scale=alt.Scale(
                            domain=["CUSUM", "BOCPD", "PELT", "HMM"],
                            range=["#d95f02", "#1b9e77", "#e7298a", "#7570b3"],
                        ),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("timestamp:T", title="timestamp",
                                    format=TS_TIP_FMT),
                        alt.Tooltip("source:N", title="source"),
                        alt.Tooltip("detail:N", title="detail"),
                    ],
                )
                .properties(height=280, title="Event timeline (this prefix)")
            )
            st.altair_chart(marker_chart, width="stretch")
        else:
            st.caption(
                "No detector events and no regime switches in this prefix, so there is "
                "nothing to plot."
            )

        session_config = {
            "anchor": pd.Timestamp(resolved),
            "preset": preset_key,
            "cusum": {
                key: cusum_values[key]
                for key in ("k", "h", "cooldown_bars", "reset_factor")
            },
            "bocpd_change_threshold": float(bocpd_thr_ui),
            "matching_window_bars": int(cd_read["agreement_window"]),
            "min_separation_bars": min_sep_s,
            "input_name": cd_read["input_name"],
            "n_bars_prefix": int(pos + 1),
            "duration_distribution": dur_dist_s,
            "max_duration_bars": max_dur_s,
            "horizons": list(horizons_s),
            "train_window": train_s,
            "data_path": str(ctx.get("data_path") or ""),
            "model_path": str(ctx.get("model_path") or ""),
        }
        if not pelt_read.get("error"):
            session_config["pelt"] = {
                "cost_model": pelt_cost_s,
                "penalty": pelt_penalty_s,
                "min_size": pelt_min_size_s,
                "window_length": pelt_window_s,
                "eval_frequency": pelt_eval_freq_s,
                "n_events": pelt_read["n_events"],
                "n_evaluations": pelt_read["n_evaluations"],
            }
        if not pelt_read.get("error") and pelt_read["n_events"]:
            # Build the event frame outside the save button too: the volatility overlay
            # can mark PELT events without the user having to save an experiment first.
            pelt_events_df = pelt_read["events"].copy()
            pelt_events_df["bar_index"] = (
                pelt_events_df["latest_estimated_index"] + pelt_read["warmup_bars"]
            )
            pelt_events_df["timestamp"] = pelt_events_df["latest_estimated_timestamp"]
        if st.button(
            "Save workspace artifacts to experiments/", key="tl_save"
        ):
            try:
                target = write_timeline_artifacts(
                    Path("experiments"),
                    anchor=pd.Timestamp(resolved),
                    config=session_config,
                    cusum_events=cus_events,
                    bocpd_events=boc_events,
                    comparison=comparison,
                    summary=cards,
                    pelt_events=pelt_events_df,
                )
                st.success(
                    f"Saved to {target}. The session overrides went into that directory "
                    "only; config/default.yaml was not modified."
                )
            except Exception as exc:
                st.error(f"Could not save artifacts: {type(exc).__name__}: {exc}")

    # ---- context around the query ------------------------------------------
    st.subheader("Regime around that time")
    pos = int(series.index.searchsorted(resolved, side="right")) - 1
    if pos < 0:
        pos = 0
    window = st.slider("Bars of context", 48, 2000, 288, step=48)
    view = series.iloc[max(0, pos - window // 2): pos + window // 2]
    if "close" in view.columns:
        time_line_chart(view[["close"]], height=380, y_title="close")
    tbl = view[["regime_label", "state_probability", "confidence", "posterior_type"]].tail(12)
    if not tbl.empty:
        # The index is hidden in this table, so carry the full timestamp explicitly
        # rather than leaving the reader unable to tell which bar each row is.
        tbl = tbl.copy()
        tbl.insert(0, "timestamp", [t.strftime(TS_TIP_FMT) for t in tbl.index])
        st.dataframe(tbl, hide_index=True, width="stretch")

    if include_smoothed and "smoothed_regime_RESEARCH_ONLY" in payload:
        st.subheader("Filtered vs smoothed (research-only)")
        st.warning(
            "The smoothed posterior below is conditioned on candles **after** the "
            "requested time. It is shown only to demonstrate how much look-ahead "
            "smoothing introduces - it is not a signal."
        )
        st.dataframe(pd.DataFrame([{
            "filtered (live-safe)": payload["regime"],
            "filtered probability": float(payload["regime_probability"]),
            "smoothed (RESEARCH_ONLY)": payload["smoothed_regime_RESEARCH_ONLY"],
            "smoothed probability": float(payload["smoothed_probability_RESEARCH_ONLY"]),
        }]), hide_index=True, width="stretch")

    futures = {k: v for k, v in payload.items() if k.endswith("_FUTURE_INFO")}
    if futures:
        with st.expander("What happened next (evaluation only)"):
            st.caption(
                "These returns were computed from prices *after* the queried bar. "
                "The filter could not have known them, and they are excluded from "
                "every live signal."
            )
            st.dataframe(
                pd.DataFrame([{"horizon": k.replace("_FUTURE_INFO", "").replace("forward_return_", ""),
                               "forward return": v} for k, v in futures.items()]),
                hide_index=True, width="stretch",
            )

    with st.expander("Full payload (JSON)"):
        show_json(payload)

    volatility_overlay(
        ctx,
        ohlcv,
        series,
        resolved,
        cus_events=cus_events,
        boc_events=boc_events,
        pelt_events=pelt_events_df,
    )

    trend_overlay(ctx, ohlcv, resolved)
    expected_return_overlay(ctx, ohlcv, resolved)
    trend_reversal_overlay(ctx, ohlcv, resolved)


def _as_epoch(ts: pd.Timestamp) -> int:
    return int(pd.Timestamp(ts).timestamp())


def _resolve_query_time(stamp: Any) -> Optional[pd.Timestamp]:
    """Honour a ``?t=<epoch>`` deep link, otherwise use the datetime input.

    The quick-pick links let a user bookmark or share a specific bar. ``st.query_params``
    replaced ``streamlit.query_params`` in newer Streamlit releases, so both spellings
    are tolerated.
    """
    epoch = None
    getter = getattr(st, "query_params", None)
    if getter is not None:
        try:
            epoch = getter.get("t")
        except Exception:
            epoch = None
    if epoch not in (None, ""):
        try:
            return pd.Timestamp(float(epoch), tz="UTC")
        except (TypeError, ValueError):
            st.warning(f"Ignoring unreadable ?t={epoch!r}.")
    if stamp is None:
        return None
    if isinstance(stamp, (tuple, list)):  # date-only input
        stamp = stamp[0]
    return pd.Timestamp(stamp, tz="UTC")


def page_model(ctx: Dict[str, Any]) -> None:
    st.header("Model and diagnostics")
    meta = read_json(out_path(ctx["cfg"], "metadata_path", "experiment_metadata.json"))
    dq = read_json(out_path(ctx["cfg"], "data_quality_csv", "data_quality_report.json"))
    comparison = read_csv(out_path(ctx["cfg"], "model_comparison_csv", "model_comparison.csv"))
    probe = read_csv(out_path(ctx["cfg"], "leakage_probe_csv", "leakage_probe.csv"))

    if meta:
        st.subheader("Run metadata")
        flat = {k: v for k, v in meta.items() if isinstance(v, (str, int, float, bool))}
        st.dataframe(pd.DataFrame([flat]), hide_index=True, width="stretch")

    if comparison is not None and not comparison.empty:
        st.subheader("State-count comparison")
        st.caption("All candidates are reported. Selection used held-out predictive density, "
                   "not in-sample BIC alone.")
        st.dataframe(comparison, hide_index=True, width="stretch")

    if probe is not None and not probe.empty:
        st.subheader("No-lookahead audit")
        leaks = int((probe.get("leaks", pd.Series([0])).astype(bool)).sum()) if "leaks" in probe else 0
        (st.success if leaks == 0 else st.error)(
            f"{len(probe)} feature/cut-point cells tested, {leaks} leaking cells."
        )
        st.dataframe(probe.head(50), hide_index=True, width="stretch")

    if dq:
        st.subheader("Data quality")
        show_json({k: v for k, v in dq.items() if k not in {"gaps", "issues"}})

    st.subheader("Runtime notes")
    st.markdown(
        "- A full-covariance EM fit over ~40k x 26 features costs roughly 40 s per cold "
        "restart; restarts after the first are warm-started and take well under a second.\n"
        "- `hmm.parallel_n_jobs` fits the candidate state counts in separate processes.\n"
        "- Use `--preset fast` for a smoke run and `--preset colab` on a free Colab runtime."
    )





def _liq_load_latest_derived(settings):
    root = settings.derived_dir()
    files = sorted(root.rglob("*.parquet"))
    if not files:
        return None
    # read last few files
    frames = []
    for p in files[-50:]:
        try:
            frames.append(pd.read_parquet(p))
        except Exception:
            continue
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    if df.empty or "feature_time" not in df.columns:
        return None
    df["feature_time"] = pd.to_datetime(df["feature_time"], utc=True, errors="coerce")
    df = df.dropna(subset=["feature_time"]).sort_values("feature_time")
    return df


def page_liquidity_intelligence(ctx: Dict[str, Any]) -> None:
    """Market liquidity / order-flow intelligence (real collected Binance data only)."""
    from src.liquidity_intelligence.config import settings_from_config as liq_settings_from_config
    from src.liquidity_intelligence.api import latest_liquidity_snapshot
    from src.liquidity_intelligence.collector import BinanceFuturesMarketClient, collect_snapshot_once
    from src.liquidity_intelligence.orderbook import LocalOrderBook
    from src.liquidity_intelligence.score import compute_liquidity_score, score_contributions
    from src.liquidity_intelligence.ledger import load_table as load_liq_table, FORECAST_COLS as LIQ_FCOLS, OUTCOME_COLS as LIQ_OCOLS, join_forecasts_outcomes as join_liq
    from src.liquidity_intelligence.walk_forward import run_walk_forward as run_liq_walk_forward, build_training_frame
    from src.liquidity_intelligence.storage import read_json

    st.header("Market Liquidity & Order Flow Intelligence")
    st.caption(
        "Forecasts and execution estimates are based on real Binance USD-M BTCUSDT market data collected by this module. "
        "No historical order-book data is fabricated from OHLCV candles."
    )

    settings = liq_settings_from_config()
    snap = latest_liquidity_snapshot()
    coverage = read_json(settings.coverage_path(), default={}) or {}
    datasets = (coverage.get("datasets") or {}) if isinstance(coverage, dict) else {}
    derived_cov = datasets.get("derived_microstructure_features", {}) if isinstance(datasets, dict) else {}

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Derived rows collected", f"{int(derived_cov.get('rows', 0) or 0)}")
    c2.metric("Ledger forecasts", f"{snap.n_forecasts}")
    c3.metric("Matured outcomes", f"{snap.n_matured_outcomes}")
    c4.metric("Latest forecast origin", snap.origin_timestamp or "?")

    with st.expander("Data collection / status", expanded=not bool(derived_cov.get("rows", 0))):
        proxy_template = (
            os.environ.get("BINANCE_PROXY_URL_TEMPLATE")
            or os.environ.get("BINANCE_PROXY")
            or str(settings.collector.get("proxy_url_template") or settings.collector.get("proxy") or "")
        ).strip() or "https://quantnet-fapi-relay.vercel.app/api/fetch?url={urlencoded} (default)"
        st.write({
            "exchange": settings.exchange,
            "symbol": settings.symbol,
            "storage_root": str(settings.storage_root()),
            "rest_proxy": proxy_template,
            "collector_ws_streams": {
                "depth": settings.collector.get("depth_stream"),
                "trades": settings.collector.get("trade_stream"),
                "mark": settings.collector.get("mark_stream"),
                "liquidations": settings.collector.get("liquidation_stream"),
            },
            "coverage_generated_at": coverage.get("generated_at"),
        })
        if datasets:
            cov_rows = []
            for name, meta in datasets.items():
                cov_rows.append({
                    "dataset": name,
                    "rows": meta.get("rows"),
                    "first_timestamp": meta.get("first_timestamp"),
                    "last_timestamp": meta.get("last_timestamp"),
                    "path": meta.get("path"),
                    "sha256(listing)": str(meta.get("sha256", ""))[:16] + "..." if meta.get("sha256") else None,
                })
            st.dataframe(pd.DataFrame(cov_rows), use_container_width=True, hide_index=True)
        st.info(
            "Historical order-book depth is only available from the time this collector runs. "
            "If coverage is insufficient, the page will show monitoring where possible and mark forecasts as insufficient-data until enough real rows are collected."
        )
        if ctx.get("can_run_models") and not ctx.get("read_only_deployment"):
            col_a, col_b = st.columns(2)
            if col_a.button("Collect one real snapshot now (REST)", key="liq_collect_once"):
                with st.spinner("Collecting real Binance USD-M snapshot/trades/liquidations..."):
                    try:
                        res = collect_snapshot_once(settings, BinanceFuturesMarketClient(settings))
                        st.success("Collected real snapshot and derived features.")
                        st.json(res)
                        st.rerun()
                    except Exception as e:
                        msg = str(e)
                        st.error(f"Collection failed: {type(e).__name__}: {msg}")
                        if "451" in msg or "restricted location" in msg.lower():
                            st.info("REST collection uses the same relay style as Download Data. Set BINANCE_PROXY_URL_TEMPLATE (or liquidity collector proxy_url_template) to a Binance-fapi-allowed relay, e.g. https://quantnet-fapi-relay.vercel.app/api/fetch?url={urlencoded}.")
            if col_b.button("Run walk-forward forecast update (real data only)", key="liq_run_wf"):
                with st.spinner("Running walk-forward liquidity forecasts on collected real data..."):
                    try:
                        result = run_liq_walk_forward(settings=settings)
                        st.session_state["liq_wf_last_result"] = {
                            "forecasts": len(result.forecasts),
                            "outcomes": len(result.outcomes),
                            "failures": result.failures[-50:],
                        }
                        if len(result.forecasts) == 0 and not result.failures:
                            st.warning(
                                "Walk-forward finished but produced 0 forecasts. "
                                "This usually means there is not enough real collected history yet "
                                f"(need >= {int(settings.walk_forward.get('min_train_rows', 500))} derived rows; "
                                f"defaults target ~{int(settings.walk_forward.get('initial_train_rows', 2000))} rows before the first origin). "
                                "Keep the collector running (or collect more snapshots) and try again."
                            )
                        elif len(result.forecasts) == 0 and result.failures:
                            st.error("Walk-forward produced 0 forecasts.")
                        else:
                            st.success(f"Forecasts: {len(result.forecasts)} | outcomes: {len(result.outcomes)} | failures: {len(result.failures)}")
                        if result.failures:
                            st.warning("Issues reported (not faked):")
                            st.dataframe(pd.DataFrame(result.failures).tail(50), use_container_width=True, hide_index=True)
                        if len(result.forecasts) > 0 or len(result.outcomes) > 0:
                            st.rerun()
                    except Exception as e:
                        st.error(f"Walk-forward failed: {type(e).__name__}: {e}")
            last_wf = st.session_state.get("liq_wf_last_result")
            if last_wf:
                st.caption(f"Last walk-forward: forecasts={last_wf.get('forecasts', 0)} outcomes={last_wf.get('outcomes', 0)} failures={len(last_wf.get('failures', []))}")
        else:
            st.caption("Collection/walk-forward controls require run-model permission and a writable local runtime.")

    # Load latest derived real data
    derived_df = _liq_load_latest_derived(settings)
    if derived_df is None or derived_df.empty:
        st.warning("No real derived liquidity/order-flow dataset found yet. Use the collector (or run `python scripts/collect_liquidity_data.py --mode once`) to collect actual Binance market data.")
        st.stop()

    derived_df = compute_liquidity_score(derived_df, settings.raw)
    latest = derived_df.iloc[-1].to_dict()
    latest_time = pd.Timestamp(latest.get("feature_time"))

    # SECTION A - OVERVIEW
    st.subheader("SECTION A ? MARKET LIQUIDITY OVERVIEW")
    st.caption("LIVE OBSERVATION (latest collected derived row) unless explicitly marked as forecast.")
    age_s = (pd.Timestamp.now(tz="UTC") - latest_time).total_seconds() if pd.notna(latest_time) else None
    stale_after = float(settings.collector.get("stale_after_s", 30))
    is_stale = age_s is None or age_s > max(stale_after, 5 * int(settings.collector.get("feature_interval_s", 60)))
    health = "STALE" if is_stale else "OK"
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Current liquidity score", f"{float(latest.get('liquidity_score')):.2f}" if pd.notna(latest.get('liquidity_score')) else "N/A")
    m2.metric("Current liquidity regime", str(latest.get("liquidity_regime") or "UNKNOWN"))
    m3.metric("Current bid-ask spread (bps)", f"{float(latest.get('spread_bps')):.4f}" if pd.notna(latest.get('spread_bps')) else "N/A")
    m4.metric("Data collection health", health)
    n1, n2, n3, n4 = st.columns(4)
    n1.metric("Total bid depth (qty)", f"{float(latest.get('bid_depth_qty')):,.2f}" if pd.notna(latest.get('bid_depth_qty')) else "N/A")
    n2.metric("Total ask depth (qty)", f"{float(latest.get('ask_depth_qty')):,.2f}" if pd.notna(latest.get('ask_depth_qty')) else "N/A")
    n3.metric("Order-book imbalance (top20)", f"{float(latest.get('imbalance_top20')):+.4f}" if pd.notna(latest.get('imbalance_top20')) else "N/A")
    n4.metric("Net aggressive flow (notional)", f"{float(latest.get('net_taker_notional')):+,.0f}" if pd.notna(latest.get('net_taker_notional')) else "N/A")
    st.caption(f"Latest observed feature_time (UTC): {latest_time} | age: {age_s:.0f}s" if age_s is not None else f"Latest observed feature_time: {latest_time}")

    with st.expander("Liquidity score contributions (transparent)", expanded=False):
        contrib = pd.DataFrame(score_contributions(pd.Series(latest), settings.raw))
        st.dataframe(contrib, use_container_width=True, hide_index=True)

    # Load forecasts/outcomes
    forecasts = load_liq_table(settings.ledger_path(), LIQ_FCOLS)
    outcomes = load_liq_table(settings.outcomes_path(), LIQ_OCOLS)
    joined = join_liq(forecasts, outcomes) if not forecasts.empty else pd.DataFrame()

    def _latest_task_preds(task: str) -> pd.DataFrame:
        if forecasts.empty:
            return pd.DataFrame()
        f = forecasts[forecasts["task"].astype(str) == task].copy()
        if f.empty:
            return pd.DataFrame()
        f["timestamp"] = pd.to_datetime(f["timestamp"], utc=True, errors="coerce")
        latest_ts = f["timestamp"].max()
        f = f[f["timestamp"] == latest_ts].copy()
        return f

    # SECTION B - LIQUIDITY FORECAST
    st.subheader("SECTION B ? LIQUIDITY FORECAST")
    if forecasts.empty:
        n_feat = int(derived_cov.get("rows", 0) or len(derived_df))
        min_rows = int(settings.walk_forward.get("min_train_rows", 500))
        init_rows = int(settings.walk_forward.get("initial_train_rows", 2000))
        st.info(
            "No model forecasts available yet. Collect enough real data, then run walk-forward forecast update. "
            f"Collected derived rows: {n_feat}. Walk-forward needs >= {min_rows} rows (default initial window {init_rows}) "
            f"at ~{int(settings.collector.get('feature_interval_s', 60))}s intervals before first forecasts appear."
        )
    else:
        liq_score = _latest_task_preds("liquidity_score")
        liq_reg = _latest_task_preds("liquidity_regime")
        depth = _latest_task_preds("order_book_depth")
        depletion = _latest_task_preds("liquidity_depletion")
        rows = []
        for h in settings.horizon_labels:
            row = {"horizon": h}
            s = liq_score[liq_score["horizon_label"].astype(str) == h]
            r = liq_reg[liq_reg["horizon_label"].astype(str) == h]
            d = depth[depth["horizon_label"].astype(str) == h]
            p = depletion[depletion["horizon_label"].astype(str) == h]
            if not s.empty:
                # prefer baseline/rolling/ridge/lightgbm/random_forest in order
                s2 = s.sort_values("model")
                row["predicted_liquidity_score"] = pd.to_numeric(s2["pred_value"], errors="coerce").dropna().iloc[-1] if pd.to_numeric(s2["pred_value"], errors="coerce").notna().any() else None
            if not r.empty:
                r2 = r.sort_values("model")
                row["predicted_liquidity_regime"] = str(r2["pred_label"].dropna().iloc[-1]) if r2["pred_label"].notna().any() else None
            if not d.empty:
                d2 = d.sort_values("model")
                row["predicted_total_depth_qty"] = pd.to_numeric(d2["pred_value"], errors="coerce").dropna().iloc[-1] if pd.to_numeric(d2["pred_value"], errors="coerce").notna().any() else None
            if not p.empty:
                p2 = p.sort_values("model")
                row["liquidity_deterioration_probability"] = pd.to_numeric(p2["pred_proba"], errors="coerce").dropna().iloc[-1] if pd.to_numeric(p2["pred_proba"], errors="coerce").notna().any() else None
            rows.append(row)
        bdf = pd.DataFrame(rows)
        st.dataframe(bdf, use_container_width=True, hide_index=True)
        st.caption("MODEL FORECAST values shown above; current observed values are in Section A.")

    # SECTION C - ORDER FLOW FORECAST
    st.subheader("SECTION C ? ORDER FLOW FORECAST")
    if forecasts.empty:
        st.info("No order-flow forecasts available yet.")
    else:
        def _metric_rows(task, col_name):
            t = _latest_task_preds(task)
            rows=[]
            for h in settings.horizon_labels:
                x=t[t["horizon_label"].astype(str)==h]
                v=None
                if not x.empty:
                    vv=pd.to_numeric(x["pred_value"], errors="coerce") if "pred_value" in x.columns else pd.Series(dtype=float)
                    if vv.notna().any(): v=float(vv.dropna().iloc[-1])
                rows.append({"horizon":h,col_name:v})
            return pd.DataFrame(rows)
        buy = _metric_rows("buy_side_pressure", "predicted_buy_pressure")
        sell = _metric_rows("sell_side_pressure", "predicted_sell_pressure")
        imb = _metric_rows("order_book_imbalance", "predicted_order_book_imbalance")
        # net taker approximated by buy-sell pressure * recent notional scale? better show imbalance and pressure
        cdf = buy.merge(sell, on="horizon", how="outer").merge(imb, on="horizon", how="outer")
        st.dataframe(cdf, use_container_width=True, hide_index=True)
        lta = _latest_task_preds("large_order_activity")
        if not lta.empty:
            st.markdown("**Predicted large aggressive trade intensity (count in horizon window)**")
            st.dataframe(lta[["horizon_label","model","pred_value"]].rename(columns={"horizon_label":"horizon","pred_value":"predicted_large_trade_count"}), use_container_width=True, hide_index=True)

    # SECTION D - SPREAD AND DEPTH
    st.subheader("SECTION D ? SPREAD AND ORDER-BOOK DEPTH")
    d1,d2,d3,d4 = st.columns(4)
    d1.metric("Current spread (bps)", f"{float(latest.get('spread_bps')):.4f}" if pd.notna(latest.get('spread_bps')) else "N/A")
    d2.metric("Bid depth (qty)", f"{float(latest.get('bid_depth_qty')):,.2f}" if pd.notna(latest.get('bid_depth_qty')) else "N/A")
    d3.metric("Ask depth (qty)", f"{float(latest.get('ask_depth_qty')):,.2f}" if pd.notna(latest.get('ask_depth_qty')) else "N/A")
    d4.metric("Depth imbalance", f"{float(latest.get('depth_imbalance')):+.4f}" if pd.notna(latest.get('depth_imbalance')) else "N/A")
    if not forecasts.empty:
        spread_fc = _latest_task_preds("bid_ask_spread_bps")
        if not spread_fc.empty:
            st.markdown("**Forecast spread (bps)**")
            show = spread_fc[["horizon_label","model","pred_value"]].copy()
            cur_sp = float(latest.get("spread_bps")) if pd.notna(latest.get("spread_bps")) else np.nan
            if pd.notna(cur_sp):
                show["expected_expansion_contraction_bps"] = pd.to_numeric(show["pred_value"], errors="coerce") - cur_sp
            st.dataframe(show.rename(columns={"horizon_label":"horizon","pred_value":"predicted_spread_bps"}), use_container_width=True, hide_index=True)
    depth_cols = [c for c in ["bid_depth_1bps_qty","ask_depth_1bps_qty","bid_depth_5bps_qty","ask_depth_5bps_qty","bid_depth_10bps_qty","ask_depth_10bps_qty","bid_depth_25bps_qty","ask_depth_25bps_qty"] if c in derived_df.columns]
    if depth_cols:
        st.markdown("**Depth by distance from mid (latest observation)**")
        dd = []
        for bps in [1,5,10,25]:
            dd.append({"bps":bps, "bid_qty": latest.get(f"bid_depth_{bps}bps_qty"), "ask_qty": latest.get(f"ask_depth_{bps}bps_qty"), "total_qty": latest.get(f"total_depth_{bps}bps_qty")})
        st.dataframe(pd.DataFrame(dd), use_container_width=True, hide_index=True)

    # SECTION E - EXECUTION INTELLIGENCE
    st.subheader("SECTION E ? EXECUTION INTELLIGENCE")
    st.caption("ESTIMATED EXECUTION RESULT from latest synchronized order-book snapshot when available. Uses actual visible depth; no extrapolation beyond visible depth without marking it.")
    exec_col1, exec_col2 = st.columns(2)
    side = exec_col1.selectbox("Side", ["buy","sell"], key="liq_exec_side")
    amount = exec_col2.number_input("Order size (USDT)", min_value=100.0, value=100000.0, step=1000.0, key="liq_exec_amount")
    # use latest stored snapshot for execution estimate
    snap_files = sorted(settings.snapshots_dir().rglob("*.parquet"))
    book_est = None
    if snap_files:
        try:
            srow = pd.read_parquet(snap_files[-1]).iloc[-1].to_dict()
            bids = json.loads(srow.get("bids_json") or "[]")
            asks = json.loads(srow.get("asks_json") or "[]")
            book = LocalOrderBook(settings.symbol)
            book.load_snapshot({"lastUpdateId": int(srow.get("last_update_id") or 0), "bids": bids, "asks": asks}, event_time=str(srow.get("event_time")))
            book_est = book.estimate_market_order(side, float(amount))
            st.markdown("**Instantaneous order-book sweep estimate (actual visible depth)**")
            st.json(book_est)
            if not book_est.get("fully_filled"):
                st.warning("Requested size exceeds visible stored depth. Result is partial and marked extrapolated/not fully filled; do not treat as complete execution.")
        except Exception as e:
            st.warning(f"Could not compute execution estimate from latest snapshot: {e}")
    else:
        st.info("No real order-book snapshot stored yet. Collect a snapshot first.")

    # table for standard sizes
    if snap_files:
        try:
            rows=[]
            for sz in [10000,50000,100000,250000,500000,1000000]:
                for sd in ["buy","sell"]:
                    est = book.estimate_market_order(sd, float(sz))
                    rows.append({
                        "side":sd,"size_usdt":sz,
                        "estimated_vwap":est.get("vwap_price"),
                        "expected_slippage_bps":est.get("expected_slippage_bps"),
                        "expected_market_impact_bps":est.get("expected_market_impact_bps"),
                        "filled_notional":est.get("filled_notional_usdt"),
                        "fully_filled":est.get("fully_filled"),
                        "extrapolated":est.get("extrapolated"),
                    })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        except Exception:
            pass

    # SECTION F - LIQUIDITY DEPLETION RISK
    st.subheader("SECTION F ? LIQUIDITY DEPLETION RISK")
    if forecasts.empty:
        st.info("No depletion forecasts available yet.")
    else:
        dep = _latest_task_preds("liquidity_depletion")
        if dep.empty:
            st.info("No depletion probability forecasts available yet.")
        else:
            show = dep[["horizon_label","model","pred_proba","pred_label"]].copy().rename(columns={"horizon_label":"horizon","pred_proba":"depletion_probability"})
            st.dataframe(show, use_container_width=True, hide_index=True)
            # simple risk class by max prob
            probs = pd.to_numeric(dep["pred_proba"], errors="coerce").dropna()
            maxp = float(probs.max()) if not probs.empty else None
            risk = "UNKNOWN"
            if maxp is not None:
                risk = "HIGH" if maxp >= 0.7 else "MEDIUM" if maxp >= 0.4 else "LOW"
            st.metric("Depletion risk classification (max horizon/model prob)", risk)
    st.caption(f"Current depth deterioration proxy (300s): {latest.get('deterioration_300s')} | spread expansion rate (300s): {latest.get('spread_expansion_rate_300s')}")

    # SECTION G - LARGE ORDER ACTIVITY
    st.subheader("SECTION G ? LARGE ORDER ACTIVITY")
    g1,g2,g3,g4 = st.columns(4)
    g1.metric("Large trades (latest window)", f"{int(latest.get('large_trade_count') or 0)}")
    g2.metric("Large buy count", f"{int(latest.get('large_buy_count') or 0)}")
    g3.metric("Large sell count", f"{int(latest.get('large_sell_count') or 0)}")
    g4.metric("Large trade qty", f"{float(latest.get('large_trade_qty') or 0.0):,.3f}")
    st.caption("Large trades are identified by a rolling quantile threshold (configured; default 99th percentile of recent lookback).")

    # SECTION H - LIQUIDATION CASCADE RISK
    st.subheader("SECTION H ? LIQUIDATION CASCADE RISK")
    if forecasts.empty:
        st.info("No liquidation-cascade forecasts available yet.")
    else:
        cas = _latest_task_preds("liquidation_cascade")
        if cas.empty:
            st.info("No liquidation-cascade forecasts available yet.")
        else:
            show = cas[["horizon_label","model","pred_proba","pred_label"]].copy().rename(columns={"horizon_label":"horizon","pred_proba":"cascade_probability"})
            st.dataframe(show, use_container_width=True, hide_index=True)
            probs = pd.to_numeric(cas["pred_proba"], errors="coerce").dropna()
            maxp = float(probs.max()) if not probs.empty else None
            risk = "UNKNOWN"
            if maxp is not None:
                risk = "HIGH" if maxp >= 0.7 else "MEDIUM" if maxp >= 0.4 else "LOW"
            st.metric("Cascade risk classification", risk)
    st.caption("Observed liquidation events are real collected feed events; cascade probability is a model forecast and may be unavailable/uncertain with limited history.")

    # SECTION I - MODEL PERFORMANCE / VALIDATION
    st.subheader("SECTION I ? MODEL PERFORMANCE AND VALIDATION")
    if joined.empty:
        st.info("No matured forecast/outcome pairs yet. Run walk-forward after collecting enough real data.")
    else:
        from src.liquidity_intelligence.evaluation import score_frame, calibration_table
        metrics = score_frame(joined)
        if not metrics.empty:
            st.markdown("**Model performance by target / horizon**")
            st.dataframe(metrics, use_container_width=True, hide_index=True)
        # calibration for probability targets
        for task in ["liquidity_depletion","liquidation_cascade","spread_expansion","large_trade_event"]:
            g = joined[(joined["task"].astype(str)==task) & (joined["actual_value"].notna())].copy()
            if g.empty: continue
            cal = calibration_table(g)
            if not cal.empty:
                st.markdown(f"**Calibration: {task}**")
                st.dataframe(cal, use_container_width=True, hide_index=True)
        st.markdown("**Actual vs predicted (recent matured rows)**")
        recent = joined[joined["actual_value"].notna()].copy().tail(200)
        cols = [c for c in ["timestamp","task","horizon_label","model","pred_value","actual_value","pred_proba","actual_label","error","abs_error"] if c in recent.columns]
        st.dataframe(recent[cols].tail(200), use_container_width=True, hide_index=True)

    st.caption("Limitations: real-time/real-history depth depends on collector uptime. No fabricated historical order book. Forecasts shown only when real collected features exist; some optional model families may be unavailable in this environment and are reported as unavailable/fallback.")
def page_market_structure(ctx: Dict[str, Any]) -> None:
    """Causal market structure & price action intelligence (ledger-backed)."""
    from src.market_structure.api import latest_market_structure_snapshot
    from src.market_structure.config import settings_from_config as market_structure_settings_from_config
    from src.market_structure.ledger import load_table as load_ms_table, FORECAST_COLS as MS_FORECAST_COLS, OUTCOME_COLS as MS_OUTCOME_COLS, join_forecasts_outcomes as join_ms
    from src.market_structure.walk_forward import run_walk_forward as run_ms_walk_forward
    from src.market_structure.evaluation import score_frame as score_ms_frame

    st.header("Market Structure & Price Action Intelligence")

    settings = market_structure_settings_from_config()
    snap = latest_market_structure_snapshot()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ledger forecasts", f"{snap.n_forecasts}")
    c2.metric("Matured outcomes", f"{snap.n_matured_outcomes}")
    c3.metric("Latest origin", snap.origin_timestamp or "?")
    c4.metric("Structure state", snap.structure_state or "?")

    if ctx.get("can_run_models") and not ctx.get("read_only_deployment"):
        with st.expander("Run walk-forward", expanded=False):
            max_origins = st.number_input("Max origins (most recent)", min_value=10, max_value=2000, value=int(settings.walk_forward.get('max_origins', 120)), step=10)
            if st.button("Run walk-forward", type="primary"):
                df = ctx.get("data")
                if df is None or df.empty:
                    st.error("No OHLCV data loaded.")
                else:
                    prog = st.progress(0.0, text="Starting walk-forward...")
                    status = st.empty()

                    def _cb(done: int, total: int, origin_ts: str) -> None:
                        msg = str(origin_ts)
                        if total <= 0:
                            prog.progress(0.0, text=msg)
                            status.caption(msg)
                            return
                        pct = float(done) / float(total) if total else 1.0
                        prog.progress(min(max(pct, 0.0), 1.0), text=f"Walk-forward {done}/{total} origins ({pct:.0%})")
                        status.caption(f"Current origin: {msg}")

                    with st.spinner("Running walk-forward..."):
                        res = run_ms_walk_forward(df, settings=settings, max_origins=int(max_origins), progress_callback=_cb)
                    prog.progress(1.0, text="Walk-forward complete.")
                    st.success(f"Forecasts: {len(res.forecasts)} | Matured outcomes: {len(res.outcomes)} | Failures: {len(res.failures)}")
                    if res.failures:
                        st.dataframe(pd.DataFrame(res.failures).tail(50), use_container_width=True)

    forecasts = load_ms_table(settings.ledger_path(), MS_FORECAST_COLS)
    outcomes = load_ms_table(settings.outcomes_path(), MS_OUTCOME_COLS)
    joined = join_ms(forecasts, outcomes)
    if forecasts.empty:
        st.info("No walk-forward results yet.")
        return

    forecasts = forecasts.copy()
    forecasts['timestamp'] = pd.to_datetime(forecasts['timestamp'], utc=True, errors='coerce')
    joined['timestamp'] = pd.to_datetime(joined.get('timestamp'), utc=True, errors='coerce')
    joined['outcome_timestamp'] = pd.to_datetime(joined.get('outcome_timestamp'), utc=True, errors='coerce')

    latest_ts = forecasts['timestamp'].max()
    latest = forecasts[forecasts['timestamp'] == latest_ts].copy()

    st.subheader("Latest walk-forward forecasts")
    show_cols = [c for c in ['timestamp','horizon_label','task','model','pred_proba','pred_value','confidence','structure_state','regime_state','btc_price'] if c in latest.columns]
    st.dataframe(latest[show_cols].sort_values(['horizon_label','task','model']), use_container_width=True)

    st.subheader("Forecast probability history")
    chart_df = forecasts.copy()
    chart_df["pred_proba"] = pd.to_numeric(chart_df.get("pred_proba"), errors="coerce")
    chart_df = chart_df.dropna(subset=["timestamp", "pred_proba"])
    if chart_df.empty:
        st.info("No forecast probabilities yet.")
    else:
        agg = (
            chart_df.groupby(["timestamp", "task"], as_index=False)["pred_proba"]
            .mean()
            .sort_values("timestamp")
            .tail(1000)
        )
        st.line_chart(agg, x="timestamp", y="pred_proba", color="task")

    st.subheader("Model performance (matured outcomes)")
    metrics = score_ms_frame(joined)
    if metrics.empty:
        st.info("No matured outcomes yet.")
    else:
        st.dataframe(metrics.sort_values(['task','horizon_label','model']), use_container_width=True)

    st.subheader("Recent matured outcomes")
    matured = joined[pd.to_numeric(joined.get('actual_value'), errors='coerce').notna()].copy()
    if matured.empty:
        st.info("No matured outcomes yet.")
    else:
        cols = [c for c in ['timestamp','outcome_timestamp','task','horizon_label','model','pred_proba','pred_value','actual_value','hit','abs_error','structure_state'] if c in matured.columns]
        st.dataframe(matured.sort_values('outcome_timestamp').tail(200)[cols], use_container_width=True)

def page_download(ctx: Dict[str, Any]) -> None:
    """Fetch current USD-M futures candles from the Binance public API into a local file.

    This page only *moves data*. It says nothing about what the regimes mean, and it
    deliberately does not retrain: a model fitted on one series cannot be trusted on
    another, so downloading and retraining are separate, explicit steps.

    Futures only. Spot is not offered: spot and USD-M futures are different books and
    their candles cannot be merged into one file, so giving a market choice here only
    invites a file that the provenance checks will later refuse to amend.
    """
    if ctx.get("read_only_deployment"):
        st.info(
            "Hosted read-only mode: downloads update this running app session's local data. "
            "They do not commit to GitHub unless a GitHub Actions workflow is triggered separately."
        )
    st.header("Download data")
    st.caption(
        "Fetches USD-M futures OHLCV candles from the Binance public REST API "
        "(the `fapi` klines endpoint only). No API key and no account are needed. "
        "If Binance returns HTTP 451, the built-in proxy relay can be used."
    )

    # Quick action: update the active/default dataset via proxy (no Android app needed).
    quick_target = str(ctx.get("data_path") or (ROOT / "data" / "sincestart.parquet"))
    quick_path = Path(quick_target)
    st.subheader("Quick update (proxy)")
    st.caption(
        f"Updates `{quick_path.name}` using Binance REST through the configured/built-in proxy relay. "
        "This updates the dataset used by this running app; it does not commit to GitHub."
    )
    qcol1, qcol2 = st.columns([1, 2])
    quick_lookback = qcol1.number_input(
        "Quick update overlap (days)", min_value=0, max_value=30, value=2, key="quick_proxy_lookback"
    )
    quick_clicked = qcol2.button(
        "Download latest via proxy",
        type="primary",
        key="download_latest_via_proxy",
        help="Fetch latest complete BTCUSDT 15m futures candles via the proxy relay and refresh the loaded dataset.",
    )

    try:
        from src.market_data import (
            INTERVALS,
            BinanceKlinesClient,
            BinanceVisionClient,
            DownloadError,
            GeoBlockedError,
            amend_frame,
            save_frame,
            update_local_file,
        )
    except ImportError:
        # Streamlit can hot-reload app/streamlit_app.py while keeping an older
        # src.market_data module cached in sys.modules. Fall back to the direct
        # client in that case; a full app reboot loads the proxy-capable module.
        from src.market_data import (
            INTERVALS,
            BinanceKlinesClient,
            DownloadError,
            amend_frame,
            save_frame,
            update_local_file,
        )
        BinanceVisionClient = None  # type: ignore[assignment]
        GeoBlockedError = DownloadError
        st.caption(
            "Proxy/archive support needs a full app reboot after deployment; using "
            "the already-loaded downloader for now."
        )

    if quick_clicked:
        _apply_proxy_secrets()
        try:
            quick_client = BinanceKlinesClient(
                symbol="BTCUSDT",
                interval="15m",
                market="futures",
                url_template=_proxy_template_default(),
                min_interval_s=0.25,
            )
        except TypeError:
            quick_client = BinanceKlinesClient(
                symbol="BTCUSDT", interval="15m", market="futures", min_interval_s=0.25
            )
        status = st.status("Downloading latest candles via proxy...", expanded=True)
        bar = st.progress(0.0, text="Starting...")
        active_client = {"obj": quick_client}

        def _qreport(rows: int, _cursor: pd.Timestamp, total: int) -> None:
            fraction = min(1.0, rows / total) if total else 0.0
            bar.progress(
                fraction,
                text=f"{rows:,} of ~{total:,} candles ({fraction:.0%}) - request {active_client['obj'].requests_made}",
            )

        try:
            result = update_local_file(
                quick_client,
                quick_path,
                lookback_days=int(quick_lookback),
                limit=1000,
                progress=_qreport,
            )
        except Exception as exc:
            status.update(label="Proxy download failed", state="error")
            st.error(f"{type(exc).__name__}: {exc}")
            bar.empty()
        else:
            bar.empty()
            manifest = refresh_dataset_manifest_for_path(quick_path) if quick_path.exists() else None
            load_dataset.clear()
            st.session_state["active_data_override"] = str(quick_path)
            status.update(label="Proxy download complete", state="complete")
            st.success(result.summary())
            if result.last is not None:
                st.caption(f"Latest complete candle: {fmt_ts(result.last, with_tz=False)} UTC")
            if manifest and _manifest_for_data_path(manifest, str(quick_path)):
                st.caption(
                    f"Manifest refreshed: rows={manifest.get('rows')} latest={manifest.get('latest_candle')} checksum verified."
                )
            st.rerun()

    active = ctx.get("data")
    can_amend = active is not None and not active.empty
    detected = _detect_interval(active.index) if can_amend else None

    # Files in data/ can be continued straight from disk: app-written files carry a
    # provenance sidecar (symbol, interval, market), so update_local_file refuses a
    # form selection that does not match, instead of silently mixing two series.
    data_dir = ROOT / "data"
    data_files = (
        sorted(
            p.name for p in data_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".parquet", ".pq", ".csv")
        )
        if data_dir.is_dir() else []
    )

    modes = ["Start a new file"]
    if can_amend:
        modes.append("Amend the active data")
    if data_files:
        modes.append("Continue a file on disk")
    default_mode = (
        "Amend the active data" if can_amend
        else ("Continue a file on disk" if data_files else modes[0])
    )
    if not can_amend and not data_files:
        st.info(
            "Load a file in the sidebar (upload one, or point **OHLCV data** at a file) "
            "and it can be amended here. Put a parquet/csv file in `data/` and it can "
            "also be continued from its last candle without loading it."
        )

    with st.form("download_form"):
        st.markdown("**What should this download do?**")
        mode = st.radio(
            "Mode",
            modes,
            index=modes.index(default_mode),
            horizontal=True,
            help="Amending re-fetches a recent overlap, overwriting those bars with the "
                 "exchange's version, then appends everything newer. It is the way to "
                 "fix a tail that was saved while a candle was still forming. "
                 "Continuing a file on disk appends from that file's last stored candle "
                 "onward, without loading it in the sidebar first.",
        )
        amending = mode == "Amend the active data"
        continuing = mode == "Continue a file on disk"
        existing_file = None

        if amending and can_amend:
            c_a, c_b = st.columns(2)
            c_a.metric("Active candles", f"{len(active):,}")
            c_b.metric("Active range", f"{fmt_ts(active.index[0], with_tz=False)} -> "
                                     f"{fmt_ts(active.index[-1], with_tz=False)}")
            if detected:
                st.caption(f"Detected interval: **{detected}**.")

        if continuing:
            existing_file = st.selectbox(
                "Existing file",
                data_files,
                help="The download starts just after this file's last stored candle and "
                     "appends everything newer, then rewrites the file in place. The "
                     "symbol and interval below must match what the file already holds: "
                     "files this app wrote carry a provenance sidecar that refuses a "
                     "mismatch rather than silently mixing two series.",
            )
            st.caption(f"File to update: `{data_dir / existing_file}`")

        c1, c2, c3 = st.columns(3)
        symbol = c1.text_input("Symbol", value="BTCUSDT").strip().upper()
        interval = c2.selectbox(
            "Interval",
            list(INTERVALS),
            index=list(INTERVALS).index(detected or "15m"),
        )
        fmt_options = ["parquet", "csv"]
        active_path_text = str(ctx.get("data_path") or "")
        active_suffix = Path(active_path_text).suffix.lower().lstrip(".")
        fmt_default = active_suffix if active_suffix in fmt_options else "parquet"
        fmt = c3.selectbox(
            "Format",
            fmt_options,
            index=fmt_options.index(fmt_default),
        )

        source = st.selectbox(
            "Data source",
            ["Binance Vision archive (no proxy needed)", "Binance REST API"],
            help=(
                "The Vision archive serves daily/monthly CSV files and works when the "
                "REST API is geo-blocked. It is published after each UTC day closes, "
                "so the newest available 15m bar is 23:45 UTC of the previous day. "
                "Select the REST API only if you have configured a working proxy below."
            ),
        )

        c5, c6 = st.columns(2)
        window = c5.selectbox(
            "How far back",
            ["All available data", "Custom (days)"],
            help="'All available data' asks the exchange for every candle it holds, "
                 "from the symbol's first listing. Ignored when amending or "
                 "continuing, since the existing data already decides where the "
                 "history begins.",
        )
        days = c6.number_input(
            "Days",
            min_value=1, max_value=4000, value=365,
            help="Used when 'How far back' is set to Custom (days). If the file already "
                 "exists, only the missing bars are fetched and this is ignored.",
        )
        # The Days field is deliberately never disabled, and no caption here depends on
        # `window`. Widgets inside a form do not re-render until the form is submitted,
        # so a `disabled=window == ...` binding, or any live feedback derived from the
        # selection, would be computed from the previous run and be wrong. The value is
        # simply ignored when "All available data" is selected.
        st.caption(
            "**Days** is used only when *How far back* is set to *Custom (days)*, and "
            "only when the file does not exist yet."
        )
        lookback = st.number_input(
            "Re-fetch overlap (days)",
            min_value=0, max_value=30, value=0,
            help="Re-download the last N days instead of appending. Use 1 if a previous "
                 "run caught a bar while it was still forming.",
        )

        _apply_proxy_secrets()
        with st.expander("Proxy settings (for HTTP 451)", expanded=False):
            st.caption(
                "HTTP 451 means Binance is blocking the host's region. Point the "
                "request through a relay whose egress is in an allowed region. "
                "Secrets can also supply `BINANCE_FUTURES_BASE_URL`, "
                "`BINANCE_PROXY_URL_TEMPLATE`, and `HTTPS_PROXY`."
            )
            base_col, template_col = st.columns(2)
            base_url = base_col.text_input(
                "Futures API base URL",
                value=_futures_base_url_default(),
                help="Use this if your relay mirrors Binance's `/fapi/v1/klines` path.",
            )
            proxy_template = template_col.text_input(
                "Proxy URL template",
                value=_proxy_template_default(),
                help=(
                    "Use `{url}` for a raw relay, or `{urlencoded}` for a query-string "
                    "relay, e.g. `https://proxy.example/raw?url={urlencoded}`."
                ),
            )
            proxy_url = st.text_input(
                "HTTP(S) proxy URL (optional)",
                value=os.getenv("HTTPS_PROXY", ""),
                help=(
                    "A normal HTTP/HTTPS proxy. It must exit in a region Binance "
                    "allows; otherwise HTTP 451 will remain."
                ),
            )
            st.caption(
                "Hosted/remote runs can use the built-in relay template above (no Android app needed). "
                "Override it with a secret or your own relay if needed."
            )

        if continuing:
            # The file is rewritten in place, so there is nothing to type: the format
            # and path the file already has win over anything chosen here.
            st.caption(
                "Format is ignored: the file keeps its own suffix and is rewritten in "
                "place under the same name."
            )
        else:
            default_destination = None
            if amending and active_path_text:
                candidate = Path(active_path_text)
                try:
                    if candidate.exists() and candidate.resolve().parent == data_dir.resolve():
                        # Amend the file the dashboard is actually using, so the
                        # default data path stays the same after a refresh.
                        default_destination = str(candidate)
                except OSError:
                    pass
            if default_destination is None:
                default_name = (
                    f"amended_{interval}.{'parquet' if fmt == 'parquet' else 'csv'}"
                    if amending
                    else f"live_{interval}.{'parquet' if fmt == 'parquet' else 'csv'}"
                )
                default_destination = str(ROOT / "data" / default_name)
            destination = st.text_input("Save to", value=default_destination)
        submitted = st.form_submit_button("Download", type="primary")

    if not submitted:
        if continuing:
            preview_target = str(data_dir / existing_file) if existing_file else ""
        else:
            preview_target = destination
        if preview_target:
            _download_preview(preview_target, interval)
        return

    if continuing:
        if not existing_file:
            st.warning("Pick the file to continue, or choose a different mode.")
            return
        dest = data_dir / existing_file
        preview_target = str(dest)
    else:
        # The typed suffix must match the chosen format, otherwise the writer raises on
        # an extension it does not support.
        expected = ".parquet" if fmt == "parquet" else ".csv"
        suffix = Path(destination).suffix.lower()
        if suffix not in (expected, ""):
            st.warning(
                f"Format is **{fmt}** but the path ends in `{suffix or 'no extension'}`. "
                f"Using `{expected.lstrip('.')}` instead."
            )
            destination = str(Path(destination).with_suffix(expected))

        dest = Path(destination)
        preview_target = destination
    proxies = {"http": proxy_url, "https": proxy_url} if proxy_url else None
    try:
        api_client = BinanceKlinesClient(
            symbol=symbol,
            interval=interval,
            market="futures",
            base_url=base_url,
            url_template=proxy_template,
            proxies=proxies,
            min_interval_s=0.25,
        )
    except TypeError:
        # Older cached module without proxy kwargs: keep the page usable.
        api_client = BinanceKlinesClient(
            symbol=symbol, interval=interval, market="futures", min_interval_s=0.25
        )
        st.caption(
            "The running process has an old downloader module. Reboot the app to "
            "enable proxy settings."
        )

    use_archive = source.startswith("Binance Vision")
    archive_client = None
    if BinanceVisionClient is not None:
        try:
            archive_client = BinanceVisionClient(
                symbol=symbol, interval=interval, market="futures"
            )
        except TypeError:
            archive_client = None
    if use_archive and archive_client is None:
        st.error(
            "The archive downloader is not loaded in this process. Reboot the app "
            "from Manage app, then try again."
        )
        return

    status = st.status("Downloading...", expanded=True)
    # A full-history 15m pull is a few hundred requests, so report real progress
    # instead of an indeterminate spinner.
    bar = st.progress(0.0, text="Starting...")
    active_client = {"obj": archive_client if use_archive else api_client}

    def _report(rows: int, _cursor: pd.Timestamp, total: int) -> None:
        fraction = min(1.0, rows / total) if total else 0.0
        bar.progress(
            fraction,
            text=f"{rows:,} of ~{total:,} candles ({fraction:.0%}) - request "
                 f"{active_client['obj'].requests_made}",
        )

    def _download_with(selected_client: Any) -> Tuple[Any, Any]:
        active_client["obj"] = selected_client
        if amending:
            fetched, merged_frame = amend_frame(
                selected_client, active,
                lookback_days=int(lookback),
                limit=1000,
                progress=_report,
            )
            save_frame(merged_frame, dest, client=selected_client)
            return fetched, merged_frame
        if continuing:
            # Existing file on disk: update_local_file reads its last stored bar,
            # fetches only what is newer (plus the optional overlap), merges, and
            # rewrites the file in place with its provenance sidecar intact.
            return update_local_file(
                selected_client, dest,
                lookback_days=int(lookback),
                limit=1000,
                progress=_report,
            ), None
        return update_local_file(
            selected_client, dest,
            lookback_days=int(lookback),
            all_history=(window == "All available data"),
            initial_days=int(days),
            limit=1000,
            progress=_report,
        ), None

    try:
        with st.spinner("Fetching candles..."):
            if use_archive:
                result, merged = _download_with(archive_client)
            else:
                try:
                    result, merged = _download_with(api_client)
                except GeoBlockedError:
                    if archive_client is None:
                        raise
                    status.write(
                        "Binance REST API is geo-blocked; switching to the Binance "
                        "Vision archive (no proxy needed)."
                    )
                    bar.progress(0.0, text="Switching to archive...")
                    result, merged = _download_with(archive_client)
    except GeoBlockedError as exc:
        status.update(label="Download failed", state="error")
        st.error(f"{exc}")
        st.caption(
            "Both the REST API and the Vision archive are blocked from this host. "
            "A proxy in an allowed region is needed, or update the bundled data file "
            "from a machine/network where Binance is reachable."
        )
        return
    except DownloadError as exc:
        status.update(label="Download failed", state="error")
        st.error(f"{exc}")
        st.caption("If this is a rate limit, wait a minute and try again.")
        return
    except Exception as exc:  # network stack, bad path, permission, ...
        status.update(label="Download failed", state="error")
        st.error(f"{type(exc).__name__}: {exc}")
        return
    finally:
        bar.empty()

    if result.rows_written:
        status.update(label="Download complete", state="complete")
        st.success(result.summary())
    else:
        status.update(label="Already up to date", state="complete")
        st.info(result.summary())

    if use_archive and result.last is not None:
        today = pd.Timestamp.now(tz="UTC")
        st.info(
            f"Latest published 15m bar: **{fmt_ts(result.last, with_tz=False)} UTC**. "
            f"Binance Vision publishes each UTC day only after it closes, so "
            f"{today:%Y-%m-%d} data appears after that day ends. This is an archive "
            "cutoff, not a failed download."
        )

    for warning in result.warnings:
        st.warning(warning)
    if result.dropped_incomplete:
        st.caption(
            f"{result.dropped_incomplete} still-forming candle(s) were not written. "
            "The final bar on the exchange is still moving; re-run in a few minutes "
            "to pick it up once it closes."
        )

    m1, m2, m3 = st.columns(3)
    m1.metric("New candles", f"{result.rows_written:,}")
    m2.metric("Requests", f"{result.requests_made:,}")
    if amending or continuing:
        m3.metric("Bars overwritten", f"{result.duplicates_removed:,}")
    else:
        m3.metric("Duplicates merged", f"{result.duplicates_removed:,}")

    st.caption(f"Saved to `{result.path or dest}`")

    if dest.exists():
        # Make whatever was just written the data every page reads. This matters twice:
        # a fresh download could otherwise leave the sidebar pointing at the configured
        # path, and an in-place update to a file that was *already* the active one is
        # invisible because load_dataset caches by path string. Clearing the cache and
        # setting the override means the next run reads the new bytes with no manual
        # re-upload (the path a download writes is exactly what the upload box replaced
        # by hand before).
        manifest = refresh_dataset_manifest_for_path(dest)
        load_dataset.clear()
        st.session_state["active_data_override"] = str(dest)
        if manifest and _manifest_for_data_path(manifest, str(dest)):
            st.caption(
                f"Dataset manifest refreshed for `{dest.name}` "
                f"(latest candle {manifest.get('latest_candle')}, checksum verified)."
            )

    if amending:
        st.success(
            f"The dashboard is now using `{dest.name}`: {len(merged):,} candles, ending "
            f"{fmt_ts(merged.index[-1], with_tz=False)} UTC."
        )
        st.caption(
            "Use *Stop using the amended file* in the sidebar to go back to your "
            "uploaded data."
        )
    else:
        # Being explicit here matters: a fresh file is *not* a model, and the trained
        # bundle was fitted on some other series.
        st.subheader("Next step")
        st.info(
            "This downloads candles only. It does not retrain the model.\n\n"
            "The model bundle in `models/` was fitted on a specific series. Pointing it at "
            "a different one produces confident-looking readings that mean nothing, "
            "because the states were defined by the training data. To use new data for "
            "real, retrain on it:\n\n"
            "```bash\n"
            f"python train.py --data {dest} --preset fast --no-walk-forward\n"
            "```\n\n"
            "Regime labels describe what the market has been doing. They are not "
            "forecasts of what it will do next."
        )
    _download_preview(preview_target, interval)


def _detect_interval(index: pd.DatetimeIndex) -> Optional[str]:
    """Infer the candle spacing of a loaded series, or ``None`` if it is ambiguous.

    Amending has to know the interval or the exchange's bars will not line up with the
    stored ones. The modal spacing is used rather than the median, so a file with a few
    gaps still resolves to its true interval.
    """
    from src.market_data import INTERVALS

    if index is None or len(index) < 3:
        return None
    deltas = pd.Series(index).diff().dropna()
    deltas = deltas[deltas > pd.Timedelta(0)]
    if deltas.empty:
        return None
    step_ms = int(deltas.value_counts().idxmax().value // 1_000_000)
    for name, millis in INTERVALS.items():
        if millis == step_ms:
            return name
    return None


def _download_preview(destination: str, interval: str = "15m") -> None:
    """Show what is currently on disk, so a refresh is verifiable without a rerun."""
    path = Path(destination)
    if not path.exists():
        return
    st.subheader("Currently on disk")
    try:
        if path.suffix.lower() in (".parquet", ".pq"):
            frame = pd.read_parquet(path)
        else:
            frame = pd.read_csv(path, index_col=0, parse_dates=True)
    except Exception as exc:
        st.warning(f"Could not read `{path.name}`: {exc}")
        return
    if frame.empty:
        st.warning(f"`{path.name}` is empty.")
        return

    # The downloader writes the timestamp as a real column rather than relying on the
    # index, so the file on disk is normalised here rather than assuming a shape.
    if not isinstance(frame.index, pd.DatetimeIndex):
        column = next(
            (c for c in ("timestamp", "date", "datetime", "time") if c in frame.columns),
            None,
        )
        if column is None:
            st.warning(f"`{path.name}` has no recognisable timestamp column.")
            return
        frame = frame.set_index(column)
        frame.index = pd.to_datetime(frame.index, utc=True, errors="coerce")
        frame = frame[frame.index.notna()]
        if frame.empty:
            st.warning(f"`{path.name}` has no parseable timestamps.")
            return

    now = pd.Timestamp.now(tz="UTC")
    index = pd.DatetimeIndex(frame.index)
    if index.tz is None:
        index = index.tz_localize("UTC")
    stale_min = (now - index[-1]).total_seconds() / 60
    cols = ["open", "high", "low", "close", "volume"]
    st.caption(
        f"{len(frame):,} candles | {fmt_ts(index[0], with_tz=False)} -> "
        f"{fmt_ts(index[-1], with_tz=False)} UTC"
    )

    from src.market_data import _read_provenance

    meta = _read_provenance(path)
    if meta:
        st.caption(
            f"Source: {meta.get('symbol', '?')} {meta.get('interval', '?')} "
            f"**{meta.get('market', '?')}** | last updated "
            f"{str(meta.get('updated_utc', '?'))[:19].replace('T', ' ')} UTC"
        )
    if stale_min > 0:
        (st.warning if stale_min > 60 else st.caption)(
            f"Newest candle is {stale_min:.0f} minutes old."
        )
    st.dataframe(
        frame[[c for c in cols if c in frame.columns]].tail(10).iloc[::-1],
        width="stretch",
    )

    from src.market_data import find_gaps

    try:
        gaps = find_gaps(index, interval)
    except ValueError:
        gaps = pd.DatetimeIndex([])
    if len(gaps):
        st.caption(
            f"{len(gaps):,} period(s) missing inside the stored range "
            f"(first: {fmt_ts(gaps[0], with_tz=False)} UTC). Exchange gaps are real; "
            "the loader records them and the feature builder treats them as elapsed time."
        )


#: Prediction files worth auditing, best default first. The in-sample files are listed
#: but never first, because agreeing with data you were fitted on proves very little.
_PREDICTION_CANDIDATES = (
    ("outputs/real_futures", "holdout_predictions.csv", "out-of-sample holdout"),
    ("outputs/real_futures", "regime_predictions.csv", "IN-SAMPLE (fitted on these bars)"),
    ("outputs", "holdout_predictions.csv", "out-of-sample holdout"),
    ("outputs", "regime_predictions.csv", "IN-SAMPLE (fitted on these bars)"),
)


def _audit_sources() -> List[tuple]:
    out: List[tuple] = []
    for folder, name, note in _PREDICTION_CANDIDATES:
        path = ROOT / folder / name
        if path.exists():
            out.append((str(path), f"{folder}/{name} - {note}"))
    return out


def _data_candidates(ctx: Dict[str, Any]) -> List[tuple]:
    """OHLCV files the audit could use, the active one first.

    The active sidebar data is preferred because the reader is usually looking at the
    same series the rest of the dashboard is showing. But the audit is frequently used
    to grade a model trained on a *different* series (the real-futures model against the
    real-futures candles), so the known data files are offered as alternatives rather
    than the audit being allowed to fail on a silent timestamp mismatch.
    """
    out: List[tuple] = []
    seen = set()
    active = ctx.get("data_path")
    if active and Path(active).exists():
        out.append((str(active), f"{Path(active).name} (active)"))
        seen.add(str(Path(active).resolve()))
    for folder, name in (
        ("data", "sincestart.parquet"),
        ("data", "BTCUSDT_binance-futures_15m.parquet"),
        ("data", "btcusdt_15m.csv"),
    ):
        path = ROOT / folder / name
        if path.exists() and str(path.resolve()) not in seen:
            out.append((str(path), f"{folder}/{name}"))
            seen.add(str(path.resolve()))
    return out


def _overlaps(pred_path: str, data_path: str) -> bool:
    """Whether a prediction file and a data file share any timestamp at all.

    Comparing a model against candles it never saw timestamps from is a silent failure:
    every bar is dropped, the confusion matrix is empty, and a reader can mistake that
    for "the two agree on nothing". Checking first turns it into a clear message.
    """
    preds = read_csv(pred_path)
    if preds is None or preds.empty or "timestamp" not in preds.columns:
        return False
    manifest = read_dataset_manifest()
    frame = load_dataset(data_path, None, "", dataset_signature(data_path, manifest))
    if frame is None or frame.empty:
        return False
    try:
        stamps = pd.DatetimeIndex(pd.to_datetime(preds["timestamp"], utc=True))
        return len(stamps.intersection(frame.index)) > 0
    except Exception:
        return False


@st.cache_data(show_spinner="Scoring regimes against a transparent reference...")
def audit_scores(
    pred_path: str, ref_key: str, data_id: str, data_path: str,
    trend_bars: int, trend_snr: float, low_vol_ratio: float, baseline: int,
) -> Optional[Dict[str, Any]]:
    """Run the whole audit off the main script so it is cached and testable.

    The reference is computed over the *whole* stored history and only then intersected
    with the prediction rows. Computing it over the holdout alone would leave the first
    ~2,700 bars without a volatility baseline, and scoring those would measure the
    warm-up placeholder rather than the reference.
    """
    from src.reference_regime import (
        ReferenceParams, compare, outcome_table, reference_regimes,
    )

    preds = read_csv(pred_path)
    if preds is None or preds.empty:
        return None
    manifest = read_dataset_manifest()
    ohlcv = load_dataset(data_path, None, "", dataset_signature(data_path, manifest))
    if ohlcv is None or ohlcv.empty:
        return None

    params = ReferenceParams(
        trend_bars=trend_bars, trend_snr=trend_snr,
        low_vol_ratio=low_vol_ratio, vol_baseline_window=baseline,
    )
    reference = reference_regimes(ohlcv, params)
    result = compare(preds, reference)
    result["params"] = params.describe()
    result["table"] = outcome_table(preds, reference, ohlcv, horizons=(4, 12, 36, 96))
    result["reference"] = reference
    return result


def page_classifier_audit(ctx: Dict[str, Any]) -> None:
    """Grade the HMM against a reference regime built from raw OHLCV alone.

    This is deliberately *not* a backtest. No position is taken, no capital is risked and
    no PnL is computed. The only question is whether the label the model prints is the
    label a simple, readable set of rules would also print -- and then whether either
    label corresponds to anything that actually happened next.
    """
    st.header("Classifier audit")
    st.caption(
        "Grades the HMM against a **reference regime** computed straight from raw OHLCV "
        "by rules you can read. The reference never sees the model's features, so this is "
        "not the model marking its own homework."
    )
    st.info(
        "**This is not a backtest.** No position is opened, no capital is at risk and no "
        "PnL is calculated. It answers one question: is the regime label worth having?"
    )

    sources = _audit_sources()
    if not sources:
        st.warning(
            "No prediction files found. Train a model first, e.g.\n\n"
            "```bash\npython train.py --data data/BTCUSDT_binance-futures_15m.parquet "
            "--preset fast --states 4 --covariance-type diag --no-walk-forward "
            "--out-dir outputs/real_futures\n```"
        )
        return

    labels = [label for _, label in sources]
    choice = st.sidebar.selectbox("Predictions to audit", labels, index=0)
    pred_path = sources[labels.index(choice)][0]
    in_sample = "IN-SAMPLE" in choice
    if in_sample:
        st.warning(
            "These predictions are **in-sample**: the model was fitted on these very "
            "bars, so agreement here measures how well it memorised its own training "
            "data, not how well it generalises. Use the holdout file to judge the model."
        )

    # Predictions and candles must come from the same series, or every bar is dropped.
    candidates = _data_candidates(ctx)
    if not candidates:
        st.warning("No OHLCV data found to compare against.")
        return
    matching = [c for c in candidates if _overlaps(pred_path, c[0])]
    if not matching:
        st.error(
            "These predictions share **no timestamps** with any available OHLCV file, so "
            "there is nothing to compare. The model was probably trained on a different "
            "series than the active data (for example, the real-futures model against the "
            "synthetic sample file). Pick a matching data file in the sidebar."
        )
        st.stop()
    data_labels = [label for _, label in candidates]
    data_choice = st.sidebar.selectbox(
        "Candles to compare against", data_labels,
        index=data_labels.index(matching[0][1]),
    )
    audit_data_path = candidates[data_labels.index(data_choice)][0]
    if not _overlaps(pred_path, audit_data_path):
        st.error(
            "That file shares no timestamps with these predictions. Pick another data file."
        )
        st.stop()

    st.sidebar.subheader("Reference rules")
    st.sidebar.caption(
        "The reference reads only close, high and low. Every rule is causal: the label on "
        "bar *t* uses bars up to *t* and nothing after it."
    )
    trend_bars = st.sidebar.slider("Trend window (bars)", 24, 336, 96, step=24)
    trend_snr = st.sidebar.slider("Trend must beat noise by", 0.5, 4.0, 1.5, step=0.25)
    low_vol_ratio = st.sidebar.slider("Low vol below this share of median", 0.3, 0.95, 0.70, step=0.05)
    baseline = st.sidebar.slider("Volatility baseline (bars)", 336, 6720, 2688, step=336)
    st.sidebar.caption(
        "These are judgement calls, not fitted parameters. Loosen the trend threshold to "
        "call more bars trending; the agreement figures below will move as you do."
    )

    manifest = read_dataset_manifest()
    ohlcv = load_dataset(audit_data_path, None, "", dataset_signature(audit_data_path, manifest))
    if ohlcv is None or ohlcv.empty:
        st.warning("No usable OHLCV data, so there is nothing to compare against.")
        return
    st.caption(
        f"Comparing `{Path(pred_path).parent.name}/{Path(pred_path).name}` against "
        f"`{Path(audit_data_path).name}` ({len(ohlcv):,} candles)."
    )

    scores = audit_scores(
        pred_path, "regime_key", id(ohlcv), audit_data_path,
        trend_bars, trend_snr, low_vol_ratio, baseline,
    )
    if scores is None:
        st.error("Could not score these predictions. Check the files and the data path.")
        return

    n = scores["n_compared"]
    kappa = scores["kappa"]
    chance = scores["expected_by_chance"]

    # ---- headline ------------------------------------------------------------
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Bars compared", f"{n:,}")
    m2.metric("Raw agreement", f"{scores['agreement']:.1%}")
    m3.metric("Cohen's kappa", "-" if pd.isna(kappa) else f"{kappa:.3f}")
    m4.metric("Chance agreement", f"{chance:.1%}")

    if not pd.isna(kappa):
        if kappa < 0.05:
            st.warning(
                f"Kappa of {kappa:.3f} is barely above the {chance:.1%} you would get by "
                "chance. The two classifiers mostly disagree, and disagreeing more often "
                "than chance. Treat the labels as provisional."
            )
        elif kappa < 0.20:
            st.info(
                f"Kappa of {kappa:.3f} is weak but real: better than chance, nowhere near "
                "agreement. The model and the reference are picking up overlapping but "
                "different things."
            )
        else:
            st.success(
                f"Kappa of {kappa:.3f} indicates substantial agreement beyond chance."
            )
    st.caption(
        "Raw agreement flatters a lazy classifier: always answering `SIDEWAYS` scores well "
        "whenever `SIDEWAYS` is common. Kappa corrects for that and can be zero or "
        "negative for no better than chance."
    )

    # ---- where they differ ---------------------------------------------------
    st.subheader("Confusion matrix")
    st.caption("Rows are the model's call, columns are what the reference said.")
    confusion = pd.DataFrame(scores["confusion"]).T
    confusion.index.name = "HMM \\ reference"
    confusion.columns.name = None
    shares = confusion.div(confusion.sum(axis=1).replace(0, pd.NA), axis=0)
    view = confusion.astype(int).astype(str) + "  (" + (shares * 100).round(1).fillna(0).astype(str) + "%)"
    view.index = [f"{i} ({scores['hmm_counts'].get(i, 0):,})" for i in view.index]
    st.dataframe(view)

    st.subheader("Agreement by model regime")
    per = pd.DataFrame(scores["per_hmm_regime"]).T
    per.index.name = "HMM regime"
    st.dataframe(
        per[["n", "agreed", "agreement"]].style.format(
            {"agreement": "{:.1%}", "n": "{:,.0f}", "agreed": "{:,.0f}"}
        )
    )

    top = scores["top_disagreements"][:8]
    if top:
        st.subheader("Most common disagreements")
        st.dataframe(
            pd.DataFrame(top).rename(
                columns={"hmm": "HMM said", "ref": "reference said", "n": "bars"}
            ),
            hide_index=True,
        )

    # ---- does any of it mean anything? --------------------------------------
    st.subheader("Did the tape agree? (forward returns)")
    st.caption(
        "Mean forward return after each bar, grouped by each classifier's own label. "
        "A label only earns its place if the following bars behave differently. The "
        "**t** column is a Welch test against every other bar -- a small |t| means the "
        "label does not actually separate the future, however tidy the mean looks."
    )
    table = scores["table"]
    if not table.empty:
        shown = table[["source", "regime", "label", "n", "mean_fwd_12", "pos_fwd_12",
                       "t_fwd_12", "mean_fwd_96", "t_fwd_96"]].copy()
        st.dataframe(
            shown.style.format({
                "mean_fwd_12": "{:.4%}", "pos_fwd_12": "{:.1%}", "t_fwd_12": "{:+.2f}",
                "mean_fwd_96": "{:.4%}", "t_fwd_96": "{:+.2f}", "n": "{:,.0f}",
            }),
            hide_index=True,
        )
        st.caption(
            "The 96-bar column is 24 hours ahead at 15-minute bars. A regime whose |t| is "
            "under about 2 is not distinguishable from noise at this sample size."
        )

    # ---- single bar inspector ------------------------------------------------
    st.subheader("Inspect one bar")
    st.caption(
        "Pick any timestamp and see what each classifier said, the numbers behind the "
        "reference's call, and what the tape did afterwards."
    )
    reference = scores["reference"]
    shared = pd.DatetimeIndex(
        pd.to_datetime(read_csv(pred_path)["timestamp"], utc=True)
    ).intersection(reference.index)
    if len(shared) == 0:
        st.warning("No timestamps in common between the predictions and the data.")
        return

    pick = st.selectbox(
        "Timestamp (UTC)", shared, index=len(shared) - 1,
        format_func=lambda t: fmt_ts(t, with_tz=False),
    )
    bar = reference.loc[pick]
    preds = read_csv(pred_path)
    row = preds[pd.to_datetime(preds["timestamp"], utc=True) == pick]
    hmm_key = str(row["regime_key"].iloc[0]) if len(row) else "?"
    agreed = "agree" if hmm_key == bar["ref_key"] else "disagree"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("HMM", hmm_key)
    c2.metric("Reference", str(bar["ref_key"]))
    c3.metric("Verdict", agreed)
    c4.metric("Close", f"{float(bar['close']):,.2f}")

    d1, d2 = st.columns(2)
    with d1:
        st.markdown("**Why the reference said that**")
        ratio = bar["ref_volatility_ratio"]
        st.write(
            f"- Drift over {trend_bars} bars: **{bar['ref_trend_return']:+.2%}**\n"
            f"- Noise expected over that window: **{bar['ref_trend_noise']:.2%}**\n"
            f"- Signal-to-noise: **{bar['ref_trend_snr']:+.2f}x** "
            f"(needs {trend_snr:g}x to count as trending)\n"
            f"- Volatility vs trailing median: **{ratio:.2f}x** "
            f"(below {low_vol_ratio:.2f}x counts as low vol)"
        )
    with d2:
        st.markdown("**What happened next**")
        from src.reference_regime import forward_returns as _fwd

        fwd = _fwd(ohlcv, (4, 12, 36, 96))
        if pick in fwd.index:
            row_f = fwd.loc[pick]
            lines: List[str] = []
            for h, v in row_f.items():
                if pd.isna(v):
                    continue
                bars = int(str(h).rsplit("_", 1)[1])
                lines.append(f"- Next {bars} bars ({bars * 15 // 60}h): **{v:+.2%}**")
            st.write("\n".join(lines) or "- No future bars in the data yet.")

    st.subheader("Reference rules in force")
    st.code(scores["params"], language="text")
    with st.expander("How the reference is built"):
        st.markdown(
            "- **Trend** - return over the trend window, divided by the volatility-scaled "
            "noise expected over that same window. A bar is BULL or BEAR when the drift "
            "clears the multiple set in the sidebar.\n"
            "- **Low volatility** - applied last, so a quiet tape is called quiet whatever "
            "its drift. It compares trailing realized volatility with its own trailing "
            "median, so it marks a *change* into calm rather than an absolute property.\n"
            "- **Sideways** - everything else, and every bar before the baseline has "
            "enough history. Those warm-up bars are excluded from the scoring above.\n\n"
            "The comparison is a yardstick, not the truth. It is a different, simpler set "
            "of opinions about the same tape, so disagreement means one of the two is "
            "reading the market differently -- it does not by itself say which is right."
        )


# ======================================================================================
# Regime persistence (HSMM / Non-Homogeneous HSMM duration models)
# ======================================================================================
#: 15-minute bars: the horizons the brief asks end-before risks for.
PERSISTENCE_END_BEFORE = {4: "1h", 12: "3h", 24: "6h", 48: "12h", 96: "24h"}

#: Ablation variants: which change-detection scores each NH variant may see.
#: CUSUM/BOCPD enter only as *covariates* - never as labels or as a data source.
PERSISTENCE_VARIANTS = {
    "NH base (no CPD)": (),
    "NH +CUSUM": ("cusum_score",),
    "NH +BOCPD": ("bocpd_probability",),
    "NH +both": ("cusum_score", "bocpd_probability"),
}
PERSISTENCE_SLUG = {
    "NH base (no CPD)": "nhsmm_base",
    "NH +CUSUM": "nhsmm_plus_cusum",
    "NH +BOCPD": "nhsmm_plus_bocpd",
    "NH +both": "nhsmm_full",
}
PERSISTENCE_BASE_COVARIATES = (
    "regime_age",
    "standardized_return",
    "realized_vol",
    "momentum",
    "trend_strength",
    "hmm_confidence",
)
PERSISTENCE_STATES = ("BULL", "BEAR", "SIDEWAYS", "LOW_VOL")


@st.cache_data(show_spinner="Fitting duration models (walk-forward)...")
def compute_persistence_bundle(
    ohlcv: pd.DataFrame,
    model_path: str,
    duration_distribution: str,
    max_duration_bars: int,
    horizons: tuple,
    train_window: int,
    test_stride: int,
    retrain_frequency: int,
    variants: tuple,
    cd_args: tuple,
) -> Dict[str, Any]:
    """Fit HSMM/NH duration models over the window and score them walk-forward.

    Everything here is causal: the regime series is the HMM's *filtered* output, the
    change-detection scores are point-in-time, and every forecast is produced by a model
    fitted only on bars before the prediction. Leakage is covered by
    ``tests/test_hsmm.py::test_future_data_invariance_*``.
    """
    from src.change_detection import prepare_inputs

    (
        input_name,
        agreement_bars,
        min_sep_bars,
        hmm_tol_bars,
        vol_window,
        cusum_h,
        cusum_k,
        cusum_cooldown,
        bocpd_thr,
        bocpd_expected,
        require_dir,
        center_window,
        base_cfg,
    ) = cd_args

    # Full coverage: the default detector keeps only `detection.history_bars` (2000),
    # which would silently truncate this page's regime series. A fresh instance over the
    # same model with a lifted cap keeps the cached shared bundle untouched.
    try:
        base_detector = RegimeDetector.load(model_path=model_path)
        detector = RegimeDetector(base_detector.model, base_detector.cfg, history_bars=len(ohlcv))
        regimes_df = detector.detect(ohlcv)
    except Exception as exc:
        return {"error": f"Regime series failed: {type(exc).__name__}: {exc}"}
    if regimes_df is None or regimes_df.empty:
        return {"error": "The HMM produced no usable regime rows for this window."}

    frame = pd.DataFrame(index=regimes_df.index)
    frame["regime"] = regimes_df["regime_key"].astype(str)
    frame["hmm_confidence"] = regimes_df["confidence"].astype(float)

    try:
        prep = prepare_inputs(ohlcv, vol_window=int(vol_window))
        frame["standardized_return"] = prep.frame["standardized_return"].reindex(frame.index)
        frame["realized_vol"] = prep.frame["realized_vol"].reindex(frame.index)
        fb = detector.build_features(ohlcv)
        frame["momentum"] = fb.frame["roc"].reindex(frame.index)
        frame["trend_strength"] = fb.frame["adx"].reindex(frame.index)
    except Exception as exc:
        return {"error": f"Feature build failed: {type(exc).__name__}: {exc}"}

    # Change-detection covariates. Optional: if the detectors cannot run here, the CPD
    # ablations drop out with a note instead of the page failing.
    cpd_note = ""
    try:
        res = run_change_detection(
            ohlcv, input_name, agreement_bars, min_sep_bars, hmm_tol_bars, vol_window,
            cusum_h, cusum_k, cusum_cooldown, bocpd_thr, bocpd_expected, require_dir,
            center_window, None, base_cfg,
        )
    except Exception as exc:
        res = {"error": f"{type(exc).__name__}: {exc}"}
    cpd_ok = isinstance(res, dict) and not res.get("error")
    if cpd_ok:
        frame["cusum_score"] = res["online"]["cusum_change_score"].reindex(frame.index)
        frame["bocpd_probability"] = res["online"]["bocpd_change_probability"].reindex(frame.index)
    else:
        cpd_note = (
            "Change-detection scores are unavailable for this window, so the CPD "
            "ablations were skipped."
        )

    selected = [v for v in variants if v in PERSISTENCE_VARIANTS] or ["NH base (no CPD)"]
    if not cpd_ok:
        selected = [v for v in selected if not PERSISTENCE_VARIANTS[v]]
        if not selected:
            return {
                "error": (
                    "Change-detection scores are unavailable and every requested NH "
                    "variant needs them. Pick 'NH base (no CPD)' or fix the detectors."
                )
            }

    # Regime age: causal run-length of the current regime (bars since the last switch).
    regimes_list = frame["regime"].tolist()
    ages = np.ones(len(regimes_list), dtype=int)
    for i in range(1, len(regimes_list)):
        ages[i] = ages[i - 1] + 1 if regimes_list[i] == regimes_list[i - 1] else 1
    frame["regime_age_bars"] = ages

    required = [
        "regime", "hmm_confidence", "standardized_return", "realized_vol",
        "momentum", "trend_strength", "regime_age_bars",
    ]
    if any(PERSISTENCE_VARIANTS[v] for v in selected):
        required += ["cusum_score", "bocpd_probability"]
    frame = frame.dropna(subset=required).copy()
    if len(frame) < 600:
        return {
            "error": (
                f"Only {len(frame)} usable bars after feature warm-up; at least 600 are "
                "needed to fit and evaluate the duration models."
            )
        }
    regimes_list = frame["regime"].tolist()
    horizons = [int(h) for h in horizons]

    hsmm_cfg = HSMMConfig(
        duration_distribution=str(duration_distribution),
        max_duration_bars=int(max_duration_bars),
    )

    def hs_factory(train, train_feats=None):
        return HSMM(config=hsmm_cfg).fit(train)

    def make_nh_factory(cfg_v):
        def factory(train, train_feats=None):
            base = HSMM(config=hsmm_cfg).fit(train)
            return NonHomogeneousHSMM(config=cfg_v).fit(train, train_feats or {}, hsmm=base)
        return factory

    ev = PersistenceEvaluator(
        walk_forward=WalkForwardConfig(
            train_window_bars=int(train_window),
            test_stride=int(test_stride),
            retrain_frequency=int(retrain_frequency),
        ),
        horizons=tuple(horizons),
    )

    metrics: Dict[str, Any] = {}
    wf_preds: Dict[str, pd.DataFrame] = {}
    try:
        r = ev.evaluate(regimes_list, features={}, model_factory=hs_factory)
    except Exception as exc:
        return {"error": f"HSMM walk-forward failed: {type(exc).__name__}: {exc}"}
    metrics["HSMM"] = r["metrics"]
    wf_preds["HSMM"] = r["predictions"]

    variant_cfgs: Dict[str, NHSMMConfig] = {}
    variant_feats: Dict[str, Dict[str, np.ndarray]] = {}
    core_feats = {
        name: frame[name].to_numpy(float)
        for name in ("standardized_return", "realized_vol", "momentum",
                     "trend_strength", "hmm_confidence")
    }
    for v in selected:
        extra = PERSISTENCE_VARIANTS[v]
        cfg_v = NHSMMConfig(
            max_duration_bars=int(max_duration_bars),
            covariates=PERSISTENCE_BASE_COVARIATES + extra,
        )
        feats = dict(core_feats)
        for col in extra:
            feats[col] = frame[col].to_numpy(float)
        variant_cfgs[v] = cfg_v
        variant_feats[v] = feats
        try:
            r = ev.evaluate(regimes_list, features=feats, model_factory=make_nh_factory(cfg_v))
        except Exception as exc:
            return {"error": f"{v} walk-forward failed: {type(exc).__name__}: {exc}"}
        metrics[v] = r["metrics"]
        wf_preds[v] = r["predictions"]

    # Baselines: a constant forecast (train-window persistence base rate) and the HMM's
    # own confidence used directly as a persistence probability.
    preds0 = wf_preds["HSMM"]
    targets = compute_persistence_targets(regimes_list, horizons)
    test_mask = preds0["is_test"].to_numpy()
    hmm_conf = frame["hmm_confidence"].to_numpy(float)
    baselines: Dict[str, Dict[str, Any]] = {"Naive (train base rate)": {}, "HMM confidence": {}}
    train_slice = targets.iloc[: int(train_window)]
    for k in horizons:
        ycol = targets[f"y_{k}"].to_numpy(float)
        tr = train_slice[f"y_{k}"].to_numpy(float)
        tr = tr[np.isfinite(tr)]
        if tr.size:
            base_rate = float(tr.mean())
        else:
            fin = ycol[np.isfinite(ycol)]
            base_rate = float(fin.mean()) if fin.size else 0.5
        m = test_mask & np.isfinite(ycol)
        if int(m.sum()) >= 5:
            baselines["Naive (train base rate)"][str(k)] = evaluate_persistence(
                ycol[m], np.full(int(m.sum()), base_rate)
            )
            m2 = m & np.isfinite(hmm_conf)
            baselines["HMM confidence"][str(k)] = evaluate_persistence(ycol[m2], hmm_conf[m2])

    # Per-bar forecasts from the final full-window fit (for display, not for metrics).
    disp = frame.copy()
    hsmm_full = HSMM(config=hsmm_cfg).fit(regimes_list)
    surv = np.full((len(frame), len(horizons)), np.nan)
    for i in range(len(frame)):
        out = hsmm_full.predict_persistence(regimes_list, idx=i, horizons=horizons)
        for j, k in enumerate(horizons):
            surv[i, j] = out.get(f"hsmm_survival_{k}", np.nan)
    for j, k in enumerate(horizons):
        disp[f"hsmm_survival_{k}"] = surv[:, j]

    remaining: Dict[str, Any] = {
        "HSMM": hsmm_full.predict_remaining_duration(regimes_list),
    }
    next_regimes: Dict[str, Dict[str, float]] = {
        "HSMM": {k: float(v) for k, v in hsmm_full.predict_next_regime(regimes_list).items()
                 if k.startswith("hsmm_next_")},
    }
    for v in selected:
        slug = PERSISTENCE_SLUG[v]
        feats = variant_feats[v]
        model = NonHomogeneousHSMM(config=variant_cfgs[v]).fit(
            regimes_list, feats, hsmm=hsmm_full
        )
        surv = np.full((len(frame), len(horizons)), np.nan)
        for i in range(len(frame)):
            out = model.predict_persistence(regimes_list, idx=i, horizons=horizons, features=feats)
            for j, k in enumerate(horizons):
                surv[i, j] = out.get(f"nhsmm_survival_{k}", np.nan)
        for j, k in enumerate(horizons):
            disp[f"{slug}_survival_{k}"] = surv[:, j]
        remaining[v] = model.predict_remaining_duration(regimes_list, features=feats)
        next_regimes[v] = {
            k: float(val) for k, val in model.predict_next_regime(
                regimes_list, features=feats
            ).items() if k.startswith("nhsmm_next_")
        }

    return {
        "frame": disp,
        "metrics": metrics,
        "baselines": baselines,
        "targets": targets,
        "wf_predictions": wf_preds,
        "horizons": horizons,
        "variants": selected,
        "remaining": remaining,
        "next_regimes": next_regimes,
        "cpd_note": cpd_note,
        "n_bars": int(len(frame)),
        "duration_distribution": str(duration_distribution),
        "max_duration_bars": int(max_duration_bars),
        "walk_forward": {
            "train_window_bars": int(train_window),
            "test_stride": int(test_stride),
            "retrain_frequency": int(retrain_frequency),
        },
    }


def page_regime_persistence(ctx: Dict[str, Any]) -> None:
    st.header("Regime persistence (duration models)")
    st.caption(
        "Research only. These are forecasts of how likely the *current* regime is to "
        "survive a given horizon - duration/persistence probabilities, not trade signals. "
        "Everything is scored walk-forward on held-out bars."
    )
    detector = get_detector(ctx["model_path"], ctx["data_path"])
    if detector is None:
        st.error("The model bundle exists but could not be loaded.")
        return

    st.sidebar.subheader("Regime persistence")
    bars = st.sidebar.slider("Candles to analyse", 1000, 8000, 4000, step=500)
    duration_distribution = st.sidebar.selectbox(
        "Duration distribution", ["negative_binomial", "poisson", "empirical"]
    )
    max_duration_bars = st.sidebar.slider(
        "Max regime duration (bars, 72h = 288)", 48, 576, 288, step=24
    )
    st.sidebar.subheader("Walk-forward")
    train_window = st.sidebar.slider("Train window (bars)", 500, 5000, 2000, step=250)
    test_stride = st.sidebar.slider("Test stride (bars)", 6, 96, 24, step=6)
    retrain_frequency = st.sidebar.slider("Retrain every (bars)", 24, 384, 96, step=24)
    st.sidebar.subheader("Ablations (NH covariates)")
    variants = st.sidebar.multiselect(
        "NH variants to evaluate",
        list(PERSISTENCE_VARIANTS),
        default=["NH base (no CPD)", "NH +both"],
        help=(
            "CUSUM/BOCPD scores enter the hazard model only as covariates. Comparing "
            "base vs +CPD variants measures how much change-detection information they add."
        ),
    )

    ohlcv = data_tail(ctx, n=bars)
    if ohlcv is None or ohlcv.empty:
        st.warning(
            "No usable OHLCV data, so there is no series to model. Upload a CSV/Parquet "
            "file in the sidebar, or fix the data path."
        )
        return

    cfg = ctx["cfg"]
    hsmm_block = cfg.get("hsmm") or {}
    horizons = tuple(
        int(h) for h in (hsmm_block.get("horizons") or [1, 4, 8, 12, 24, 48, 96])
    )

    cd = cfg.get("change_detection") or {}
    engine_cfg = dict(cd.get("engine") or {})
    cusum_cfg = dict(cd.get("cusum") or {})
    bocpd_cfg = dict(cd.get("bocpd") or {})
    config_center = (
        (((cd.get("input_overrides") or {}).get("realized_vol") or {}).get("cusum") or {})
    ).get("center_window")
    cd_args = (
        str(cd.get("input_name") or "log_return_1"),
        int(engine_cfg.get("agreement_window_bars", 8)),
        int(engine_cfg.get("min_separation_bars", 12)),
        int(engine_cfg.get("hmm_transition_tolerance_bars", 4)),
        int(cd.get("vol_window") or 96),
        float(cusum_cfg.get("h", 5.0)),
        float(cusum_cfg.get("k", 1.25)),
        int(cusum_cfg.get("cooldown_bars", 12)),
        float(bocpd_cfg.get("change_threshold", 0.05)),
        float(bocpd_cfg.get("expected_run_length") or 100.0),
        bool(engine_cfg.get("require_direction_agreement", True)),
        float(config_center) if config_center else None,
        cd,
    )

    bundle = compute_persistence_bundle(
        ohlcv,
        ctx["model_path"],
        duration_distribution,
        int(max_duration_bars),
        horizons,
        int(train_window),
        int(test_stride),
        int(retrain_frequency),
        tuple(variants),
        cd_args,
    )
    if bundle.get("error"):
        st.error(bundle["error"])
        return
    if bundle.get("cpd_note"):
        st.info(bundle["cpd_note"])

    frame: pd.DataFrame = bundle["frame"]
    horizons = bundle["horizons"]
    last = frame.iloc[-1]
    h_rem = bundle["remaining"]["HSMM"]

    st.subheader("Latest reading")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current regime", str(last["regime"]))
    c2.metric("Regime age", f"{int(last['regime_age_bars'])} bars")
    c3.metric("E[remaining]", f"{float(h_rem['hsmm_expected_remaining_bars']):.1f} bars")
    c4.metric("Median remaining", f"{float(h_rem['hsmm_median_remaining_bars']):.1f} bars")
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("HMM confidence", f"{float(last['hmm_confidence']):.1%}")
    surv_6h = last.get("hsmm_survival_24")
    if surv_6h is not None and np.isfinite(surv_6h):
        c6.metric("P(survive 6h)", f"{float(surv_6h):.1%}")
    end_24h = last.get("hsmm_survival_96")
    if end_24h is not None and np.isfinite(end_24h):
        c7.metric("P(end within 24h)", f"{1.0 - float(end_24h):.1%}")
    c8.metric("Bars evaluated", f"{bundle['n_bars']:,}")

    st.subheader("Probability the current regime survives")
    rows = []
    for k in horizons:
        label = f"{k} bars" + (f" ({PERSISTENCE_END_BEFORE[k]})" if k in PERSISTENCE_END_BEFORE else "")
        row: Dict[str, Any] = {"horizon": label}
        h_val = last.get(f"hsmm_survival_{k}")
        row["HSMM"] = float(h_val) if h_val is not None and np.isfinite(h_val) else None
        for v in bundle["variants"]:
            val = last.get(f"{PERSISTENCE_SLUG[v]}_survival_{k}")
            row[v] = float(val) if val is not None and np.isfinite(val) else None
        row["HMM confidence (proxy)"] = float(last["hmm_confidence"])
        if k in PERSISTENCE_END_BEFORE:
            row["P(end within horizon) - HSMM"] = (
                1.0 - row["HSMM"] if row["HSMM"] is not None else None
            )
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "Survival probabilities are conditional on the regime having already lasted as "
        "long as it has: older regimes are expected to end sooner."
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Expected remaining duration")
        rem_rows = [
            {
                "model": "HSMM",
                "expected bars": float(h_rem["hsmm_expected_remaining_bars"]),
                "median bars": float(h_rem["hsmm_median_remaining_bars"]),
            }
        ]
        for v in bundle["variants"]:
            r = bundle["remaining"][v]
            rem_rows.append(
                {
                    "model": v,
                    "expected bars": float(r.get("nhsmm_expected_remaining_bars", np.nan)),
                    "median bars": float(r.get("nhsmm_median_remaining_bars", np.nan)),
                }
            )
        st.dataframe(pd.DataFrame(rem_rows), hide_index=True, width="stretch")

    with right:
        st.subheader("Next-regime probabilities")
        nxt_rows = []
        for state in PERSISTENCE_STATES:
            row = {"next regime": state}
            for model_name, vals in bundle["next_regimes"].items():
                row[model_name] = float(vals.get(f"{'hsmm' if model_name == 'HSMM' else 'nhsmm'}_next_{state.lower()}_prob", np.nan))
            nxt_rows.append(row)
        st.dataframe(pd.DataFrame(nxt_rows), hide_index=True, width="stretch")

    st.subheader("Walk-forward evaluation")
    st.caption(
        f"Refit every {bundle['walk_forward']['retrain_frequency']} bars over a "
        f"{bundle['walk_forward']['train_window_bars']:,}-bar rolling training window; "
        f"scored every {bundle['walk_forward']['test_stride']} bars on held-out data only. "
        "Lower Brier/log-loss is better; higher ROC-AUC/accuracy is better."
    )
    metric_names = [
        "brier", "log_loss", "roc_auc", "ece",
        "accuracy", "balanced_accuracy", "precision", "recall", "f1",
    ]
    metric_choice = st.selectbox("Metric", metric_names, index=0)
    series_rows = []
    for group, source in list(bundle["metrics"].items()) + list(bundle["baselines"].items()):
        for k in horizons:
            cell = (source or {}).get(str(k)) or {}
            val = cell.get(metric_choice)
            if val is not None and np.isfinite(val):
                series_rows.append({"model": group, "horizon": k, "value": float(val)})
    if series_rows:
        eval_df = pd.DataFrame(series_rows)
        chart = (
            alt.Chart(eval_df)
            .mark_line(point=True)
            .encode(
                x=alt.X("horizon:O", title="Horizon (bars)"),
                y=alt.Y("value:Q", title=metric_choice),
                color=alt.Color("model:N", title="Model"),
                tooltip=["model", "horizon", alt.Tooltip("value:Q", format=".4f")],
            )
            .properties(height=360)
        )
        st.altair_chart(chart, width="stretch")
    else:
        st.info("No metric values were produced for this configuration.")

    with st.expander("Full metric tables"):
        for group, source in list(bundle["metrics"].items()) + list(bundle["baselines"].items()):
            if not source:
                continue
            st.markdown(f"**{group}**")
            rows = []
            for k in horizons:
                cell = source.get(str(k)) or {}
                if cell:
                    rows.append({"horizon": k, **cell})
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    with st.expander("Calibration (reliability)"):
        h_pick = st.selectbox(
            "Horizon",
            horizons,
            index=horizons.index(24) if 24 in horizons else 0,
        )
        preds = bundle["wf_predictions"]["HSMM"]
        ycol = bundle["targets"][f"y_{h_pick}"].to_numpy(float)
        pcol = preds[f"persistence_{h_pick}"].to_numpy(float)
        mask = preds["is_test"].to_numpy() & np.isfinite(ycol) & np.isfinite(pcol)
        if int(mask.sum()) < 20:
            st.info("Not enough held-out points for a calibration chart.")
        else:
            cal = pd.DataFrame({"p": pcol[mask], "y": ycol[mask]})
            cal["bin"] = pd.cut(cal["p"], bins=np.linspace(0.0, 1.0, 11), include_lowest=True)
            rel = (
                cal.groupby("bin", observed=True)
                .agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
                .reset_index()
                .dropna(subset=["predicted"])
            )
            st.dataframe(rel, hide_index=True, width="stretch")
            x_title = f"predicted P(survive {h_pick} bars)"
            scales = alt.Scale(domain=[0, 1])
            line = alt.Chart(pd.DataFrame({"v": [0.0, 1.0]})).mark_line(color="grey").encode(
                x=alt.X("v:Q", title=x_title, scale=scales),
                y=alt.Y("v:Q", title="observed share", scale=scales),
            )
            pts = (
                alt.Chart(rel)
                .mark_circle(size=80)
                .encode(
                    x=alt.X("predicted:Q", title=x_title, scale=scales),
                    y=alt.Y("observed:Q", title="observed share", scale=scales),
                    size=alt.Size("n:Q", title="bars in bin"),
                    tooltip=["predicted", "observed", "n"],
                )
            )
            st.altair_chart((line + pts).properties(height=360), width="stretch")

    st.subheader("Per-bar persistence forecasts")
    st.dataframe(frame.tail(200), width="stretch")
    st.download_button(
        "Download full predictions (CSV)",
        frame.to_csv().encode("utf-8"),
        file_name="regime_persistence_predictions.csv",
        mime="text/csv",
    )

    if st.button("Save persistence experiment"):
        ts = pd.Timestamp.now(tz="UTC").strftime("%Y%m%d_%H%M%S")
        outdir = ROOT / "outputs" / "hsmm" / f"experiment_{ts}"
        outdir.mkdir(parents=True, exist_ok=True)
        payload = {
            "metrics": bundle["metrics"],
            "baselines": bundle["baselines"],
            "remaining": bundle["remaining"],
            "next_regimes": bundle["next_regimes"],
        }
        (outdir / "metrics.json").write_text(
            json.dumps(payload, indent=2, default=float), encoding="utf-8"
        )
        frame.to_csv(outdir / "predictions.csv")
        (outdir / "config.json").write_text(
            json.dumps(
                {
                    "duration_distribution": bundle["duration_distribution"],
                    "max_duration_bars": bundle["max_duration_bars"],
                    "horizons": horizons,
                    "variants": bundle["variants"],
                    "walk_forward": bundle["walk_forward"],
                    "candles": int(bars),
                    "saved_at_utc": ts,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        st.success(f"Saved to `{outdir.relative_to(ROOT)}`")

    with st.expander("How this stays honest"):
        st.markdown(
            "- Every forecast is made by a model fitted only on bars *before* the "
            "prediction (`tests/test_hsmm.py::test_future_data_invariance_*` proves "
            "appending future data changes nothing).\n"
            "- Metrics come from walk-forward held-out bars only; no random splits, no "
            "tuning on the scored window.\n"
            "- CUSUM/BOCPD scores are covariates, never labels; ablations quantify what "
            "they add.\n"
            "- Persistence targets are `regime[t+k] == regime[t]` from the same filtered "
            "HMM series the rest of the app shows.\n"
            "- This is duration research, not a trading system: no PnL, no signals."
        )


def _volatility_run_settings(
    settings: Any,
    *,
    forecast_every: int,
    refit_every: int,
    max_origins: int,
) -> Any:
    """Session overrides for one run, without writing ``config/default.yaml``.

    The overrides go into the settings object, so they are part of the config hash
    written to every ledger row. That is what makes an experiment reproducible from
    its metadata even when it did not use the file's cadence.
    """
    from dataclasses import replace

    walk_forward = dict(settings.walk_forward)
    walk_forward["forecast_every_bars"] = int(forecast_every)
    walk_forward["refit_every_bars"] = int(refit_every)
    walk_forward["max_origins"] = int(max_origins)
    return replace(settings, walk_forward=walk_forward)


def page_volatility_forecast(ctx: Dict[str, Any]) -> None:
    """Volatility research page: persisted forecasts, walk-forward scores, ranking.

    Sections A-H of the research brief. The page is deliberately independent of the
    regime detector bundle and of the Timeline page: forecasts come from
    ``outputs/volatility_forecast/ledger.parquet``, and a run is an explicit action.
    """
    from src.volatility.config import model_label, settings_are_enabled
    from src.volatility.evaluation import calibration_bins, calibration_fit
    from src.volatility.reporting import (
        coverage_table,
        current_overview,
        forecast_points,
        forecast_realized_pairs,
        realised_vol_frame,
    )

    st.header("Volatility Forecast")
    st.caption(
        "Forecasts are **expected variance/volatility over the next h bars**, not price "
        "direction. Every historical forecast shown here is read from the durable ledger, "
        "so changing a config value never rewrites what a past run predicted. No trading "
        "signal, position, return or PnL is produced anywhere on this page."
    )

    flash = st.session_state.pop("_vol_flash", None)
    if flash:
        st.success(flash)
    failure_flash = st.session_state.pop("_vol_failure_flash", None)
    if failure_flash:
        st.warning(failure_flash)

    settings = volatility_settings()
    if not settings_are_enabled(settings):
        st.warning(
            "Volatility forecasting is disabled in `config/default.yaml` "
            "(`volatility_forecast.enabled: false`). The page is read-only here; enable "
            "it in the config when you want to run models."
        )
        return

    frame = ctx.get("data")
    bundle = volatility_bundle()
    joined_all = bundle.get("joined", pd.DataFrame())
    experiments = volatility_experiments()
    experiment_ids = _vol_experiment_ids(joined_all)

    # Auto-refresh: keep the ledger current to the latest loaded closed candle.
    # Disabled under pytest so headless app tests do not mutate the ledger.
    import os as _os

    data_end = (
        pd.Timestamp(frame.index[-1]) if frame is not None and not frame.empty else None
    )
    if data_end is not None and data_end.tzinfo is None:
        data_end = data_end.tz_localize("UTC")
    latest_origin = None
    if joined_all is not None and not joined_all.empty:
        origin_col = "origin_timestamp" if "origin_timestamp" in joined_all.columns else "origin"
        if origin_col in joined_all.columns:
            origins = pd.to_datetime(joined_all[origin_col], utc=True, errors="coerce").dropna()
            if not origins.empty:
                latest_origin = pd.Timestamp(origins.max())

    needs_refresh = bool(
        data_end is not None and (latest_origin is None or data_end > latest_origin)
    )
    # On-load auto-refresh is opt-in: fitting every model synchronously while
    # opening the page blocks the UI for a long time.  The explicit Run forecast
    # action below is the default path and shows progress while it fits.
    _auto_refresh_enabled = (
        bool(getattr(settings, "auto_refresh_on_load", False))
        and "PYTEST_CURRENT_TEST" not in _os.environ
    )
    if _auto_refresh_enabled and needs_refresh:
        guard_key = f"_vol_auto_{data_end.value}_{settings.config_hash()}"
        if not st.session_state.get(guard_key):
            st.session_state[guard_key] = True
            try:
                from src.volatility.registry import available_models
                from src.volatility.walk_forward import forecast_latest

                # Fit on a trailing slice: the engine's target caches scale with
                # the full history, so refreshing from 250k bars made the page
                # appear frozen.  The forecast origin is still the last closed
                # candle and only that trailing window is used causally.
                refresh_frame = frame
                window_bars = int(getattr(settings, "auto_refresh_window_bars", 15000) or 0)
                if window_bars > 0 and len(frame) > window_bars:
                    refresh_frame = frame.tail(window_bars)
                with st.spinner("Updating volatility forecast to latest closed candle..."):
                    forecast_latest(
                        refresh_frame,
                        settings=settings,
                        cfg=ctx["cfg"],
                        model_ids=list(available_models(settings)),
                        write_ledger=True,
                    )
                st.rerun()
            except Exception as exc:  # noqa: BLE001 - show stale data, don't block page
                # Allow a retry on the next rerun instead of pinning the page
                # to a stale ledger for the rest of the session.
                st.session_state.pop(guard_key, None)
                st.warning(
                    "Automatic volatility refresh to latest candle failed: "
                    f"{type(exc).__name__}: {exc}. Showing last stored ledger."
                )
    ledger_rows = 0 if joined_all is None or joined_all.empty else int(len(joined_all))
    matured_rows = (
        int(joined_all["outcome_status"].eq("matured").sum())
        if ledger_rows
        else 0
    )

    header = st.columns(6)
    header[0].metric("Ledger forecasts", f"{ledger_rows:,}")
    header[1].metric("Matured outcomes", f"{matured_rows:,}")
    header[2].metric("Experiment directories", f"{len(experiments):,}")
    header[3].metric("Candles available", f"{len(frame):,}" if frame is not None else "N/A")
    header[4].metric(
        "Ledger origin",
        _fmt_ts_short(latest_origin) if latest_origin is not None else "none",
        help="Newest forecast origin persisted in the append-only ledger.",
    )
    header[5].metric(
        "Data cutoff",
        _fmt_ts_short(data_end) if data_end is not None else "N/A",
        help="Last closed candle loaded in the sidebar.",
    )
    if needs_refresh:
        lag = (
            "no forecast origin yet"
            if latest_origin is None
            else f"{(data_end - latest_origin) / pd.Timedelta(minutes=settings.bar_minutes):,.0f} bars behind"
        )
        auto_note = (
            "Auto-refresh on page load is enabled in config and may take a while."
            if _auto_refresh_enabled
            else "Open section E and choose Run forecast to update it explicitly."
        )
        st.caption(
            f"Volatility ledger is {lag}. {auto_note} "
            "The last stored ledger remains readable in the meantime."
        )
    st.caption(
        f"Ledger `{settings.ledger_path()}` is append-only; outcomes live in "
        f"`{settings.evaluations_path()}`. The defaults in `config/default.yaml` are never "
        "written by this page."
    )

    # ---- experiment scope -----------------------------------------------------
    experiment_id = ""
    if experiment_ids:
        f1, f2 = st.columns([3, 2])
        selected_experiment = f1.selectbox(
            "Experiment scope",
            experiment_ids,
            index=0,
            key="vf_experiment",
            help="The default is the most recently generated experiment. Repeated runs "
                 "append new experiments, so pooling them would count the same origin "
                 "more than once.",
        )
        pooled = f2.checkbox(
            "Pool all experiments",
            value=False,
            key="vf_pooled",
            help="Advanced/diagnostic view. If the same origins were forecast by several "
                 "runs, pooled metrics count those rows more than once and the paired "
                 "bootstrap's dependence assumption is weakened.",
        )
        experiment_id = "" if pooled else selected_experiment
        if pooled:
            st.warning(
                "You are pooling every experiment in the ledger. Runs that share origins "
                "are counted more than once; treat the comparison and ranking below as "
                "diagnostic, not as an out-of-sample claim."
            )
    else:
        st.info(
            "No forecast ledger exists yet. Section E writes one; until then the overview, "
            "metrics and ranking below have nothing to show."
        )

    ledger_sig = _file_signature(settings.ledger_path())
    eval_sig = _file_signature(settings.evaluations_path())
    metrics_bundle = volatility_ledger_metrics(ledger_sig, eval_sig, experiment_id)
    ledger_frame = _vol_ledger_frame(joined_all, experiment_id)

    # ---- E. explicit run actions ---------------------------------------------
    # Placed first for usability: the rest of the page describes, this block produces.
    with st.expander(
        "E. Run forecast or walk-forward evaluation",
        expanded=ledger_rows == 0 or needs_refresh,
    ):
        st.caption(
            "Both actions append to the ledger and never overwrite an existing forecast. "
            "Each run receives a new experiment id; artifact files are written under "
            f"`{settings.experiments_dir()}` only when the checkbox below is on. "
            "A single latest-candle forecast fits on a trailing window of "
            f"{int(getattr(settings, 'auto_refresh_window_bars', 15000)):,} bars by default "
            "(`runtime.auto_refresh_window_bars`) so it stays responsive."
        )
        if frame is None or frame.empty:
            st.warning("No OHLCV data is loaded, so no model can be fitted. Load data in the sidebar first.")

        from src.volatility.registry import available_models

        # Only variance models are selectable here.  Auxiliary target classifiers
        # are driven by their own config flags and emitted by the target pipeline.
        model_options = list(available_models(settings))
        default_models = [m for m in model_options if m != "lstm"] or model_options
        chosen_models = st.multiselect(
            "Models",
            model_options,
            default=default_models,
            format_func=model_label,
            key="vf_run_models",
            help="The historical-volatility baseline is mandatory and always included.",
        )
        action = st.radio(
            "Action",
            ["Forecast at the latest closed bar", "Walk-forward evaluation"],
            horizontal=True,
            key="vf_run_action",
        )
        window_bars: Optional[int] = None
        forecast_every = int(settings.walk_forward.get("forecast_every_bars", 24))
        refit_every = settings.walk_forward.get("refit_every_bars")
        refit_every = int(refit_every) if refit_every else forecast_every
        max_origins = int(settings.walk_forward.get("max_origins", 400))
        available_bars = 0 if frame is None else len(frame)
        if action.startswith("Forecast"):
            latest_window = int(getattr(settings, "auto_refresh_window_bars", 15000) or 0)
            if latest_window > 0 and available_bars > 0:
                window_bars = min(available_bars, latest_window)
        if action.startswith("Walk-forward"):
            choices: List[tuple] = []
            for label, bars in (
                ("Last 6,000 bars", 6000),
                ("Last 15,000 bars", 15000),
                ("Last 30,000 bars", 30000),
                ("Last 50,000 bars", 50000),
                ("All available bars", available_bars),
            ):
                if 0 < bars <= available_bars and (label, bars) not in choices:
                    choices.append((label, bars))
            if not choices:
                choices = [("All available bars", max(available_bars, 1))]
            r1, r2, r3, r4 = st.columns(4)
            window_label = r1.selectbox(
                "Evaluation window",
                [label for label, _ in choices],
                index=min(1, len(choices) - 1),
                key="vf_run_window",
                help="The window is a trailing slice of the active candles. Training rows "
                     "still expand within that slice; nothing before the slice is used.",
            )
            window_bars = dict(choices)[window_label]
            forecast_every = int(
                r2.number_input(
                    "Forecast every (bars)", min_value=1, max_value=672,
                    value=min(forecast_every, 672), step=1, key="vf_run_every",
                )
            )
            refit_every = int(
                r3.number_input(
                    "Refit every (bars)", min_value=1, max_value=5000,
                    value=min(max(refit_every, forecast_every), 5000), step=1,
                    key="vf_run_refit",
                )
            )
            max_origins = int(
                r4.number_input(
                    "Max origins", min_value=1, max_value=5000,
                    value=min(max_origins, 5000), step=1, key="vf_run_max_origins",
                )
            )
            st.caption(
                "Refitting less often than forecasting keeps the model parameters fixed "
                "between refits while new forecasts are still issued at every origin; both "
                "cadences are written to the experiment metadata."
            )
        a1, a2 = st.columns(2)
        write_artifacts = a1.checkbox(
            "Write experiment artifacts and CSV exports",
            value=True,
            key="vf_run_write_artifacts",
        )
        overwrite = a2.checkbox(
            "Overwrite an existing experiment directory",
            value=False,
            key="vf_run_overwrite",
            disabled=not write_artifacts,
            help="Only affects the experiment directory. The shared ledger remains "
                 "append-only: this checkbox cannot replace an existing forecast row.",
        )

        run_clicked = st.button(
            "Run forecast" if action.startswith("Forecast") else "Run walk-forward evaluation",
            type="primary",
            key="vf_run_button",
            disabled=not chosen_models or frame is None or frame.empty,
        )
        if run_clicked:
            import time as _time

            run_settings = _volatility_run_settings(
                settings,
                forecast_every=forecast_every,
                refit_every=refit_every,
                max_origins=max_origins,
            )
            run_frame = frame if window_bars is None else frame.tail(int(window_bars))
            required = run_settings.min_history_bars + run_settings.max_horizon_bars
            if run_frame is None or len(run_frame) < required:
                st.error(
                    f"The selected window has {0 if run_frame is None else len(run_frame)} "
                    f"candles; this configuration needs at least {required}."
                )
            else:
                progress = st.progress(0.0, text="Starting...")

                def _on_progress(fraction: float, message: str) -> None:
                    progress.progress(
                        float(np.clip(fraction, 0.0, 1.0)), text=str(message)
                    )

                started = _time.perf_counter()
                try:
                    if action.startswith("Forecast"):
                        from src.volatility.walk_forward import forecast_latest

                        result = forecast_latest(
                            run_frame,
                            settings=run_settings,
                            cfg=ctx["cfg"],
                            model_ids=chosen_models,
                            write_ledger=True,
                            progress=_on_progress,
                        )
                    else:
                        from src.volatility.walk_forward import run_walk_forward

                        result = run_walk_forward(
                            run_frame,
                            settings=run_settings,
                            cfg=ctx["cfg"],
                            model_ids=chosen_models,
                            write_ledger=True,
                            progress=_on_progress,
                        )
                    elapsed = _time.perf_counter() - started
                    n_failures = 0 if result.failures is None else int(len(result.failures))
                    message = (
                        f"Experiment {result.metadata.get('experiment_id')} finished in "
                        f"{elapsed:,.1f}s: {result.metadata.get('n_forecasts', 0):,} forecasts, "
                        f"{result.metadata.get('n_evaluations', 0):,} matured outcomes, "
                        f"{n_failures} model-level failure(s)."
                    )
                    if n_failures:
                        st.session_state["_vol_failure_flash"] = (
                            f"{n_failures} model-level failure(s) were recorded in the "
                            "experiment metadata; other models completed. See section F."
                        )
                    if write_artifacts:
                        try:
                            from src.volatility.artifacts import write_experiment

                            target = write_experiment(
                                result, run_settings, ctx["cfg"], overwrite=overwrite
                            )
                            message += f" Artifacts written to {target}."
                        except FileExistsError as exc:
                            st.warning(str(exc))
                        except Exception as exc:  # noqa: BLE001 - ledger already written
                            st.error(
                                "The forecasts were written to the ledger, but the experiment "
                                f"directory failed: {type(exc).__name__}: {exc}"
                            )
                    st.session_state["_vol_flash"] = message
                    st.rerun()
                except Exception as exc:  # noqa: BLE001 - report, keep the page usable
                    progress.empty()
                    st.error(f"Run failed: {type(exc).__name__}: {exc}")

    # ---- B. horizon ----------------------------------------------------------
    st.subheader("B. Horizon")
    horizon_labels = list(settings.horizon_bars)
    default_horizon = (
        settings.primary_horizon
        if settings.primary_horizon in horizon_labels
        else horizon_labels[0]
    )
    horizon_label = st.selectbox(
        "Forecast horizon",
        horizon_labels,
        index=horizon_labels.index(default_horizon),
        format_func=lambda value: f"{value} ({settings.horizon_bars[value]} bars)",
        key="vf_horizon",
        help="The 6h (24-bar) horizon is the primary research horizon. Every section "
             "below follows this selection unless it explicitly says otherwise.",
    )
    st.caption(
        f"Target: RV(t,h) = sum of the next {settings.horizon_bars[horizon_label]} squared "
        f"one-bar log returns. Variance is in fraction^2; volatility is its square root; "
        f"annualisation multiplies per-bar variance by {settings.annualization_bars:,.0f} "
        "before taking the square root."
    )

    # ---- A. current overview -------------------------------------------------
    st.subheader("A. Current forecast overview")
    horizon_frame = (
        ledger_frame.loc[ledger_frame["horizon_label"] == horizon_label].copy()
        if not ledger_frame.empty
        else pd.DataFrame()
    )
    if horizon_frame.empty:
        st.info(
            f"No ledger rows for the {horizon_label} horizon in this scope. Run a forecast "
            "in section E, or choose a different experiment."
        )
    else:
        overview = current_overview(horizon_frame, horizon_label)
        if overview.empty:
            st.info("The selected rows do not yield a latest forecast per model.")
        else:
            data_end = pd.Timestamp(frame.index[-1]) if frame is not None and not frame.empty else None
            ages: List[float] = []
            for origin in overview["origin"]:
                if data_end is None:
                    ages.append(np.nan)
                else:
                    ages.append((data_end - pd.Timestamp(origin)) / pd.Timedelta(hours=1))
            display = pd.DataFrame(
                {
                    "model": overview["model"],
                    "origin (UTC)": overview["origin"].map(_fmt_ts_short),
                    "forecast vol (ann.)": overview["forecast_vol_annualized"].map(_fmt_pct),
                    "h-bar vol": overview["forecast_vol"].map(lambda value: _fmt_pct(value, 3)),
                    "h-bar move ($)": _fmt_price_moves(
                        frame, overview["origin"], overview["forecast_vol"]
                    ),
                    "vol regime": overview.get("vol_regime_class", pd.Series([None]*len(overview))).fillna("N/A"),
                    "P(up/down/flat)": [
                        "/".join([_fmt_pct(overview.get(c, pd.Series([np.nan]*len(overview))).iloc[k], 2) for c in ["p_up","p_down","p_flat"]])
                        if any(pd.notna(overview.get(c, pd.Series([np.nan]*len(overview))).iloc[k]) for c in ["p_up","p_down","p_flat"]) else "N/A"
                        for k in range(len(overview))
                    ],
                    "P(spike)/P(contract)": [
                        (f"{_fmt_pct(overview.get('p_spike', pd.Series([np.nan]*len(overview))).iloc[k],2)}/" 
                         f"{_fmt_pct(overview.get('p_contraction', pd.Series([np.nan]*len(overview))).iloc[k],2)}")
                        if any(pd.notna(overview.get(c, pd.Series([np.nan]*len(overview))).iloc[k]) for c in ["p_spike","p_contraction"]) else "N/A"
                        for k in range(len(overview))
                    ],
                    "realised vol (ann.)": overview["realized_vol_annualized"].map(_fmt_pct),
                    "regime at origin": overview["regime"].fillna("N/A"),
                    "origin age (h)": [f"{value:.1f}" if np.isfinite(value) else "N/A" for value in ages],
                    "outcome": overview["outcome_status"].fillna("immature"),
                    "version": overview["model_version"],
                    "config": overview["config_hash"].astype(str).str.slice(0, 8),
                }
            )
            st.dataframe(display, hide_index=True, width="stretch")
            st.caption(
                "`h-bar move ($)` is the one-sigma expected move in quote currency at "
                "that forecast's origin close (h-bar vol × close then), e.g. 1.8% on a "
                "$50,000 bar is about $900. It is the expected magnitude, not direction."
            )
            latest = overview["origin"].max()
            if data_end is not None and latest is not None:
                age_hours = (data_end - pd.Timestamp(latest)) / pd.Timedelta(hours=1)
                if age_hours > settings.bar_minutes / 60.0:
                    st.info(
                        f"The newest forecast in this scope originates {age_hours:,.1f} h "
                        "before the latest candle. Run section E to issue forecasts at the "
                        "latest closed bar; existing rows are kept."
                    )
            st.caption(
                "A forecast for horizon h is an expectation over the h bars *after* its "
                "origin. An immature row has no realised outcome yet and is never scored; "
                "'immature' is not a zero error."
            )

    # ---- C. forecast vs realised --------------------------------------------
    st.subheader("C. Forecast vs realised volatility")
    chart_models = _vol_model_options(horizon_frame)
    if not chart_models or frame is None or frame.empty:
        st.info(
            "This chart needs both a forecast in the ledger and loaded candles for the "
            "realised side."
        )
    else:
        c1, c2 = st.columns([2, 1])
        chart_model = c1.selectbox(
            "Model to display",
            chart_models,
            index=(
                chart_models.index("har_rv")
                if "har_rv" in chart_models
                else (chart_models.index("historical") if "historical" in chart_models else 0)
            ),
            format_func=model_label,
            key="vf_chart_model",
        )
        bars_shown = c2.selectbox(
            "Bars shown", [500, 1000, 2000, 5000], index=1, key="vf_chart_bars"
        )
        realised = realised_vol_frame(frame, settings).tail(bars_shown).copy()
        realised["timestamp"] = realised.index
        realised["realized_vol_pct"] = realised["realized_vol_annualized"] * 100.0
        points = forecast_points(
            horizon_frame,
            model_id=chart_model,
            horizon_label=horizon_label,
            bar_minutes=settings.bar_minutes,
        )
        if not points.empty:
            window_start = realised.index[0]
            in_window = points.loc[
                (points["origin_timestamp"] >= window_start)
                | (points["maturity_timestamp"] >= window_start)
            ].copy()
            if in_window.empty:
                st.warning(
                    f"Every {horizon_label} forecast for this model matured before "
                    f"{_fmt_ts_short(window_start)}, the start of the {bars_shown:,}-bar "
                    "window. Increase **Bars shown** to see them. They are shown from the "
                    "ledger as issued; none is recomputed with current parameters."
                )
            points = in_window
            points["forecast_vol_pct"] = points["forecast_volatility_annualized"] * 100.0
            points["realized_vol_pct"] = (
                pd.to_numeric(points["realized_volatility_annualized"], errors="coerce") * 100.0
            )
            if "forecast_variance_low" in points.columns and "forecast_variance_high" in points.columns:
                points["vol_low_pct"] = np.sqrt(points["forecast_variance_low"].clip(lower=0).astype(float)) * 100.0
                points["vol_high_pct"] = np.sqrt(points["forecast_variance_high"].clip(lower=0).astype(float)) * 100.0
        layers: List[alt.Chart] = []
        if not realised.empty:
            layers.append(
                alt.Chart(realised)
                .mark_line(color="#4C78A8", strokeWidth=2.0)
                .encode(
                    x=alt.X(
                        "timestamp:T",
                        title=None,
                        axis=alt.Axis(format=TS_AXIS_FMT, labelOverlap="greedy"),
                    ),
                    y=alt.Y(
                        "realized_vol_pct:Q",
                        title="annualised volatility (%)",
                        scale=alt.Scale(zero=False),
                    ),
                    tooltip=[
                        alt.Tooltip("timestamp:T", title="bar", format=TS_TIP_FMT),
                        alt.Tooltip("realized_vol_pct:Q", title="realised vol (%)", format=".3f"),
                    ],
                )
            )
        if not points.empty and "vol_low_pct" in points.columns and "vol_high_pct" in points.columns and points[["vol_low_pct","vol_high_pct"]].notna().any().any():
            band = alt.Chart(points).mark_area(opacity=0.15, color="#F58518").encode(
                x=alt.X("origin_timestamp:T", title=None),
                y=alt.Y("vol_low_pct:Q", scale=alt.Scale(zero=False)),
                y2=alt.Y2("vol_high_pct:Q"),
                tooltip=[
                    alt.Tooltip("origin_timestamp:T", title="forecast origin", format=TS_TIP_FMT),
                    alt.Tooltip("vol_low_pct:Q", title="vol low (% ann.)", format=".3f"),
                    alt.Tooltip("vol_high_pct:Q", title="vol high (% ann.)", format=".3f"),
                ],
            )
            layers.append(band)
        if not points.empty:
            layers.append(
                alt.Chart(points)
                .mark_point(filled=True, size=85, shape="circle", color="#F58518")
                .encode(
                    x=alt.X("origin_timestamp:T", title=None),
                    y=alt.Y("forecast_vol_pct:Q", scale=alt.Scale(zero=False)),
                    tooltip=[
                        alt.Tooltip("origin_timestamp:T", title="forecast origin", format=TS_TIP_FMT),
                        alt.Tooltip("maturity_timestamp:T", title="matures", format=TS_TIP_FMT),
                        alt.Tooltip("forecast_vol_pct:Q", title="forecast vol (% ann.)", format=".3f"),
                        alt.Tooltip("forecast_volatility:Q", title="h-bar vol (fraction)", format=".5f"),
                        alt.Tooltip("outcome_status:N", title="outcome"),
                    ],
                )
            )
            matured = points.loc[points["realized_vol_pct"].notna()].copy()
            matured["outcome_timestamp"] = pd.to_datetime(matured["outcome_end"], utc=True)
            matured = matured.loc[matured["outcome_timestamp"].notna()]
            if not matured.empty:
                layers.append(
                    alt.Chart(matured)
                    .mark_point(filled=False, size=110, shape="diamond", strokeWidth=1.5,
                                color="#E45756")
                    .encode(
                        x=alt.X("outcome_timestamp:T", title=None),
                        y=alt.Y("realized_vol_pct:Q", scale=alt.Scale(zero=False)),
                        tooltip=[
                            alt.Tooltip("outcome_timestamp:T", title="realised at", format=TS_TIP_FMT),
                            alt.Tooltip("realized_vol_pct:Q", title="realised vol (% ann.)", format=".3f"),
                            alt.Tooltip("qlike_loss:Q", title="QLIKE", format=".4f"),
                        ],
                    )
                )
        if layers:
            st.altair_chart(
                alt.layer(*layers).properties(height=380).resolve_scale(color="independent"),
                width="stretch",
            )
        st.caption(
            "Orange circles are forecasts at their origin; red hollow diamonds are the "
            "realised value at maturity. They are different observations: the forecast is "
            "never drawn as if it were realised at the origin. The shaded band (where present) "
            "is an empirical quantile interval, not a calibrated predictive interval."
        )
        if not points.empty:
            table = pd.DataFrame(
                {
                    "origin (UTC)": points["origin_timestamp"].map(_fmt_ts_short),
                    "matures (UTC)": points["maturity_timestamp"].map(_fmt_ts_short),
                    "forecast vol (ann.)": points["forecast_volatility_annualized"].map(_fmt_pct),
                    "h-bar vol": points["forecast_volatility"].map(lambda value: _fmt_pct(value, 3)),
                    "h-bar move ($)": _fmt_price_moves(
                        frame, points["origin_timestamp"], points["forecast_volatility"]
                    ),
                    "realised vol (ann.)": points["realized_volatility_annualized"].map(_fmt_pct),
                    "QLIKE": points["qlike_loss"].map(lambda value: _fmt_num(value, 4)),
                    "outcome": points["outcome_status"].fillna("immature"),
                }
            )
            st.dataframe(table.tail(20), hide_index=True, width="stretch")
            st.caption(
                "`h-bar move ($)` is the one-sigma expected move at the forecast origin's "
                "close (h-bar vol × close then), not a direction or a guarantee."
            )
            st.download_button(
                "Download this model's forecasts (CSV)",
                data=points.to_csv(index=False).encode("utf-8"),
                file_name=f"volatility_forecasts_{chart_model}_{horizon_label}.csv",
                mime="text/csv",
                key="vf_download_model_forecasts",
            )

    # ---- D. comparison -------------------------------------------------------
    st.subheader("D. Comparison with the historical baseline")
    metrics = metrics_bundle.get("metrics", pd.DataFrame())
    comparisons = metrics_bundle.get("comparisons", pd.DataFrame())
    if metrics is None or metrics.empty:
        st.info("No matured, scored forecasts in this scope, so no comparison exists yet.")
    else:
        metrics_h = metrics.loc[metrics["horizon_label"] == horizon_label].copy()
        comparisons_h = (
            comparisons.loc[comparisons["horizon_label"] == horizon_label].copy()
            if comparisons is not None and not comparisons.empty
            else pd.DataFrame()
        )
        merged = metrics_h.copy()
        if not comparisons_h.empty:
            merged = merged.merge(
                comparisons_h[
                    [
                        "model_id",
                        "n_pairs",
                        "mean_delta_qlike",
                        "ci_low",
                        "ci_high",
                        "p_value",
                        "relative_improvement",
                        "statistically_supported",
                        "claim_improvement",
                        "reason",
                    ]
                ],
                on="model_id",
                how="left",
                suffixes=("", "_comparison"),
            )
        def _comparison_text(row: pd.Series) -> str:
            if str(row["model_id"]) == "historical":
                return "baseline"
            baseline = _opt_float(row.get("mean_delta_qlike"))
            if baseline is None:
                return "N/A (insufficient pairs)"
            ci_low = _opt_float(row.get("ci_low"))
            ci_high = _opt_float(row.get("ci_high"))
            if ci_low is None or ci_high is None:
                return "N/A (no bootstrap CI)"
            return f"{baseline:+.4f} QLIKE [{ci_low:+.4f}, {ci_high:+.4f}]"

        def _supported_text(row: pd.Series) -> str:
            if str(row["model_id"]) == "historical":
                return "—"
            claim = row.get("claim_improvement")
            if claim is True:
                return "supported"
            supported = row.get("statistically_supported")
            if supported is True:
                return "significant, below materiality"
            return "not supported"

        # A ledger containing only the mandatory baseline produces no paired rows at
        # all.  Reading `merged["p_value"]` unconditionally then raises; a single-model
        # experiment is a normal state (the run action explicitly allows it).
        p_values = (
            merged["p_value"]
            if "p_value" in merged.columns
            else pd.Series([None] * len(merged), index=merged.index)
        )
        display = pd.DataFrame(
            {
                "model": merged["model_id"].map(model_label),
                "n scored": merged["n"].fillna(0).astype(int),
                "QLIKE": merged["qlike"].map(lambda value: _fmt_num(value, 4)),
                "excluded": merged["qlike_excluded"].fillna(0).astype(int),
                "MAE (vol)": merged["mae"].map(lambda value: _fmt_num(value, 7)),
                "RMSE (vol)": merged["rmse"].map(lambda value: _fmt_num(value, 7)),
                "bias (vol)": merged["bias"].map(lambda value: _fmt_num(value, 8)),
                "paired vs historical": merged.apply(_comparison_text, axis=1),
                "p": p_values.map(lambda value: _fmt_num(value, 4)),
                "claim": merged.apply(_supported_text, axis=1),
                "N/A reason": merged["qlike_reason"].fillna(""),
            }
        )
        st.dataframe(display, hide_index=True, width="stretch")
        st.caption(
            "Lower QLIKE is better. The comparison uses only origins where both models have "
            "a matured forecast, and a circular block bootstrap with block length >= h. An "
            "improvement is claimed only when the bootstrap interval is wholly below zero, "
            f"p < 0.05 and the relative gain is at least "
            f"{float(settings.evaluation.get('min_relative_improvement', 0.02)):.0%}. "
            "The baseline row is the comparator, never a claim."
        )
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Download metrics (CSV)",
            data=metrics_h.to_csv(index=False).encode("utf-8"),
            file_name=f"volatility_metrics_{horizon_label}.csv",
            mime="text/csv",
            key="vf_download_metrics",
        )
        if not comparisons_h.empty:
            dl2.download_button(
                "Download paired comparisons (CSV)",
                data=comparisons_h.to_csv(index=False).encode("utf-8"),
                file_name=f"volatility_comparisons_{horizon_label}.csv",
                mime="text/csv",
                key="vf_download_comparisons",
            )

    # ---- F. walk-forward metrics --------------------------------------------
    st.subheader("F. Walk-forward metrics")
    tabs = st.tabs(
        ["By horizon", "By regime", "By volatility level", "By period", "Coverage", "Failures"]
    )
    with tabs[0]:
        if metrics is None or metrics.empty:
            st.info("No matured forecasts to score.")
        else:
            horizon_display = metrics.copy()
            horizon_display.insert(0, "model", horizon_display["model_id"].map(model_label))
            st.dataframe(
                horizon_display[
                    [
                        "model", "horizon_label", "horizon_bars", "n", "qlike", "qlike_n",
                        "qlike_excluded", "mae", "rmse", "bias", "qlike_reason",
                    ]
                ],
                hide_index=True,
                width="stretch",
            )
            plot_data = metrics.loc[metrics["qlike"].notna()].copy()
            if not plot_data.empty:
                plot_data["model"] = plot_data["model_id"].map(model_label)
                chart = (
                    alt.Chart(plot_data)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X("horizon_label:N", title="horizon", sort=horizon_labels),
                        y=alt.Y("qlike:Q", title="out-of-sample QLIKE"),
                        color=alt.Color("model:N", title=None),
                        tooltip=[
                            alt.Tooltip("model:N", title="model"),
                            alt.Tooltip("horizon_label:N", title="horizon"),
                            alt.Tooltip("qlike:Q", title="QLIKE", format=".4f"),
                            alt.Tooltip("qlike_n:Q", title="scored", format=".0f"),
                        ],
                    )
                    .properties(height=320)
                )
                st.altair_chart(chart, width="stretch")
            st.caption(
                "QLIKE = y/f - log(y/f) - 1 on realised and forecast variance, with ratios "
                "clipped for numerical safety. Rows with a zero/non-finite forecast are "
                "excluded and counted; an undefined metric is `N/A` with a reason, never "
                "silently zero."
            )
    for tab, frame_key, label in (
        (tabs[1], "by_regime", "regime"),
        (tabs[2], "by_volatility_level", "volatility level"),
        (tabs[3], "by_period", "chronological period"),
    ):
        with tab:
            table = metrics_bundle.get(frame_key, pd.DataFrame())
            if table is None or table.empty:
                st.info(
                    f"The {label} breakdown needs matured forecasts and regime/volatility "
                    "context. It is empty in this scope."
                )
            else:
                display = table.copy()
                display.insert(0, "model", display["model_id"].map(model_label))
                st.dataframe(display, hide_index=True, width="stretch")
                st.caption(
                    f"Counts are matured forecast rows by {label}; QLIKE is only defined "
                    "where the forecast and realised variance are both positive. This is a "
                    "descriptive breakdown, not a separate significance test."
                )
    with tabs[4]:
        coverage = coverage_table(ledger_frame)
        if coverage is None or coverage.empty:
            st.info("No coverage to report in this scope.")
        else:
            st.dataframe(coverage, hide_index=True, width="stretch")
            st.caption(
                "Immature rows are stored but never scored. Their presence is why a horizon "
                "can show fewer scored forecasts than forecast rows."
            )
    with tabs[5]:
        if not experiment_id:
            st.info("Select a single experiment to see its recorded model-level failures.")
        else:
            metadata_path = settings.experiments_dir() / experiment_id / "metadata.json"
            metadata = read_json(str(metadata_path))
            failures = (metadata or {}).get("failures") or []
            if failures:
                st.dataframe(pd.DataFrame(failures), hide_index=True, width="stretch")
                st.caption(
                    "Model-level failures are isolated: the other models still completed, "
                    "and no forecast was fabricated for the failed model."
                )
            else:
                st.success("No model-level failures were recorded for this experiment.")
            with st.expander("Experiment metadata (JSON)"):
                if metadata:
                    show_json(metadata)
                else:
                    st.info(f"No `{metadata_path}` was found.")

    # ---- G. calibration ------------------------------------------------------
    st.subheader("G. Calibration")
    st.caption(
        "Calibration asks whether a forecast of x% realised x%, not whether it moved in the "
        "right direction. The regression is descriptive: overlapping h-bar targets make "
        "its standard errors optimistic, so no significance claim is made here."
    )
    cal_models = _vol_model_options(horizon_frame)
    if not cal_models:
        st.info("No matured forecasts in this scope to calibrate.")
    else:
        chosen_cal = st.multiselect(
            "Models",
            cal_models,
            default=cal_models[: min(3, len(cal_models))],
            format_func=model_label,
            key="vf_calibration_models",
        )
        rows: List[Dict[str, Any]] = []
        pair_frames: List[pd.DataFrame] = []
        for model_id in chosen_cal:
            subset = horizon_frame.loc[
                (horizon_frame["model_id"] == model_id)
                & horizon_frame["realized_variance"].notna()
            ]
            if subset.empty:
                rows.append(
                    {
                        "model": model_label(model_id),
                        "n": 0,
                        "slope": "N/A",
                        "intercept": "N/A",
                        "R²": "N/A",
                        "note": "no matured forecasts",
                    }
                )
                continue
            fit = calibration_fit(subset)
            bins = calibration_bins(subset, settings)
            rows.append(
                {
                    "model": model_label(model_id),
                    "n": int(fit.get("n") or len(subset)),
                    "slope": _fmt_num(fit.get("slope"), 3),
                    "intercept": _fmt_num(fit.get("intercept"), 8),
                    "R²": _fmt_num(fit.get("r2"), 3),
                    "note": fit.get("reason") or (
                        "slope < 1 = forecasts too timid; > 1 = too aggressive"
                    ),
                }
            )
            if not bins.empty:
                pair_frames.append(
                    pd.DataFrame(
                        {
                            "model": model_label(model_id),
                            "predicted bin": bins["predicted_bin"],
                            "n": bins["n"],
                            "mean forecast vol": bins["mean_predicted_vol"],
                            "mean realised vol": bins["mean_realized_vol"],
                            "bias": bins["bias_vol"],
                            "MAE": bins["mae_vol"],
                        }
                    )
                )
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        pairs = pd.concat(
            [
                forecast_realized_pairs(horizon_frame, model_id=model_id,
                                        horizon_label=horizon_label)
                .assign(model=model_label(model_id))
                for model_id in chosen_cal
            ],
            ignore_index=True,
        ) if chosen_cal else pd.DataFrame()
        if not pairs.empty:
            pairs["forecast_pct"] = pairs["forecast_volatility_annualized"] * 100.0
            pairs["realized_pct"] = pairs["realized_volatility_annualized"] * 100.0
            lo_edge = float(np.nanmin([pairs["forecast_pct"].min(), pairs["realized_pct"].min()]))
            hi_edge = float(np.nanmax([pairs["forecast_pct"].max(), pairs["realized_pct"].max()]))
            if not np.isfinite(lo_edge) or not np.isfinite(hi_edge) or hi_edge <= lo_edge:
                hi_edge = lo_edge + 1.0
            guide = pd.DataFrame({"x": [lo_edge, hi_edge], "y": [lo_edge, hi_edge]})
            scatter = (
                alt.Chart(pairs)
                .mark_circle(size=45, opacity=0.65)
                .encode(
                    x=alt.X("forecast_pct:Q", title="forecast annualised vol (%)",
                            scale=alt.Scale(domain=[lo_edge, hi_edge], zero=False)),
                    y=alt.Y("realized_pct:Q", title="realised annualised vol (%)",
                            scale=alt.Scale(domain=[lo_edge, hi_edge], zero=False)),
                    color=alt.Color("model:N", title=None),
                    tooltip=[
                        alt.Tooltip("model:N", title="model"),
                        alt.Tooltip("origin_timestamp:T", title="origin", format=TS_TIP_FMT),
                        alt.Tooltip("forecast_pct:Q", title="forecast (%)", format=".3f"),
                        alt.Tooltip("realized_pct:Q", title="realised (%)", format=".3f"),
                    ],
                )
            )
            guide_chart = alt.Chart(guide).mark_line(
                color="#888888", strokeDash=[4, 4]
            ).encode(x="x:Q", y="y:Q")
            st.altair_chart(
                alt.layer(scatter, guide_chart)
                .properties(width=440, height=440)
                .resolve_scale(x="shared", y="shared"),
                width="content",
            )
            st.caption("Dashed line = 1:1. Points above it were under-forecast; below it, over-forecast.")
        if pair_frames:
            with st.expander("Calibration bins (predicted vs realised volatility)"):
                st.dataframe(pd.concat(pair_frames, ignore_index=True), hide_index=True,
                             width="stretch")

    # ---- H. ranking ----------------------------------------------------------
    st.subheader("H. Model ranking (out-of-sample only)")
    ranking = metrics_bundle.get("ranking", pd.DataFrame())
    if ranking is None or ranking.empty:
        st.info(
            "No ranking yet: a horizon needs matured forecasts before any model can be "
            f"ranked. Comparisons also require at least {int(settings.evaluation.get('min_samples', 30))} "
            "scored rows to be considered eligible."
        )
    else:
        best = ranking.loc[ranking["rank"] == 1].copy()
        if not best.empty:
            best["model"] = best["model_id"].map(model_label)
            best = best.rename(columns={"horizon_label": "horizon", "n": "scored"})
            best_columns = ["horizon", "model", "qlike", "scored"]
            if "reason" in best.columns:
                best_columns.append("reason")
            st.dataframe(
                best[best_columns],
                hide_index=True,
                width="stretch",
            )
        st.caption(
            "Ranking uses out-of-sample QLIKE only; in-sample fit never enters. Each horizon "
            "is ranked independently, so the same model does not have to win every horizon. "
            "A rank is not an improvement claim: that requires the paired block-bootstrap "
            "evidence in section D."
        )
        with st.expander("Full ranking (all models and horizons)"):
            full = ranking.copy()
            full.insert(1, "model", full["model_id"].map(model_label))
            st.dataframe(full, hide_index=True, width="stretch")
            st.download_button(
                "Download ranking (CSV)",
                data=ranking.to_csv(index=False).encode("utf-8"),
                file_name="volatility_ranking.csv",
                mime="text/csv",
                key="vf_download_ranking",
            )

    # ---- I-L: additional spec sections --------------------------------------
    st.subheader("I. Direction, spike, contraction, regime class (risk context only)")
    st.caption(
        "Auxiliary outputs are diagnostic/risk context only. They do not independently create "
        "directional signals and must not auto-increase leverage. Contraction is not breakout proof. "
        "N/A means: target disabled in config, insufficient history, or no matured outcome yet "
        "(run a full walk-forward via section E to populate hit rates)."
    )
    aux = horizon_frame.copy() if horizon_frame is not None else pd.DataFrame()
    if aux.empty:
        st.info("No horizon rows available for auxiliary targets.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        def _hit(col):
            s = pd.to_numeric(aux.get(col), errors='coerce') if col in aux.columns else pd.Series(dtype=float)
            return f"{s.mean()*100:.1f}%" if len(s.dropna()) else "N/A"
        c1.metric("Direction hit rate", _hit('direction_correct'))
        c2.metric("Spike hit rate", _hit('spike_correct'))
        c3.metric("Contraction hit rate", _hit('contraction_correct'))
        c4.metric("Regime-class hit rate", _hit('regime_correct'))
        reg_cls = metrics_bundle.get("regime_classification", {}) if isinstance(metrics_bundle, dict) else {}
        if reg_cls:
            rc1, rc2, rc3 = st.columns(3)
            rc1.metric("Regime accuracy", _fmt_pct(reg_cls.get("accuracy"), 2) if reg_cls.get("accuracy") is not None else "N/A")
            rc2.metric("Regime macro-F1", _fmt_num(reg_cls.get("macro_f1"), 4))
            rc3.metric("Transition accuracy", _fmt_pct(reg_cls.get("transition_accuracy"), 2) if reg_cls.get("transition_accuracy") is not None else "N/A")
            conf = reg_cls.get("confusion")
            if isinstance(conf, list) and conf:
                st.caption("Regime confusion matrix (rows=actual, cols=predicted counts)")
                st.dataframe(pd.DataFrame(conf), hide_index=True, width="stretch")
        show_cols = [c for c in ["origin_timestamp","model_id","horizon_label","predicted_direction","realized_direction","direction_correct","p_up","p_down","p_flat","p_spike","realized_spike","spike_correct","p_contraction","realized_contraction","contraction_correct","vol_regime_class","realized_vol_regime_class","regime_correct","forecast_variance_low","forecast_variance_high","uncertainty_method"] if c in aux.columns]
        if show_cols:
            view = aux[show_cols].sort_values("origin_timestamp").tail(200).copy()
            view["origin_timestamp"] = view["origin_timestamp"].map(_fmt_ts_short)
            st.dataframe(view, hide_index=True, width="stretch")
        else:
            st.info("Auxiliary target columns unavailable in this scope (disabled targets or old ledger rows).")

    st.subheader("J. Realized estimators and diagnostics")
    st.caption("Realized variance/proxies are in fraction^2 over the horizon; annualized vol is sqrt(per-bar variance * bars_per_year). Missing estimators remain N/A (no fabrication).")
    diag_cols = [c for c in ["origin_timestamp","model_id","horizon_label","realized_variance","realized_rv_bipower","realized_rv_parkinson","realized_rv_garman_klass","realized_rv_rogers_satchell","realized_quarticity"] if c in (horizon_frame.columns if horizon_frame is not None else [])]
    if horizon_frame is None or horizon_frame.empty or not diag_cols:
        st.info("No realized estimator diagnostics available.")
    else:
        diag = horizon_frame[diag_cols].dropna(subset=["realized_variance"]).tail(300).copy()
        if diag.empty:
            st.info("Realized estimator columns present but no matured rows in scope.")
        else:
            diag["origin_timestamp"] = pd.to_datetime(diag["origin_timestamp"], utc=True, errors="coerce")
            melt_cols = [c for c in diag.columns if c.startswith("realized_rv_") or c == "realized_variance"]
            plot_df = diag.melt(id_vars=["origin_timestamp","model_id","horizon_label"], value_vars=melt_cols, var_name="estimator", value_name="value")
            plot_df = plot_df[pd.to_numeric(plot_df["value"], errors="coerce").notna()]
            if not plot_df.empty:
                ch = alt.Chart(plot_df).mark_line().encode(
                    x=alt.X("origin_timestamp:T", title="origin", axis=alt.Axis(format=TS_AXIS_FMT)),
                    y=alt.Y("value:Q", title="realized variance (fraction^2)", scale=alt.Scale(zero=False)),
                    color=alt.Color("estimator:N", title=None),
                    tooltip=[alt.Tooltip("origin_timestamp:T", format=TS_TIP_FMT), "estimator:N", alt.Tooltip("value:Q", format=".8f")],
                ).properties(height=320)
                st.altair_chart(ch, width="stretch")
            st.dataframe(diag.tail(100).assign(origin_timestamp=lambda d: d["origin_timestamp"].map(_fmt_ts_short)), hide_index=True, width="stretch")

    st.subheader("K. Volatility of volatility / intraday / asymmetry / long-memory (diagnostics)")
    st.caption("Diagnostic-only section. Values are computed causally from available history where present; unavailable values are shown as N/A.")
    if frame is None or frame.empty:
        st.info("No loaded candle frame for diagnostics.")
    else:
        rets = np.log(frame["close"].astype(float)).diff()
        rv_short = rets.rolling(24).var()
        rv_long = rets.rolling(96).var()
        vov = rv_short.rolling(96).std()
        diag_df = pd.DataFrame({"timestamp": frame.index, "rv_24": rv_short.values, "rv_96": rv_long.values, "vol_of_vol_96": vov.values}).tail(500).dropna(subset=["rv_96"])
        if not diag_df.empty:
            m = diag_df.melt("timestamp", var_name="metric", value_name="value")
            st.altair_chart(alt.Chart(m.dropna()).mark_line().encode(x=alt.X("timestamp:T", axis=alt.Axis(format=TS_AXIS_FMT)), y=alt.Y("value:Q", scale=alt.Scale(zero=False)), color="metric:N", tooltip=[alt.Tooltip("timestamp:T", format=TS_TIP_FMT),"metric:N",alt.Tooltip("value:Q", format=".8f")]).properties(height=280), width="stretch")
        asym = pd.DataFrame({"lag":[1,2,4,8]})
        asym["corr_neg_ret_sq_next"] = [float(pd.Series(np.where(rets<0, rets, 0)).shift(l).corr(rets**2)) for l in [1,2,4,8]]
        st.dataframe(asym, hide_index=True, width="stretch")

    st.subheader("L. Structured snapshot / guardrails")
    st.caption("Read-only integration snapshot. Volatility does not independently determine directional signals, must not auto-increase leverage, and contraction is not breakout proof.")
    try:
        from src.volatility.api import latest_volatility_snapshot
        snap = latest_volatility_snapshot(settings=settings, joined=joined_all, cutoff=pd.Timestamp(frame.index[-1]) if frame is not None and not frame.empty else None)
        st.json(snap.to_dict())
    except Exception as exc:
        st.warning(f"Structured snapshot unavailable: {type(exc).__name__}: {exc}")

    # ---- artifacts -----------------------------------------------------------
    st.subheader("Experiment artifacts")
    st.caption(
        "Every explicit run can write a self-contained experiment directory (metadata, "
        "forecasts, outcomes, metrics, comparisons, ranking, breakdowns, calibration, "
        "failures, config snapshot and fit reports). The shared ledger is append-only; "
        "only the experiment directory can be overwritten, and only via the explicit "
        "checkbox in section E."
    )
    if not experiments:
        st.info(f"No experiment directories under `{settings.experiments_dir()}` yet.")
    else:
        options = [str(item["experiment_id"]) for item in experiments]
        artifact_experiment = st.selectbox(
            "Experiment directory", options, index=0, key="vf_artifact_experiment"
        )
        info = next(
            (item for item in experiments if str(item["experiment_id"]) == artifact_experiment),
            {},
        )
        a1, a2, a3 = st.columns(3)
        a1.metric("Forecasts", f"{int(info.get('n_forecasts') or 0):,}")
        a2.metric("Matured", f"{int(info.get('n_evaluations') or 0):,}")
        a3.metric("Failures", f"{int(info.get('n_failures') or 0):,}")
        st.caption(
            f"Generated {_fmt_ts_short(info.get('generated_at'))} | data "
            f"{_fmt_ts_short(info.get('data_start'))} -> {_fmt_ts_short(info.get('data_end'))}"
        )
        directory = settings.experiments_dir() / artifact_experiment
        if directory.exists():
            for path in sorted(directory.iterdir()):
                if not path.is_file():
                    continue
                mime = "text/csv" if path.suffix.lower() == ".csv" else "application/octet-stream"
                st.download_button(
                    f"Download {path.name}",
                    data=path.read_bytes(),
                    file_name=path.name,
                    mime=mime,
                    key=f"vf_artifact_dl_{artifact_experiment}_{path.name}",
                )
            metadata_path = directory / "metadata.json"
            if metadata_path.exists():
                with st.expander("metadata.json"):
                    show_json(read_json(str(metadata_path)))

    st.divider()
    _er_compact_panel(
        ctx,
        title="Expected return (companion ledger, research only)",
        key_prefix="er_volatility",
    )
    _trev_compact_panel(
        ctx,
        title="Trend reversal (confirmation only, research only)",
        key_prefix="trev_volatility",
    )


# ======================================================================================
# Trend Reversal Intelligence (shared, read-only helpers)
# ======================================================================================
@st.cache_resource(show_spinner=False)
def trend_reversal_settings() -> Any:
    from src.trend_reversal.config import settings_from_config

    return settings_from_config(get_config())


@st.cache_data(show_spinner="Loading the reversal ledger...")
def trend_reversal_ledger(
    predictions_sig: tuple, outcomes_sig: tuple
) -> Dict[str, pd.DataFrame]:
    from src.trend_reversal.ledger import (
        join_predictions_outcomes,
        read_outcomes,
        read_predictions,
    )

    settings = trend_reversal_settings()
    predictions = read_predictions(settings)
    outcomes = read_outcomes(settings)
    return {
        "predictions": predictions,
        "outcomes": outcomes,
        "joined": join_predictions_outcomes(predictions, outcomes),
    }


def trend_reversal_frames() -> Dict[str, pd.DataFrame]:
    settings = trend_reversal_settings()
    return trend_reversal_ledger(
        _file_signature(settings.ledger_path()),
        _file_signature(settings.outcomes_path()),
    )


@st.cache_data(show_spinner=False)
def trend_reversal_experiments(directory_sig: tuple) -> pd.DataFrame:
    from src.trend_reversal.artifacts import list_experiments

    return list_experiments(trend_reversal_settings())


@st.cache_data(show_spinner=False)
def trend_reversal_events(
    data_sig: tuple, config_hash: str, frame: pd.DataFrame, tail: int = 0
) -> pd.DataFrame:
    """Accepted structural reversal points; ``tail=0`` means the whole frame."""
    from src.trend_reversal.config import settings_from_config
    from src.trend_reversal.labels import detect_reversal_events
    from src.trend_reversal.walk_forward import _trend_states

    settings = settings_from_config(get_config())
    if settings.config_hash() != str(config_hash) or frame is None or frame.empty:
        return pd.DataFrame()
    window = frame.tail(int(tail)) if tail and tail > 0 else frame
    states, _ = _trend_states(window, settings, get_config(), 0)
    return detect_reversal_events(window, settings, trend_states=states)


def _trev_pct(value: Any, digits: int = 1) -> str:
    number = _opt_float(value)
    return "N/A" if number is None else f"{number * 100.0:.{digits}f}%"


def _trev_risk_class(value: Any, bands: Sequence[tuple]) -> str:
    number = _opt_float(value)
    if number is None:
        return "Unknown"
    percent = number * 100.0
    for upper, label in bands:
        if percent <= float(upper):
            return str(label)
    return str(bands[-1][1])


def _trev_model_choices(frame: pd.DataFrame) -> List[str]:
    if frame is None or frame.empty or "model" not in frame.columns:
        return []
    available = sorted(str(value) for value in frame["model"].dropna().unique())
    for preferred in ("lightgbm", "logistic_regression", "xgboost", "random_forest"):
        if preferred in available:
            return [preferred] + [value for value in available if value != preferred]
    return available


# ======================================================================================
# Trend Intelligence
# ======================================================================================
@st.cache_resource(show_spinner=False)
def trend_settings() -> Any:
    from src.trend_intelligence.config import settings_from_config

    return settings_from_config(get_config())


@st.cache_data(show_spinner="Loading the trend ledger...")
def trend_ledger(predictions_sig: tuple, outcomes_sig: tuple) -> Dict[str, pd.DataFrame]:
    from src.trend_intelligence.ledger import (
        join_predictions_outcomes,
        read_outcomes,
        read_predictions,
    )

    settings = trend_settings()
    predictions = read_predictions(settings)
    outcomes = read_outcomes(settings)
    return {
        "predictions": predictions,
        "outcomes": outcomes,
        "joined": join_predictions_outcomes(predictions, outcomes),
    }


def trend_ledger_frames() -> Dict[str, pd.DataFrame]:
    settings = trend_settings()
    return trend_ledger(
        _file_signature(settings.ledger_path()),
        _file_signature(settings.outcomes_path()),
    )


@st.cache_data(show_spinner=False)
def trend_experiments(directory_sig: tuple) -> pd.DataFrame:
    from src.trend_intelligence.artifacts import list_experiments

    return list_experiments(trend_settings())


@st.cache_data(show_spinner="Scoring matured trend forecasts...")
def trend_metrics_bundle(
    predictions_sig: tuple, outcomes_sig: tuple, experiment_id: str
) -> Dict[str, Any]:
    """Recompute every table from matured ledger rows, keyed by the ledger signature.

    Only matured rows are scored.  Immature forecasts are stored but never counted as
    zero error, and their presence is why prediction and matured counts differ.
    """
    from src.trend_intelligence import diagnostics as diag
    from src.trend_intelligence import evaluation as ev
    from src.trend_intelligence.ledger import (
        join_predictions_outcomes,
        matured_mask,
        read_outcomes,
        read_predictions,
    )
    from src.trend_intelligence.reporting import coverage_summary

    settings = trend_settings()
    predictions = read_predictions(settings)
    outcomes = read_outcomes(settings)
    if experiment_id and not predictions.empty:
        predictions = predictions.loc[
            predictions["experiment_id"] == experiment_id
        ].copy()
        outcomes = outcomes.loc[outcomes["experiment_id"] == experiment_id].copy()
    joined = join_predictions_outcomes(predictions, outcomes)
    matured = (
        joined.loc[matured_mask(joined)].copy()
        if not joined.empty
        else joined
    )
    tables = ev.evaluate_run(matured, settings)
    diagnostics = diag.conditional_diagnostics(matured, settings)
    costs = diag.cost_sensitivity(matured, settings)

    comparisons: List[pd.DataFrame] = []
    models = set(matured["model"].dropna()) if not matured.empty else set()
    for model_a, model_b in (
        ("lightgbm_regime", "lightgbm"),
        ("lightgbm_regime", "persistence"),
        ("lightgbm", "persistence"),
    ):
        if model_a in models and model_b in models:
            frame = ev.compare_models_paired(
                matured, settings, model_a=model_a, model_b=model_b
            )
            if frame is not None and not frame.empty:
                comparisons.append(frame)
    comparison_frame = (
        pd.concat(comparisons, ignore_index=True) if comparisons else pd.DataFrame()
    )
    return {
        **tables,
        "diagnostics": diagnostics,
        "cost_sensitivity": costs,
        "comparisons": comparison_frame,
        "coverage": coverage_summary(predictions, outcomes, settings),
        "matured": matured,
    }


def _trend_experiment_ids(
    predictions: pd.DataFrame, experiments: Optional[pd.DataFrame]
) -> List[str]:
    ids: List[str] = []
    if predictions is not None and not predictions.empty and "experiment_id" in predictions:
        order = (
            predictions.assign(
                _created=pd.to_datetime(predictions.get("created_at"), utc=True, errors="coerce")
            )
            .groupby("experiment_id")["_created"]
            .max()
            .sort_values(ascending=False)
        )
        ids.extend(str(value) for value in order.index)
    if experiments is not None and not experiments.empty and "experiment_id" in experiments:
        ids.extend(str(value) for value in experiments["experiment_id"].dropna())
    return list(dict.fromkeys(ids))


def _trend_scope(
    frame: pd.DataFrame, experiment_id: str, column: str = "experiment_id"
) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    if experiment_id and column in frame.columns:
        return frame.loc[frame[column] == experiment_id].copy()
    return frame.copy()


def _trend_matured(joined: pd.DataFrame) -> pd.DataFrame:
    if joined is None or joined.empty:
        return pd.DataFrame()
    from src.trend_intelligence.ledger import matured_mask

    return joined.loc[matured_mask(joined)].copy()


def _trend_thresholds(settings: Any, metadata: Optional[Dict[str, Any]]) -> List[float]:
    if metadata:
        values = metadata.get("thresholds")
        if isinstance(values, (list, tuple)) and len(values) == 4:
            try:
                return [float(v) for v in values]
            except (TypeError, ValueError):
                pass
    return [float(v) for v in settings.classification["thresholds"]]


def _trend_probability_display(row: Mapping[str, Any]) -> pd.DataFrame:
    from src.trend_intelligence.reporting import probability_table

    table = probability_table(row)
    table["probability"] = table["probability"].map(lambda v: _fmt_num(v, 3))
    return table.rename(
        columns={"outcome": "outcome", "probability": "probability", "set": "set"}
    )


def page_trend_intelligence(ctx: Dict[str, Any]) -> None:
    """Trend strength research page: causal assessment, forecasts, walk-forward scores.

    The page is deliberately ungated: the current assessment and the score history use
    only candles, and the forecast sections work from the trend ledger's own artefacts.
    A missing regime-detector bundle must not hide it.
    """
    from src.trend_intelligence.classification import (
        category_label,
        label_frame,
        score_components,
    )
    from src.trend_intelligence.config import model_label, settings_are_enabled
    from src.trend_intelligence.evaluation import (
        confusion_frame,
        per_class_frame,
    )
    from src.trend_intelligence.indicators import compute_indicators
    from src.trend_intelligence.reporting import (
        forecast_matrix,
        history_and_forecast,
        probability_sums,
        staleness,
    )
    from src.trend_intelligence.targets import STRENGTH_CLASSES


    st.header("Trend Intelligence")
    st.caption(
        "Causal trend **strength** (0-100) and **direction** are separate quantities. "
        "The strength score is direction-agnostic, so a strong bearish trend cannot be "
        "labelled bullish. Every historical forecast below is read from the immutable "
        "ledger; changing a config value never rewrites what a past run predicted. "
        "Nothing here changes an existing signal or risk setting."
    )
    _vol_compact_panel(ctx, title="Volatility context (read-only, risk only)", key_prefix="vol_trend")

    flash = st.session_state.pop("_trend_flash", None)
    if flash:
        st.success(flash)
    failure_flash = st.session_state.pop("_trend_failure_flash", None)
    if failure_flash:
        st.warning(failure_flash)

    settings = trend_settings()
    if not settings_are_enabled(settings):
        st.warning(
            "Trend intelligence is disabled in `config/default.yaml` "
            "(`trend_intelligence.enabled: false`). The page is read-only here; enable it "
            "in the config when you want to run models."
        )
        return

    frame = ctx.get("data")
    # Capture this now: later sections build their own small tables and a reused
    # local name must never let a RangeIndex masquerade as a candle timestamp.
    last_candle = (
        frame.index[-1] if frame is not None and not frame.empty else None
    )
    bundle = trend_ledger_frames()
    predictions = bundle.get("predictions", pd.DataFrame())
    outcomes = bundle.get("outcomes", pd.DataFrame())
    experiment_table = trend_experiments(_file_signature(settings.experiments_dir()))
    experiment_ids = _trend_experiment_ids(predictions, experiment_table)

    ledger_rows = 0 if predictions is None or predictions.empty else int(len(predictions))
    matured_rows = 0 if outcomes is None or outcomes.empty else int(len(outcomes))

    header = st.columns(4)
    header[0].metric("Ledger forecasts", f"{ledger_rows:,}")
    header[1].metric("Matured outcomes", f"{matured_rows:,}")
    header[2].metric(
        "Experiment directories", f"{0 if experiment_table is None else len(experiment_table):,}"
    )
    header[3].metric("Candles available", f"{len(frame):,}" if frame is not None else "N/A")
    st.caption(
        f"Predictions: `{settings.ledger_path()}`; outcomes: `{settings.outcomes_path()}`. "
        "The ledger is append-only and outcomes are attached separately. The defaults in "
        "`config/default.yaml` are never written by this page."
    )

    # ---- experiment scope -----------------------------------------------------
    experiment_id = ""
    if experiment_ids:
        s1, s2 = st.columns([3, 2])
        scope = s1.selectbox(
            "Experiment scope",
            ["All experiments (pooled)"] + experiment_ids,
            index=1,
            key="ti_experiment",
            help="The default is the most recent experiment. Repeated runs append new "
                 "experiments, so pooling them can count the same origin more than once.",
        )
        experiment_id = "" if scope.startswith("All") else scope
        pooled = experiment_id == ""
        s2.caption(
            "Pooled metrics can double-count origins. Use a single experiment for any "
            "out-of-sample claim."
            if pooled
            else f"Scope: `{experiment_id}`"
        )
        if pooled and len(experiment_ids) > 1:
            st.warning(
                "You are pooling every experiment in the ledger. Runs that share origins "
                "are counted more than once; metrics and comparisons are diagnostic."
            )
    else:
        st.info(
            "No trend forecast ledger exists yet. The current assessment below works from "
            "candles alone; run a walk-forward evaluation to populate the forecast sections."
        )

    scope_predictions = _trend_scope(predictions, experiment_id)
    scope_outcomes = _trend_scope(outcomes, experiment_id)
    scope_joined = _trend_scope(bundle.get("joined", pd.DataFrame()), experiment_id)
    scope_matured = _trend_matured(scope_joined)

    experiment_meta: Optional[Dict[str, Any]] = None
    if experiment_id:
        experiment_meta = read_json(
            str(settings.experiments_dir() / experiment_id / "metadata.json")
        )
    thresholds = _trend_thresholds(settings, experiment_meta)

    # ---- A. current assessment ------------------------------------------------
    st.subheader("A. Current trend assessment")
    st.caption(
        f"Computed causally from the most recent candles with "
        f"`adx_period={settings.indicators['adx_period']}`, "
        f"`ema_fast={settings.indicators['ema_fast']}`/`ema_slow={settings.indicators['ema_slow']}` "
        f"and a {settings.walk_forward.get('warmup_bars', 512)}-bar warm-up. The category cut "
        f"points are the training quantiles frozen before the first out-of-sample origin; "
        f"the fallback configured cuts are shown when no experiment metadata is available."
    )
    state = pd.DataFrame()
    components = pd.DataFrame()
    indicators = None
    if frame is None or frame.empty:
        st.warning("No OHLCV data is loaded. Load data in the sidebar to see a live reading.")
    elif len(frame) < max(200, int(settings.walk_forward.get("warmup_bars", 512))) + 50:
        st.warning(
            f"Only {len(frame):,} candles are loaded; the indicators need at least "
            f"{max(200, int(settings.walk_forward.get('warmup_bars', 512))) + 50:,} to be usable."
        )
    else:
        lookback = frame.tail(6000).copy()
        indicators = compute_indicators(lookback, settings)
        state = label_frame(indicators.frame, thresholds, settings)
        components = score_components(indicators.frame, settings)
        last = state.iloc[-1]
        score_value = pd.to_numeric(pd.Series([last.get("trend_score")]), errors="coerce").iloc[0]
        if not np.isfinite(float(score_value)):
            st.warning(
                "The latest bar is still inside the indicator warm-up, so no score exists yet."
            )
        else:
            direction = last.get("trend_direction")
            category = last.get("trend_category")
            label = category_label(
                category,
                direction,
                ranging_category=settings.targets["ranging_category"],
            )
            m = st.columns(5)
            m[0].metric("Trend strength", f"{float(score_value):.1f} / 100")
            m[1].metric("Category", str(category))
            m[2].metric("Direction", str(direction))
            m[3].metric("Assessment", label)
            m[4].metric("Last close", f"{float(frame['close'].iloc[-1]):,.2f}")
            st.caption(
                f"Last candle {_fmt_ts_short(last_candle)} UTC. Strength and direction are "
                "separate: **strength** says how much trend exists, **direction** says which "
                "way. `NEUTRAL` is the configured dead band and is the operational ranging "
                "definition used by the targets."
            )

            weights = settings.score["weights"]
            spec = [
                ("ADX", "adx", "adx", weights.get("adx", 0.0)),
                ("ADXR", "adxr", "adxr", weights.get("adxr", 0.0)),
                ("Aroon oscillator", "aroon_osc", "aroon", weights.get("aroon", 0.0)),
                ("Kaufman efficiency", "efficiency_ratio", "efficiency", weights.get("efficiency", 0.0)),
                ("Choppiness", "choppiness", "choppiness", weights.get("choppiness", 0.0)),
                ("Normalised EMA separation", "ema_separation", "ema_separation", weights.get("ema_separation", 0.0)),
                ("MA slope / ATR", "ma_slope_atr", "slope_atr", weights.get("slope_atr", 0.0)),
                ("Rolling R²", "trend_r2", "r_squared", weights.get("r_squared", 0.0)),
                ("Trend persistence", "trend_persistence", "persistence", weights.get("persistence", 0.0)),
                ("Directional movement strength", "directional_strength", "directional_movement", weights.get("directional_movement", 0.0)),
                ("Price displacement / ATR", "displacement_atr", "displacement", weights.get("displacement", 0.0)),
            ]
            component_row = components.iloc[-1]
            raw_row = indicators.frame.iloc[-1]
            rows = []
            for name, raw_col, comp_col, weight in spec:
                rows.append(
                    {
                        "indicator": name,
                        "raw": _fmt_num(raw_row.get(raw_col), 4),
                        "bounded [0, 1]": _fmt_num(component_row.get(comp_col), 4),
                        "weight": f"{float(weight):.2f}",
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption(
                "The eleven components measure the same latent behaviour and are correlated; "
                "they are not eleven independent confirmations. The score is an aggregate "
                "index, not a probability, and it is not a trading signal."
            )

    # ---- run action -----------------------------------------------------------
    with st.expander(
        "Run a walk-forward evaluation",
        expanded=ledger_rows == 0,
    ):
        st.caption(
            "A run fits every enabled model at chronological refit origins, issues causal "
            "forecasts every `forecast_every` bars, attaches outcomes only after they mature, "
            "and appends immutable rows to the ledger. Refit cadence and forecast cadence are "
            "separate and both are written to the experiment metadata."
        )
        available_bars = 0 if frame is None else len(frame)
        if frame is None or frame.empty:
            st.warning("No OHLCV data is loaded. Load data in the sidebar before running.")
        model_options = list(settings.enabled_models)
        default_models = [m for m in model_options if m not in ("tcn", "lstm")] or model_options
        existing_models = set(scope_predictions["model"].dropna()) if not scope_predictions.empty else set()
        chosen_models = st.multiselect(
            "Models",
            model_options,
            default=existing_models or set(default_models),
            format_func=model_label,
            key="ti_run_models",
            help="The persistence/Markov baseline is the honest comparator; keep it enabled.",
        )
        r1, r2, r3, r4 = st.columns(4)
        max_default = max(200, available_bars - settings.max_horizon_bars - 2)
        initial_train = int(
            r1.number_input(
                "Initial train (bars)",
                min_value=200,
                max_value=max(200, max_default),
                value=int(
                    np.clip(
                        int(settings.walk_forward["initial_train_bars"]),
                        200,
                        max(200, max_default),
                    )
                ),
                step=100,
                key="ti_run_initial",
                help="The first out-of-sample origin. Training labels end at fit_origin - h.",
            )
        )
        forecast_every = int(
            r2.number_input(
                "Forecast every (bars)",
                min_value=1,
                max_value=672,
                value=min(int(settings.walk_forward["forecast_every_bars"]), 672),
                step=1,
                key="ti_run_every",
            )
        )
        default_refit = int(settings.walk_forward.get("refit_every_bars") or forecast_every)
        refit_every = int(
            r3.number_input(
                "Refit every (bars)",
                min_value=1,
                max_value=20000,
                value=min(max(default_refit, forecast_every), 20000),
                step=1,
                key="ti_run_refit",
            )
        )
        max_origins = int(
            r4.number_input(
                "Max origins",
                min_value=1,
                max_value=20000,
                value=min(int(settings.walk_forward.get("max_origins", 4000)), 20000),
                step=1,
                key="ti_run_origins",
                help="A deterministic even-spacing cap applied before any forecast is made.",
            )
        )
        use_regime = st.checkbox(
            "Use the independent causal HMM as model context",
            value=bool(settings.regime.get("enabled", False)),
            key="ti_run_regime",
            help="The HMM is fitted on an early burn-in window and filtered forward. It is "
                 "never a future label. Its incremental value is reported as a paired "
                 "block-bootstrap difference, not as a significance claim.",
        )
        a1, a2, a3 = st.columns(3)
        write_artifacts = a1.checkbox(
            "Write experiment artifacts", value=True, key="ti_run_artifacts"
        )
        overwrite = a2.checkbox(
            "Overwrite an existing experiment directory",
            value=False,
            key="ti_run_overwrite",
            disabled=not write_artifacts,
        )
        window_bars: Optional[int] = None
        if available_bars:
            choices: List[tuple] = []
            for label, bars in (
                ("Last 6,000 bars", 6000),
                ("Last 15,000 bars", 15000),
                ("Last 30,000 bars", 30000),
                ("Last 50,000 bars", 50000),
                ("All available bars", available_bars),
            ):
                if 0 < bars <= available_bars and (label, bars) not in choices:
                    choices.append((label, bars))
            if not choices:
                choices = [("All available bars", available_bars)]
            window_labels = [label for label, _ in choices]
            # A trailing window is the safe default.  "All available bars" on a
            # multi-year 15m file means dozens of refits and can run for hours,
            # which is not what someone refreshing a stale forecast expects.
            default_window = (
                window_labels.index("Last 15,000 bars")
                if "Last 15,000 bars" in window_labels
                else len(window_labels) - 1
            )
            window_label = a3.selectbox(
                "Data window",
                window_labels,
                index=default_window,
                key="ti_run_window",
                help=(
                    "A trailing slice of the active candles; nothing before the slice is "
                    "used. The default keeps a refresh interactive. Choose 'All available "
                    "bars' only for a deliberate full-history benchmark."
                ),
            )
            window_bars = dict(choices)[window_label]

        run_clicked = st.button(
            "Run trend walk-forward",
            type="primary",
            key="ti_run_button",
            disabled=not chosen_models or frame is None or frame.empty,
        )
        if run_clicked:
            import copy
            import time as _time

            run_settings = copy.deepcopy(settings)
            wf = dict(run_settings.walk_forward)
            wf.update(
                {
                    "initial_train_bars": int(initial_train),
                    "refit_every_bars": int(refit_every),
                    "forecast_every_bars": int(forecast_every),
                    "max_origins": int(max_origins),
                }
            )
            run_settings.walk_forward = wf
            chosen = list(chosen_models)
            if not use_regime and "lightgbm_regime" in chosen:
                chosen.remove("lightgbm_regime")
                st.warning("`lightgbm_regime` needs the HMM context, so it was dropped.")
            run_settings.enabled_models = tuple(chosen)
            run_settings.regime = {**dict(run_settings.regime), "enabled": bool(use_regime)}
            for model_id, block in run_settings.models.items():
                block["enabled"] = model_id in chosen
            run_frame = frame if window_bars is None else frame.tail(int(window_bars))
            required = (
                int(initial_train)
                + settings.max_horizon_bars
                + int(settings.walk_forward.get("warmup_bars", 512))
                + 2
            )
            if run_frame is None or len(run_frame) < required:
                st.error(
                    f"The selected window has {0 if run_frame is None else len(run_frame)} "
                    f"candles; this configuration needs at least {required}."
                )
            elif not chosen:
                st.error("No model is enabled, so there is nothing to fit.")
            else:
                progress = st.progress(0.0, text="Starting...")
                messages: List[str] = []

                def _on_progress(message: str) -> None:
                    messages.append(str(message))
                    fraction = min(0.99, 0.05 + 0.9 * (len(messages) / max(8, len(messages) + 4)))
                    progress.progress(float(np.clip(fraction, 0.0, 1.0)), text=str(message))

                started = _time.perf_counter()
                try:
                    from src.trend_intelligence.walk_forward import run_walk_forward

                    result = run_walk_forward(
                        run_frame,
                        cfg=ctx["cfg"],
                        settings=run_settings,
                        write_ledger=True,
                        write_artifacts=bool(write_artifacts),
                        max_origins=int(max_origins),
                        overwrite_artifacts=bool(overwrite),
                        progress=_on_progress,
                    )
                    elapsed = _time.perf_counter() - started
                    n_failures = int(len(result.metadata.get("failures") or []))
                    message = (
                        f"Experiment {result.experiment_id} finished in {elapsed:,.1f}s: "
                        f"{len(result.predictions):,} forecasts, {len(result.outcomes):,} "
                        f"matured outcomes, {n_failures} model-level failure(s)."
                    )
                    if n_failures:
                        st.session_state["_trend_failure_flash"] = (
                            f"{n_failures} model-level failure(s) were recorded in the "
                            "experiment metadata; other models completed."
                        )
                    st.session_state["_trend_flash"] = message
                    # Show the run that just finished. The scope selectbox keeps its
                    # previous valid choice otherwise, so a fresh refresh could sit
                    # behind an older experiment and still look stale.
                    st.session_state["ti_experiment"] = result.experiment_id
                    st.rerun()
                except Exception as exc:  # noqa: BLE001 - report, keep the page usable
                    progress.empty()
                    st.error(f"Run failed: {type(exc).__name__}: {exc}")

    # ---- staleness ------------------------------------------------------------
    if frame is not None and not frame.empty and not scope_predictions.empty:
        latest_prediction = pd.to_datetime(
            scope_predictions["timestamp"], utc=True, errors="coerce"
        ).max()
        age = staleness(latest_prediction, frame.index[-1], settings.bar_minutes)
        if age.get("stale"):
            st.warning(
                f"Stale forecast: {age.get('note')}. The ledger is append-only and never "
                "invents a forecast to fill the gap. If you changed the data file, these "
                "rows also belong to a different date range. Run a new walk-forward on the "
                "loaded candles to refresh it (see **Run a walk-forward evaluation**)."
            )
            from src.trend_intelligence.bundle import bundle_exists

            if experiment_id and bundle_exists(settings, experiment_id):
                st.caption(
                    "This experiment saved its fitted models, so the new candles can be "
                    "scored without refitting. That appends forecasts only, using the same "
                    "frozen thresholds and the same `refit_index`; nothing already in the "
                    "ledger is edited."
                )
                if st.button(
                    "Fast refresh: score the new candles with the saved model",
                    key="ti_fast_refresh",
                ):
                    from src.trend_intelligence.refresh import refresh_predictions

                    with st.spinner("Scoring only the bars after the last ledger origin..."):
                        try:
                            refresh_result = refresh_predictions(
                                frame,
                                cfg=ctx["cfg"],
                                settings=settings,
                                experiment_id=experiment_id,
                            )
                        except Exception as exc:  # noqa: BLE001 - keep the page usable
                            st.error(f"Refresh failed: {type(exc).__name__}: {exc}")
                        else:
                            if (
                                refresh_result.new_predictions == 0
                                and refresh_result.new_outcomes == 0
                            ):
                                st.info(refresh_result.note)
                            else:
                                if refresh_result.warnings:
                                    st.session_state["_trend_failure_flash"] = (
                                        "Refresh notes: "
                                        + "; ".join(refresh_result.warnings)
                                    )
                                st.session_state["_trend_flash"] = (
                                    f"Predict-only refresh appended "
                                    f"{refresh_result.new_predictions:,} forecasts and "
                                    f"{refresh_result.new_outcomes:,} matured outcomes; "
                                    f"latest origin "
                                    f"{_fmt_ts_short(refresh_result.latest_origin or refresh_result.previous_origin)}."
                                )
                                st.rerun()
        else:
            st.caption(f"Ledger is current with the loaded candles ({age.get('note')}).")

    # ---- B. forecast scores ---------------------------------------------------
    st.subheader("B. Forecast scores by horizon")
    st.caption(
        "Each row is the latest forecast issued for that horizon. The score interval is "
        "the empirical 10th-90th residual interval from the calibration slice, expressed "
        "as a marginal uncertainty; it is not conditioned on the regime."
    )
    forecast_models = (
        sorted(scope_predictions["model"].dropna().unique().tolist())
        if not scope_predictions.empty
        else []
    )
    chart_model = ""
    horizon_labels = [h.label for h in settings.horizons]
    if not forecast_models:
        st.info("No forecasts in this scope. Run a walk-forward evaluation above.")
    else:
        default_model = (
            "lightgbm" if "lightgbm" in forecast_models else forecast_models[0]
        )
        model_col, horizon_col = st.columns([2, 1])
        chart_model = model_col.selectbox(
            "Model",
            forecast_models,
            index=forecast_models.index(default_model),
            format_func=model_label,
            key="ti_forecast_model",
            help="The default reading prefers a learned model; the persistence baseline is "
                 "still selectable and is what the page compares against.",
        )
        chart_horizon = horizon_col.selectbox(
            "Detail horizon",
            horizon_labels,
            index=horizon_labels.index(settings.primary_horizon)
            if settings.primary_horizon in horizon_labels
            else 0,
            key="ti_detail_horizon",
        )
        matrix = forecast_matrix(scope_predictions, model=chart_model)
        if matrix.empty:
            st.info("This model has no forecasts in the selected scope.")
        else:
            display = pd.DataFrame(
                {
                    "horizon": matrix["horizon_label"],
                    "matures (UTC)": matrix["forecast_end"].map(_fmt_ts_short),
                    "forecast score": matrix["predicted_score"].map(lambda v: _fmt_num(v, 2)),
                    "interval low": matrix["interval_low"].map(lambda v: _fmt_num(v, 2)),
                    "interval high": matrix["interval_high"].map(lambda v: _fmt_num(v, 2)),
                    "category": matrix["predicted_category"].fillna("N/A"),
                    "direction": matrix["predicted_direction"].fillna("N/A"),
                    "label": matrix["predicted_label"].fillna("N/A"),
                    "Δ score": matrix["expected_delta_score"].map(lambda v: _fmt_num(v, 2)),
                    "uncertainty": matrix["forecast_uncertainty"].map(lambda v: _fmt_num(v, 2)),
                    "HMM regime": matrix["hmm_regime"].fillna("—"),
                    "version": matrix["model_version"].fillna("—"),
                }
            )
            st.dataframe(display, hide_index=True, width="stretch")
            st.caption(
                "Forecasts are future quantities. They are never drawn as if they were "
                "realised at the origin; the history chart below ends at the last candle."
            )

    # ---- C. probability analysis ---------------------------------------------
    st.subheader("C. Probability analysis")
    st.caption(
        "Only mutually exclusive sets are expected to sum to one. Strength change "
        "(strengthening/stable/weakening), the future direction "
        "(bear/neutral/bull) and, for non-neutral origins, the direction outcome "
        "(continuation/reversal/ranging) are three separate sets. "
        "Continuation and reversal are undefined at a neutral origin (`N/A`), not zero."
    )
    if not forecast_models or not chart_model:
        st.info("No forecast probabilities are available in this scope.")
    else:
        matrix = forecast_matrix(scope_predictions, model=chart_model)
        detail = matrix.loc[matrix["horizon_label"] == chart_horizon] if not matrix.empty else pd.DataFrame()
        if detail.empty:
            st.info(f"No {chart_horizon} row for {model_label(chart_model)} in this scope.")
        else:
            row = detail.iloc[-1]
            p1, p2 = st.columns([3, 2])
            with p1:
                st.markdown(f"**Probability sets — {chart_horizon}**")
                st.dataframe(
                    _trend_probability_display(row), hide_index=True, width="stretch"
                )
            sums = probability_sums(row)
            with p2:
                st.markdown("**Sum check**")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "set": "strength change",
                                "sum": _fmt_num(sums.get("strength"), 3),
                                "expected": "1.000",
                            },
                            {
                                "set": "direction outcome",
                                "sum": _fmt_num(sums.get("direction_outcome"), 3),
                                "expected": "1.000 (non-neutral origin)",
                            },
                            {
                                "set": "future direction",
                                "sum": _fmt_num(sums.get("future_direction"), 3),
                                "expected": "1.000",
                            },
                        ]
                    ),
                    hide_index=True,
                    width="stretch",
                )
            st.caption(
                f"Origin {_fmt_ts_short(row.get('timestamp'))} UTC, matures "
                f"{_fmt_ts_short(row.get('forecast_end'))} UTC. The origin direction was "
                f"`{row.get('current_direction', 'N/A')}`; the model expects "
                f"`{row.get('predicted_direction', 'N/A')}`."
            )

    # ---- D. visualisations ----------------------------------------------------
    st.subheader("D. Visualisations")
    bars_shown = st.selectbox(
        "History bars shown in chart 1",
        [500, 1000, 2000, 4000, 6000],
        index=2,
        key="ti_chart_bars",
    )

    # Chart 1: causal score history with category bands.
    if state is None or state.empty:
        st.info("Chart 1 needs at least one usable bar of history.")
    else:
        history = pd.DataFrame(
            {
                "timestamp": state.index,
                "trend_score": pd.to_numeric(state["trend_score"], errors="coerce").to_numpy(dtype="float64"),
                "direction": state["trend_direction"].astype("object"),
                "category": state["trend_category"].astype("object"),
                "label": state["trend_label"].astype("object"),
            }
        ).tail(int(bars_shown))
        history = history.loc[history["trend_score"].notna()]
        if history.empty:
            st.info("Chart 1: the selected window is still inside the warm-up.")
        else:
            categories = list(settings.categories)
            edges = [0.0] + [float(t) for t in thresholds] + [100.0]
            band = pd.DataFrame(
                {
                    "y0": edges[:-1],
                    "y1": edges[1:],
                    "category": categories[: len(edges) - 1],
                }
            )
            bands = (
                alt.Chart(band)
                .mark_rect(opacity=0.10)
                .encode(
                    y=alt.Y("y0:Q", title="trend strength (0-100)"),
                    y2="y1:Q",
                    color=alt.Color("category:N", title=None, legend=None),
                )
            )
            line = (
                alt.Chart(history)
                .mark_line(color="#4C78A8", strokeWidth=1.8)
                .encode(
                    x=alt.X(
                        "timestamp:T",
                        title=None,
                        axis=alt.Axis(format=TS_AXIS_FMT, labelOverlap="greedy"),
                    ),
                    y=alt.Y("trend_score:Q", scale=alt.Scale(domain=[0, 100])),
                    tooltip=[
                        alt.Tooltip("timestamp:T", title="bar", format=TS_TIP_FMT),
                        alt.Tooltip("trend_score:Q", title="score", format=".1f"),
                        alt.Tooltip("direction:N", title="direction"),
                        alt.Tooltip("category:N", title="category"),
                        alt.Tooltip("label:N", title="label"),
                    ],
                )
            )
            rules = (
                alt.Chart(pd.DataFrame({"y": thresholds}))
                .mark_rule(color="#888888", strokeDash=[3, 3])
                .encode(y="y:Q")
            )
            st.altair_chart(
                alt.layer(bands, rules, line).properties(height=340),
                width="stretch",
            )
            st.caption(
                "Chart 1 of 7 — **actual, causal** score history, shaded by category band. "
                "The bands are the training-quantile cut points; the dashed rules mark them."
            )

    # Chart 2: forecast score per horizon with uncertainty.
    chart_matrix = (
        forecast_matrix(scope_predictions, model=chart_model)
        if chart_model
        else pd.DataFrame()
    )
    if chart_matrix.empty:
        st.info("Chart 2 needs forecasts in the selected scope.")
    else:
        fmat = chart_matrix.copy()
        fmat["predicted_score"] = pd.to_numeric(fmat["predicted_score"], errors="coerce")
        fmat = fmat.loc[fmat["predicted_score"].notna()]
        order = [h.label for h in settings.horizons]
        points = (
            alt.Chart(fmat)
            .mark_point(filled=True, size=90, color="#F58518")
            .encode(
                x=alt.X("horizon_label:N", sort=order, title="forecast horizon"),
                y=alt.Y(
                    "predicted_score:Q",
                    title="forecast trend strength",
                    scale=alt.Scale(domain=[0, 100]),
                ),
                tooltip=[
                    alt.Tooltip("horizon_label:N", title="horizon"),
                    alt.Tooltip("predicted_score:Q", title="forecast score", format=".1f"),
                    alt.Tooltip("interval_low:Q", title="interval low", format=".1f"),
                    alt.Tooltip("interval_high:Q", title="interval high", format=".1f"),
                    alt.Tooltip("predicted_direction:N", title="direction"),
                    alt.Tooltip("predicted_category:N", title="category"),
                ],
            )
        )
        interval = fmat.dropna(subset=["interval_low", "interval_high"])
        layers = [points]
        if not interval.empty:
            layers.append(
                alt.Chart(interval)
                .mark_rule(color="#F58518", strokeWidth=3, opacity=0.45)
                .encode(
                    x=alt.X("horizon_label:N", sort=order),
                    y=alt.Y("interval_low:Q"),
                    y2="interval_high:Q",
                )
            )
        current_value = (
            float(pd.to_numeric(state["trend_score"], errors="coerce").dropna().iloc[-1])
            if state is not None and not state.empty
            and pd.to_numeric(state["trend_score"], errors="coerce").notna().any()
            else None
        )
        if current_value is not None:
            layers.append(
                alt.Chart(pd.DataFrame({"y": [current_value]}))
                .mark_rule(color="#4C78A8", strokeDash=[5, 4])
                .encode(y="y:Q")
            )
        st.altair_chart(
            alt.layer(*layers).properties(height=320), width="stretch"
        )
        st.caption(
            "Chart 2 of 7 — **forecast** score by horizon with its uncertainty interval. "
            "The dashed blue line is the latest *current* score for reference only; the "
            "forecast points are not history and are not connected to it."
        )

    # Chart 3: predicted vs realised score.
    if scope_matured.empty or not chart_model:
        st.info("Chart 3 needs matured forecasts in the selected scope.")
    else:
        pair = scope_matured.loc[
            (scope_matured["model"] == chart_model)
            & (scope_matured["horizon_label"] == chart_horizon)
        ].copy()
        pair["actual_score"] = pd.to_numeric(pair["actual_score"], errors="coerce")
        pair["predicted_score"] = pd.to_numeric(pair["predicted_score"], errors="coerce")
        pair = pair.dropna(subset=["actual_score", "predicted_score"])
        if pair.empty:
            st.info(
                f"Chart 3: no matured {chart_horizon} rows for {model_label(chart_model)}."
            )
        else:
            guide = pd.DataFrame({"x": [0.0, 100.0], "y": [0.0, 100.0]})
            scatter = (
                alt.Chart(pair)
                .mark_circle(size=45, opacity=0.55, color="#4C78A8")
                .encode(
                    x=alt.X(
                        "predicted_score:Q",
                        title="predicted score",
                        scale=alt.Scale(domain=[0, 100]),
                    ),
                    y=alt.Y(
                        "actual_score:Q",
                        title="realised score",
                        scale=alt.Scale(domain=[0, 100]),
                    ),
                    tooltip=[
                        alt.Tooltip("timestamp:T", title="origin", format=TS_TIP_FMT),
                        alt.Tooltip("predicted_score:Q", title="predicted", format=".1f"),
                        alt.Tooltip("actual_score:Q", title="realised", format=".1f"),
                        alt.Tooltip("predicted_category:N", title="predicted category"),
                        alt.Tooltip("actual_category:N", title="actual category"),
                    ],
                )
            )
            identity = (
                alt.Chart(guide)
                .mark_line(color="#888888", strokeDash=[4, 4])
                .encode(x="x:Q", y="y:Q")
            )
            st.altair_chart(
                alt.layer(scatter, identity)
                .properties(width=460, height=400)
                .resolve_scale(x="shared", y="shared"),
                width="content",
            )
            st.caption(
                f"Chart 3 of 7 — matured out-of-sample pairs for {model_label(chart_model)} "
                f"at {chart_horizon}. Dashed line = perfect forecast. No point is an "
                "in-sample fit."
            )

    # Chart 4: probability composition across horizons.
    if chart_matrix.empty:
        st.info("Chart 4 needs forecasts in the selected scope.")
    else:
        prob_cols = ["prob_weakening", "prob_stable", "prob_strengthening"]
        available = [c for c in prob_cols if c in chart_matrix.columns]
        long = chart_matrix.loc[:, ["horizon_label"] + available].melt(
            id_vars="horizon_label", var_name="outcome", value_name="probability"
        )
        long["probability"] = pd.to_numeric(long["probability"], errors="coerce")
        long = long.dropna(subset=["probability"])
        if long.empty:
            st.info("Chart 4: probabilities are missing for this model.")
        else:
            long["outcome"] = long["outcome"].map(
                {
                    "prob_weakening": "Weakening",
                    "prob_stable": "Stable",
                    "prob_strengthening": "Strengthening",
                }
            )
            st.altair_chart(
                alt.Chart(long)
                .mark_bar()
                .encode(
                    x=alt.X("horizon_label:N", sort=order, title="forecast horizon"),
                    y=alt.Y("probability:Q", title="probability", stack="zero"),
                    color=alt.Color(
                        "outcome:N",
                        title=None,
                        scale=alt.Scale(
                            domain=["Weakening", "Stable", "Strengthening"],
                            range=["#E45756", "#B0B0B0", "#54A24B"],
                        ),
                    ),
                    order=alt.Order(
                        "outcome:N", sort="ascending"
                    ),
                    tooltip=[
                        alt.Tooltip("horizon_label:N", title="horizon"),
                        alt.Tooltip("outcome:N", title="outcome"),
                        alt.Tooltip("probability:Q", title="probability", format=".3f"),
                    ],
                )
                .properties(height=300),
                width="stretch",
            )
            st.caption(
                "Chart 4 of 7 — **mutually exclusive** strength-change probabilities; the "
                "three bars sum to one per horizon. The continuation/reversal/ranging set "
                "is separate and is shown in section C."
            )

    # ---- E. walk-forward metrics ---------------------------------------------
    st.subheader("E. Walk-forward metrics")
    st.caption(
        "Research only. Every row below is a matured out-of-sample forecast, never an "
        "in-sample fit. This is not a significance claim and the trading diagnostics are "
        "not a profitability claim; the section changes no existing signal or risk "
        "setting. Lower MAE/RMSE/Brier and higher R²/Spearman/accuracy are better."
    )
    metrics_bundle = trend_metrics_bundle(
        _file_signature(settings.ledger_path()),
        _file_signature(settings.outcomes_path()),
        experiment_id,
    )
    metrics = metrics_bundle.get("metrics", pd.DataFrame())
    diagnostics = metrics_bundle.get("diagnostics", pd.DataFrame())
    costs = metrics_bundle.get("cost_sensitivity", pd.DataFrame())
    ranking = metrics_bundle.get("ranking", pd.DataFrame())
    comparisons = metrics_bundle.get("comparisons", pd.DataFrame())

    if metrics is None or metrics.empty:
        st.info(
            "No matured, scored forecasts in this scope. Until a forecast's horizon has "
            "elapsed it is stored but never scored; an immature row is not a zero error."
        )
    else:
        display = metrics.copy()
        display["model"] = display["model"].map(model_label)
        numeric_cols = [
            "mae",
            "rmse",
            "r2",
            "spearman",
            "change_direction_accuracy",
            "change_direction_accuracy_material",
            "category_accuracy",
            "category_macro_f1",
            "direction_accuracy",
            "direction_macro_f1",
            "strength_event_accuracy",
            "strength_brier",
            "strength_ece",
            "direction_brier",
            "direction_ece",
            "interval_coverage_80",
        ]
        for column in numeric_cols:
            if column in display.columns:
                display[column] = display[column].map(lambda v: _fmt_num(v, 4))
        keep = [
            "model",
            "horizon_label",
            "n_matured",
            "mae",
            "rmse",
            "r2",
            "spearman",
            "change_direction_accuracy",
            "category_accuracy",
            "category_macro_f1",
            "direction_accuracy",
            "strength_event_accuracy",
            "strength_brier",
            "strength_ece",
            "interval_coverage_80",
        ]
        st.dataframe(
            display.loc[:, [c for c in keep if c in display.columns]],
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Lower MAE/RMSE/Brier and higher R²/Spearman/accuracy are better. "
            "`change_direction_accuracy` asks whether the *sign of the score change* was "
            "right; it is not a price-direction accuracy. All rows are out-of-sample and "
            "matured; overlapping h-bar targets make the effective sample smaller than "
            "the row count."
        )

        if ranking is not None and not ranking.empty:
            best = ranking.copy()
            best["model"] = best["model"].map(model_label)
            st.markdown("**Best model per horizon (reporting only, by out-of-sample MAE)**")
            st.dataframe(
                best.rename(columns={"horizon_label": "horizon"})[
                    ["horizon", "model", "mae", "rmse", "r2", "n_matured"]
                ],
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "Ranking is computed after every forecast exists and never feeds back into "
                "a prediction. A rank is not a significance claim; section G gives the "
                "paired bootstrap interval."
            )

        # Chart 6: category confusion matrix for the detail selection.
        pair = scope_matured.loc[
            (scope_matured["model"] == chart_model)
            & (scope_matured["horizon_label"] == chart_horizon)
        ] if chart_model else pd.DataFrame()
        if pair.empty:
            st.info("Chart 6 needs matured rows for the selected model and horizon.")
        else:
            wide = confusion_frame(
                pair["actual_category"], pair["predicted_category"], settings.categories
            ).rename_axis("actual").reset_index()
            long = wide.melt(id_vars="actual", var_name="predicted", value_name="n")
            heat = (
                alt.Chart(long)
                .mark_rect()
                .encode(
                    x=alt.X("predicted:N", sort=list(settings.categories), title="predicted"),
                    y=alt.Y("actual:N", sort=list(settings.categories), title="actual"),
                    color=alt.Color(
                        "n:Q", title="rows", scale=alt.Scale(scheme="blues")
                    ),
                    tooltip=[
                        alt.Tooltip("actual:N", title="actual"),
                        alt.Tooltip("predicted:N", title="predicted"),
                        alt.Tooltip("n:Q", title="rows"),
                    ],
                )
            )
            text = (
                alt.Chart(long.loc[long["n"] > 0])
                .mark_text(fontSize=11)
                .encode(
                    x=alt.X("predicted:N", sort=list(settings.categories)),
                    y=alt.Y("actual:N", sort=list(settings.categories)),
                    text=alt.Text("n:Q", format=".0f"),
                )
            )
            st.altair_chart(
                alt.layer(heat, text).properties(height=300), width="stretch"
            )
            st.caption(
                f"Chart 6 of 7 — category confusion matrix for {model_label(chart_model)} "
                f"at {chart_horizon}. A diagonal-heavy matrix is necessary but not "
                "sufficient: adjacent categories are far less costly than bear/bull swaps."
            )

        with st.expander("Conditional trading diagnostics (research only)"):
            st.warning(
                "Hypothetical, overlapping trades; no position sizing, stops, funding or "
                "market impact beyond the stated cost. This is a diagnostic of information "
                "content, **not** a strategy and **not** a profitability claim. It changes no "
                "existing signal or risk setting."
            )
            if diagnostics is None or diagnostics.empty:
                st.info("No directional forecasts matured, so no trade diagnostic exists.")
            else:
                show = diagnostics.copy()
                for column in ("win_rate", "gross_expectancy", "net_expectancy",
                               "profit_factor", "sortino", "max_drawdown", "total_net_return"):
                    if column in show.columns:
                        show[column] = show[column].map(lambda v: _fmt_num(v, 5))
                st.dataframe(show, hide_index=True, width="stretch")
            if costs is not None and not costs.empty:
                st.markdown("**Cost sensitivity (net expectancy as round-trip cost rises)**")
                show = costs.copy()
                for column in ("gross_expectancy", "net_expectancy", "profit_factor",
                               "sortino", "max_drawdown", "total_net_return"):
                    if column in show.columns:
                        show[column] = show[column].map(lambda v: _fmt_num(v, 5))
                st.dataframe(show, hide_index=True, width="stretch")

    # ---- F. calibration -------------------------------------------------------
    st.subheader("F. Calibration and classification quality")
    st.caption(
        "Calibration asks whether a predicted probability of x% happened about x% of the "
        "time. Isotonic calibration is fitted on the chronological tail of each training "
        "window only; it is never fitted on the test rows. When there are too few rows the "
        "raw probabilities are kept and `calibration_active` records that."
    )
    calibration = metrics_bundle.get("calibration", pd.DataFrame())
    if calibration is None or calibration.empty or not chart_model:
        st.info("No matured probabilities in this scope to calibrate.")
    else:
        pset = st.selectbox(
            "Probability set",
            ["strength", "direction"],
            index=0,
            key="ti_calibration_set",
            help="Strength change and future direction are separate mutually exclusive sets.",
        )
        rel = calibration.loc[
            (calibration["model"] == chart_model)
            & (calibration["horizon_label"] == chart_horizon)
            & (calibration["probability_set"] == pset)
        ].copy()
        if rel.empty:
            st.info("This model/horizon/set has no reliability bins yet.")
        else:
            rel["mean_predicted"] = pd.to_numeric(rel["mean_predicted"], errors="coerce")
            rel["observed"] = pd.to_numeric(rel["observed"], errors="coerce")
            rel = rel.dropna(subset=["mean_predicted", "observed"])
            if rel.empty:
                st.info("The reliability bins are empty after dropping missing values.")
            else:
                guide = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
                lines = (
                    alt.Chart(rel)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X(
                            "mean_predicted:Q",
                            title="mean predicted probability",
                            scale=alt.Scale(domain=[0, 1]),
                        ),
                        y=alt.Y(
                            "observed:Q",
                            title="observed frequency",
                            scale=alt.Scale(domain=[0, 1]),
                        ),
                        color=alt.Color("class:N", title=None),
                        tooltip=[
                            alt.Tooltip("class:N", title="class"),
                            alt.Tooltip("bin:Q", title="bin"),
                            alt.Tooltip("n:Q", title="rows"),
                            alt.Tooltip("mean_predicted:Q", title="predicted", format=".3f"),
                            alt.Tooltip("observed:Q", title="observed", format=".3f"),
                        ],
                    )
                )
                identity = (
                    alt.Chart(guide)
                    .mark_line(color="#888888", strokeDash=[4, 4])
                    .encode(x="x:Q", y="y:Q")
                )
                st.altair_chart(
                    alt.layer(lines, identity)
                    .properties(width=460, height=380)
                    .resolve_scale(x="shared", y="shared"),
                    width="content",
                )
                st.caption(
                    f"Chart 5 of 7 — reliability for {model_label(chart_model)} at "
                    f"{chart_horizon} ({pset}). A point on the dashed 1:1 line is calibrated; "
                    "above it the model was under-confident, below it over-confident. "
                    "Bins with few rows are noisy."
                )
                with st.expander("Reliability bins"):
                    st.dataframe(rel, hide_index=True, width="stretch")

    if not scope_matured.empty and chart_model:
        metric_row = metrics.loc[
            (metrics["model"] == chart_model) & (metrics["horizon_label"] == chart_horizon)
        ] if metrics is not None and not metrics.empty else pd.DataFrame()
        if not metric_row.empty:
            row = metric_row.iloc[0]
            b = st.columns(4)
            b[0].metric("Strength Brier", _fmt_num(row.get("strength_brier"), 4))
            b[1].metric("Strength ECE", _fmt_num(row.get("strength_ece"), 4))
            b[2].metric("Direction Brier", _fmt_num(row.get("direction_brier"), 4))
            b[3].metric("Direction ECE", _fmt_num(row.get("direction_ece"), 4))
            st.caption(
                f"Calibration was active on {_fmt_num(float(pd.to_numeric(pd.Series([row.get('calibration_active_fraction')]), errors='coerce').iloc[0]) * 100.0, 1)}% "
                "of these rows. Brier and ECE are proper scoring diagnostics; the 80% "
                f"interval covered {_fmt_num(float(pd.to_numeric(pd.Series([row.get('interval_coverage_80')]), errors='coerce').iloc[0]) * 100.0, 1)}% "
                "of realised scores."
            )

        # Per-class precision/recall.
        pair = scope_matured.loc[
            (scope_matured["model"] == chart_model)
            & (scope_matured["horizon_label"] == chart_horizon)
        ].copy()
        if not pair.empty:
            predicted_event = np.asarray(
                [
                    STRENGTH_CLASSES[int(np.argmax(row))]
                    for row in pair[["prob_weakening", "prob_stable", "prob_strengthening"]].to_numpy(dtype="float64")
                ]
            )
            rows = []
            for task, actual, predicted, labels in (
                ("category", pair["actual_category"], pair["predicted_category"], settings.categories),
                ("direction", pair["actual_direction"], pair["predicted_direction"], ("BEAR", "NEUTRAL", "BULL")),
                ("strength event", pair["actual_strength_event"], predicted_event, STRENGTH_CLASSES),
            ):
                class_table = per_class_frame(actual, predicted, labels)
                class_table.insert(0, "task", task)
                rows.append(class_table)
            st.markdown("**Per-class precision / recall**")
            st.dataframe(pd.concat(rows, ignore_index=True), hide_index=True, width="stretch")
            st.caption(
                "Macro-F1 and balanced accuracy in section E average these classes equally, "
                "so a rare 'Very Strong' class is not hidden by the majority class."
            )

    # ---- G. HMM comparison ----------------------------------------------------
    st.subheader("G. Does the causal HMM add value?")
    st.caption(
        "The HMM is an independent context model, fitted on an early burn-in window and "
        "advanced with the forward filter. Its state probabilities are inputs only; the "
        "smoother is never used and HMM states are never equated with trend labels. "
        "This section compares `lightgbm_regime` with the same model without HMM features."
    )
    hmm_rows = pd.DataFrame()
    if comparisons is not None and not comparisons.empty:
        hmm_rows = comparisons.loc[
            (comparisons["model_a"] == "lightgbm_regime")
            & (comparisons["model_b"] == "lightgbm")
        ].copy()
    if hmm_rows.empty:
        st.info(
            "No paired HMM comparison in this scope. It needs both `lightgbm_regime` and "
            "`lightgbm` to have matured forecasts at the same origins."
        )
    else:
        show = hmm_rows.copy()
        for column in ("difference_a_minus_b", "ci_low", "ci_high", "share_a_better"):
            if column in show.columns:
                show[column] = show[column].map(lambda v: _fmt_num(v, 4))
        st.dataframe(show, hide_index=True, width="stretch")
        st.caption(
            "A negative difference means model A had the lower loss. The interval describes "
            "sampling uncertainty; it is not a p-value and no significance claim is made. "
            "An interval spanning zero means this fixture does not distinguish the two."
        )
        chart_rows = hmm_rows.loc[hmm_rows["metric"] == "mae_score"].copy()
        if chart_rows.empty:
            chart_rows = hmm_rows.copy()
        chart_rows["difference_a_minus_b"] = pd.to_numeric(
            chart_rows["difference_a_minus_b"], errors="coerce"
        )
        chart_rows = chart_rows.dropna(subset=["difference_a_minus_b"])
        if chart_rows.empty:
            st.info("Chart 7: the paired differences are missing.")
        else:
            order_h = [h.label for h in settings.horizons]
            zero = pd.DataFrame({"x": [0.0]})
            points = (
                alt.Chart(chart_rows)
                .mark_point(filled=True, size=80, color="#72B7B2")
                .encode(
                    x=alt.X("difference_a_minus_b:Q", title="MAE difference (A − B)"),
                    y=alt.Y("horizon_label:N", sort=order_h, title="horizon"),
                    tooltip=[
                        alt.Tooltip("horizon_label:N", title="horizon"),
                        alt.Tooltip("difference_a_minus_b:Q", title="difference", format=".4f"),
                        alt.Tooltip("ci_low:Q", title="CI low", format=".4f"),
                        alt.Tooltip("ci_high:Q", title="CI high", format=".4f"),
                        alt.Tooltip("n:Q", title="pairs"),
                    ],
                )
            )
            bars = (
                alt.Chart(chart_rows)
                .mark_rule(strokeWidth=2, color="#72B7B2", opacity=0.5)
                .encode(
                    y=alt.Y("horizon_label:N", sort=order_h),
                    x=alt.X("ci_low:Q"),
                    x2="ci_high:Q",
                )
            )
            zero_rule = (
                alt.Chart(zero)
                .mark_rule(color="#888888", strokeDash=[4, 4])
                .encode(x="x:Q")
            )
            st.altair_chart(
                alt.layer(bars, points, zero_rule).properties(height=300),
                width="stretch",
            )
            st.caption(
                "Chart 7 of 7 — paired block-bootstrap MAE difference (HMM model minus the "
                "same model without HMM features). Points left of zero favour the HMM model; "
                "bars are the bootstrap interval. This is evidence about this fixture, not "
                "a claim that HMM features help in general."
            )
        if experiment_meta:
            regime_meta = experiment_meta.get("regime") or {}
            if regime_meta:
                st.caption(
                    f"HMM burn-in ended at {regime_meta.get('burnin_end_timestamp', 'N/A')}; "
                    f"status `{regime_meta.get('status', 'fitted')}`, "
                    f"{regime_meta.get('n_components', 'N/A')} components."
                )

    # ---- H. coverage, staleness, failures ------------------------------------
    st.subheader("H. Coverage and failures")
    coverage = metrics_bundle.get("coverage", pd.DataFrame())
    if coverage is None or coverage.empty:
        st.info("No coverage to report in this scope.")
    else:
        show = coverage.copy()
        show["model"] = show["model"].map(model_label)
        st.dataframe(show, hide_index=True, width="stretch")
        if not bool(coverage["meets_1000_oos"].any()):
            st.warning(
                "No model/horizon reaches 1,000 matured out-of-sample points in this scope. "
                "The actual counts are shown; the brief's target was not met and no "
                "coverage is fabricated."
            )
        st.caption(
            "Predictions are issued at every origin; an outcome is attached only after its "
            "horizon has elapsed. That is why matured counts trail prediction counts."
        )

    if last_candle is not None and not scope_predictions.empty:
        latest_prediction = pd.to_datetime(
            scope_predictions["timestamp"], utc=True, errors="coerce"
        ).max()
        age = staleness(latest_prediction, last_candle, settings.bar_minutes)
        st.markdown("**Staleness**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "latest prediction (UTC)": _fmt_ts_short(latest_prediction),
                        "last candle (UTC)": _fmt_ts_short(last_candle),
                        "bars behind": age.get("bars_behind"),
                        "stale": bool(age.get("stale")),
                        "note": age.get("note"),
                    }
                ]
            ),
            hide_index=True,
            width="stretch",
        )

    if experiment_meta:
        failures = experiment_meta.get("failures") or []
        st.markdown("**Model-level failures recorded for this experiment**")
        if failures:
            st.dataframe(pd.DataFrame(failures), hide_index=True, width="stretch")
            st.caption(
                "Failures are isolated: the other models still completed and no forecast "
                "was fabricated for a failed model."
            )
        else:
            st.success("No model-level failures were recorded.")
        st.caption(
            f"Thresholds frozen for this experiment: "
            f"{', '.join(f'{float(t):.2f}' for t in thresholds)}. "
            f"Refit every {experiment_meta.get('refit_every_bars', 'N/A')} bars; "
            f"forecast every {experiment_meta.get('forecast_every_bars', 'N/A')} bars; "
            f"window `{experiment_meta.get('train_window', 'N/A')}`."
        )

    # ---- I. artifacts ---------------------------------------------------------
    st.subheader("I. Experiment artifacts")
    st.caption(
        "Each explicit run can write a self-contained experiment directory: metadata, "
        "predictions, outcomes, metrics, comparisons, diagnostics, coverage, fit reports "
        "and the indicator/target documentation. The shared ledger is append-only; only "
        "the experiment directory can be overwritten, and only via the run checkbox."
    )
    if experiment_table is None or experiment_table.empty:
        st.info(f"No experiment directories under `{settings.experiments_dir()}` yet.")
    else:
        artifact_options = [str(value) for value in experiment_table["experiment_id"]]
        default_index = (
            artifact_options.index(experiment_id) if experiment_id in artifact_options else 0
        )
        artifact_experiment = st.selectbox(
            "Experiment directory",
            artifact_options,
            index=default_index,
            key="ti_artifact_experiment",
        )
        info = experiment_table.loc[
            experiment_table["experiment_id"] == artifact_experiment
        ].iloc[0]
        a = st.columns(3)
        a[0].metric("Forecasts", f"{int(info.get('n_predictions') or 0):,}")
        a[1].metric("Matured", f"{int(info.get('n_matured') or 0):,}")
        a[2].metric(
        "Created",
        _fmt_ts_short(info.get("created_at")),
        help=f"Full timestamp: {info.get('created_at')}",
    )
        st.caption(f"Directory: `{info.get('path')}` | models: {info.get('models') or '—'}")
        directory = settings.experiments_dir() / artifact_experiment
        if (directory / "refresh_log.json").exists():
            st.caption(
                "These per-run CSV/metadata counts describe the original walk-forward. "
                "Predict-only refreshes are appended to the shared ledger and listed in "
                "`refresh_log.json`; the ledger is the canonical record."
            )
        if directory.exists():
            for path in sorted(directory.iterdir()):
                if not path.is_file():
                    continue
                mime = (
                    "text/csv"
                    if path.suffix.lower() == ".csv"
                    else "application/json"
                    if path.suffix.lower() == ".json"
                    else "text/plain"
                )
                st.download_button(
                    f"Download {path.name}",
                    data=path.read_bytes(),
                    file_name=path.name,
                    mime=mime,
                    key=f"ti_artifact_dl_{artifact_experiment}_{path.name}",
                )
            metadata_path = directory / "metadata.json"
            if metadata_path.exists():
                with st.expander("metadata.json"):
                    show_json(read_json(str(metadata_path)))
        if not scope_predictions.empty:
            st.download_button(
                "Download the scoped forecasts (CSV)",
                data=scope_predictions.to_csv(index=False).encode("utf-8"),
                file_name=(
                    f"trend_predictions_{experiment_id or 'all'}.csv"
                ),
                mime="text/csv",
                key="ti_download_predictions",
            )

    # ---- J-N. Trend Reversal Intelligence (same page, confirmation only) --------
    # This is deliberately appended to the existing page rather than creating a new
    # page. Every probability below is read from the immutable reversal ledger.
    from src.trend_reversal.config import settings_are_enabled as trev_settings_enabled
    from src.trend_reversal.evaluation import (
        detection_rate,
        evaluate_reversals,
        warning_diagnostics,
    )
    from src.trend_reversal.reporting import (
        current_assessment,
        directional_probabilities,
        probability_sets,
    )

    trev_settings = trend_reversal_settings()
    trev_frames = trend_reversal_frames()
    trev_predictions = trev_frames.get("predictions", pd.DataFrame())
    trev_outcomes = trev_frames.get("outcomes", pd.DataFrame())
    trev_joined = trev_frames.get("joined", pd.DataFrame())
    trev_available = not trev_predictions.empty

    st.divider()
    st.subheader("J. Reversal intelligence: current confirmation")
    st.caption(
        "This is a **confirmation layer**, not a signal. It estimates the calibrated "
        "probability that the current trend is replaced by a confirmed structural "
        "reversal inside the forward horizon. A normal pullback is not labelled a "
        "reversal. Every number here comes from a stored out-of-sample row; nothing is "
        "fabricated when the ledger is empty."
    )
    if not trev_settings_enabled(trev_settings):
        st.warning(
            "Trend reversal is disabled in `config/default.yaml` "
            "(`trend_reversal.enabled: false`). Sections J-N are read-only and empty."
        )

    st.markdown("**Risk-class thresholds (session only; config is never rewritten)**")
    default_bands = {label: float(upper) for upper, label in trev_settings.risk_bands}
    upper_so_far = 0
    bands: List[tuple] = []
    band_widgets = st.columns(5)
    for index, (label, fallback) in enumerate(
        (
            ("Very Low", default_bands.get("Very Low", 20.0)),
            ("Low", default_bands.get("Low", 40.0)),
            ("Moderate", default_bands.get("Moderate", 60.0)),
            ("High", default_bands.get("High", 80.0)),
        )
    ):
        lower = max(int(upper_so_far) + 1, 1)
        initial = min(max(int(fallback), lower), 99)
        with band_widgets[index]:
            value = st.number_input(
                f"{label} up to (%)",
                min_value=lower,
                max_value=99,
                value=initial,
                step=1,
                key=f"trev_band_{index}",
            )
            upper_so_far = value
            bands.append((float(value), label))
    bands.append((100.0, "Very High"))
    with band_widgets[4]:
        st.caption("Very High: 80–100% by default, shown as the final band.")

    horizons = list(trev_settings.horizon_bars)
    trev_horizon = st.selectbox(
        "Reversal horizon",
        horizons,
        index=horizons.index(trev_settings.primary_horizon)
        if trev_settings.primary_horizon in horizons
        else 0,
        key="trev_horizon",
        help="Forward bars are configured separately from the feature lookback.",
    )
    trev_models = _trev_model_choices(trev_predictions)
    trev_model = (
        st.selectbox("Reversal model", trev_models, index=0, key="trev_model")
        if trev_models
        else None
    )
    trev_row = current_assessment(
        frame if frame is not None else pd.DataFrame(),
        trev_settings,
        predictions=trev_predictions,
        horizon=trev_horizon,
        model=trev_model,
        cfg=get_config(),
    )
    reversal_probability = trev_row.get("prob_reversal")
    cards = st.columns(6)
    cards[0].metric("Current trend", str(trev_row.get("trend") or "N/A"))
    cards[1].metric(
        "Expected direction",
        str(trev_row.get("expected_direction")) if trev_available else "N/A",
    )
    cards[2].metric(
        "Horizon",
        f"{trev_horizon} / {trev_settings.horizon_bars.get(trev_horizon, 'N/A')} bars",
    )
    cards[3].metric("Model confidence", _fmt_num(trev_row.get("model_confidence"), 3))
    cards[4].metric("Trend strength", _fmt_num(trev_row.get("trend_strength"), 1))
    cards[5].metric("Risk class", _trev_risk_class(reversal_probability, bands))
    detail = st.columns(3)
    detail[0].metric("P(confirmed reversal)", _trev_pct(reversal_probability, 2))
    detail[1].metric(
        "Stage at origin",
        str(trev_row.get("stage")) if trev_available else "untrained",
    )
    detail[2].metric(
        "Calibration",
        "active" if trev_row.get("calibration_active") else ("N/A" if not trev_available else "fallback"),
    )
    if trev_available:
        st.caption(
            f"Ledger origin {_fmt_ts_short(trev_row.get('timestamp'))} UTC | model "
            f"`{trev_row.get('model')}` | experiment `{trev_row.get('experiment_id')}`. "
            f"Origin trend: {trev_row.get('origin_trend')}"
            + (
                " (matches current)."
                if trev_row.get("trend_matches_origin")
                else " (current trend has since moved; the stored read is historical)."
            )
            + " Model confidence is 1 minus normalised entropy of the probability "
            "vector, not a claim of accuracy. Confirmation only: no signal, forecast "
            "or risk setting is changed."
        )
    else:
        st.warning(
            "Untrained: no out-of-sample reversal forecast exists yet. The current trend "
            "is computed causally from candles, but the probability, stage, confidence "
            "and risk class are intentionally left unstated rather than invented. Run a "
            "walk-forward in section N or use `experiments/run_trend_reversal.py`."
        )

    st.subheader("K. Directional probabilities (conditional, not additive)")
    if not trev_available:
        st.info("No ledger forecast exists, so no directional probability is shown.")
    else:
        directional = directional_probabilities(trev_row)
        directional["probability"] = directional["probability"].map(
            lambda value: _trev_pct(value, 2)
        )
        directional["active"] = directional["active"].map(
            lambda flag: "yes" if bool(flag) else "no"
        )
        st.dataframe(directional, hide_index=True, width="stretch")
        sets = probability_sets(trev_row)
        exclusive = pd.DataFrame(
            [
                {
                    "outcome": str(key),
                    "probability": _trev_pct(sets.get(key), 2),
                }
                for key in ("continuation", "to_bullish", "to_bearish")
            ]
        )
        st.markdown("**Mutually exclusive set for this origin trend**")
        st.dataframe(exclusive, hide_index=True, width="stretch")
        st.caption(
            "The four rows above answer four *different* conditional questions "
            "(Bullish→Bearish, Bearish→Bullish, Sideways→Bullish, Sideways→Bearish). "
            "Only the row matching the ledger origin trend applies; it is marked active "
            "even if the current trend has since moved. They must never be summed. The "
            "three-row table is the actual probability distribution for that origin trend."
        )

    st.subheader("L. Historical reversal probability")
    if not trev_available:
        st.info("The history chart needs persisted forecasts; none exists yet.")
    else:
        hist = trev_predictions.loc[
            (trev_predictions["horizon_label"].astype(str) == trev_horizon)
            & (trev_predictions["model"].astype(str) == str(trev_model))
        ].copy()
        if hist.empty:
            st.info(f"No {trev_horizon} forecasts for `{trev_model}` in the ledger.")
        else:
            hist["timestamp"] = pd.to_datetime(hist["timestamp"], utc=True, errors="coerce")
            hist["prob_reversal"] = pd.to_numeric(hist["prob_reversal"], errors="coerce")
            series = (
                hist.dropna(subset=["timestamp", "prob_reversal"])
                .groupby("timestamp")["prob_reversal"]
                .mean()
                .sort_index()
                .tail(1200)
                .to_frame()
            )
            if series.empty:
                st.info("No finite probabilities to plot for this selection.")
            else:
                threshold = float(trev_settings.evaluation["warning_probability"])
                plot = series.reset_index(names="timestamp")
                history_line = (
                    alt.Chart(plot)
                    .mark_line(color="#4C78A8", strokeWidth=1.8)
                    .encode(
                        x=alt.X(
                            "timestamp:T",
                            title=None,
                            axis=alt.Axis(format=TS_AXIS_FMT, labelOverlap="greedy"),
                        ),
                        y=alt.Y(
                            "prob_reversal:Q",
                            title="P(confirmed reversal)",
                            scale=alt.Scale(domain=[0, 1]),
                        ),
                        tooltip=[
                            alt.Tooltip("timestamp:T", title="origin", format=TS_TIP_FMT),
                            alt.Tooltip("prob_reversal:Q", title="P(reversal)", format=".3f"),
                        ],
                    )
                )
                threshold_rule = (
                    alt.Chart(pd.DataFrame({"threshold": [threshold]}))
                    .mark_rule(color="#888888", strokeDash=[4, 4])
                    .encode(y="threshold:Q")
                )
                st.altair_chart(
                    alt.layer(history_line, threshold_rule)
                    .resolve_scale(y="shared")
                    .properties(height=300),
                    width="stretch",
                )
                st.caption(
                    f"Out-of-sample origins only, at {trev_horizon}. The dotted decision "
                    f"threshold is {threshold * 100:.0f}%; the history is not refitted by "
                    "this page."
                )

    st.subheader("M. Reversal points and predicted vs actual")
    trev_sig = (
        len(frame) if frame is not None else 0,
        str(frame.index[0]) if frame is not None and not frame.empty else "",
        str(frame.index[-1]) if frame is not None and not frame.empty else "",
        float(frame["close"].iloc[-1]) if frame is not None and not frame.empty else 0.0,
    )
    trev_events = (
        trend_reversal_events(trev_sig, trev_settings.config_hash(), frame)
        if frame is not None and not frame.empty
        else pd.DataFrame()
    )
    display_events = (
        trev_events.loc[
            (
                pd.to_datetime(trev_events["timestamp"], utc=True)
                >= frame.index[max(0, len(frame) - 1500)]
            )
            & (pd.to_datetime(trev_events["timestamp"], utc=True) <= frame.index[-1])
        ].copy()
        if not trev_events.empty and frame is not None and len(frame) >= 2
        else pd.DataFrame()
    )
    matched = pd.DataFrame()
    if not trev_outcomes.empty and not trev_predictions.empty:
        matched = trev_outcomes.merge(
            trev_predictions[
                [
                    "prediction_id",
                    "trend",
                    "model",
                    "horizon_label",
                    "prob_reversal",
                    "risk_class",
                    "expected_direction",
                ]
            ],
            on="prediction_id",
            how="left",
            suffixes=("", "_prediction"),
        )
        matched = matched.loc[
            (matched["horizon_label"].astype(str) == trev_horizon)
            & (matched["model"].astype(str) == str(trev_model))
        ].copy()
    if frame is None or frame.empty:
        st.info("Load candles to see reversal points on price.")
    else:
        price = frame.tail(1500)[["close"]].reset_index(names="timestamp").copy()
        price["timestamp"] = pd.to_datetime(price["timestamp"], utc=True)
        layers = [
            alt.Chart(price)
            .mark_line(color="#4C78A8", strokeWidth=1.5)
            .encode(
                x=alt.X(
                    "timestamp:T",
                    title=None,
                    axis=alt.Axis(format=TS_AXIS_FMT, labelOverlap="greedy"),
                ),
                y=alt.Y("close:Q", title="close", scale=alt.Scale(zero=False)),
                tooltip=[
                    alt.Tooltip("timestamp:T", title="bar", format=TS_TIP_FMT),
                    alt.Tooltip("close:Q", title="close", format=",.2f"),
                ],
            )
        ]
        if not display_events.empty:
            actual = display_events.merge(price[["timestamp", "close"]], on="timestamp", how="inner")
            if not actual.empty:
                layers.append(
                    alt.Chart(actual)
                    .mark_point(filled=True, size=110, opacity=0.9)
                    .encode(
                        x="timestamp:T",
                        y="close:Q",
                        color=alt.Color(
                            "direction:N",
                            title="actual reversal",
                            scale=alt.Scale(
                                domain=["Bullish", "Bearish"],
                                range=["#54A24B", "#E45756"],
                            ),
                        ),
                        tooltip=[
                            alt.Tooltip("timestamp:T", title="confirmed", format=TS_TIP_FMT),
                            alt.Tooltip("direction:N", title="reversal to"),
                            alt.Tooltip("kind:N", title="structure"),
                            alt.Tooltip("displacement_atr:Q", title="displacement / ATR", format=".2f"),
                        ],
                    )
                )
        if not matched.empty:
            window_start, window_end = price["timestamp"].iloc[0], price["timestamp"].iloc[-1]
            points = matched.copy()
            points["origin_timestamp"] = pd.to_datetime(
                points["origin_timestamp"], utc=True, errors="coerce"
            )
            points = points.loc[
                points["origin_timestamp"].between(window_start, window_end)
            ].merge(
                price[["timestamp", "close"]].rename(
                    columns={"timestamp": "origin_timestamp", "close": "origin_close"}
                ),
                on="origin_timestamp",
                how="inner",
            )
            if not points.empty:
                layers.append(
                    alt.Chart(points)
                    .mark_point(shape="diamond", filled=True, size=90, opacity=0.85)
                    .encode(
                        x=alt.X("origin_timestamp:T", title=None),
                        y=alt.Y("origin_close:Q", title=None),
                        color=alt.Color(
                            "warning_correct:N",
                            title="warning correct",
                            scale=alt.Scale(domain=[True, False], range=["#54A24B", "#E45756"]),
                        ),
                        tooltip=[
                            alt.Tooltip("origin_timestamp:T", title="origin", format=TS_TIP_FMT),
                            alt.Tooltip("prob_reversal:Q", title="P(reversal)", format=".3f"),
                            alt.Tooltip("actual_outcome:N", title="actual"),
                            alt.Tooltip("warning_correct:N", title="warning correct"),
                        ],
                    )
                )
        st.altair_chart(alt.layer(*layers).resolve_scale(y="shared").properties(height=360), width="stretch")
        st.caption(
            "Circles are accepted structural reversals (BOS/CHoCH with ATR noise band "
            "and displacement). Diamonds are stored forecast origins whose outcome has "
            "matured. No line joins an origin to a future price. Pullbacks that failed "
            "the structure/noise/displacement rules are not plotted."
        )
        if matched.empty:
            st.info("No matured prediction/outcome pairs for this model and horizon yet.")
        else:
            shown = matched.tail(25).copy()
            shown["origin (UTC)"] = shown["origin_timestamp"].map(_fmt_ts_short)
            shown["P(reversal)"] = shown["prob_reversal"].map(
                lambda value: _trev_pct(value, 2)
            )
            shown["warning"] = shown["warning"].fillna(False).astype(bool).map(
                lambda flag: "yes" if flag else "no"
            )
            shown["correct"] = shown["warning_correct"].fillna(False).astype(bool).map(
                lambda flag: "yes" if flag else "no"
            )
            st.dataframe(
                shown.loc[
                    :,
                    [
                        "origin (UTC)",
                        "trend",
                        "expected_direction",
                        "P(reversal)",
                        "warning",
                        "actual_outcome",
                        "correct",
                    ],
                ],
                hide_index=True,
                width="stretch",
            )

    st.subheader("N. Reversal validation, horizon view and diagnostics")
    validation = evaluate_reversals(trev_joined, trev_settings)
    metrics = validation.get("metrics", pd.DataFrame())
    if metrics is None or metrics.empty:
        st.info(
            "No matured out-of-sample reversal rows exist, so no precision, recall, "
            "AUC, Brier or ECE is reported. Immature forecasts are never scored as zero "
            "error."
        )
    else:
        shown_metrics = metrics.copy()
        for column in (
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
            "brier",
            "ece",
            "fpr",
            "fnr",
            "avg_warning_lead_hours",
            "multiclass_brier",
            "multiclass_ece",
            "base_rate",
        ):
            if column in shown_metrics.columns:
                shown_metrics[column] = shown_metrics[column].map(
                    lambda value: _fmt_num(value, 4)
                )
        keep = [
            "model",
            "horizon_label",
            "trend",
            "n_matured",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
            "brier",
            "ece",
            "fpr",
            "fnr",
            "avg_warning_lead_hours",
        ]
        st.dataframe(
            shown_metrics.loc[:, [c for c in keep if c in shown_metrics.columns]],
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Matured rows only. ROC-AUC and PR-AUC are NaN when a slice has only one "
            "class; that is an honest absence of evidence, not a zero score. Overlapping "
            "horizons make the effective sample smaller than the row count."
        )
        reliability = validation.get("reliability", pd.DataFrame())
        if reliability is not None and not reliability.empty:
            rel = reliability.dropna(subset=["actual", "predicted"]).copy()
            if not rel.empty:
                guide = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
                curve = (
                    alt.Chart(rel)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X("predicted:Q", title="mean predicted", scale=alt.Scale(domain=[0, 1])),
                        y=alt.Y("actual:Q", title="observed frequency", scale=alt.Scale(domain=[0, 1])),
                        tooltip=[
                            alt.Tooltip("bin:Q", title="bin"),
                            alt.Tooltip("count:Q", title="rows"),
                            alt.Tooltip("predicted:Q", title="predicted", format=".3f"),
                            alt.Tooltip("actual:Q", title="actual", format=".3f"),
                        ],
                    )
                )
                identity = (
                    alt.Chart(guide)
                    .mark_line(color="#888888", strokeDash=[4, 4])
                    .encode(x="x:Q", y="y:Q")
                )
                st.altair_chart(
                    alt.layer(curve, identity)
                    .properties(width=420, height=340)
                    .resolve_scale(x="shared", y="shared"),
                    width="content",
                )

    st.markdown("**Horizon view (newest stored origin per horizon)**")
    if not trev_available:
        st.caption("No reversal ledger yet; the horizon view stays empty.")
    else:
        latest = trev_predictions.sort_values("timestamp").copy()
        latest = latest.groupby(["model", "horizon_label"], as_index=False).tail(1)
        latest = latest.loc[latest["model"].astype(str) == str(trev_model)]
        if latest.empty:
            st.caption(f"No `{trev_model}` forecasts to show.")
        else:
            latest = latest.copy()
            latest["origin (UTC)"] = latest["timestamp"].map(_fmt_ts_short)
            latest["P(reversal)"] = latest["prob_reversal"].map(
                lambda value: _trev_pct(value, 2)
            )
            latest["P(continuation)"] = latest["prob_continuation"].map(
                lambda value: _trev_pct(value, 2)
            )
            latest["confidence"] = latest["model_confidence"].map(
                lambda value: _fmt_num(value, 3)
            )
            st.dataframe(
                latest.loc[
                    :,
                    [
                        "horizon_label",
                        "origin (UTC)",
                        "trend",
                        "expected_direction",
                        "stage",
                        "risk_class",
                        "P(reversal)",
                        "P(continuation)",
                        "confidence",
                    ],
                ].rename(columns={"horizon_label": "horizon", "trend": "origin trend"}),
                hide_index=True,
                width="stretch",
            )

    diagnostics = warning_diagnostics(trev_joined, trev_events, trev_settings)
    false_warnings = diagnostics.get("false_warnings", pd.DataFrame())
    missed = diagnostics.get("missed_reversals", pd.DataFrame())
    d1, d2, d3 = st.columns(3)
    d1.metric("False warnings", f"{0 if false_warnings.empty else len(false_warnings):,}")
    d2.metric("Missed reversals", f"{0 if missed.empty else len(missed):,}")
    d3.metric("Detection rate", _fmt_num(detection_rate(trev_joined, trev_events), 3))
    if not trev_joined.empty:
        with st.expander("False warnings and missed reversals"):
            if false_warnings.empty:
                st.caption("No matured warning was followed by continuation.")
            else:
                st.dataframe(
                    false_warnings.loc[
                        :,
                        [
                            c
                            for c in (
                                "timestamp",
                                "model",
                                "horizon_label",
                                "trend",
                                "prob_reversal",
                                "actual_outcome",
                            )
                            if c in false_warnings.columns
                        ],
                    ],
                    hide_index=True,
                    width="stretch",
                )
            if missed.empty:
                st.caption("No accepted reversal event was outside the forecast coverage.")
            else:
                st.dataframe(
                    missed.loc[
                        :,
                        [
                            c
                            for c in (
                                "timestamp",
                                "direction",
                                "from_trend",
                                "kind",
                                "displacement_atr",
                            )
                            if c in missed.columns
                        ],
                    ],
                    hide_index=True,
                    width="stretch",
                )
            st.caption(
                "A missed reversal is an accepted structural event not matched by a "
                "stored prediction. A false warning is a matured forecast that crossed "
                "the configured warning threshold but was followed by continuation."
            )

    with st.expander("Run a reversal walk-forward", expanded=not trev_available):
        st.caption(
            "Opt-in only. Fits the enabled classifiers at chronological refit origins, "
            "calibrates on a chronological validation tail, attaches outcomes only after "
            "the horizon matures, and appends immutable rows. No existing forecast or "
            "signal is edited."
        )
        if frame is None or frame.empty:
            st.warning("No OHLCV data is loaded. Load candles in the sidebar first.")
        else:
            c1, c2, c3 = st.columns([1.1, 1.1, 2.6])
            trev_origins = c1.number_input(
                "Reversal forecast origins",
                min_value=8,
                max_value=2000,
                value=min(80, int(trev_settings.walk_forward.get("max_origins") or 80)),
                step=8,
                key="trev_run_origins",
            )
            trev_every = c2.number_input(
                "Reversal forecast every N bars",
                min_value=4,
                max_value=512,
                value=int(trev_settings.walk_forward.get("forecast_every_bars", 48)),
                step=4,
                key="trev_run_every",
            )
            confirm_trev = c3.checkbox(
                "Append to the immutable reversal ledger and write an experiment",
                value=False,
                key="trev_run_confirm",
            )
            if not st.button(
                "Run reversal walk-forward",
                key="trev_run_button",
                type="primary",
                disabled=not confirm_trev,
            ):
                if not confirm_trev:
                    st.caption("Tick the confirmation box to enable the run.")
            else:
                from src.trend_reversal.config import settings_from_config
                from src.trend_reversal.walk_forward import run_walk_forward

                run_settings = settings_from_config(get_config())
                run_settings.walk_forward["max_origins"] = int(trev_origins)
                run_settings.walk_forward["forecast_every_bars"] = int(trev_every)
                status = st.status("Running the reversal walk-forward...", expanded=True)
                try:
                    result = run_walk_forward(
                        frame,
                        cfg=get_config(),
                        settings=run_settings,
                        write_ledger=True,
                        write_artifacts=True,
                        progress=lambda message: status.write(message),
                    )
                except Exception as exc:  # noqa: BLE001 - surfaced in the UI
                    status.update(label="Walk-forward failed", state="error")
                    st.error(f"{type(exc).__name__}: {exc}")
                else:
                    status.update(label="Walk-forward complete", state="complete")
                    st.success(
                        f"Experiment `{result.experiment_id}`: {len(result.predictions):,} "
                        f"predictions, {len(result.outcomes):,} matured outcomes, "
                        f"{len(result.events):,} accepted reversal events."
                    )
                    st.cache_data.clear()
                    st.rerun()


# ======================================================================================
# Expected Return Forecasting
# ======================================================================================
@st.cache_resource(show_spinner=False)
def expected_return_settings() -> Any:
    from src.expected_return.config import settings_from_config

    return settings_from_config(get_config())


@st.cache_data(show_spinner="Loading the expected-return ledger...")
def expected_return_ledger(
    predictions_sig: tuple, outcomes_sig: tuple
) -> Dict[str, pd.DataFrame]:
    from src.expected_return.ledger import (
        join_predictions_outcomes,
        read_outcomes,
        read_predictions,
    )

    settings = expected_return_settings()
    predictions = read_predictions(settings)
    outcomes = read_outcomes(settings)
    return {
        "predictions": predictions,
        "outcomes": outcomes,
        "joined": join_predictions_outcomes(predictions, outcomes),
    }


def expected_return_frames() -> Dict[str, pd.DataFrame]:
    settings = expected_return_settings()
    return expected_return_ledger(
        _file_signature(settings.ledger_path()),
        _file_signature(settings.outcomes_path()),
    )


@st.cache_data(show_spinner=False)
def expected_return_experiments(directory_sig: tuple) -> pd.DataFrame:
    from src.expected_return.artifacts import list_experiments

    return list_experiments(expected_return_settings())


def _er_pct(value: Any, digits: int = 3) -> str:
    out = _opt_float(value)
    return "N/A" if out is None else f"{out * 100.0:.{digits}f}%"


def _er_default_model(frame: pd.DataFrame) -> str:
    available = sorted(str(m) for m in frame["model"].dropna().unique()) if "model" in frame.columns else []
    if not available:
        return "zero"
    for preferred in ("lightgbm", "ridge", "ensemble_equal", "zero"):
        if preferred in available:
            return preferred
    return available[0]


def _er_run_panel(ctx: Dict[str, Any], key_prefix: str = "er") -> None:
    """Explicit, opt-in walk-forward run that appends to the ledger."""
    from src.expected_return.config import settings_from_config
    from src.expected_return.walk_forward import run_walk_forward

    data = ctx.get("data")
    if data is None or data.empty:
        st.info(
            "Load candles in the sidebar (or configure `data.path`) before running a "
            "walk-forward. The page will not synthesise data."
        )
        return
    settings = settings_from_config(get_config())
    c1, c2, c3 = st.columns([1.1, 1.2, 2.6])
    origins = c1.number_input(
        "Forecast origins this run",
        min_value=20,
        max_value=2000,
        value=min(200, int(settings.walk_forward.get("max_origins") or 200)),
        step=20,
        key=f"{key_prefix}_origins",
        help="Caps runtime. Each origin produces one forecast per model and horizon.",
    )
    every = c2.number_input(
        "Forecast every N bars",
        min_value=1,
        max_value=512,
        value=int(settings.walk_forward.get("forecast_every_bars", 96)),
        step=4,
        key=f"{key_prefix}_every",
        help=(
            "Use 1 to put the final forecast origin on the newest closed candle. "
            "The default 96-bar cadence can stop up to 24 h before the last bar."
        ),
    )
    confirm = c3.checkbox(
        "Append to the immutable ledger and write an experiment directory",
        value=False,
        key=f"{key_prefix}_confirm",
        help="A run never overwrites a stored forecast. It appends new rows with a new "
             "experiment_id and a new model_version.",
    )
    if not st.button(
        "Run expected-return walk-forward",
        key=f"{key_prefix}_run",
        type="primary",
        disabled=not confirm,
    ):
        if not confirm:
            st.caption(
                "Tick the confirmation box to enable the run. The engine fits every "
                "enabled model at each refit origin; a full-history run can take minutes."
            )
        return
    settings.walk_forward["max_origins"] = int(origins)
    settings.walk_forward["forecast_every_bars"] = int(every)
    status = st.status("Running the expected-return walk-forward...", expanded=True)
    try:
        result = run_walk_forward(
            data,
            cfg=get_config(),
            settings=settings,
            write_ledger=True,
            write_artifacts=True,
            progress=lambda message: status.write(message),
        )
    except Exception as exc:  # noqa: BLE001 - surfaced to the user
        status.update(label="Walk-forward failed", state="error")
        st.error(f"{type(exc).__name__}: {exc}")
        return
    status.update(label="Walk-forward complete", state="complete")
    st.success(
        f"Experiment `{result.experiment_id}`: {result.n_predictions:,} predictions, "
        f"{result.n_outcomes:,} matured outcomes."
    )
    st.cache_data.clear()
    st.rerun()


def _trev_compact_panel(
    ctx: Dict[str, Any],
    *,
    title: str = "Trend reversal (confirmation only, research only)",
    key_prefix: str = "trev_compact",
) -> None:
    """Additive read-only panel for pages that already show forecasts or risk."""
    from src.trend_reversal.config import settings_are_enabled
    from src.trend_reversal.reporting import current_assessment

    st.subheader(title)
    settings = trend_reversal_settings()
    if not settings_are_enabled(settings):
        st.caption(
            "Trend reversal is disabled in `config/default.yaml` "
            "(`trend_reversal.enabled: false`), so this panel is empty."
        )
        return
    predictions = trend_reversal_frames().get("predictions", pd.DataFrame())
    if predictions is None or predictions.empty:
        st.caption(
            "No reversal ledger yet. Open **Trend Intelligence** and run a causal "
            "walk-forward, or use `experiments/run_trend_reversal.py`; this panel only "
            "reads persisted forecasts."
        )
        return
    row = current_assessment(
        ctx.get("data") if ctx.get("data") is not None else pd.DataFrame(),
        settings,
        predictions=predictions,
        horizon=settings.primary_horizon,
        cfg=get_config(),
    )
    if not row.get("available"):
        st.warning(
            "Untrained: the ledger exists but has no forecast for the primary horizon. "
            "No probability is fabricated."
        )
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current trend", str(row.get("trend")))
    c2.metric("Expected direction", str(row.get("expected_direction")))
    c3.metric("P(reversal)", _trev_pct(row.get("prob_reversal"), 2))
    c4.metric("Risk class", _trev_risk_class(row.get("prob_reversal"), settings.risk_bands))
    st.caption(
        f"Origin {_fmt_ts_short(row.get('timestamp'))} UTC | {row.get('horizon_label')} "
        f"({row.get('horizon_bars')} bars) | origin trend {row.get('origin_trend')} | "
        f"{row.get('stage')} | confidence "
        f"{_fmt_num(row.get('model_confidence'), 3)}. Read-only confirmation layer; "
        "no signal or risk setting is changed."
    )


def _trev_validation_panel(ctx: Dict[str, Any]) -> None:
    """Additive validation summary for the existing Walk-forward page."""
    from src.trend_reversal.config import settings_are_enabled
    from src.trend_reversal.evaluation import evaluate_reversals

    settings = trend_reversal_settings()
    if not settings_are_enabled(settings):
        st.caption(
            "Trend reversal is disabled in `config/default.yaml`, so there is nothing to "
            "validate here."
        )
        return
    joined = trend_reversal_frames().get("joined", pd.DataFrame())
    if joined is None or joined.empty:
        st.caption("No reversal ledger yet, so there is no out-of-sample validation to show.")
        return
    metrics = evaluate_reversals(joined, settings).get("metrics", pd.DataFrame())
    if metrics is None or metrics.empty:
        st.caption(
            "Reversal forecasts exist but none has matured yet; nothing is scored as an "
            "error or a success prematurely."
        )
        return
    with st.expander("Trend reversal validation (matured out-of-sample only)"):
        shown = metrics.loc[
            metrics["horizon_label"].astype(str) == settings.primary_horizon
        ].copy()
        if shown.empty:
            st.caption(f"No matured rows for the primary {settings.primary_horizon} horizon.")
            return
        for column in ("precision", "recall", "f1", "roc_auc", "pr_auc", "brier", "ece"):
            if column in shown.columns:
                shown[column] = shown[column].map(lambda value: _fmt_num(value, 4))
        keep = [
            c
            for c in (
                "model",
                "trend",
                "n_matured",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "pr_auc",
                "brier",
                "ece",
            )
            if c in shown.columns
        ]
        st.dataframe(shown.loc[:, keep], hide_index=True, width="stretch")
        st.caption(
            "ROC-AUC and PR-AUC stay NaN when a trend slice has no positive events. "
            "This is a confirmation-layer diagnostic, not a trading result."
        )


def _vol_compact_panel(
    ctx: Dict[str, Any],
    *,
    title: str = "Volatility Forecast (risk context only)",
    key_prefix: str = "vol_compact",
) -> None:
    """Read-only persisted volatility snapshot. Never creates signals or raises leverage."""
    from src.volatility.api import latest_volatility_snapshot
    from src.volatility.config import settings_are_enabled

    st.subheader(title)
    settings = volatility_settings()
    if not settings_are_enabled(settings):
        st.caption("Volatility Forecast is disabled in config (`volatility_forecast.enabled: false`).")
        return
    bundle = volatility_bundle()
    joined = bundle.get("joined", pd.DataFrame())
    if joined is None or joined.empty:
        st.caption("No volatility ledger rows yet. Open **Volatility Forecast** to run a causal walk-forward; this panel only reads persisted forecasts.")
        return
    cutoff = None
    data = ctx.get("data")
    if data is not None and not data.empty:
        cutoff = pd.Timestamp(data.index[-1])
    snap = latest_volatility_snapshot(settings=settings, joined=joined, cutoff=cutoff)
    if not snap.horizons:
        st.warning("Volatility snapshot unavailable (no persisted horizons).")
        return
    primary = next((h for h in snap.horizons if h.horizon_label == settings.primary_horizon), None) or (snap.horizons[0] if snap.horizons else None)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{settings.primary_horizon} vol (ann.)", _fmt_pct(primary.forecast_volatility_annualized, 2))
    c2.metric("Regime", primary.vol_regime_class or "N/A")
    c3.metric("P(spike)", _fmt_pct(primary.p_spike, 1))
    c4.metric("P(contraction)", _fmt_pct(primary.p_contraction, 1))
    stale = "stale" if snap.is_stale else "current"
    st.caption(
        f"Origin {snap.as_of or 'N/A'} | model {snap.model_id or 'N/A'} | {stale}. "
        "Risk/context only: does not independently create directional signals, must not auto-increase leverage, contraction is not breakout proof."
    )
    if snap.is_stale and snap.stale_reason:
        st.warning(snap.stale_reason)


def _er_compact_panel(
    ctx: Dict[str, Any],
    *,
    title: str = "Expected return (ledger cross-check)",
    key_prefix: str = "er_compact",
) -> None:
    """Additive panel for existing Forecast / Signal pages."""
    from src.expected_return.config import settings_are_enabled
    from src.expected_return.reporting import forecasts_at_or_before

    settings = expected_return_settings()
    if not settings_are_enabled(settings):
        st.caption(
            "Expected-return forecasting is disabled in `config/default.yaml` "
            "(`expected_return.enabled: false`), so this panel is empty."
        )
        return
    bundle = expected_return_frames()
    predictions = bundle.get("predictions", pd.DataFrame())
    if predictions is None or predictions.empty:
        st.caption(
            "No expected-return ledger yet. Open **Expected Return Forecast** to run a "
            "causal walk-forward; this panel only reads persisted forecasts."
        )
        return
    st.subheader(title)
    latest = predictions.sort_values("timestamp").iloc[-1]
    model = _er_default_model(predictions)
    causal = forecasts_at_or_before(predictions, latest["timestamp"])
    rows: List[Dict[str, Any]] = []
    for label in settings.horizon_bars:
        subset = causal.loc[
            (causal["horizon_label"] == label) & (causal["model"] == model)
        ]
        if subset.empty:
            continue
        row = subset.sort_values("timestamp").iloc[-1]
        rows.append(
            {
                "horizon": label,
                "origin (UTC)": _fmt_ts_short(row.get("timestamp")),
                "expected return": _er_pct(row.get("predicted_simple_return")),
                "direction": str(row.get("predicted_direction") or "N/A"),
                "P(up)": _fmt_num(row.get("prob_up"), 3),
                "80% interval": (
                    f"{_er_pct(row.get('interval_low'), 3)} - "
                    f"{_er_pct(row.get('interval_high'), 3)}"
                ),
                "sigma (horizon-aligned)": _er_pct(
                    row.get("forecast_uncertainty"), 3
                ),
            }
        )
    if not rows:
        st.caption("The ledger has forecasts but none for a configured horizon.")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "80% interval": st.column_config.TextColumn("80% interval", width="large"),
        "origin (UTC)": st.column_config.TextColumn("origin (UTC)", width="small"),
    })
    st.caption(
        "Read-only. Every row comes from the immutable expected-return ledger; the "
        "interval and sigma are horizon-aligned (a 6h forecast uses a 6h sigma). "
        "Research only, not a trading signal."
    )


def _er_validation_panel(ctx: Dict[str, Any]) -> None:
    """Additive validation summary for the Walk-forward page."""
    from src.expected_return.config import settings_are_enabled
    from src.expected_return.reporting import model_comparison

    settings = expected_return_settings()
    if not settings_are_enabled(settings):
        st.caption(
            "Expected-return forecasting is disabled in `config/default.yaml` "
            "(`expected_return.enabled: false`), so there is nothing to validate."
        )
        return
    joined = expected_return_frames().get("joined", pd.DataFrame())
    if joined is None or joined.empty:
        st.caption(
            "No expected-return ledger yet, so there is nothing to validate here."
        )
        return
    matured = joined.loc[joined["actual_log_return"].notna()]
    if matured.empty:
        st.caption("Expected-return forecasts exist but none has matured yet.")
        return
    table = model_comparison(matured, settings, horizon_label=settings.primary_horizon)
    if table is None or table.empty:
        st.caption("Not enough matured rows for the configured primary horizon.")
        return
    with st.expander(
        f"Expected-return validation ({settings.primary_horizon} horizon, matured only)"
    ):
        columns = [
            "model",
            "n",
            "mae",
            "rmse",
            "hit_rate",
            "mae_skill",
            "interval_coverage",
            "beats_baseline",
        ]
        display = table.loc[:, [c for c in columns if c in table.columns]].copy()
        for column in ("mae", "rmse"):
            display[column] = display[column].map(lambda v: _fmt_num(v, 6))
        for column in ("hit_rate", "mae_skill", "interval_coverage"):
            if column in display.columns:
                display[column] = display[column].map(lambda v: _fmt_num(v, 3))
        st.dataframe(display, hide_index=True, width="stretch")
        st.caption(
            "Out-of-sample and matured only. `mae_skill` is 1 - model MAE / zero-return "
            "MAE; `beats_baseline` is the paired block-bootstrap verdict against zero."
        )


def page_expected_return(ctx: Dict[str, Any]) -> None:
    """Expected-return research page (sections A-H), ledger-backed and causal."""
    from src.expected_return.config import (
        model_label,
        settings_are_enabled,
    )
    from src.expected_return.evaluation import (
        economic_simulation,
        period_breakdown,
        regime_breakdown,
    )
    from src.expected_return.reporting import (
        causal_join,
        coverage_table,
        forecasts_at_or_before,
        latest_forecast,
        model_comparison,
        prediction_history,
        readiness_summary,
        recent_outcome_status,
        resolve_cutoff,
    )

    st.header("Expected Return Forecast")
    _vol_compact_panel(ctx, title="Volatility context (read-only, risk only)", key_prefix="vol_er")
    st.caption(
        "Forward log return `ln(Close[t+h] / Close[t])` at 1h / 3h / 6h / 12h / 24h on "
        "15-minute bars. Strictly chronological walk-forward, immutable ledger, "
        "horizon-aligned uncertainty. **Research only; no live trading.**"
    )

    settings = expected_return_settings()
    if not settings_are_enabled(settings):
        st.info(
            "The engine is disabled in your config (`expected_return.enabled: false`). "
            "Enable it to compute or display forecasts."
        )
        return

    bundle = expected_return_frames()
    predictions = bundle.get("predictions", pd.DataFrame())
    outcomes = bundle.get("outcomes", pd.DataFrame())
    joined = bundle.get("joined", pd.DataFrame())
    readiness = readiness_summary(settings)

    # ---- A. status and provenance -------------------------------------------
    st.subheader("A. Status and provenance")
    latest_row = latest_forecast(joined)
    experiments = expected_return_experiments(
        _file_signature(settings.experiments_dir())
    )
    data = ctx.get("data")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Forecasts", f"{readiness['predictions']:,}")
    m2.metric("Matured outcomes", f"{readiness['matured']:,}")
    m3.metric("Experiments", f"{readiness['experiments']:,}")
    m4.metric(
        "Latest origin",
        _fmt_ts_short(latest_row.get("timestamp")) if latest_row is not None else "N/A",
        help=(
            None
            if latest_row is None
            else f"Full timestamp: {latest_row.get('timestamp')}"
        ),
    )
    if latest_row is not None:
        stale_note = "current"
        try:
            origin = pd.Timestamp(latest_row["timestamp"])
            if origin.tzinfo is None:
                origin = origin.tz_localize("UTC")
            reference = (
                pd.Timestamp(data.index[-1])
                if data is not None and not data.empty
                else pd.Timestamp.now(tz="UTC")
            )
            if reference.tzinfo is None:
                reference = reference.tz_localize("UTC")
            age_bars = int(
                max(
                    0,
                    (reference - origin).total_seconds()
                    / 60.0
                    / float(settings.bar_minutes),
                )
            )
            stale_note = "current" if age_bars == 0 else f"{age_bars} bars behind data"
        except Exception:  # noqa: BLE001
            stale_note = "age unknown"
        m5.metric("Ledger age", stale_note)
    else:
        m5.metric("Ledger age", "N/A")
    st.caption(
        f"Ledger `{settings.ledger_path()}` | outcomes `{settings.outcomes_path()}` | "
        f"config hash `{(latest_row.get('config_hash') if latest_row is not None else None) or 'N/A'}`. "
        "Forecasts are append-only; a retrain creates a new experiment and model version."
    )
    st.info(
        "Zero-return baseline is always reported. A learned model is only interesting "
        "when its paired loss difference against zero excludes zero; the tables below "
        "show both the point metrics and that verdict. No metric is fabricated."
    )

    if predictions is None or predictions.empty:
        data = ctx.get("data")
        if data is not None and not data.empty:
            guard_key = f"_er_auto_empty_{pd.Timestamp(data.index[-1]).value}_{settings.config_hash()}"
            if not st.session_state.get(guard_key):
                st.session_state[guard_key] = True
                try:
                    from src.expected_return.walk_forward import forecast_latest

                    with st.spinner("Building expected-return forecast for latest closed candle..."):
                        forecast_latest(
                            data,
                            cfg=get_config(),
                            settings=settings,
                            write_ledger=True,
                            write_artifacts=True,
                        )
                    st.cache_data.clear()
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.warning(
                        "Automatic expected-return refresh failed: "
                        f"{type(exc).__name__}: {exc}. Showing empty ledger state."
                    )
        st.warning(
            "The expected-return ledger is empty. Run a walk-forward below or from the "
            "CLI:\n\n"
            "```bash\n"
            "python experiments/run_expected_return.py --bars 40000 --origins 200\n"
            "```\n\n"
            "A run writes its rows only when it finishes: until then the ledger file "
            "does not exist and these counters stay at zero. Re-open this page after "
            "the run completes; the ledger is read back from disk, never recomputed "
            "here."
        )
        with st.expander("Run a walk-forward now", expanded=True):
            _er_run_panel(ctx, key_prefix="er_empty")
        return

    # Auto-refresh to the newest loaded closed candle.
    if data is not None and not data.empty and latest_row is not None:
        data_end = pd.Timestamp(data.index[-1])
        try:
            latest_origin = pd.Timestamp(latest_row["timestamp"])
            if latest_origin.tzinfo is None:
                latest_origin = latest_origin.tz_localize("UTC")
            if data_end.tzinfo is None:
                data_end = data_end.tz_localize("UTC")
        except Exception:  # noqa: BLE001
            latest_origin = None
        if latest_origin is not None and data_end > latest_origin:
            guard_key = f"_er_auto_{data_end.value}_{settings.config_hash()}"
            if not st.session_state.get(guard_key):
                st.session_state[guard_key] = True
                try:
                    from src.expected_return.walk_forward import forecast_latest

                    with st.spinner("Updating expected-return forecast to latest closed candle..."):
                        forecast_latest(
                            data,
                            cfg=get_config(),
                            settings=settings,
                            write_ledger=True,
                            write_artifacts=True,
                        )
                    st.cache_data.clear()
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.warning(
                        "Automatic expected-return refresh to latest candle failed: "
                        f"{type(exc).__name__}: {exc}. Showing last stored ledger."
                    )

    # ---- B. controls ---------------------------------------------------------
    st.subheader("B. Controls")
    labels = list(settings.horizon_bars)
    default_horizon = (
        settings.primary_horizon
        if settings.primary_horizon in labels
        else labels[0]
    )
    available_models = [
        str(m) for m in predictions["model"].dropna().unique()
    ]
    model_order = [
        m
        for m in ("zero", "ridge", "lightgbm", "xgboost", "quantile", "catboost", "ensemble_equal", "ensemble_weighted")
        if m in available_models
    ]
    model_order += [m for m in sorted(available_models) if m not in model_order]
    c1, c2, c3, c4 = st.columns([1.1, 1.5, 2.0, 1.0])
    horizon_label = c1.selectbox(
        "Horizon",
        labels,
        index=labels.index(default_horizon),
        format_func=lambda value: f"{value} ({settings.horizon_bars[value]} bars)",
        key="er_horizon",
    )
    model_id = c2.selectbox(
        "Model",
        model_order,
        index=(
            model_order.index("lightgbm")
            if "lightgbm" in model_order
            else 0
        ),
        format_func=model_label,
        key="er_model",
    )
    latest_origin = pd.Timestamp(predictions["timestamp"].max())
    cutoff_text = c3.text_input(
        "Causal cutoff (UTC ISO)",
        value=latest_origin.isoformat(),
        key="er_cutoff",
        help="Only forecast origins at or before this timestamp are shown. Outcomes are "
             "shown only when their outcome timestamp is also at or before it.",
    )
    try:
        cutoff = resolve_cutoff(cutoff_text)
    except (TypeError, ValueError) as exc:
        st.error(f"Invalid cutoff: {exc}")
        return
    window = c4.number_input(
        "History bars", min_value=50, max_value=5000, value=500, step=50, key="er_window"
    )

    causal_predictions = forecasts_at_or_before(predictions, cutoff)
    causal_joined = causal_join(predictions, outcomes, cutoff)
    if causal_predictions.empty:
        st.warning(
            "No forecast was issued at or before this cutoff. Move the cutoff later; "
            "the page never draws a forecast from the future."
        )
        with st.expander("Run a walk-forward now"):
            action = st.radio(
                "Action",
                ["Forecast at latest closed bar", "Walk-forward evaluation"],
                key="er_action_none",
                horizontal=True,
            )
            if action.startswith("Forecast"):
                if st.button("Run latest-candle expected-return forecast", key="er_latest_none"):
                    if ctx.get("data") is None or ctx["data"].empty:
                        st.error("Load candles in the sidebar before running a forecast.")
                    else:
                        try:
                            from src.expected_return.walk_forward import forecast_latest

                            result = forecast_latest(
                                ctx["data"],
                                cfg=get_config(),
                                settings=settings,
                                write_ledger=True,
                                write_artifacts=True,
                            )
                            st.success(
                                f"Latest-candle forecast written. Experiment `{result.experiment_id}`."
                            )
                            st.cache_data.clear()
                            st.rerun()
                        except Exception as exc:  # noqa: BLE001
                            st.error(f"{type(exc).__name__}: {exc}")
            else:
                _er_run_panel(ctx, key_prefix="er_none")
        return

    # ---- C. latest forecast --------------------------------------------------
    st.subheader(f"C. Latest causal forecast ({horizon_label})")
    selected = causal_predictions.loc[
        (causal_predictions["horizon_label"] == horizon_label)
        & (causal_predictions["model"] == model_id)
    ].sort_values("timestamp")
    if selected.empty:
        st.info(
            f"No {horizon_label} forecast for {model_label(model_id)} at or before this "
            "cutoff."
        )
    else:
        row = selected.iloc[-1]
        outcome_match = (
            outcomes.loc[outcomes["prediction_id"] == row["prediction_id"]]
            if outcomes is not None and not outcomes.empty
            else pd.DataFrame()
        )
        matured_by_cutoff = (
            not outcome_match.empty
            and pd.notna(outcome_match.iloc[0].get("outcome_timestamp"))
            and pd.Timestamp(outcome_match.iloc[0]["outcome_timestamp"]) <= cutoff
        )
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric(
            "Expected return",
            _er_pct(row.get("predicted_simple_return")),
            help="Simple return implied by the predicted log return: exp(x) - 1.",
        )
        k2.metric("Direction", str(row.get("predicted_direction") or "N/A"))
        k3.metric(
            "P(up)",
            _fmt_num(row.get("prob_up"), 3),
            help="Probability the horizon return ends above the configured "
                 "neutral band (5 bps).",
        )
        _lo = _opt_float(row.get("interval_low"))
        _hi = _opt_float(row.get("interval_high"))
        _half = (
            (abs(_hi - _lo) / 2.0 * 100.0)
            if _lo is not None and _hi is not None
            else None
        )
        k4.metric(
            "80% interval",
            ("N/A" if _half is None else f"±{_half:.2f}%"),
            help=(
                "Full 80% predictive interval for the "
                f"{horizon_label} horizon: "
                f"{_er_pct(row.get('interval_low'), 3)} to "
                f"{_er_pct(row.get('interval_high'), 3)}. "
                "Mean ± 1.2816 × the horizon sigma. "
                "Hover this metric for the exact endpoints."
            ),
        )
        k5.metric(
            "Horizon sigma",
            _er_pct(row.get("forecast_uncertainty"), 3),
            help=f"Method: {row.get('sigma_method') or 'N/A'}. Horizon-aligned, not annualised.",
        )
        status_text = (
            "realised by the cutoff"
            if matured_by_cutoff
            else "pending (outcome not matured by the cutoff)"
        )
        st.caption(
            f"Origin {_fmt_ts_short(row.get('timestamp'))} -> matures "
            f"{_fmt_ts_short(row.get('forecast_end'))} | model version "
            f"`{row.get('model_version') or 'N/A'}` | experiment "
            f"`{row.get('experiment_id') or 'N/A'}` | {status_text}."
        )
        st.caption(
            "The interval and sigma are for the full horizon. A 6h forecast is paired "
            "with a 6h log-return standard deviation, never a per-bar or annualised one. "
            "Probabilities come from a normal predictive density around that sigma."
        )

    # ---- D. all horizons -----------------------------------------------------
    st.subheader("D. Forecast term structure")
    rows: List[Dict[str, Any]] = []
    for label in labels:
        subset = causal_predictions.loc[
            (causal_predictions["horizon_label"] == label)
            & (causal_predictions["model"] == model_id)
        ].sort_values("timestamp")
        if subset.empty:
            continue
        record = subset.iloc[-1]
        rows.append(
            {
                "horizon": label,
                "bars": int(record.get("horizon_bars")),
                "origin (UTC)": _fmt_ts_short(record.get("timestamp")),
                "expected return %": float(record.get("predicted_simple_return")) * 100.0
                if _opt_float(record.get("predicted_simple_return")) is not None
                else np.nan,
                "low %": float(record.get("interval_low")) * 100.0
                if _opt_float(record.get("interval_low")) is not None
                else np.nan,
                "high %": float(record.get("interval_high")) * 100.0
                if _opt_float(record.get("interval_high")) is not None
                else np.nan,
                "direction": str(record.get("predicted_direction") or "N/A"),
                "P(up)": _opt_float(record.get("prob_up")),
                "sigma %": float(record.get("forecast_uncertainty")) * 100.0
                if _opt_float(record.get("forecast_uncertainty")) is not None
                else np.nan,
                "sigma method": record.get("sigma_method"),
            }
        )
    if rows:
        term = pd.DataFrame(rows)
        st.dataframe(term, hide_index=True, width="stretch")
        chart_frame = term.dropna(subset=["expected return %"]).copy()
        if not chart_frame.empty:
            bar = alt.Chart(chart_frame).mark_bar().encode(
                x=alt.X("horizon:N", sort=labels, title=None),
                y=alt.Y("expected return %:Q", title="expected return (%)"),
                color=alt.Color(
                    "direction:N",
                    scale=alt.Scale(
                        domain=["UP", "NEUTRAL", "DOWN"],
                        range=["#00A65A", "#8A8F98", "#D7263D"],
                    ),
                ),
                tooltip=[
                    alt.Tooltip("horizon:N", title="horizon"),
                    alt.Tooltip("expected return %:Q", format=".4f"),
                    alt.Tooltip("low %:Q", format=".4f"),
                    alt.Tooltip("high %:Q", format=".4f"),
                    alt.Tooltip("direction:N"),
                    alt.Tooltip("P(up):Q", format=".3f"),
                ],
            )
            rules = alt.Chart(chart_frame).mark_rule(color="#333333", opacity=0.7).encode(
                x=alt.X("horizon:N", sort=labels),
                y=alt.Y("low %:Q"),
                y2="high %:Q",
            )
            st.altair_chart((bar + rules).properties(height=260), width="stretch")
        st.caption(
            "Latest forecast per horizon from the same model. Bars are the point "
            "estimate; the vertical rules are the 80% intervals."
        )
    else:
        st.info("No forecasts for the selected model at this cutoff.")

    # ---- E. forecast history -------------------------------------------------
    st.subheader("E. Forecast history and realised outcomes")
    history = prediction_history(
        causal_joined,
        horizon_label=horizon_label,
        model=model_id,
        limit=int(window),
    )
    if history is None or history.empty:
        st.info("No history for this model and horizon at or before the cutoff.")
    else:
        history = history.copy()
        history["timestamp"] = pd.to_datetime(history["timestamp"], utc=True)
        history["predicted_pct"] = pd.to_numeric(
            history["predicted_simple_return"], errors="coerce"
        ) * 100.0
        history["actual_pct"] = pd.to_numeric(
            history["actual_simple_return"], errors="coerce"
        ) * 100.0
        history["low_pct"] = pd.to_numeric(history["interval_low"], errors="coerce") * 100.0
        history["high_pct"] = pd.to_numeric(history["interval_high"], errors="coerce") * 100.0
        band = alt.Chart(history.dropna(subset=["low_pct", "high_pct"])).mark_area(
            opacity=0.18, color="#4C78A8"
        ).encode(
            x=alt.X("timestamp:T", title=None, axis=alt.Axis(format=TS_AXIS_FMT, labelOverlap="greedy")),
            y=alt.Y("low_pct:Q", title="return (%)"),
            y2=alt.Y2("high_pct:Q"),
        )
        predicted_line = alt.Chart(history).mark_line(
            color="#4C78A8", strokeWidth=2.0
        ).encode(
            x="timestamp:T",
            y="predicted_pct:Q",
            tooltip=[
                alt.Tooltip("timestamp:T", title="origin", format=TS_TIP_FMT),
                alt.Tooltip("predicted_pct:Q", title="predicted %", format=".4f"),
                alt.Tooltip("actual_pct:Q", title="actual %", format=".4f"),
                alt.Tooltip("predicted_direction:N", title="direction"),
                alt.Tooltip("forecast_uncertainty:Q", title="sigma", format=".5f"),
            ],
        )
        actual_line = alt.Chart(
            history.dropna(subset=["actual_pct"])
        ).mark_line(color="#F58518", strokeWidth=2.0).encode(
            x="timestamp:T", y="actual_pct:Q"
        )
        st.altair_chart(
            (band + predicted_line + actual_line).properties(height=320),
            width="stretch",
        )
        matured = history.loc[history["actual_pct"].notna()]
        c_a, c_b, c_c = st.columns(3)
        c_a.metric("Matured shown", f"{len(matured):,}")
        if not matured.empty:
            c_b.metric(
                "Hit rate",
                _fmt_num(
                    float(
                        (
                            np.sign(matured["predicted_pct"])
                            == np.sign(matured["actual_pct"])
                        ).mean()
                    ),
                    3,
                ),
            )
            c_c.metric(
                "MAE",
                _fmt_num(
                    float(
                        (
                            matured["predicted_pct"] - matured["actual_pct"]
                        ).abs().mean()
                    ),
                    4,
                )
                + " pp",
            )
        st.caption(
            "Blue: forecast issued at its origin. Orange: realised simple return, drawn "
            "only for outcomes matured by the cutoff. The shaded band is the stored "
            "interval. Immature forecasts remain pending."
        )

    # ---- F. model comparison -------------------------------------------------
    st.subheader(f"F. Model comparison ({horizon_label}, matured only)")
    matured_all = causal_joined.loc[causal_joined["actual_log_return"].notna()]
    comparison = model_comparison(matured_all, settings, horizon_label=horizon_label)
    if comparison is None or comparison.empty:
        st.info("No matured outcomes at this cutoff, so no comparison is possible yet.")
    else:
        display = comparison.copy()
        for column in ("mae", "rmse", "mae_zero", "rmse_zero", "mean_difference", "ci_low", "ci_high"):
            if column in display.columns:
                display[column] = display[column].map(lambda v: _fmt_num(v, 6))
        for column in ("r2", "pearson", "spearman", "hit_rate", "mae_skill", "interval_coverage"):
            if column in display.columns:
                display[column] = display[column].map(lambda v: _fmt_num(v, 3))
        if "beats_baseline" in display.columns:
            display["beats_baseline"] = display["beats_baseline"].map(
                lambda v: "yes" if v is True else ("no" if v is False else "N/A")
            )
        st.dataframe(display, hide_index=True, width="stretch")
        st.caption(
            "Ranked by MAE. `hit_rate` counts NEUTRAL as a direction and uses the "
            "configured 5 bps band. `beats_baseline` is the 95% paired block-bootstrap "
            "interval of (model loss - zero loss): yes only when the whole interval is "
            "below zero. No significance claim is made beyond that."
        )
        best = comparison.dropna(subset=["mae"]).head(1)
        if not best.empty:
            record = best.iloc[0]
            st.caption(
                f"Lowest MAE at this cutoff: **{model_label(str(record['model']))}** "
                f"({_fmt_num(record['mae'], 6)} log-return units, n={int(record['n'])})."
            )
        st.download_button(
            "Download model comparison (CSV)",
            data=comparison.to_csv(index=False).encode("utf-8"),
            file_name=f"expected_return_comparison_{horizon_label}.csv",
            mime="text/csv",
            key="er_download_comparison",
        )

    # ---- G. uncertainty ------------------------------------------------------
    st.subheader("G. Horizon-aligned uncertainty")
    coverage = coverage_table(causal_joined, settings)
    if coverage is None or coverage.empty:
        st.info("No forecasts carry a volatility estimate at this cutoff.")
    else:
        subset = coverage.loc[coverage["horizon_label"] == horizon_label].copy()
        for column in ("mean_sigma_pct", "interval_coverage", "nominal_coverage", "gap"):
            if column in subset.columns:
                subset[column] = subset[column].map(lambda v: _fmt_num(v, 4))
        st.dataframe(subset, hide_index=True, width="stretch")
        st.caption(
            "`mean_sigma_pct` is the average stored horizon sigma (a percentage of the "
            "origin price). `interval_coverage` is the share of matured returns inside "
            "the stored 80% interval; `gap` is realised minus nominal. A large positive "
            "gap means the intervals were conservative, not that the point forecast was "
            "accurate. HAR-RV is fitted per origin; GARCH curves are refreshed at each "
            "refit and fall back to HAR if the fit fails."
        )
        full = coverage.copy()
        for column in ("mean_sigma_pct", "interval_coverage", "nominal_coverage", "gap"):
            if column in full.columns:
                full[column] = full[column].map(lambda v: _fmt_num(v, 4))
        with st.expander("Uncertainty by horizon and model"):
            st.dataframe(full, hide_index=True, width="stretch")

    # ---- H. validation -------------------------------------------------------
    st.subheader("H. Validation and research-only diagnostics")
    if matured_all.empty:
        st.info("No matured forecasts at this cutoff; validation is empty by construction.")
    else:
        h1, h2 = st.columns(2)
        with h1:
            st.markdown("**Chronological period breakdown (MAE)**")
            periods = period_breakdown(matured_all, settings)
            if periods is None or periods.empty:
                st.caption("Not enough matured rows for a period split.")
            else:
                show = periods.loc[
                    periods["horizon_label"] == horizon_label,
                    [c for c in ("model", "period", "n", "mae", "rmse") if c in periods.columns],
                ].copy()
                for column in ("mae", "rmse"):
                    if column in show.columns:
                        show[column] = show[column].map(lambda v: _fmt_num(v, 6))
                st.dataframe(show, hide_index=True, width="stretch")
        with h2:
            st.markdown("**Causal market-regime breakdown (MAE)**")
            regimes = regime_breakdown(matured_all, settings)
            if regimes is None or regimes.empty:
                st.caption("No regime labels were stored with these forecasts.")
            else:
                show = regimes.loc[
                    regimes["horizon_label"] == horizon_label,
                    [c for c in ("model", "market_regime", "n", "mae", "hit_rate") if c in regimes.columns],
                ].copy()
                for column in ("mae",):
                    if column in show.columns:
                        show[column] = show[column].map(lambda v: _fmt_num(v, 6))
                if "hit_rate" in show.columns:
                    show["hit_rate"] = show["hit_rate"].map(lambda v: _fmt_num(v, 3))
                st.dataframe(show, hide_index=True, width="stretch")

        st.markdown("**Research-only economic simulation**")
        sim_rows = []
        for model_name in sorted(matured_all["model"].dropna().unique()):
            sim = economic_simulation(
                matured_all.loc[matured_all["horizon_label"] == horizon_label],
                settings,
                model=str(model_name),
            )
            sim_rows.append({"model": model_name, **sim})
        if sim_rows:
            sim_frame = pd.DataFrame(sim_rows)
            for column in (
                "hit_rate",
                "mean_return_bps",
                "median_return_bps",
                "cumulative_log_return",
                "max_drawdown",
                "sharpe_per_trade",
                "total_cost_bps",
            ):
                if column in sim_frame.columns:
                    sim_frame[column] = sim_frame[column].map(lambda v: _fmt_num(v, 4))
            st.dataframe(sim_frame, hide_index=True, width="stretch")
            st.caption(
                "Positions are hypothetical, overlap across origins, and charge the "
                "configured fee and slippage on both legs. This changes no existing "
                "signal and is not a profitability claim."
            )
        st.markdown("**Leakage guards enforced by construction**")
        st.markdown(
            "- Features use trailing windows only; targets live in a separate module.\n"
            "- Train/validation splits are chronological and purged by the horizon.\n"
            "- Scalers and imputers are fitted on training rows only.\n"
            "- The HMM uses filtered posteriors only; the smoother is never called.\n"
            "- A forecast row is never edited; outcomes are attached separately.\n"
            "- The page reads origins `<= cutoff` and outcomes `<= cutoff` only."
        )

    st.markdown("**Recent forecast status**")
    status_frame = recent_outcome_status(predictions, outcomes, limit=25)
    if status_frame is None or status_frame.empty:
        st.caption("No forecasts yet.")
    else:
        st.dataframe(status_frame, hide_index=True, width="stretch")

    if experiments is not None and not experiments.empty:
        with st.expander("Experiment directories"):
            st.dataframe(experiments, hide_index=True, width="stretch")

    st.download_button(
        "Download causal forecasts shown (CSV)",
        data=causal_predictions.to_csv(index=False).encode("utf-8"),
        file_name=f"expected_return_predictions_{horizon_label}.csv",
        mime="text/csv",
        key="er_download_predictions",
    )

    with st.expander("Run another walk-forward"):
        action = st.radio(
            "Action",
            ["Forecast at latest closed bar", "Walk-forward evaluation"],
            key="er_action_again",
            horizontal=True,
        )
        if action.startswith("Forecast"):
            data = ctx.get("data")
            if st.button("Run latest-candle expected-return forecast", key="er_latest_again"):
                if data is None or data.empty:
                    st.error("Load candles in the sidebar before running a forecast.")
                else:
                    try:
                        from src.expected_return.walk_forward import forecast_latest

                        result = forecast_latest(
                            data,
                            cfg=get_config(),
                            settings=settings,
                            write_ledger=True,
                            write_artifacts=True,
                        )
                        st.success(
                            f"Latest-candle forecast written. Experiment `{result.experiment_id}`."
                        )
                        st.cache_data.clear()
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"{type(exc).__name__}: {exc}")
        else:
            _er_run_panel(ctx, key_prefix="er_again")


def page_access_control(ctx: Dict[str, Any]) -> None:
    """Admin-only view of demo users, roles, permissions and active session."""
    st.header("Access control")
    user = ctx.get("auth_user")
    st.metric("Signed in as", user.display_name if user else "?")
    st.metric("Role", user.role if user else "?")
    st.dataframe(pd.DataFrame(sample_user_rows()), use_container_width=True)
    st.markdown("**Role permissions**")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "role": role,
                    "label": ROLE_LABELS.get(role, role),
                    "permissions": ", ".join(sorted(perms)),
                }
                for role, perms in sorted(ROLE_PERMISSIONS.items())
            ]
        ),
        use_container_width=True,
    )


def page_sentiment_intelligence(ctx: Dict[str, Any]) -> None:
    """Market Sentiment & Behavioural Intelligence (real permitted sources only)."""
    from src.sentiment_intelligence.config import settings_from_config as si_settings
    from src.sentiment_intelligence.api import latest_sentiment_snapshot
    from src.sentiment_intelligence.features import build_sentiment_features
    from src.sentiment_intelligence.analysis import divergence_analysis, crowding_analysis, panic_euphoria_factors
    from src.sentiment_intelligence.ledger import load_table as si_load, FORECAST_COLS as SI_FCOLS, OUTCOME_COLS as SI_OCOLS, join_forecasts_outcomes as si_join
    from src.sentiment_intelligence.storage import load_parquet_dataset, read_json
    from src.sentiment_intelligence.collectors import collect_all
    from src.sentiment_intelligence.walk_forward import run_walk_forward as si_run_wf

    st.header("Market Sentiment & Behavioural Intelligence")
    st.caption("Real permitted news/social/Fear & Greed/derivatives data only. Forecasts are causal walk-forward outputs; unavailable sources remain unavailable and are never silently imputed as neutral.")

    settings = si_settings()
    snap = latest_sentiment_snapshot()
    coverage = read_json(settings.coverage_path(), default={}) or {}
    datasets = coverage.get("datasets", {}) if isinstance(coverage, dict) else {}
    source_status = coverage.get("source_status", {}) if isinstance(coverage, dict) else {}

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ledger forecasts", int(snap.n_forecasts))
    c2.metric("Matured outcomes", int(snap.n_matured_outcomes))
    c3.metric("Latest forecast", snap.latest_forecast_at or "none")
    c4.metric("Data sources", len(source_status))

    with st.expander("Data collection / source coverage", expanded=not bool(source_status)):
        st.write({"symbol": settings.symbol, "horizons": settings.horizon_bars, "primary_horizon": settings.primary_horizon, "storage_root": str(settings.storage_root())})
        cov_rows = []
        for name, meta in (datasets or {}).items():
            cov_rows.append({"dataset": name, "rows": meta.get("rows"), "first": meta.get("first_timestamp"), "last": meta.get("last_timestamp"), "path": meta.get("path")})
        if cov_rows:
            st.dataframe(pd.DataFrame(cov_rows), use_container_width=True, hide_index=True)
        st.json(source_status or {"note": "No source status yet. Run collection."})
        if ctx.get("can_run_models") and not ctx.get("read_only_deployment"):
            if st.button("Collect news/social/Fear&Greed/derivatives now (permitted sources)", key="si_collect"):
                with st.spinner("Collecting permitted public sentiment data..."):
                    try:
                        res = collect_all(settings)
                        st.success("Collection attempt finished. Source-by-source status below.")
                        st.json(res)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Collection failed: {type(e).__name__}: {e}")
            if st.button("Run sentiment walk-forward forecast update", key="si_wf"):
                with st.spinner("Running strictly chronological walk-forward..."):
                    try:
                        cfg = get_config()
                        data_path = str(cfg.get("data.path", "data/sincestart.parquet"))
                        manifest = read_dataset_manifest()
                        sig = dataset_signature(data_path, manifest)
                        bars = load_dataset(data_path, None, "", sig)
                        if bars is None or bars.empty:
                            st.error("Canonical BTCUSDT dataset unavailable; cannot run walk-forward without real OHLCV bars.")
                        else:
                            if not isinstance(bars.index, pd.DatetimeIndex):
                                tcol = "timestamp" if "timestamp" in bars.columns else ("date" if "date" in bars.columns else None)
                                if tcol:
                                    bars = bars.set_index(pd.to_datetime(bars[tcol], utc=True, errors="coerce")).sort_index()
                            result = si_run_wf(bars, settings=settings)
                            st.session_state["si_last_wf"] = {"forecasts": len(result.forecasts), "outcomes": len(result.outcomes), "failures": result.failures[-20:]}
                            if len(result.forecasts) == 0:
                                min_rows = int(settings.walk_forward.get("min_train_rows", 200))
                                init_rows = int(settings.walk_forward.get("initial_train_rows", 500))
                                st.warning(f"Walk-forward produced 0 forecasts. Need >= {min_rows} real observations (default first origin ~{init_rows}); no synthetic history is created.")
                            else:
                                st.success(f"Forecasts: {len(result.forecasts)} | outcomes: {len(result.outcomes)} | failures: {len(result.failures)}")
                            if result.failures:
                                st.dataframe(pd.DataFrame(result.failures).tail(30), use_container_width=True, hide_index=True)
                            if len(result.forecasts):
                                st.rerun()
                    except Exception as e:
                        st.error(f"Walk-forward failed: {type(e).__name__}: {e}")
        else:
            st.caption("Collection/walk-forward require run-model permission and writable local runtime.")

    last = st.session_state.get("si_last_wf")
    if last:
        st.caption(f"Last walk-forward: forecasts={last.get('forecasts',0)} outcomes={last.get('outcomes',0)} issues={len(last.get('failures',[]))}")

    news = load_parquet_dataset(settings.news_dir(), columns=["published_at", "first_seen_at", "collection_at", "source", "title", "sentiment_score", "confidence", "dedupe_key"])
    social = load_parquet_dataset(settings.social_dir(), columns=["published_at", "first_seen_at", "source", "text", "sentiment_score", "confidence"])
    fng = load_parquet_dataset(settings.fear_greed_dir(), columns=["published_at", "first_seen_at", "value", "classification"])
    deriv = load_parquet_dataset(settings.derivatives_dir(), columns=["event_time", "collection_at", "metric", "fundingRate", "openInterest", "longShortRatio", "buySellRatio"])

    # Build live feature context from last canonical candle timestamp (causal guard).
    cfg = get_config()
    data_path = str(cfg.get("data.path", "data/sincestart.parquet"))
    bars = load_dataset(data_path, None, "", dataset_signature(data_path, read_dataset_manifest()))
    feat = pd.DataFrame()
    latest_row = pd.Series(dtype=float)
    if bars is not None and not bars.empty:
        b = bars.copy()
        if not isinstance(b.index, pd.DatetimeIndex):
            tcol = "timestamp" if "timestamp" in b.columns else ("date" if "date" in b.columns else None)
            if tcol:
                b = b.set_index(pd.to_datetime(b[tcol], utc=True, errors="coerce")).sort_index()
        feat = build_sentiment_features(b, settings)
        if not feat.empty:
            latest_row = feat.iloc[-1]

    forecasts = si_load(settings.ledger_path(), SI_FCOLS)
    outcomes = si_load(settings.outcomes_path(), SI_OCOLS)
    joined = si_join(forecasts, outcomes) if not forecasts.empty else pd.DataFrame()

    def _latest(task: str) -> pd.DataFrame:
        if forecasts.empty:
            return pd.DataFrame()
        f = forecasts[forecasts["task"].astype(str) == task].copy()
        if f.empty:
            return f
        f["timestamp"] = pd.to_datetime(f["timestamp"], utc=True, errors="coerce")
        t = f["timestamp"].max()
        return f[(f["timestamp"] == t) & (f["horizon_label"] == settings.primary_horizon)]

    # SECTION A
    st.subheader("SECTION A ? MARKET SENTIMENT OVERVIEW")
    st.caption("LIVE OBSERVATION from collected data. Model forecasts are shown separately below.")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Combined sentiment", f"{float(latest_row.get('combined_sentiment_score', np.nan)):+.3f}" if pd.notna(latest_row.get("combined_sentiment_score", np.nan)) else "N/A")
    a2.metric("News sentiment", f"{float(latest_row.get('news_sentiment', np.nan)):+.3f}" if pd.notna(latest_row.get("news_sentiment", np.nan)) else "N/A")
    a3.metric("Social sentiment", f"{float(latest_row.get('social_sentiment', np.nan)):+.3f}" if pd.notna(latest_row.get("social_sentiment", np.nan)) else "N/A")
    a4.metric("Fear & Greed", f"{float(latest_row.get('fear_greed', np.nan)):.0f}" if pd.notna(latest_row.get("fear_greed", np.nan)) else "N/A")
    st.write({"regime": str(latest_row.get("sentiment_regime", "unavailable")), "source_coverage": float(latest_row.get("source_coverage", np.nan)) if pd.notna(latest_row.get("source_coverage", np.nan)) else None, "fng_age_hours": float(latest_row.get("fear_greed_age_h", np.nan)) if pd.notna(latest_row.get("fear_greed_age_h", np.nan)) else None})
    st.dataframe(pd.DataFrame([{ "source": k, "status": (v or {}).get("status"), "reason": (v or {}).get("reason") } for k, v in (source_status or {}).items()]), use_container_width=True, hide_index=True)

    # SECTION B
    st.subheader("SECTION B ? MARKET SENTIMENT FORECAST")
    ms = _latest("market_sentiment")
    if ms.empty:
        st.info("No market-sentiment forecasts yet. Collect real data and run walk-forward.")
    else:
        show = ms[["horizon_label", "model", "prob_bullish", "prob_bearish", "pred_value", "confidence", "timestamp"]].copy()
        st.dataframe(show, use_container_width=True, hide_index=True)
        sel = st.selectbox("Forecast horizon", options=sorted(ms["horizon_label"].astype(str).unique()), key="si_b_horizon")
        sub = ms[ms["horizon_label"].astype(str) == sel].iloc[-1]
        st.metric("Direction", "bullish" if float(sub.get("pred_value", 0)) > 0 else "bearish" if float(sub.get("pred_value", 0)) < 0 else "neutral")

    # SECTION C
    st.subheader("SECTION C ? FEAR AND GREED FORECAST")
    fg = _latest("fear_greed")
    if fg.empty:
        st.info("No Fear & Greed forecasts yet.")
    else:
        st.dataframe(fg[["horizon_label", "model", "pred_value", "timestamp"]], use_container_width=True, hide_index=True)
        if not fng.empty:
            chart = fng.copy()
            chart["published_at"] = pd.to_datetime(chart["published_at"], utc=True, errors="coerce")
            st.line_chart(chart.set_index("published_at")["value"].sort_index().tail(200))
        ext = joined[(joined["task"].astype(str) == "fear_greed")] if not joined.empty else pd.DataFrame()
        if not ext.empty and {"actual_value", "pred_value"}.issubset(ext.columns):
            st.line_chart(pd.concat([pd.to_numeric(ext["actual_value"], errors="coerce").rename("actual"), pd.to_numeric(ext["pred_value"], errors="coerce").rename("predicted")], axis=1).tail(200))

    # SECTION D
    st.subheader("SECTION D ? NEWS INTELLIGENCE")
    if news.empty:
        st.info("No news observations collected yet.")
    else:
        n = news.copy()
        n["published_at"] = pd.to_datetime(n["published_at"], utc=True, errors="coerce")
        n = n.sort_values("published_at").tail(30)
        st.dataframe(n[["published_at", "first_seen_at", "source", "title", "sentiment_score", "confidence", "dedupe_key"]], use_container_width=True, hide_index=True)
        st.metric("Unique dedupe keys", int(n["dedupe_key"].nunique()))
        st.metric("Negative intensity", f"{float(latest_row.get('news_negative_intensity', np.nan)):.3f}" if pd.notna(latest_row.get("news_negative_intensity", np.nan)) else "N/A")
        st.metric("Positive intensity", f"{float(latest_row.get('news_positive_intensity', np.nan)):.3f}" if pd.notna(latest_row.get("news_positive_intensity", np.nan)) else "N/A")
    nf = _latest("news_sentiment")
    st.dataframe(nf[["horizon_label", "pred_value", "timestamp"]], use_container_width=True, hide_index=True) if not nf.empty else st.info("No news-sentiment forecast yet.")

    # SECTION E
    st.subheader("SECTION E ? SOCIAL SENTIMENT")
    if social.empty:
        st.info("No social observations collected yet. X remains unavailable without valid API credentials.")
    else:
        s = social.copy()
        s["published_at"] = pd.to_datetime(s["published_at"], utc=True, errors="coerce")
        st.dataframe(s.sort_values("published_at").tail(30)[["published_at", "source", "text", "sentiment_score", "confidence"]], use_container_width=True, hide_index=True)
        st.metric("Bullish ratio", f"{float(latest_row.get('social_positive_ratio', np.nan)):.2f}" if pd.notna(latest_row.get("social_positive_ratio", np.nan)) else "N/A")
        st.metric("Bearish ratio", f"{float(latest_row.get('social_negative_ratio', np.nan)):.2f}" if pd.notna(latest_row.get("social_negative_ratio", np.nan)) else "N/A")
        st.metric("Disagreement", f"{float(latest_row.get('social_disagreement', np.nan)):.3f}" if pd.notna(latest_row.get("social_disagreement", np.nan)) else "N/A")
    sf = _latest("social_sentiment")
    st.dataframe(sf[["horizon_label", "pred_value", "timestamp"]], use_container_width=True, hide_index=True) if not sf.empty else st.info("No social-sentiment forecast yet.")

    # SECTION F
    st.subheader("SECTION F ? SENTIMENT DIVERGENCE")
    div = divergence_analysis(latest_row)
    st.json(div)
    df = _latest("sentiment_divergence")
    if df.empty:
        st.info("No divergence forecasts yet.")
    else:
        st.dataframe(df[["horizon_label", "pred_value", "pred_proba", "confidence", "timestamp"]], use_container_width=True, hide_index=True)
    if not joined.empty and "sentiment_divergence" in joined["task"].astype(str).values:
        st.caption("Historical divergence outcomes are available from the ledger below; divergence is not treated as an automatic trading signal.")
        st.dataframe(joined[joined["task"].astype(str) == "sentiment_divergence"].tail(100), use_container_width=True, hide_index=True)

    # SECTION G
    st.subheader("SECTION G ? CROWD POSITIONING")
    cr = crowding_analysis(latest_row, settings)
    st.json(cr)
    cf = _latest("crowd_positioning")
    if cf.empty:
        st.info("No crowd-positioning forecasts yet.")
    else:
        st.dataframe(cf[["horizon_label", "pred_value", "pred_proba", "confidence", "timestamp"]], use_container_width=True, hide_index=True)

    # SECTION H
    st.subheader("SECTION H ? PANIC AND EUPHORIA FORECAST")
    fac = panic_euphoria_factors(latest_row)
    ph, eh = st.columns(2)
    pf = _latest("panic_probability")
    ef = _latest("euphoria_probability")
    with ph:
        st.markdown("**Panic probability**")
        if pf.empty:
            st.info("No panic forecast yet.")
        else:
            st.metric("Probability", f"{float(pf.iloc[-1].get('pred_proba', np.nan)):.2%}" if pd.notna(pf.iloc[-1].get("pred_proba", np.nan)) else "N/A")
        st.json(fac["panic"])
    with eh:
        st.markdown("**Euphoria probability**")
        if ef.empty:
            st.info("No euphoria forecast yet.")
        else:
            st.metric("Probability", f"{float(ef.iloc[-1].get('pred_proba', np.nan)):.2%}" if pd.notna(ef.iloc[-1].get("pred_proba", np.nan)) else "N/A")
        st.json(fac["euphoria"])

    # SECTION I
    st.subheader("SECTION I ? MODEL VALIDATION")
    from src.sentiment_intelligence.walk_forward import SentimentResult
    res = SentimentResult(settings, forecasts, outcomes, joined, pd.DataFrame(), [])
    if res.joined.empty:
        st.info("No matured out-of-sample results yet. Validation appears after forecasts mature.")
    else:
        if not forecasts.empty:
            st.dataframe(joined.tail(200), use_container_width=True, hide_index=True)
        hist = joined.copy()
        if {"pred_value", "actual_value"}.issubset(hist.columns):
            chart = pd.concat([pd.to_numeric(hist["actual_value"], errors="coerce").rename("actual"), pd.to_numeric(hist["pred_value"], errors="coerce").rename("predicted")], axis=1).dropna().tail(200)
            if not chart.empty:
                st.line_chart(chart)
        st.caption("Calibration metrics are computed only from matured out-of-sample ledger rows; no in-sample results are presented.")
    st.json({"coverage": coverage.get("datasets", {}), "source_status": source_status})


@st.cache_data(show_spinner="Evaluating signal agreement...")
def signals_payload(
    frame: pd.DataFrame, model_path: str, hsmm_bars: int, config_sig: str
) -> Dict[str, Any]:
    """One shared consensus payload, computed exactly as the hourly job does."""
    return compute_signals(frame, load_config(), model_path, hsmm_bars=int(hsmm_bars))


def page_signals(ctx: Dict[str, Any]) -> None:
    st.header("Signals")
    if not require_artifacts(ctx):
        return
    st.caption(
        "Direction consensus from HMM, HSMM and Trend Intelligence on futures "
        "BTCUSDT 15m candles. All three readings are causal and use only the "
        "trailing window shown below."
    )

    hsmm_bars = st.number_input(
        "Bars used for the HSMM fit",
        min_value=600,
        max_value=4000,
        value=3000,
        step=500,
        key="signals_hsmm_bars",
    )
    ohlcv = data_tail(ctx, n=int(hsmm_bars))
    if ohlcv is None or ohlcv.empty:
        st.warning(
            "No usable OHLCV data, so there is no direction reading to show. "
            "Upload a CSV/Parquet file in the sidebar, or fix the data path."
        )
        return

    config_sig = json.dumps(ctx["cfg"].as_dict(), sort_keys=True, default=str)
    payload = signals_payload(
        ohlcv, str(ctx["model_path"]), int(hsmm_bars), config_sig
    )
    agreement = payload.get("agreement") or {}
    directions = agreement.get("directions") or {}
    readings = agreement.get("readings") or {}

    c1, c2, c3 = st.columns(3)
    c1.metric("Agreement", str(agreement.get("status", "NO AGREE")))
    c2.metric("Direction", str(agreement.get("direction") or "—"))
    c3.metric("As of", fmt_ts(payload.get("as_of")))
    st.caption(agreement.get("reason", ""))

    rows = []
    for name, label in (("hmm", "HMM"), ("hsmm", "HSMM"), ("trend", "Trend Intelligence")):
        detail = readings.get(name) or {}
        reading = (
            detail.get("regime_key")
            or detail.get("raw_direction")
            or detail.get("label")
            or "—"
        )
        value = detail.get("confidence")
        if value is None:
            value = detail.get("score")
        rows.append(
            {
                "Component": label,
                "Direction": directions.get(name) or "unavailable",
                "Reading": reading,
                "Confidence / score": _number(value, 4) if value is not None else "—",
                "Bars": (
                    str(detail.get("bars_used"))
                    if detail.get("bars_used") is not None
                    else "—"
                ),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("HSMM persistence")
    hsmm = payload.get("hsmm") or {}
    if not hsmm.get("available"):
        st.info(str(hsmm.get("reason") or "HSMM reading unavailable."))
    else:
        st.caption(
            f"Current regime: `{hsmm.get('current_regime_key')}` | "
            f"age: {hsmm.get('age_bars')} bars | fitted on {hsmm.get('bars_used')} bars"
        )
        horizon_labels = {"4": "1h", "12": "3h", "24": "6h", "48": "12h", "96": "24h"}
        persistence_rows = []
        for key, value in (hsmm.get("persistence") or {}).items():
            if not str(key).startswith("hsmm_survival_"):
                continue
            horizon = str(key).rsplit("_", 1)[-1]
            persistence_rows.append(
                {
                    "Horizon": horizon_labels.get(horizon, f"{horizon} bars"),
                    "P(same regime)": float(value),
                }
            )
        if persistence_rows:
            st.dataframe(pd.DataFrame(persistence_rows), hide_index=True, width="stretch")
        next_rows = [
            {
                "Next regime": str(key)
                .replace("hsmm_next_", "")
                .replace("_prob", "")
                .upper(),
                "Probability": float(value),
            }
            for key, value in (hsmm.get("next_probabilities") or {}).items()
        ]
        if next_rows:
            st.dataframe(pd.DataFrame(next_rows), hide_index=True, width="stretch")

    st.subheader("Trend Intelligence ledger snapshot")
    snapshot = payload.get("trend_snapshot") or {}
    if snapshot.get("available"):
        keys = (
            "timestamp",
            "forecast_horizon",
            "trend_direction",
            "trend_strength_category",
            "trend_strength_score",
            "prob_continuation",
            "prob_reversal",
            "prob_bull",
            "prob_bear",
            "prob_neutral",
            "stale",
            "age_bars",
            "note",
        )
        show_json({key: snapshot.get(key) for key in keys})
    else:
        st.info(str(snapshot.get("note") or "No trend ledger snapshot available."))
    with st.expander("Raw current_state payload"):
        show_json(payload.get("trend") or {})

    if payload.get("errors"):
        st.caption("Component warnings: " + "; ".join(str(e) for e in payload["errors"]))
    with st.expander("Raw signals payload"):
        show_json(payload)

    st.warning(
        "Consensus display only — not financial advice. No positions, PnL or "
        "backtest are computed here; agreement is not a trade signal."
    )


PAGES = {
    "Current regime": page_current,
    "Signals": page_signals,
    "Timeline (at a time)": page_timeline,
    "Price & regimes": page_price,
    "Transitions": page_transitions,
    "Durations": page_durations,
    "Regime persistence": page_regime_persistence,
    "Walk-forward": page_walk_forward,
    "Model & diagnostics": page_model,
    "Classifier audit": page_classifier_audit,
    "Change detection": page_change_detection,
    "Volatility Forecast": page_volatility_forecast,
    "Trend Intelligence": page_trend_intelligence,
    "Expected Return Forecast": page_expected_return,
    "Market Structure & Price Action Intelligence": page_market_structure,
    "Market Liquidity & Order Flow Intelligence": page_liquidity_intelligence,
    "Market Sentiment & Behavioural Intelligence": page_sentiment_intelligence,
    "Download data": page_download,
    "Access control": page_access_control,
}

#: Pages that perform work or write local state require the corresponding permission.
#: Everything else is readable by any authenticated role.
PAGE_PERMISSIONS: Dict[str, str] = {
    "Signals": "view",
    "Regime persistence": "run_models",
    "Walk-forward": "run_models",
    "Change detection": "run_models",
    "Volatility Forecast": "run_models",
    "Trend Intelligence": "run_models",
    "Expected Return Forecast": "run_models",
    "Market Liquidity & Order Flow Intelligence": "run_models",
    "Market Sentiment & Behavioural Intelligence": "run_models",
    "Download data": "download_data",
    "Access control": "manage_users",
}


def main() -> None:
    if not render_login():
        return
    user = user_from_session(st.session_state)
    if user is None:
        return
    if not has_permission(user, "view"):
        st.error("Your account does not have view access.")
        return

    ctx = sidebar(user)
    st.title("QuantNet BTC/USDT Regime Detector")
    _auto_refresh_dataset_status()
    # Global hover affordance: any text that Streamlit truncates with an ellipsis
    # gets a native tooltip carrying its full value, so hovering reveals the
    # whole string instead of "...".  Metric values are also allowed to wrap so
    # the full number is visible without hovering.  The script runs through
    # components.html because st.markdown strips <script> tags.
    st.markdown(
        """
        <style>
        [data-testid="stMetricValue"] {
            white-space: normal !important;
            word-break: break-word !important;
            overflow: visible !important;
            text-overflow: clip !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    import streamlit.components.v1 as _components
    _components.html(
        """
        <script>
        (function () {
            var doc = window.parent.document;
            if (window.parent.__erHoverFixInstalled) return;
            window.parent.__erHoverFixInstalled = true;
            var pending = false;
            function fix() {
                pending = false;
                var nodes = doc.querySelectorAll('[data-testid="stMetricValue"], [data-testid="stMetricLabel"]');
                nodes.forEach(function (el) {
                    var t = (el.textContent || '').trim();
                    if (t && el.getAttribute('title') !== t) el.setAttribute('title', t);
                });
                var all = doc.querySelectorAll('div, span, p, td, th, li, a');
                for (var i = 0; i < all.length; i++) {
                    var el = all[i];
                    var cs = window.parent.getComputedStyle(el);
                    if (cs.textOverflow === 'ellipsis' && cs.overflow !== 'visible') {
                        var t = (el.textContent || '').trim();
                        if (t && t.length < 500 && el.getAttribute('title') !== t) {
                            el.setAttribute('title', t);
                        }
                    }
                }
            }
            function schedule() {
                if (pending) return;
                pending = true;
                setTimeout(fix, 250);
            }
            schedule();
            setTimeout(fix, 600);
            setTimeout(fix, 1500);
            new MutationObserver(schedule).observe(doc.body, { childList: true, subtree: true });
        })();
        </script>
        """,
        height=0,
    )

    hidden_when_read_only = {
        name for name, perm in PAGE_PERMISSIONS.items() if perm == "run_models"
    }
    allowed_pages = [
        name
        for name in PAGES
        if has_permission(user, PAGE_PERMISSIONS.get(name, "view"))
        and not (_read_only_deployment() and name in hidden_when_read_only)
    ]
    default_page = "Market Structure & Price Action Intelligence"
    default_index = (
        allowed_pages.index(default_page)
        if default_page in allowed_pages
        else 0
    )
    choice = st.sidebar.radio("Page", allowed_pages, index=default_index)
    # Fetching data is the one thing you can usefully do before a model exists, so it
    # must not be gated behind the artefacts the other pages need.
    #
    # Change detection joins it: it is a separate set of detectors that runs off the candles
    # alone, and forcing it behind a trained HMM bundle would hide a working page until an
    # unrelated artefact existed. It only offers an HMM column when the bundle is present.
    #
    # Volatility Forecast is also ungated. Its forecasts use the volatility subsystem's own
    # burn-in HMM (fitted from the candles) rather than the regime bundle, so a missing or
    # stale bundle must not hide the page.
    #
    # Trend Intelligence joins them: its current assessment and score history need only
    # candles, and its forecast sections read the trend ledger. The regime-detector bundle
    # is unrelated to both.
    ungated = (
        "Download data",
        "Change detection",
        "Volatility Forecast",
        "Trend Intelligence",
        "Expected Return Forecast",
        "Market Structure & Price Action Intelligence",
        "Access control",
    )
    if choice not in ungated and not require_artifacts(ctx):
        return
    PAGES[choice](ctx)


if __name__ == "__main__":
    main()
