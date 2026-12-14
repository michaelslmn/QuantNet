"""
Data-quality validation for OHLCV candles.

Produces a :class:`DataQualityReport` covering every check requested in the brief:

* timestamp ordering & monotonicity
* duplicate timestamps
* missing candles / gaps
* OHLC internal consistency (``low <= open/close <= high``)
* zero or negative prices
* negative volume
* timezone consistency (naive vs aware, single offset)
* NaN / inf values
* constant-price streaks and extreme returns (informational)

The report is a first-class object: it is printed before training, exported to JSON,
and consumed by the tests. Nothing is silently dropped - :func:`validate_ohlcv`
returns a *repair* plan that the caller must explicitly apply.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .data_loader import REQUIRED_COLUMNS, freq_to_timedelta, index_to_ns

# --------------------------------------------------------------------------------------
# Report structure
# --------------------------------------------------------------------------------------
SEVERITY_ORDER = {"OK": 0, "INFO": 1, "WARN": 2, "ERROR": 3}


@dataclass
class CheckResult:
    name: str
    severity: str           # OK | INFO | WARN | ERROR
    passed: bool
    message: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "severity": self.severity,
            "passed": self.passed,
            "message": self.message,
            "details": self.details,
        }


@dataclass
class Gap:
    start: pd.Timestamp
    end: pd.Timestamp
    n_missing: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start": pd.Timestamp(self.start).isoformat(),
            "end": pd.Timestamp(self.end).isoformat(),
            "n_missing": int(self.n_missing),
        }


@dataclass
class DataQualityReport:
    n_rows: int
    start: Optional[pd.Timestamp]
    end: Optional[pd.Timestamp]
    expected_freq: str
    inferred_freq: Optional[str]
    checks: List[CheckResult] = field(default_factory=list)
    gaps: List[Gap] = field(default_factory=list)
    repair_plan: List[str] = field(default_factory=list)
    price_stats: Dict[str, float] = field(default_factory=dict)
    volume_stats: Dict[str, float] = field(default_factory=dict)

    # -- roll-ups --------------------------------------------------------------
    @property
    def errors(self) -> List[CheckResult]:
        return [c for c in self.checks if c.severity == "ERROR"]

    @property
    def warnings(self) -> List[CheckResult]:
        return [c for c in self.checks if c.severity == "WARN"]

    @property
    def ok(self) -> bool:
        """True when no ERROR-level check failed (warnings do not block)."""
        return not self.errors

    @property
    def worst_severity(self) -> str:
        if not self.checks:
            return "OK"
        return max(self.checks, key=lambda c: SEVERITY_ORDER[c.severity]).severity

    def check(self, name: str) -> Optional[CheckResult]:
        for c in self.checks:
            if c.name == name:
                return c
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_rows": int(self.n_rows),
            "start": None if self.start is None else pd.Timestamp(self.start).isoformat(),
            "end": None if self.end is None else pd.Timestamp(self.end).isoformat(),
            "expected_freq": self.expected_freq,
            "inferred_freq": self.inferred_freq,
            "ok": self.ok,
            "worst_severity": self.worst_severity,
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "checks": [c.to_dict() for c in self.checks],
            "gaps": [g.to_dict() for g in self.gaps],
            "repair_plan": list(self.repair_plan),
            "price_stats": self.price_stats,
            "volume_stats": self.volume_stats,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    # -- printing --------------------------------------------------------------
    def print_report(self, max_gaps_shown: int = 10) -> str:
        lines: List[str] = []
        add = lines.append
        bar = "=" * 78
        add(bar)
        add("DATA QUALITY REPORT".center(78))
        add(bar)
        add(f"rows            : {self.n_rows:,}")
        add(f"range           : {self.start}  ->  {self.end}")
        add(f"expected freq   : {self.expected_freq}")
        add(f"inferred freq   : {self.inferred_freq}")
        if self.price_stats:
            ps = self.price_stats
            add(
                "price           : min={min:,.2f}  max={max:,.2f}  mean={mean:,.2f}  "
                "median={median:,.2f}".format(**{k: float(v) for k, v in ps.items()})
            )
        if self.volume_stats:
            vs = self.volume_stats
            add(
                "volume          : min={min:,.4f}  max={max:,.2f}  mean={mean:,.4f}  "
                "zeros={zero_ratio:.4%}".format(**{k: float(v) for k, v in vs.items()})
            )
        add("")
        add(f"{'CHECK':<26}{'RESULT':<8}DETAIL")
        add("-" * 78)
        icon = {"OK": "[ OK ]", "INFO": "[INFO]", "WARN": "[WARN]", "ERROR": "[FAIL]"}
        for c in self.checks:
            add(f"{c.name:<26}{icon[c.severity]:<8}{c.message}")
        add("-" * 78)

        if self.gaps:
            add(f"MISSING CANDLES: {len(self.gaps)} gap(s), "
                f"{sum(g.n_missing for g in self.gaps):,} bars absent")
            for g in self.gaps[:max_gaps_shown]:
                add(f"    {g.start} -> {g.end}   ({g.n_missing} bars)")
            if len(self.gaps) > max_gaps_shown:
                add(f"    ... and {len(self.gaps) - max_gaps_shown} more")
            add("-" * 78)

        if self.repair_plan:
            add("REPAIR PLAN (not applied automatically - call apply_repairs()):")
            for step in self.repair_plan:
                add(f"    - {step}")
            add("-" * 78)

        add(f"SUMMARY: {self.worst_severity}  "
            f"(errors={len(self.errors)}, warnings={len(self.warnings)})")
        add(bar)
        text = "\n".join(lines)
        print(text)
        return text


# --------------------------------------------------------------------------------------
# Individual checks
# --------------------------------------------------------------------------------------
def _finite(arr: np.ndarray) -> bool:
    return bool(np.isfinite(arr).all())


def check_schema(df: pd.DataFrame) -> CheckResult:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if not isinstance(df.index, pd.DatetimeIndex):
        return CheckResult(
            "schema", "ERROR", False,
            "index is not a DatetimeIndex",
            {"missing_columns": missing},
        )
    if missing:
        return CheckResult(
            "schema", "ERROR", False,
            f"missing columns {missing}",
            {"missing_columns": missing},
        )
    bad_dtypes = {c: str(df[c].dtype) for c in REQUIRED_COLUMNS if not pd.api.types.is_numeric_dtype(df[c])}
    if bad_dtypes:
        return CheckResult(
            "schema", "WARN", False,
            f"non-numeric dtypes for {bad_dtypes}",
            {"bad_dtypes": bad_dtypes},
        )
    return CheckResult(
        "schema", "OK", True,
        f"all {len(REQUIRED_COLUMNS)} OHLCV columns present and numeric",
        {"index_name": df.index.name, "tz": str(df.index.tz), "columns": list(df.columns)},
    )


def check_timezone(df: pd.DataFrame) -> CheckResult:
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        return CheckResult("timezone", "ERROR", False, "index is not a DatetimeIndex", {})
    if idx.tz is None:
        return CheckResult(
            "timezone", "WARN", False,
            "timestamps are timezone-naive; interpret them with data.naive_tz",
            {"tz": None},
        )
    offsets = {str(o) for o in idx.map(lambda t: t.tzname())} if len(idx) else set()
    consistent = len(offsets) <= 1
    return CheckResult(
        "timezone", "OK" if consistent else "ERROR", consistent,
        f"timezone-aware and consistent ({idx.tz})" if consistent
        else f"MIXED timezone offsets across timestamps: {sorted(offsets)[:6]}",
        {"tz": str(idx.tz), "distinct_offsets": sorted(offsets)[:10], "n_offsets": len(offsets)},
    )


def check_ordering(df: pd.DataFrame) -> CheckResult:
    if len(df) < 2:
        return CheckResult("timestamp_ordering", "INFO", True, "single row - ordering trivially satisfied", {})
    mono = bool(df.index.is_monotonic_increasing)
    if mono:
        return CheckResult("timestamp_ordering", "OK", True, "timestamps strictly increasing", {"n_rows": len(df)})
    n_inversions = int((np.diff(index_to_ns(df.index)) <= 0).sum())
    return CheckResult(
        "timestamp_ordering", "WARN", False,
        f"{n_inversions} non-increasing step(s); the loader sorts with a stable sort",
        {"n_inversions": n_inversions},
    )


def check_duplicates(df: pd.DataFrame) -> CheckResult:
    n = int(df.index.duplicated(keep=False).sum())
    if n == 0:
        return CheckResult("duplicate_timestamps", "OK", True, "no duplicate timestamps", {"n_duplicates": 0})
    values = df.index[df.index.duplicated(keep=False)].unique()
    return CheckResult(
        "duplicate_timestamps", "WARN", False,
        f"{n} duplicated timestamp row(s) across {len(values)} distinct timestamp(s); "
        "the loader keeps the first occurrence",
        {"n_duplicates": n, "examples": [str(v) for v in values[:10]]},
    )


def check_frequency(df: pd.DataFrame, expected_freq: str) -> tuple[CheckResult, List[Gap]]:
    if len(df) < 3:
        return CheckResult("candle_frequency", "INFO", True, "not enough rows to check spacing", {}), []
    step = freq_to_timedelta(expected_freq)
    deltas = np.diff(index_to_ns(df.index))
    expected_ns = int(step.value)
    off_grid = int((deltas % expected_ns != 0).sum())
    gap_mask = deltas > expected_ns
    n_missing = int(np.sum(deltas[gap_mask] // expected_ns - 1)) if gap_mask.any() else 0
    gaps: List[Gap] = []
    if gap_mask.any():
        positions = np.flatnonzero(gap_mask)
        for pos in positions[:1000]:
            ts_prev = df.index[pos]
            ts_next = df.index[pos + 1]
            gaps.append(Gap(ts_prev, ts_next, int(deltas[pos] // expected_ns - 1)))

    ratio = n_missing / max(1, len(df) - 1)
    if off_grid:
        severity, msg = "WARN", f"{off_grid} step(s) not an exact multiple of {expected_freq}"
    elif n_missing == 0:
        severity, msg = "OK", f"no missing candles; grid aligned to {expected_freq}"
    elif ratio < 0.01:
        severity, msg = "WARN", f"{len(gaps)} gap(s) / {n_missing} missing bar(s) ({ratio:.3%})"
    else:
        severity, msg = "ERROR", f"{len(gaps)} gap(s) / {n_missing} missing bar(s) ({ratio:.3%}) - material"
    return CheckResult(
        "candle_frequency", severity, severity == "OK",
        msg,
        {
            "n_gaps": len(gaps),
            "n_missing_bars": n_missing,
            "missing_ratio": ratio,
            "off_grid_steps": off_grid,
        },
    ), gaps


def check_ohlc_consistency(df: pd.DataFrame) -> CheckResult:
    o, h, l, c = (df["open"].to_numpy(), df["high"].to_numpy(),
                  df["low"].to_numpy(), df["close"].to_numpy())
    body_high = np.maximum(o, c)
    body_low = np.minimum(o, c)
    tol = 1e-9

    bad_high = int(np.sum(h + tol < body_high))
    bad_low = int(np.sum(l - tol > body_low))
    bad_hl = int(np.sum(h + tol < l))
    total_bad = int(bad_high + bad_low + bad_hl)
    if total_bad == 0:
        return CheckResult("ohlc_consistency", "OK", True,
                           "high >= max(open, close) and low <= min(open, close) everywhere",
                           {"n_violations": 0})
    examples = []
    for i in np.flatnonzero((h + tol < body_high) | (l - tol > body_low) | (h + tol < l))[:10]:
        examples.append({"ts": str(df.index[i]), "o": float(o[i]), "h": float(h[i]),
                         "l": float(l[i]), "c": float(c[i])})
    return CheckResult(
        "ohlc_consistency", "ERROR", False,
        f"{total_bad} OHLC violation(s) ({bad_high} high<max(o,c), {bad_low} low>min(o,c), {bad_hl} high<low)",
        {"n_violations": total_bad, "examples": examples},
    )


def check_prices(df: pd.DataFrame) -> CheckResult:
    price_cols = ["open", "high", "low", "close"]
    values = df[price_cols].to_numpy(dtype="float64")
    n_zero = int(np.sum(values == 0))
    n_neg = int(np.sum(values < 0))
    n_nan = int(np.sum(~np.isfinite(values)))
    if n_neg or n_zero or n_nan:
        return CheckResult(
            "price_validity", "ERROR", False,
            f"non-positive/invalid prices: {n_neg} negative, {n_zero} zero, {n_nan} non-finite",
            {"n_negative": n_neg, "n_zero": n_zero, "n_non_finite": n_nan},
        )
    return CheckResult("price_validity", "OK", True, "all prices strictly positive and finite",
                       {"n_negative": 0, "n_zero": 0, "n_non_finite": 0})


def check_volume(df: pd.DataFrame) -> CheckResult:
    vol = df["volume"].to_numpy(dtype="float64")
    n_neg = int(np.sum(vol < 0))
    n_nan = int(np.sum(~np.isfinite(vol)))
    n_zero = int(np.sum(vol == 0))
    if n_neg or n_nan:
        return CheckResult(
            "volume_validity", "ERROR", False,
            f"invalid volume: {n_neg} negative, {n_nan} non-finite",
            {"n_negative": n_neg, "n_non_finite": n_nan, "n_zero": n_zero},
        )
    if n_zero:
        return CheckResult(
            "volume_validity", "WARN", False,
            f"{n_zero} zero-volume bar(s) ({n_zero / max(1, len(vol)):.3%})",
            {"n_zero": n_zero, "n_negative": 0, "n_non_finite": 0},
        )
    return CheckResult("volume_validity", "OK", True, "volume non-negative and finite",
                       {"n_negative": 0, "n_non_finite": 0, "n_zero": 0})


def check_nan(df: pd.DataFrame) -> CheckResult:
    counts = {c: int(df[c].isna().sum()) for c in REQUIRED_COLUMNS}
    total = sum(counts.values())
    if total == 0:
        return CheckResult("missing_values", "OK", True, "no NaNs in OHLCV", {"per_column": counts})
    return CheckResult("missing_values", "WARN", False,
                       f"{total} NaN value(s) in OHLCV", {"per_column": counts})


def check_outliers(df: pd.DataFrame, sigma: float = 12.0) -> CheckResult:
    close = df["close"].to_numpy(dtype="float64")
    if len(close) < 10:
        return CheckResult("return_outliers", "INFO", True, "not enough rows", {})
    with np.errstate(divide="ignore", invalid="ignore"):
        rets = np.diff(np.log(close))
    rets = rets[np.isfinite(rets)]
    if rets.size < 10:
        return CheckResult("return_outliers", "INFO", True, "not enough returns", {})
    med = float(np.median(rets))
    mad = float(np.median(np.abs(rets - med))) * 1.4826
    scale = mad if mad > 0 else float(np.std(rets))
    z = (rets - med) / scale if scale > 0 else np.zeros_like(rets)
    n_out = int(np.sum(np.abs(z) > sigma))
    severity = "OK" if n_out == 0 else "WARN"
    return CheckResult(
        "return_outliers", severity, n_out == 0,
        f"{n_out} 15m log-return(s) beyond {sigma:g} robust-sigma",
        {"n_outliers": n_out, "sigma": sigma, "max_abs_return": float(np.abs(rets).max())},
    )


def check_constant_streaks(df: pd.DataFrame, min_len: int = 20) -> CheckResult:
    close = df["close"].to_numpy(dtype="float64")
    if len(close) < min_len:
        return CheckResult("constant_price_streak", "INFO", True, "not enough rows", {})
    unchanged = np.concatenate([[False], np.isclose(np.diff(close), 0.0, atol=1e-12)])
    longest, run = 0, 0
    for flag in unchanged:
        run = run + 1 if flag else 0
        longest = max(longest, run)
    severity = "OK" if longest < min_len else "WARN"
    return CheckResult(
        "constant_price_streak", severity, longest < min_len,
        f"longest unchanged-close streak: {longest} bar(s)",
        {"longest_streak": int(longest)},
    )


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------
def validate_ohlcv(
    df: pd.DataFrame,
    expected_freq: str = "15m",
    *,
    raise_on_error: bool = False,
) -> DataQualityReport:
    """Run every data-quality check and return a :class:`DataQualityReport`."""
    if not isinstance(df, pd.DatetimeIndex) and not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("validate_ohlcv expects a DatetimeIndex-ed DataFrame")

    checks: List[CheckResult] = [check_schema(df)]
    if not checks[0].passed and checks[0].severity == "ERROR":
        report = DataQualityReport(n_rows=len(df), start=None, end=None,
                                   expected_freq=expected_freq, inferred_freq=None,
                                   checks=checks)
        if raise_on_error:
            raise ValueError(checks[0].message)
        return report

    checks.append(check_timezone(df))
    checks.append(check_ordering(df))
    checks.append(check_duplicates(df))
    freq_result, gaps = check_frequency(df, expected_freq)
    checks.append(freq_result)
    checks.append(check_ohlc_consistency(df))
    checks.append(check_prices(df))
    checks.append(check_volume(df))
    checks.append(check_nan(df))
    checks.append(check_outliers(df))
    checks.append(check_constant_streaks(df))

    from .data_loader import infer_freq  # local import to avoid a cycle at import time

    report = DataQualityReport(
        n_rows=len(df),
        start=df.index[0] if len(df) else None,
        end=df.index[-1] if len(df) else None,
        expected_freq=expected_freq,
        inferred_freq=infer_freq(df.index),
        checks=checks,
        gaps=gaps,
    )

    price_ok = report.check("price_validity")
    vol_ok = report.check("volume_validity")
    ohlc_ok = report.check("ohlc_consistency")
    if price_ok is not None and not price_ok.passed:
        report.repair_plan.append("drop bars with non-positive or non-finite prices")
    if vol_ok is not None and not vol_ok.passed and vol_ok.details.get("n_negative"):
        report.repair_plan.append("drop bars with negative volume")
    if ohlc_ok is not None and not ohlc_ok.passed:
        report.repair_plan.append("rebuild high/low as max/min of the open/close body")
    if gaps:
        report.repair_plan.append(
            f"{len(gaps)} gap(s) present - optionally reindex onto a complete "
            f"{expected_freq} grid (ffill prices, zero volume) with resample_ohlcv()"
        )
    if len(df) and not np.isfinite(df["close"].to_numpy(dtype="float64")).all():
        report.repair_plan.append("drop non-finite closes")

    if raise_on_error and not report.ok:
        raise ValueError("Data quality errors: " + "; ".join(c.message for c in report.errors))
    return report


def apply_repairs(df: pd.DataFrame, report: DataQualityReport, fill_gaps: bool = False) -> pd.DataFrame:
    """Explicitly apply the repair plan. Never called implicitly."""
    out = df.sort_index()
    if out.index.has_duplicates:
        out = out.loc[~out.index.duplicated(keep="first")]
    if fill_gaps and report.gaps:
        step = freq_to_timedelta(report.expected_freq)
        full = pd.date_range(out.index[0], out.index[-1], freq=step, tz=out.index.tz)
        out = out.reindex(full)
        out["open"] = out["open"].ffill()
        out["high"] = out["high"].fillna(out["close"])
        out["low"] = out["low"].fillna(out["close"])
        out["close"] = out["close"].ffill()
        out["volume"] = out["volume"].fillna(0.0)
        out = out.dropna(subset=["open", "high", "low", "close"])

    price_cols = ["open", "high", "low", "close"]
    mask = np.isfinite(out[price_cols].to_numpy(dtype="float64")).all(axis=1)
    mask &= (out[price_cols].to_numpy(dtype="float64") > 0).all(axis=1)
    out = out.loc[mask]

    out["volume"] = out["volume"].clip(lower=0.0)

    body_high = out[["open", "close"]].max(axis=1)
    body_low = out[["open", "close"]].min(axis=1)
    out["high"] = out["high"].clip(lower=body_high)
    out["low"] = out["low"].clip(upper=body_low)
    out["low"] = out["low"].clip(lower=out["low"].min())
    out["high"] = out["high"].clip(lower=out["low"])

    out.index.name = "timestamp"
    return out


def summarise_for_print(df: pd.DataFrame) -> Dict[str, Any]:
    """Small numeric summary embedded in the report."""
    close = df["close"].astype("float64")
    vol = df["volume"].astype("float64")
    return {
        "price_stats": {
            "min": float(close.min()), "max": float(close.max()),
            "mean": float(close.mean()), "median": float(close.median()),
        },
        "volume_stats": {
            "min": float(vol.min()), "max": float(vol.max()), "mean": float(vol.mean()),
            "zero_ratio": float((vol == 0).mean()),
        },
    }
