"""Incremental OHLCV download from the Binance public REST API.

The dashboard and detector need candle history that stays current. Binance's public
``/api/v3/klines`` endpoint needs no API key and no account, so this module can be used
without credentials.

Design constraints that shaped this file:

- **Public endpoints only.** No key, no signing, nothing secret to leak. The bundled
  ``BTCUSDT_binance-futures_15m.parquet`` came from the futures API; this fetches spot
  by default so that no authenticated endpoint is ever required.
- **Incremental by default.** A seven-year 15m series is ~247k rows. Re-downloading it
  to append one new bar is wasteful and rude to the API, so :func:`update_local_file`
  reads the last stored timestamp and fetches only what is missing.
- **The last candle is incomplete.** Binance returns the *currently forming* bar as the
  final element. A partial bar has low/close that will change, so it is dropped by
  default; writing it would make every downstream read see a bar that never existed in
  that form.
- **Rate limits are real.** Spot klines cost 2 request-weight per call (max 1000 rows)
  against a 6000/minute budget, and a 418/429 means the IP is being throttled. The
  client paces itself and backs off on ``Retry-After``.

Nothing here forecasts anything. It only moves candles from an exchange to disk.
"""

from __future__ import annotations

import json
import time
import zipfile
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote

import pandas as pd
import requests

#: Public REST roots. Both are public endpoints; neither needs a key or a signature.
#: Spot and USD-M futures are genuinely different markets: their candles are printed by
#: different books with different liquidity, and their open-interest and funding cycles
#: do not exist on spot at all. Appending one to the other silently corrupts the series,
#: so the market is an explicit parameter rather than an assumption.
MARKETS: Dict[str, Tuple[str, str]] = {
    "spot": ("https://api.binance.com", "/api/v3/klines"),
    "futures": ("https://fapi.binance.com", "/fapi/v1/klines"),
}

#: Public archive of daily and monthly kline CSVs. It serves static files through
#: CloudFront rather than the REST API, so it remains reachable when ``fapi`` returns
#: HTTP 451 for the host's region. Data is published once a day, which makes this a
#: catch-up source rather than a live-tail source.
BINANCE_VISION_BASE_URL = "https://data.binance.vision"

#: Backwards-compatible alias.
SPOT_BASE_URL = MARKETS["spot"][0]

#: Requests from before any Binance listing. The exchange does not error on a ``startTime``
#: that predates a symbol; it returns every candle it holds. This is therefore how
#: "all available history" is asked for, rather than guessing a listing date per market.
#: Spot BTCUSDT starts 2017-08-17 and USD-M futures 2019-09-08, so this reaches both.
ALL_HISTORY_START = "2010-01-01"

#: (milliseconds per candle, the ``interval`` string Binance expects)
INTERVALS: Dict[str, int] = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "8h": 28_800_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}

#: Column order of a Binance kline row, by index. Index 6 is the close time and is
#: dropped: the bar is stamped by its *open* time, which is what every other loader in
#: this project expects.
_KLINE_COLUMNS: Tuple[str, ...] = (
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "n_trades", "taker_buy_base",
    "taker_buy_quote", "ignore",
)

_OHLCV = ["open", "high", "low", "close", "volume"]


class DownloadError(RuntimeError):
    """Raised when the exchange cannot satisfy the request."""


class GeoBlockedError(DownloadError):
    """Binance refused the request because of the host's region (HTTP 451)."""


#: By default requests go straight to Binance. A relay/proxy can be supplied by
#: setting a URL template here, in Streamlit secrets, or from the Download page.
#: ``{url}`` is inserted raw; ``{urlencoded}`` is percent-encoded, which is what
#: query-string proxies (e.g. ``https://proxy.example/raw?url={urlencoded}``) need.
DEFAULT_URL_TEMPLATE = "{url}"


def render_request_url(template: Optional[str], target_url: str) -> str:
    """Render a user-supplied proxy template around the real Binance URL."""
    value = (template or DEFAULT_URL_TEMPLATE).strip()
    if not value or value == DEFAULT_URL_TEMPLATE:
        return target_url
    if "{urlencoded}" in value:
        return value.replace("{urlencoded}", quote(target_url, safe=""))
    if "{url}" in value:
        return value.replace("{url}", target_url)
    raise DownloadError(
        "Proxy URL template must contain `{url}` or `{urlencoded}` so the app can "
        "insert the Binance request URL."
    )


@dataclass
class DownloadResult:
    """What a download actually did, so a UI can report it honestly."""

    symbol: str
    interval: str
    market: str = "spot"
    rows_fetched: int = 0
    rows_written: int = 0
    requests_made: int = 0
    dropped_incomplete: int = 0
    duplicates_removed: int = 0
    first: Optional[pd.Timestamp] = None
    last: Optional[pd.Timestamp] = None
    path: Optional[Path] = None
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> str:
        label = f"{self.symbol} {self.interval} [{self.market}]"
        if not self.rows_written:
            return f"{label}: already up to date, nothing to add"
        span = ""
        if self.first is not None and self.last is not None:
            span = f" ({self.first:%Y-%m-%d %H:%M} -> {self.last:%Y-%m-%d %H:%M} UTC)"
        return (
            f"{label}: {self.rows_written:,} new candles{span} "
            f"in {self.requests_made} request(s)"
        )


def interval_to_millis(interval: str) -> int:
    """Map a Binance interval string to milliseconds, or raise a helpful error."""
    key = str(interval).strip()
    if key not in INTERVALS:
        supported = ", ".join(INTERVALS)
        raise ValueError(f"Unknown interval {interval!r}. Supported: {supported}")
    return INTERVALS[key]


def _to_utc_timestamp(value: Any) -> pd.Timestamp:
    """Accept a datetime, date, ISO string, or epoch number and return UTC."""
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def klines_to_frame(rows: Sequence[Sequence[Any]], *, interval: str,
                    drop_incomplete: bool = True,
                    now: Optional[pd.Timestamp] = None) -> Tuple[pd.DataFrame, int]:
    """Convert raw kline rows into the project's canonical OHLCV frame.

    Returns the frame and how many rows were dropped as still-forming. Stamping by
    ``open_time`` keeps the index continuous with every other loader here.
    """
    if not rows:
        return pd.DataFrame(columns=_OHLCV), 0

    step_ms = interval_to_millis(interval)
    records = [dict(zip(_KLINE_COLUMNS, row)) for row in rows]

    frame = pd.DataFrame.from_records(records)
    for col in _OHLCV:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    # Drop unusable rows *before* building the index. Deriving the index first and
    # then filtering raises "Length mismatch: Expected axis has 1 elements", because
    # the DatetimeIndex would still hold an entry per raw row.
    usable = frame.dropna(subset=["open", "high", "low", "close"])
    # Stamp by open_time, which is not one of the OHLCV columns.
    index = pd.to_datetime(usable["open_time"].to_numpy(dtype="int64"), unit="ms", utc=True)
    frame = usable[_OHLCV]
    frame.index = pd.DatetimeIndex(index, name="timestamp")

    dropped = 0
    if drop_incomplete and len(frame):
        # A bar is only complete once its period has fully elapsed.
        reference = _to_utc_timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
        cutoff = reference - pd.Timedelta(milliseconds=step_ms)
        incomplete = frame.index > cutoff
        dropped = int(incomplete.sum())
        frame = frame[~incomplete]

    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame[_OHLCV], dropped


def find_gaps(index: pd.DatetimeIndex, interval: str) -> pd.DatetimeIndex:
    """Return the timestamps that should exist but do not.

    Binance does not always have a bar for every period, so a gap is a *reportable*
    fact rather than an error: the loader already records gaps and the feature builder
    treats them as real elapsed time.
    """
    step_ms = interval_to_millis(interval)
    if len(index) < 2:
        return pd.DatetimeIndex([], tz="UTC")
    expected = pd.date_range(index[0], index[-1], freq=pd.Timedelta(milliseconds=step_ms))
    return expected.difference(index)


class BinanceKlinesClient:
    """Small, polite client for the public klines endpoint.

    ``session`` and ``sleep`` are injectable so the whole thing is testable without a
    network, and so a retry loop never actually sleeps during tests.
    """

    def __init__(
        self,
        symbol: str = "BTCUSDT",
        interval: str = "15m",
        *,
        market: str = "spot",
        base_url: Optional[str] = None,
        url_template: Optional[str] = None,
        proxies: Optional[Dict[str, str]] = None,
        session: Optional[requests.Session] = None,
        timeout: float = 20.0,
        max_retries: int = 3,
        min_interval_s: float = 0.25,
        sleep: Callable[[float], None] = time.sleep,
        now: Optional[Callable[[], pd.Timestamp]] = None,
    ) -> None:
        self.symbol = str(symbol).strip().upper()
        self.interval = str(interval).strip()
        interval_to_millis(self.interval)  # fail fast on a typo
        self.market = str(market).strip().lower()
        if self.market not in MARKETS:
            raise ValueError(
                f"Unknown market {market!r}. Use one of: {', '.join(sorted(MARKETS))}."
            )
        default_base, self._klines_path = MARKETS[self.market]
        self.base_url = (base_url or default_base).rstrip("/")
        self.url_template = (url_template or DEFAULT_URL_TEMPLATE).strip()
        self.proxies = proxies or None
        self.session = session or requests.Session()
        self.timeout = timeout
        self.max_retries = max(1, int(max_retries))
        self.min_interval_s = max(0.0, float(min_interval_s))
        self.sleep = sleep
        self._now = now or (lambda: pd.Timestamp.now(tz="UTC"))
        self.requests_made = 0
        self._last_request_at: Optional[float] = None

    # -- low level ------------------------------------------------------------
    def _pace(self) -> None:
        """Sleep just enough to respect ``min_interval_s`` between calls."""
        if self.min_interval_s <= 0 or self._last_request_at is None:
            return
        elapsed = time.monotonic() - self._last_request_at
        remaining = self.min_interval_s - elapsed
        if remaining > 0:
            self.sleep(remaining)

    def _request_target(self, params: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Return the URL to request and the query params to send with it.

        Direct requests keep using ``params=`` so tests and provenance records stay
        simple. A proxy template must receive the complete target URL, including its
        query string, because query-string relays need to encode the whole Binance URL.
        """
        direct_url = f"{self.base_url}{self._klines_path}"
        if self.url_template == DEFAULT_URL_TEMPLATE:
            return direct_url, dict(params)
        prepared = requests.Request("GET", direct_url, params=params).prepare()
        target_url = prepared.url or direct_url
        return render_request_url(self.url_template, target_url), None

    def source_label(self) -> str:
        """Human-readable source for the provenance sidecar."""
        return render_request_url(self.url_template, f"{self.base_url}{self._klines_path}")

    @staticmethod
    def _decode_json(response: Any, url: str) -> Any:
        """Parse JSON from a direct Binance reply or a text-rendering proxy."""
        try:
            payload = response.json()
        except ValueError:
            text = str(getattr(response, "text", "") or "")
            marker = "Markdown Content:"
            if marker in text:
                text = text.split(marker, 1)[1].strip()
            try:
                payload = json.loads(text)
            except ValueError as exc:
                raise DownloadError(f"Malformed JSON from {url}: {exc}") from exc
        if isinstance(payload, dict) and "msg" in payload:
            message = str(payload.get("msg", ""))
            if "451" in message or "restricted location" in message.lower():
                raise GeoBlockedError(
                    "Binance returned HTTP 451 through the proxy: the proxy's egress "
                    "region is also blocked. Use a relay in an allowed region."
                )
        return payload

    def _get(self, params: Dict[str, Any]) -> Any:
        url, request_params = self._request_target(params)
        last_error: Optional[Exception] = None

        for attempt in range(self.max_retries):
            self._pace()
            self._last_request_at = time.monotonic()
            kwargs: Dict[str, Any] = {"timeout": self.timeout}
            if request_params is not None:
                kwargs["params"] = request_params
            if self.proxies:
                kwargs["proxies"] = self.proxies
            if self.url_template != DEFAULT_URL_TEMPLATE:
                # Browser-style relays (e.g. CORS proxies) expect an Origin header;
                # it is sent to the relay, not to Binance.
                kwargs["headers"] = {"Origin": "http://localhost"}
            try:
                response = self.session.get(url, **kwargs)
                self.requests_made += 1
            except requests.RequestException as exc:
                last_error = exc
                self.sleep(min(2 ** attempt, 8))
                continue

            # Binance uses 418/429 as throttle signals. A proxy may surface those too.
            if response.status_code in (418, 429):
                retry_after = _retry_after_seconds(response)
                wait = retry_after if retry_after is not None else min(2 ** attempt, 30)
                last_error = DownloadError(
                    f"Rate limited (HTTP {response.status_code}); retrying in {wait:.1f}s"
                )
                self.sleep(wait)
                continue

            if response.status_code == 451:
                raise GeoBlockedError(
                    "HTTP 451 from Binance: this endpoint is geo-blocked for the host "
                    "running the app. Set a proxy URL template on the Download page "
                    "(or BINANCE_PROXY_URL_TEMPLATE in Streamlit secrets) that routes "
                    "through an allowed region, then try again."
                )

            if response.status_code == 400:
                raise DownloadError(
                    "Exchange rejected the request (HTTP 400). Check the symbol "
                    f"({self.symbol!r}) and interval ({self.interval!r})."
                )
            if response.status_code >= 400:
                last_error = DownloadError(f"HTTP {response.status_code} from {url}")
                self.sleep(min(2 ** attempt, 8))
                continue

            try:
                return self._decode_json(response, url)
            except GeoBlockedError:
                raise
            except DownloadError as exc:
                last_error = exc
                self.sleep(min(2 ** attempt, 8))

        raise DownloadError(str(last_error) or "Download failed for an unknown reason")

    # -- public ---------------------------------------------------------------
    def fetch(
        self,
        start: Any,
        end: Any = None,
        *,
        limit: int = 1000,
        drop_incomplete: bool = True,
        progress: Optional[Callable[[int, pd.Timestamp, int], None]] = None,
    ) -> DownloadResult:
        """Fetch every bar in ``[start, end]``, paging forward as needed.

        ``progress`` is called as ``progress(rows_so_far, cursor, total_estimate)``
        after each page, so a long backfill can report a real percentage instead of an
        indeterminate spinner.
        """
        step_ms = interval_to_millis(self.interval)
        start_ts = _to_utc_timestamp(start)
        end_ts = _to_utc_timestamp(end) if end is not None else self._now()
        if end_ts <= start_ts:
            raise ValueError(f"end ({end_ts}) must be after start ({start_ts})")

        limit = max(1, min(int(limit), 1000))  # Binance caps a single call at 1000
        result = DownloadResult(symbol=self.symbol, interval=self.interval)
        rows: List[Sequence[Any]] = []
        cursor = start_ts
        # A forming bar is never written, so there is no reason to request past it.
        if drop_incomplete:
            newest_complete = end_ts - pd.Timedelta(milliseconds=step_ms)
            if newest_complete < end_ts:
                end_ts = newest_complete
        total = int((end_ts - start_ts) / pd.Timedelta(milliseconds=step_ms)) + 1

        while cursor <= end_ts:
            params = {
                "symbol": self.symbol,
                "interval": self.interval,
                "startTime": int(cursor.value // 1_000_000),
                "endTime": int(end_ts.value // 1_000_000),
                "limit": limit,
            }
            batch = self._get(params)
            if not isinstance(batch, list):
                raise DownloadError(f"Expected a list of klines, got {type(batch).__name__}")
            if not batch:
                break

            rows.extend(batch)
            if progress:
                progress(len(rows), cursor, total)

            last_open = int(batch[-1][0])
            nxt = pd.Timestamp(last_open, unit="ms", tz="UTC") + pd.Timedelta(milliseconds=step_ms)
            if nxt <= cursor:
                # Defensive: a non-advancing cursor would loop forever.
                break
            cursor = nxt
            if len(batch) < limit:
                break

        frame, dropped = klines_to_frame(
            rows, interval=self.interval, drop_incomplete=drop_incomplete, now=self._now()
        )
        result.rows_fetched = len(frame)
        result.dropped_incomplete = dropped
        if len(frame):
            result.first, result.last = frame.index[0], frame.index[-1]
            gaps = find_gaps(frame.index, self.interval)
            if len(gaps):
                # Informational only. Exchange gaps are real and the loader records them.
                result.warnings.append(
                    f"{len(gaps):,} period(s) missing inside the downloaded range "
                    f"(first: {gaps[0]:%Y-%m-%d %H:%M} UTC)"
                )
        else:
            result.warnings.append("Exchange returned no bars for that range")
        return result, frame


class BinanceVisionClient:
    """Offline-style fallback for when the REST API is geo-blocked.

    Binance publishes every kline as a zipped CSV on ``data.binance.vision``. Those
    files are static CloudFront objects, so they do not trigger the REST API's HTTP
    451. Monthly files cover complete months; daily files cover the current month.
    A daily backfill is therefore a few dozen requests rather than hundreds.

    The archive is published after each UTC day closes, so it cannot supply the bar
    that is currently forming. That is acceptable: this project never writes forming
    bars anyway.
    """

    def __init__(
        self,
        symbol: str = "BTCUSDT",
        interval: str = "15m",
        *,
        market: str = "futures",
        base_url: str = BINANCE_VISION_BASE_URL,
        session: Optional[requests.Session] = None,
        timeout: float = 30.0,
        max_retries: int = 2,
        min_interval_s: float = 0.0,
        sleep: Callable[[float], None] = time.sleep,
        now: Optional[Callable[[], pd.Timestamp]] = None,
    ) -> None:
        self.symbol = str(symbol).strip().upper()
        self.interval = str(interval).strip()
        interval_to_millis(self.interval)  # fail fast on a typo
        self.market = str(market).strip().lower()
        if self.market != "futures":
            raise ValueError(
                "Binance Vision fallback supports USD-M futures only; the app's "
                "download page is futures-only as well."
            )
        self.base_url = str(base_url).rstrip("/")
        self.session = session or requests.Session()
        self.timeout = timeout
        self.max_retries = max(1, int(max_retries))
        self.min_interval_s = max(0.0, float(min_interval_s))
        self.sleep = sleep
        self._now = now or (lambda: pd.Timestamp.now(tz="UTC"))
        self.requests_made = 0
        self._last_request_at: Optional[float] = None

    def _pace(self) -> None:
        if self.min_interval_s <= 0 or self._last_request_at is None:
            return
        remaining = self.min_interval_s - (time.monotonic() - self._last_request_at)
        if remaining > 0:
            self.sleep(remaining)

    def source_label(self) -> str:
        return f"{self.base_url}/data/futures/um/{{monthly,daily}}/klines/{self.symbol}/{self.interval}/"

    def _get_bytes(self, url: str) -> Optional[bytes]:
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            self._pace()
            self._last_request_at = time.monotonic()
            try:
                response = self.session.get(url, timeout=self.timeout)
                self.requests_made += 1
            except requests.RequestException as exc:
                last_error = exc
                self.sleep(min(2 ** attempt, 8))
                continue

            if response.status_code == 404:
                # No archive yet for that day/month: normal at the edges of history.
                return None
            if response.status_code == 451:
                raise GeoBlockedError(
                    "The Binance Vision archive is also geo-blocked from this host. "
                    "A proxy in an allowed region is needed for either source."
                )
            if response.status_code >= 400:
                last_error = DownloadError(f"HTTP {response.status_code} from {url}")
                self.sleep(min(2 ** attempt, 8))
                continue
            content = getattr(response, "content", None)
            if content is None:
                last_error = DownloadError(f"Empty archive response from {url}")
                self.sleep(min(2 ** attempt, 8))
                continue
            return content if isinstance(content, bytes) else bytes(content)

        raise DownloadError(str(last_error) or f"Could not download {url}")

    def _archive_frame(self, content: bytes, url: str) -> pd.DataFrame:
        try:
            with zipfile.ZipFile(BytesIO(content)) as archive:
                names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
                if not names:
                    raise DownloadError(f"No CSV inside archive {url}")
                raw = pd.read_csv(BytesIO(archive.read(names[0])))
        except DownloadError:
            raise
        except (zipfile.BadZipFile, ValueError, OSError) as exc:
            raise DownloadError(f"Malformed Binance Vision archive {url}: {exc}") from exc

        # Vision uses the kline schema verbatim, with slightly different names for
        # three columns. Map those onto the tuple used by klines_to_frame.
        raw = raw.rename(columns={
            "count": "n_trades",
            "taker_buy_volume": "taker_buy_base",
            "taker_buy_quote_volume": "taker_buy_quote",
        })
        missing = [c for c in _KLINE_COLUMNS if c not in raw.columns]
        if missing:
            raise DownloadError(f"Archive {url} is missing columns: {', '.join(missing)}")
        rows = raw[list(_KLINE_COLUMNS)].values.tolist()
        frame, _ = klines_to_frame(rows, interval=self.interval, drop_incomplete=False)
        return frame

    def _targets(self, start: pd.Timestamp, end: pd.Timestamp) -> List[Tuple[str, pd.Timestamp, pd.Timestamp]]:
        """Return ``(url, period_start, period_end)`` in chronological order.

        Completed months come from monthly zips; the current month comes from daily
        zips so a partial archive is never treated as a complete month.
        """
        # Period has no timezone; convert explicitly so pandas does not warn.
        def as_month(ts: pd.Timestamp):
            return ts.tz_convert("UTC").tz_localize(None).to_period("M")

        now_month = as_month(self._now())
        month = as_month(start)
        last_month = as_month(end)
        targets: List[Tuple[str, pd.Timestamp, pd.Timestamp]] = []
        while month <= last_month:
            month_start = month.to_timestamp().tz_localize("UTC")
            month_end = (month + 1).to_timestamp().tz_localize("UTC") - pd.Timedelta(nanoseconds=1)
            if month < now_month:
                url = (
                    f"{self.base_url}/data/futures/um/monthly/klines/"
                    f"{self.symbol}/{self.interval}/{self.symbol}-{self.interval}-{month}.zip"
                )
                targets.append((url, month_start, month_end))
            else:
                day = max(start, month_start).normalize()
                final_day = min(end, month_end).normalize()
                while day <= final_day:
                    next_day = day + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
                    url = (
                        f"{self.base_url}/data/futures/um/daily/klines/"
                        f"{self.symbol}/{self.interval}/"
                        f"{self.symbol}-{self.interval}-{day:%Y-%m-%d}.zip"
                    )
                    targets.append((url, day, next_day))
                    day += pd.Timedelta(days=1)
            month += 1
        return targets

    def fetch(
        self,
        start: Any,
        end: Any = None,
        *,
        limit: int = 1000,
        drop_incomplete: bool = True,
        progress: Optional[Callable[[int, pd.Timestamp, int], None]] = None,
    ) -> Tuple[DownloadResult, pd.DataFrame]:
        """Fetch every archived bar in ``[start, end]``.

        ``limit`` is accepted for interface compatibility; the archive is already
        grouped into files, so it has no meaning here.
        """
        start_ts = _to_utc_timestamp(start)
        end_ts = _to_utc_timestamp(end) if end is not None else self._now()
        step_ms = interval_to_millis(self.interval)
        step = pd.Timedelta(milliseconds=step_ms)
        result = DownloadResult(symbol=self.symbol, interval=self.interval, market=self.market)
        if end_ts <= start_ts:
            raise ValueError(f"end ({end_ts}) must be after start ({start_ts})")
        if drop_incomplete:
            end_ts = min(end_ts, self._now() - step)
        if start_ts > end_ts:
            return result, pd.DataFrame(columns=_OHLCV)

        targets = self._targets(start_ts, end_ts)
        total = int((end_ts - start_ts) / step) + 1
        frames: List[pd.DataFrame] = []
        cursor = start_ts
        for url, period_start, period_end in targets:
            content = self._get_bytes(url)
            if content is not None:
                frame = self._archive_frame(content, url)
                frame = frame[(frame.index >= start_ts) & (frame.index <= end_ts)]
                if len(frame):
                    frames.append(frame)
            cursor = period_end
            if progress:
                progress(sum(len(f) for f in frames), cursor, total)

        if frames:
            frame = pd.concat(frames).sort_index()
            frame = frame[~frame.index.duplicated(keep="last")]
        else:
            frame = pd.DataFrame(columns=_OHLCV)

        dropped = 0
        if drop_incomplete and len(frame):
            cutoff = self._now() - step
            incomplete = frame.index > cutoff
            dropped = int(incomplete.sum())
            frame = frame[~incomplete]

        result.rows_fetched = len(frame)
        result.dropped_incomplete = dropped
        result.requests_made = self.requests_made
        if len(frame):
            result.first, result.last = frame.index[0], frame.index[-1]
            gaps = find_gaps(frame.index, self.interval)
            if len(gaps):
                result.warnings.append(
                    f"{len(gaps):,} period(s) missing inside the archived range "
                    f"(first: {gaps[0]:%Y-%m-%d %H:%M} UTC)"
                )
        else:
            result.warnings.append("Binance Vision archive returned no bars for that range")
        if len(targets) > len(frames):
            result.warnings.append(
                f"{len(targets) - len(frames)} archive file(s) were not published or empty; "
                "recent days appear only after the UTC day closes."
            )
        return result, frame


def _retry_after_seconds(response: Any) -> Optional[float]:
    header = None
    headers = getattr(response, "headers", None)
    if headers is not None:
        try:
            header = headers.get("Retry-After")
        except Exception:  # pragma: no cover - defensive
            header = None
    if header is None:
        return None
    try:
        return max(0.0, float(header))
    except (TypeError, ValueError):
        return None


def save_frame(
    frame: pd.DataFrame,
    destination: Any,
    *,
    client: Optional[BinanceKlinesClient] = None,
) -> Path:
    """Write a canonical OHLCV frame to disk, with provenance when the source is known.

    Used by :func:`update_local_file` and by the amend path, where the frame being saved
    originated from an upload rather than from a file this module wrote.
    """
    dest = Path(destination)
    _write(frame, dest)
    if client is not None:
        _write_provenance(
            dest,
            {
                "symbol": client.symbol,
                "interval": client.interval,
                "market": client.market,
                "source": client.source_label(),
                "rows": int(len(frame)),
                "first": frame.index[0].isoformat(),
                "last": frame.index[-1].isoformat(),
                "updated_utc": client._now().isoformat(),
            },
        )
    return dest


def _merge_tail(existing: pd.DataFrame, frame: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Overlay freshly fetched candles on stored ones, newest winning.

    ``keep="last"`` is what makes this an *amend*: a re-fetched bar replaces the stored
    one for that timestamp rather than being discarded as a duplicate. That is how a bar
    captured while still forming gets corrected.
    """
    if existing is None or existing.empty:
        return frame, 0
    before = len(existing)
    combined = pd.concat([existing[_OHLCV], frame])
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    return combined, before + len(frame) - len(combined)


def amend_frame(
    client: BinanceKlinesClient,
    existing: pd.DataFrame,
    *,
    lookback_days: int = 1,
    limit: int = 1000,
    drop_incomplete: bool = True,
    progress: Optional[Callable[[int, pd.Timestamp, int], None]] = None,
) -> Tuple[DownloadResult, pd.DataFrame]:
    """Bring an in-memory series up to date and return ``(result, merged_frame)``.

    This is the amend path for data that is not a file on disk: an upload held in
    memory, a frame loaded from a URL, or anything else the caller already has. It
    fetches from ``last - lookback_days`` so that recent bars are overwritten with
    authoritative ones, then appends everything newer. Nothing is written; the caller
    decides where the result goes.
    """
    result = DownloadResult(
        symbol=client.symbol, interval=client.interval, market=client.market
    )
    if existing is None or existing.empty:
        raise ValueError("amend_frame needs an existing series; use update_local_file for a new file")

    step = pd.Timedelta(milliseconds=interval_to_millis(client.interval))
    last = existing.index[-1]
    start = (last - pd.Timedelta(days=int(lookback_days))) if lookback_days else (last + step)

    horizon = client._now() - step if drop_incomplete else client._now()
    if start > horizon:
        result.first, result.last = existing.index[0], last
        result.rows_written = 0
        return result, existing[_OHLCV].copy()

    fetched, frame = client.fetch(
        start, limit=limit, drop_incomplete=drop_incomplete, progress=progress
    )
    result.requests_made = client.requests_made
    result.dropped_incomplete = fetched.dropped_incomplete
    result.warnings.extend(fetched.warnings)

    if frame.empty:
        result.first, result.last = existing.index[0], last
        result.rows_written = 0
        return result, existing[_OHLCV].copy()

    merged, replaced = _merge_tail(existing, frame)
    result.duplicates_removed = replaced
    result.rows_written = len(merged) - len(existing)
    result.first, result.last = merged.index[0], merged.index[-1]
    return result, merged


def update_local_file(
    client: BinanceKlinesClient,
    destination: Any,
    *,
    lookback_days: int = 0,
    initial_days: Optional[int] = None,
    all_history: bool = False,
    merge: bool = True,
    limit: int = 1000,
    drop_incomplete: bool = True,
    cfg: Any = None,
    progress: Optional[Callable[[int, pd.Timestamp, int], None]] = None,
) -> DownloadResult:
    """Bring ``destination`` up to date, appending only what is missing.

    When ``merge`` is set and the file already exists, the existing candles are read
    first and the fetch starts just after the last stored bar. ``lookback_days``
    re-fetches a small overlap, which repairs a file whose final bar was written while
    still forming.

    ``initial_days`` only applies when there is no local file yet, and bounds the
    initial backfill. Without it a brand-new file silently pulls seven years, which is
    almost never what someone asking for "the last 90 days" wanted. ``all_history``
    overrides both and asks the exchange for everything it holds, which is the only
    honest way to say "all data" without hard-coding a listing date per market.

    Appending spot candles to a futures file (or vice versa) would produce a series that
    looks continuous but is not, so the market each file was built from is recorded in a
    sidecar and a mismatch raises instead of quietly corrupting the data.
    """
    dest = Path(destination)
    result = DownloadResult(
        symbol=client.symbol, interval=client.interval, market=client.market, path=dest
    )

    recorded = _read_provenance(dest)
    if recorded:
        same_series = all(
            recorded.get(key) == expected
            for key, expected in (
                ("market", client.market),
                ("symbol", client.symbol),
                ("interval", client.interval),
            )
        )
        if not same_series:
            raise DownloadError(
                f"{dest.name} already holds "
                f"{recorded.get('symbol', '?')} {recorded.get('interval', '?')} "
                f"{recorded.get('market', '?')} candles, but this download is "
                f"{client.symbol} {client.interval} {client.market}. Spot and futures "
                "candles are different markets and cannot be merged. Write to a new "
                "file, or delete the old one first."
            )
    elif dest.exists() and merge:
        # A pre-existing file with no sidecar. A filename that names a market is the
        # only evidence available, so use it rather than assuming spot.
        guessed = _market_from_name(dest.name)
        if guessed and guessed != client.market:
            raise DownloadError(
                f"{dest.name} looks like {guessed} data, but this download is "
                f"{client.market}. Spot and futures candles cannot be merged. Pass the "
                f"matching market, or write to a new file."
            )

    existing = pd.DataFrame()
    if merge and dest.exists():
        from .data_loader import load_ohlcv  # local import: keeps module import cheap

        if cfg is None:
            from .config import load_config

            cfg = load_config()
        existing, _ = load_ohlcv(dest, cfg)

    if len(existing):
        last = existing.index[-1]
        if lookback_days:
            start = last - pd.Timedelta(days=int(lookback_days))
        else:
            start = last + pd.Timedelta(milliseconds=interval_to_millis(client.interval))
    else:
        if all_history:
            # The exchange clamps this to the symbol's first candle, so asking from
            # before any listing means "everything you have".
            start = pd.Timestamp(ALL_HISTORY_START, tz="UTC")
        else:
            start = _default_start(client)
            if initial_days:
                # A first-time download should honour the requested window, not silently
                # pull seven years.
                start = max(start, client._now() - pd.Timedelta(days=int(initial_days)))

    # When the file already reaches the last complete bar there is nothing to ask
    # for, and `fetch` rightly rejects an empty range. Report it instead of erroring,
    # because "already current" is the common case for a daily refresh.
    horizon = client._now()
    if drop_incomplete:
        horizon = horizon - pd.Timedelta(milliseconds=interval_to_millis(client.interval))
    if start > horizon:
        result.first, result.last = existing.index[0], existing.index[-1]
        result.rows_written = 0
        return result

    fetched, frame = client.fetch(
        start, limit=limit, drop_incomplete=drop_incomplete, progress=progress
    )
    result.requests_made = client.requests_made
    result.dropped_incomplete = fetched.dropped_incomplete

    if frame.empty:
        # Nothing new. Report the existing span so the UI can say "already current".
        if len(existing):
            result.first, result.last = existing.index[0], existing.index[-1]
            result.rows_written = 0
        result.warnings.extend(fetched.warnings)
        return result

    merged, replaced = _merge_tail(existing, frame)
    result.duplicates_removed = replaced

    save_frame(merged, dest, client=client)
    result.rows_written = len(merged) - len(existing) if len(existing) else len(merged)
    result.first, result.last = merged.index[0], merged.index[-1]
    result.warnings.extend(fetched.warnings)
    return result


def _default_start(client: BinanceKlinesClient) -> pd.Timestamp:
    """Where to begin when there is no local file.

    Seven years back is a deliberate default: the features need a warm-up, and the
    walk-forward validator needs a long sample, so a short default would silently
    produce an unusable file.
    """
    return client._now() - pd.Timedelta(days=7 * 365)


def _write(frame: pd.DataFrame, destination: Path) -> None:
    """Persist to CSV or parquet based on the suffix, creating parent dirs.

    The timestamp is written as a real column in both formats. Parquet would otherwise
    keep the ``DatetimeIndex`` as the index, and the loader's column sniffing then has
    no timestamp to find.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    suffix = destination.suffix.lower()
    if suffix in (".parquet", ".pq"):
        out = frame.reset_index()
        # attrs are dropped because they are not guaranteed JSON-serialisable and the
        # file on disk does not need the load report.
        out = out.copy()
        out.columns = [str(c) for c in out.columns]
        if out.columns[0] != "timestamp" and isinstance(frame.index, pd.DatetimeIndex):
            out = out.rename(columns={out.columns[0]: "timestamp"})
        out.to_parquet(destination, index=False)
    elif suffix in (".csv", ".txt", ""):
        frame.to_csv(destination, index_label="timestamp")
    else:
        raise ValueError(
            f"Unsupported destination {destination.suffix!r}; use .csv or .parquet"
        )


def _market_from_name(name: str) -> Optional[str]:
    """Guess the market from a filename, for files written before sidecars existed."""
    lowered = name.lower()
    if "futures" in lowered or "perp" in lowered or lowered.startswith("f_"):
        return "futures"
    if "spot" in lowered:
        return "spot"
    return None


def _provenance_path(destination: Path) -> Path:
    return destination.with_suffix(destination.suffix + ".meta.json")


def _write_provenance(destination: Path, payload: Dict[str, Any]) -> None:
    """Record where the candles came from, next to the data.

    This is the only thing standing between a silent spot/futures splice and a
    corrupt series, so it is written on every successful download.
    """
    _provenance_path(destination).write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )


def _read_provenance(destination: Path) -> Optional[Dict[str, Any]]:
    path = _provenance_path(destination)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None
