"""Tests for :mod:`src.market_data`.

Every test here is offline. The HTTP session is a fake, so the suite never touches the
network and never depends on Binance being up or on what the market did today.

What is worth pinning down, and why:

- **The forming bar must never be written.** Binance's last kline is still moving. If
  it reaches disk, every downstream read sees a candle that never existed in that form.
- **Incremental means incremental.** Appending one bar to a seven-year file must not
  re-download the file. A test asserts the request count, not just the row count.
- **Paging must terminate.** A buggy cursor loops forever, which is the worst possible
  failure for a download that is already writing files.
- **Rate limits are honoured.** A throttle response must be retried, not surfaced as a
  crash, and the wait must come from ``Retry-After``.
"""

from __future__ import annotations

import json
import sys
import zipfile
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.market_data import (
    ALL_HISTORY_START,
    BinanceKlinesClient,
    BinanceVisionClient,
    DownloadError,
    DownloadResult,
    GeoBlockedError,
    render_request_url,
    amend_frame,
    find_gaps,
    interval_to_millis,
    klines_to_frame,
    update_local_file,
)

NOW = pd.Timestamp("2026-01-02 00:00:00", tz="UTC")


# ======================================================================================
# Fakes
# ======================================================================================
def make_kline(open_ms: int, *, close: float = 100.0) -> list:
    """One Binance kline row with only the fields the client reads."""
    return [
        open_ms,          # open_time
        str(close),       # open
        str(close + 1),   # high
        str(close - 1),   # low
        str(close),       # close
        "12.5",           # volume
        open_ms + 899_999,  # close_time
        "1.0",            # quote_volume
        42,               # n_trades
        "6.0",            # taker_buy_base
        "6.0",            # taker_buy_quote
        "0",              # ignore
    ]


class FakeResponse:
    def __init__(self, payload, status_code=200, headers=None, text=None, content=None):
        self._payload = payload
        self.status_code = status_code
        self.headers = headers or {}
        self.content = (
            content if content is not None
            else (payload if isinstance(payload, bytes) else b"")
        )
        if text is not None:
            self.text = text
        elif isinstance(payload, bytes):
            self.text = ""
        elif isinstance(payload, str):
            self.text = payload
        elif isinstance(payload, Exception):
            self.text = str(payload)
        else:
            self.text = json.dumps(payload)

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    """Serves klines from a dict, recording every call and its params."""

    def __init__(self, pages=None, *, error_sequence=None):
        self.pages = pages or {}
        self.calls = []
        self.urls = []
        self.request_headers = []
        self.error_sequence = list(error_sequence or [])

    def get(self, url, params=None, timeout=None, **kwargs):
        self.calls.append(dict(params or {}))
        self.urls.append(url)
        self.request_headers.append(dict(kwargs.get("headers") or {}))
        if self.error_sequence:
            nxt = self.error_sequence.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt
        start = int(params.get("startTime", 0))
        limit = int(params.get("limit", 1000))
        end = int(params.get("endTime", start))
        rows = self.pages.get("rows", [])
        window = [r for r in rows if start <= int(r[0]) <= end]
        return FakeResponse(window[:limit])


def make_client(session, **kwargs):
    kwargs.setdefault("sleep", lambda _s: None)
    kwargs.setdefault("min_interval_s", 0.0)
    kwargs.setdefault("now", lambda: NOW)
    return BinanceKlinesClient(session=session, **kwargs)


# ======================================================================================
# interval mapping
# ======================================================================================
def test_interval_maps_to_milliseconds():
    assert interval_to_millis("15m") == 900_000
    assert interval_to_millis("1h") == 3_600_000
    assert interval_to_millis("1d") == 86_400_000


def test_unknown_interval_is_rejected_with_the_supported_list():
    with pytest.raises(ValueError) as err:
        interval_to_millis("7m")
    assert "15m" in str(err.value)


# ======================================================================================
# klines_to_frame
# ======================================================================================
def test_rows_become_ohlcv_indexed_by_open_time():
    step = 900_000
    base = NOW.value // 1_000_000
    rows = [make_kline(base - 2 * step), make_kline(base - step)]
    frame, dropped = klines_to_frame(rows, interval="15m", now=NOW)
    assert list(frame.columns) == ["open", "high", "low", "close", "volume"]
    assert frame.index.name == "timestamp"
    assert frame.index.tz is not None
    assert dropped == 0
    assert len(frame) == 2
    # Indexed by the bar's open time, spaced by the interval.
    assert frame.index[-1] - frame.index[0] == pd.Timedelta(milliseconds=step)


def test_the_forming_bar_is_dropped_by_default():
    """The bar that opened at `now` has not closed yet, so it must not be written."""
    last_open = NOW.value // 1_000_000
    rows = [make_kline(last_open - 900_000), make_kline(last_open)]
    frame, dropped = klines_to_frame(rows, interval="15m", drop_incomplete=True, now=NOW)
    assert dropped == 1
    assert len(frame) == 1
    assert frame.index[-1] < NOW


def test_the_forming_bar_can_be_kept_when_explicitly_asked():
    last_open = NOW.value // 1_000_000
    rows = [make_kline(last_open - 900_000), make_kline(last_open)]
    frame, dropped = klines_to_frame(rows, interval="15m", drop_incomplete=False, now=NOW)
    assert dropped == 0
    assert len(frame) == 2


def test_duplicate_timestamps_collapse_to_the_last_value():
    last_open = NOW.value // 1_000_000 - 900_000
    rows = [make_kline(last_open, close=100.0), make_kline(last_open, close=111.0)]
    frame, _ = klines_to_frame(rows, interval="15m", now=NOW)
    assert len(frame) == 1
    assert frame["close"].iloc[0] == 111.0


def test_empty_input_yields_an_empty_frame_not_an_error():
    frame, dropped = klines_to_frame([], interval="15m", now=NOW)
    assert frame.empty
    assert dropped == 0
    assert list(frame.columns) == ["open", "high", "low", "close", "volume"]


def test_rows_with_unparseable_numbers_are_dropped():
    step = 900_000
    base = NOW.value // 1_000_000
    good = make_kline(base - 2 * step)
    bad = make_kline(base - step)
    bad[1] = "not-a-number"
    frame, _ = klines_to_frame([good, bad], interval="15m", now=NOW)
    assert len(frame) == 1


# ======================================================================================
# gap detection
# ======================================================================================
def test_a_missing_period_is_reported_as_a_gap():
    step = 900_000
    base = NOW.value // 1_000_000
    index = pd.DatetimeIndex(
        [pd.Timestamp(base, unit="ms", tz="UTC"),
         pd.Timestamp(base + 2 * step, unit="ms", tz="UTC")],
        name="timestamp",
    )
    gaps = find_gaps(index, "15m")
    assert len(gaps) == 1
    assert gaps[0] == pd.Timestamp(base + step, unit="ms", tz="UTC")


def test_a_contiguous_index_has_no_gaps():
    step = 900_000
    base = NOW.value // 1_000_000
    index = pd.DatetimeIndex(
        [pd.Timestamp(base + i * step, unit="ms", tz="UTC") for i in range(5)],
        name="timestamp",
    )
    assert len(find_gaps(index, "15m")) == 0


# ======================================================================================
# fetch + paging
# ======================================================================================
def test_fetch_pages_forward_until_exhausted():
    step = 900_000
    base = NOW.value // 1_000_000
    # 5 complete bars ending one step before NOW.
    rows = [make_kline(base - (6 - i) * step) for i in range(5)]
    session = FakeSession({"rows": rows})
    client = make_client(session)

    result, frame = client.fetch(NOW - pd.Timedelta(hours=2), NOW, limit=2)  # force paging

    assert result.rows_fetched == 5
    assert len(frame) == 5
    assert len(session.calls) >= 3, "limit=2 over 5 rows must page"


def test_fetch_passes_a_bounded_start_and_end():
    rows = [make_kline(NOW.value // 1_000_000 - 900_000)]
    session = FakeSession({"rows": rows})
    client = make_client(session)
    client.fetch(NOW - pd.Timedelta(days=1), NOW)
    call = session.calls[0]
    assert call["symbol"] == "BTCUSDT"
    assert call["interval"] == "15m"
    assert call["startTime"] < call["endTime"]


def test_fetch_rejects_an_end_before_start():
    client = make_client(FakeSession())
    with pytest.raises(ValueError):
        client.fetch(NOW, NOW - pd.Timedelta(hours=1))


def test_fetch_on_empty_exchange_response_reports_no_bars():
    session = FakeSession({"rows": []})
    client = make_client(session)
    result, frame = client.fetch(NOW - pd.Timedelta(hours=1), NOW)
    assert frame.empty
    assert result.rows_fetched == 0
    assert any("no bars" in w for w in result.warnings)


def test_request_count_is_tracked():
    rows = [make_kline(NOW.value // 1_000_000 - 900_000)]
    session = FakeSession({"rows": rows})
    client = make_client(session)
    client.fetch(NOW - pd.Timedelta(hours=1), NOW)
    assert client.requests_made == len(session.calls) == 1


# ======================================================================================
# error handling / rate limits
# ======================================================================================
def test_http_400_raises_a_clear_error_naming_the_symbol():
    session = FakeSession(error_sequence=[FakeResponse({}, status_code=400)])
    client = make_client(session)
    with pytest.raises(DownloadError) as err:
        client.fetch(NOW - pd.Timedelta(hours=1), NOW)
    assert "BTCUSDT" in str(err.value)


def test_http_451_explains_that_a_proxy_is_needed():
    session = FakeSession(
        error_sequence=[FakeResponse(
            {"msg": "Service unavailable from a restricted location"}, status_code=451
        )]
    )
    client = make_client(session, market="futures", max_retries=3)
    with pytest.raises(GeoBlockedError, match="proxy URL template"):
        client.fetch(NOW - pd.Timedelta(hours=1), NOW)
    assert client.requests_made == 1, "a geo block must not be retried"


def test_proxy_template_sends_complete_encoded_target_url():
    rows = [make_kline(NOW.value // 1_000_000)]
    session = FakeSession(error_sequence=[FakeResponse(rows)])
    client = make_client(
        session,
        market="futures",
        url_template="https://proxy.test/raw?url={urlencoded}",
        max_retries=1,
    )
    result, frame = client.fetch(NOW - pd.Timedelta(minutes=15), NOW, drop_incomplete=False)

    assert len(frame) == 1
    assert session.calls[0] == {}, "query params must be embedded in the proxied URL"
    assert session.urls[0].startswith("https://proxy.test/raw?url=")
    assert session.request_headers[0].get("Origin") == "http://localhost"
    decoded = unquote(session.urls[0].split("url=", 1)[1])
    assert decoded.startswith("https://fapi.binance.com/fapi/v1/klines?")
    assert "symbol=BTCUSDT" in decoded


def test_proxy_template_must_contain_a_placeholder():
    with pytest.raises(DownloadError, match="urlencoded"):
        render_request_url("https://proxy.test/no-placeholder", "https://fapi.binance.com/x")


def test_rate_limit_is_retried_and_honours_retry_after():
    rows = [make_kline(NOW.value // 1_000_000 - 900_000)]
    waits = []
    session = FakeSession(
        error_sequence=[
            FakeResponse({}, status_code=429, headers={"Retry-After": "2.5"}),
            FakeResponse(rows),
        ]
    )
    client = make_client(session, sleep=waits.append, max_retries=3)
    result, frame = client.fetch(NOW - pd.Timedelta(hours=1), NOW)

    assert 2.5 in waits, "must back off for the interval the server asked for"
    assert result.rows_fetched == 1


def test_throttling_until_retries_are_exhausted_raises():
    session = FakeSession(error_sequence=[FakeResponse({}, status_code=429)] * 5)
    client = make_client(session, max_retries=2)
    with pytest.raises(DownloadError):
        client.fetch(NOW - pd.Timedelta(hours=1), NOW)


def test_network_exception_is_retried_then_raises():
    session = FakeSession(error_sequence=[requests.ConnectionError("boom")] * 5)
    client = make_client(session, max_retries=2)
    with pytest.raises(DownloadError):
        client.fetch(NOW - pd.Timedelta(hours=1), NOW)


def test_malformed_json_is_retried_then_raises():
    session = FakeSession(
        error_sequence=[FakeResponse(ValueError("not json"))] * 5
    )
    client = make_client(session, max_retries=2)
    with pytest.raises(DownloadError):
        client.fetch(NOW - pd.Timedelta(hours=1), NOW)


def test_a_non_list_payload_is_rejected():
    session = FakeSession(error_sequence=[FakeResponse({"error": "nope"})])
    client = make_client(session, max_retries=1)
    with pytest.raises(DownloadError):
        client.fetch(NOW - pd.Timedelta(hours=1), NOW)


# ======================================================================================
# update_local_file
# ======================================================================================
def _write_seed_file(path: Path, n: int, *, interval="15m",
                     end_offset_steps: int = 2) -> pd.Timestamp:
    """Write a small on-disk series and return its last timestamp.

    ``end_offset_steps`` places the final bar that many intervals *before* NOW, so a
    test can leave room for bars that are still complete (offset >= 2) or not.
    """
    step = interval_to_millis(interval)
    base = NOW.value // 1_000_000
    idx = [pd.Timestamp(base - (end_offset_steps + (n - 1 - i)) * step, unit="ms", tz="UTC")
           for i in range(n)]
    frame = pd.DataFrame(
        {"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 10.0}, index=idx
    )
    frame.index.name = "timestamp"
    frame.to_csv(path, index_label="timestamp")
    return idx[-1]


def test_update_appends_only_the_missing_bars(tmp_path):
    dest = tmp_path / "ohlcv.csv"
    step = 900_000
    # Leave three intervals of headroom so both new bars are fully elapsed; a bar
    # opening at NOW is still forming and would (correctly) never be written.
    last = _write_seed_file(dest, 5, end_offset_steps=3)

    # Two new *complete* bars after the stored range. A bar opening at NOW would be
    # dropped as still-forming, leaving nothing to append.
    new_rows = [make_kline(int(last.value // 1_000_000) + step * (i + 1)) for i in range(2)]
    session = FakeSession({"rows": new_rows})
    client = make_client(session)

    result = update_local_file(client, dest)

    assert dest.exists()
    out = pd.read_csv(dest, index_col="timestamp")
    assert len(out) == 7
    assert result.rows_written == 2
    # Incremental: it must not re-request the history already on disk.
    assert session.calls[0]["startTime"] == int(last.value // 1_000_000) + step


def test_update_is_a_no_op_when_already_current(tmp_path):
    dest = tmp_path / "ohlcv.csv"
    # Seed the file right up to the last complete bar, so there is nothing to ask for.
    _write_seed_file(dest, 5)
    session = FakeSession({"rows": []})
    client = make_client(session)

    result = update_local_file(client, dest)

    assert result.rows_written == 0
    assert "up to date" in result.summary()
    assert len(pd.read_csv(dest, index_col="timestamp")) == 5


def test_update_lookback_refetches_a_recent_overlap(tmp_path):
    dest = tmp_path / "ohlcv.csv"
    last = _write_seed_file(dest, 5)
    session = FakeSession({"rows": []})
    client = make_client(session)

    update_local_file(client, dest, lookback_days=2)

    requested = session.calls[0]["startTime"]
    assert requested < last.value // 1_000_000, "lookback must rewind behind the last bar"


def test_update_merges_without_creating_duplicate_timestamps(tmp_path):
    dest = tmp_path / "ohlcv.csv"
    last = _write_seed_file(dest, 5)
    # The exchange re-sends the final stored bar, as it would after a partial write.
    dup = make_kline(int(last.value // 1_000_000))
    session = FakeSession({"rows": [dup]})
    client = make_client(session)

    result = update_local_file(client, dest, lookback_days=1)

    out = pd.read_csv(dest, index_col="timestamp")
    assert not out.index.duplicated().any()
    assert result.duplicates_removed >= 1


def test_update_writes_parquet(tmp_path):
    dest = tmp_path / "ohlcv.parquet"
    step = 900_000
    base = NOW.value // 1_000_000
    rows = [make_kline(base - step * (i + 1)) for i in range(3)]
    session = FakeSession({"rows": rows})
    client = make_client(session)

    result = update_local_file(client, dest)

    assert dest.exists()
    out = pd.read_parquet(dest)
    assert len(out) == 3
    assert result.rows_written == 3


def test_written_parquet_round_trips_through_the_loader(tmp_path):
    """The timestamp must survive as a column.

    A parquet that keeps the DatetimeIndex as the index has no timestamp column, and
    the loader's sniffing fallback then renames the first numeric column -- `open` --
    to "timestamp", which corrupts the data with a confusing missing-column error.
    """
    from src.config import load_config
    from src.data_loader import load_ohlcv

    dest = tmp_path / "ohlcv.parquet"
    step = 900_000
    base = NOW.value // 1_000_000
    rows = [make_kline(base - step * (i + 1)) for i in range(3)]
    session = FakeSession({"rows": rows})
    update_local_file(make_client(session), dest)

    raw = pd.read_parquet(dest)
    assert "timestamp" in raw.columns
    assert list(raw.columns)[0] == "timestamp"

    frame, _ = load_ohlcv(dest, load_config())
    assert list(frame.columns) == ["open", "high", "low", "close", "volume"]
    assert len(frame) == 3
    assert frame.index.name == "timestamp"


def test_loader_handles_a_datetime_index_file(tmp_path):
    """Direct regression guard for the DatetimeIndex sniffing bug."""
    from src.config import load_config
    from src.data_loader import load_ohlcv

    dest = tmp_path / "indexed.parquet"
    step = 900_000
    base = NOW.value // 1_000_000
    index = pd.DatetimeIndex(
        [pd.Timestamp(base - step * (i + 1), unit="ms", tz="UTC") for i in range(3)],
        name="timestamp",
    )
    pd.DataFrame(
        {"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 3.0}, index=index
    ).to_parquet(dest)

    frame, _ = load_ohlcv(dest, load_config())
    assert "open" in frame.columns, "the open price must not be renamed to timestamp"
    assert frame.index.name == "timestamp"


def test_parquet_write_survives_the_attrs_bug(tmp_path):
    """Regression guard: the loader used to attach a dataclass to ``df.attrs``,
    which made every ``to_parquet`` call fail."""
    from src.config import load_config
    from src.data_loader import load_ohlcv

    src_csv = tmp_path / "seed.csv"
    _write_seed_file(src_csv, 3)
    frame, _ = load_ohlcv(src_csv, load_config())
    target = tmp_path / "out.parquet"
    frame.copy().to_parquet(target)  # must not raise
    assert target.exists()


def test_unsupported_extension_is_rejected(tmp_path):
    dest = tmp_path / "ohlcv.json"
    session = FakeSession({"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]})
    client = make_client(session)
    with pytest.raises(ValueError):
        update_local_file(client, dest)


def test_create_parents_for_a_nested_destination(tmp_path):
    dest = tmp_path / "a" / "b" / "ohlcv.csv"
    session = FakeSession({"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]})
    client = make_client(session)
    update_local_file(client, dest)
    assert dest.exists()


def test_merge_false_overwrites_rather_than_appending(tmp_path):
    dest = tmp_path / "ohlcv.csv"
    _write_seed_file(dest, 5)
    session = FakeSession({"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]})
    client = make_client(session)

    update_local_file(client, dest, merge=False)

    out = pd.read_csv(dest, index_col="timestamp")
    assert len(out) == 1


# ======================================================================================
# market selection: spot and futures must never be merged together
# ======================================================================================
def test_spot_uses_the_spot_endpoint():
    session = FakeSession({"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]})
    client = make_client(session, symbol="BTCUSDT", interval="15m", market="spot")
    client.fetch(NOW - pd.Timedelta(days=1))

    assert session.urls[0] == "https://api.binance.com/api/v3/klines"


def test_futures_uses_the_fapi_endpoint():
    session = FakeSession({"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]})
    client = make_client(session, symbol="BTCUSDT", interval="15m", market="futures")
    client.fetch(NOW - pd.Timedelta(days=1))

    assert session.urls[0] == "https://fapi.binance.com/fapi/v1/klines"


def test_unknown_market_is_rejected():
    with pytest.raises(ValueError, match="Unknown market"):
        BinanceKlinesClient(market="options")


def test_spot_candles_are_refused_for_a_futures_file(tmp_path):
    """The exact corruption that already happened once must now be impossible."""
    dest = tmp_path / "live.parquet"
    rows = {"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]}
    update_local_file(make_client(FakeSession(rows), market="futures"), dest, initial_days=1)

    with pytest.raises(DownloadError, match="cannot be merged"):
        update_local_file(make_client(FakeSession(rows), market="spot"), dest, initial_days=1)


def test_market_is_inferred_from_a_filename_when_no_sidecar_exists(tmp_path):
    dest = tmp_path / "BTCUSDT_binance-futures_15m.parquet"
    _write_seed_file(dest, 5)

    rows = {"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]}
    with pytest.raises(DownloadError, match="futures"):
        update_local_file(make_client(FakeSession(rows), market="spot"), dest, lookback_days=1)


def test_matching_market_against_a_futures_named_file_is_allowed(tmp_path):
    dest = tmp_path / "BTCUSDT_binance-futures_15m.csv"
    _write_seed_file(dest, 5)
    rows = {"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]}

    result = update_local_file(
        make_client(FakeSession(rows), market="futures"), dest, lookback_days=1
    )

    assert result.market == "futures"


def test_symbol_or_interval_change_is_refused(tmp_path):
    dest = tmp_path / "ohlcv.csv"
    rows = {"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]}
    update_local_file(make_client(FakeSession(rows)), dest, initial_days=1)

    with pytest.raises(DownloadError, match="cannot be merged"):
        update_local_file(
            make_client(FakeSession(rows), symbol="ETHUSDT"), dest, initial_days=1
        )

    with pytest.raises(DownloadError, match="cannot be merged"):
        update_local_file(
            make_client(FakeSession(rows), interval="1h"), dest, initial_days=1
        )


def test_provenance_sidecar_records_the_source(tmp_path):
    dest = tmp_path / "ohlcv.parquet"
    rows = {"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]}
    update_local_file(make_client(FakeSession(rows), market="futures"), dest, initial_days=1)

    meta = dest.with_suffix(dest.suffix + ".meta.json")
    assert meta.exists()
    payload = json.loads(meta.read_text(encoding="utf-8"))
    assert payload["market"] == "futures"
    assert payload["symbol"] == "BTCUSDT"
    assert payload["interval"] == "15m"
    assert payload["source"].endswith("/fapi/v1/klines")
    assert payload["rows"] > 0


def test_unrelated_filename_accepts_either_market(tmp_path):
    """Without a sidecar or a hint, do not invent a restriction."""
    dest = tmp_path / "ohlcv.csv"
    _write_seed_file(dest, 5)
    session = FakeSession({"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]})

    result = update_local_file(make_client(session, market="futures"), dest, lookback_days=1)

    assert result.rows_written > 0


def test_summary_names_the_market():
    result = DownloadResult(symbol="BTCUSDT", interval="15m", market="futures",
                            rows_written=10, requests_made=1,
                            first=pd.Timestamp("2026-01-01", tz="UTC"),
                            last=pd.Timestamp("2026-01-02", tz="UTC"))
    assert "futures" in result.summary()


# ======================================================================================
# Binance Vision archive fallback (no REST API, no proxy)
# ======================================================================================
def _vision_archive(rows) -> bytes:
    """Build the zipped CSV shape published by data.binance.vision."""
    frame = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "n_trades", "taker_buy_base", "taker_buy_quote", "ignore",
    ])
    frame = frame.rename(columns={
        "n_trades": "count",
        "taker_buy_base": "taker_buy_volume",
        "taker_buy_quote": "taker_buy_quote_volume",
    })
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("klines.csv", frame.to_csv(index=False).encode("utf-8"))
    return buffer.getvalue()


class VisionSession:
    """Serves zipped archives keyed by URL fragment."""

    def __init__(self, archives):
        self.archives = archives
        self.urls = []

    def get(self, url, timeout=None, **kwargs):
        self.urls.append(url)
        content = next(
            (payload for fragment, payload in self.archives.items() if fragment in url),
            None,
        )
        if content is None:
            return FakeResponse(b"", status_code=404, content=b"")
        return FakeResponse(content, content=content)


def make_vision_client(session, **kwargs):
    kwargs.setdefault("sleep", lambda _s: None)
    kwargs.setdefault("min_interval_s", 0.0)
    kwargs.setdefault("now", lambda: NOW)
    return BinanceVisionClient(session=session, **kwargs)


def test_vision_uses_monthly_archive_for_completed_months():
    rows = [make_kline(pd.Timestamp("2026-01-01", tz="UTC").value // 1_000_000)]
    session = VisionSession({"2026-01.zip": _vision_archive(rows)})
    client = make_vision_client(
        session, now=lambda: pd.Timestamp("2026-02-01", tz="UTC")
    )

    result, frame = client.fetch("2026-01-01", "2026-01-02", drop_incomplete=False)

    assert len(frame) == 1
    assert "/monthly/klines/BTCUSDT/15m/" in session.urls[0]
    assert result.requests_made == 1


def test_vision_uses_daily_archives_for_the_current_month():
    rows = [make_kline(pd.Timestamp("2026-01-01", tz="UTC").value // 1_000_000)]
    session = VisionSession({"2026-01-01.zip": _vision_archive(rows)})
    client = make_vision_client(session)

    result, frame = client.fetch("2026-01-01", "2026-01-02", drop_incomplete=False)

    assert len(frame) == 1
    assert "/daily/klines/BTCUSDT/15m/" in session.urls[0]
    assert result.requests_made >= 1


def test_vision_skips_unpublished_archives_with_a_warning():
    client = make_vision_client(VisionSession({}))

    result, frame = client.fetch("2026-01-01", "2026-01-02", drop_incomplete=False)

    assert frame.empty
    assert any("not published" in warning for warning in result.warnings)


def test_vision_client_can_update_a_file_without_any_proxy(tmp_path):
    dest = tmp_path / "vision.parquet"
    rows = [make_kline(pd.Timestamp("2026-01-01", tz="UTC").value // 1_000_000)]
    session = VisionSession({"2026-01-01.zip": _vision_archive(rows)})
    client = make_vision_client(session)

    result = update_local_file(client, dest, initial_days=1)

    assert result.rows_written == 1
    meta = json.loads(dest.with_suffix(dest.suffix + ".meta.json").read_text(encoding="utf-8"))
    assert "data.binance.vision" in meta["source"]


# ======================================================================================
# all-history backfill
# ======================================================================================
def _first_requested_start(session) -> int:
    """The ``startTime`` the client actually asked the exchange for."""
    return int(session.calls[0]["startTime"])


def test_all_history_asks_for_a_time_before_any_listing(tmp_path):
    session = FakeSession({"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]})
    dest = tmp_path / "ohlcv.csv"

    update_local_file(make_client(session), dest, all_history=True)

    assert pd.Timestamp(_first_requested_start(session), unit="ms", tz="UTC") == \
        pd.Timestamp(ALL_HISTORY_START, tz="UTC")


def test_all_history_ignores_the_day_limit(tmp_path):
    """The explicit "all data" choice must not be silently capped by the day field."""
    session = FakeSession({"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]})
    dest = tmp_path / "ohlcv.csv"

    update_local_file(make_client(session), dest, all_history=True, initial_days=30)

    requested = pd.Timestamp(_first_requested_start(session), unit="ms", tz="UTC")
    assert (NOW - requested) > pd.Timedelta(days=30 * 30)


def test_custom_window_is_still_honoured(tmp_path):
    session = FakeSession({"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]})
    dest = tmp_path / "ohlcv.csv"

    update_local_file(make_client(session), dest, initial_days=45)

    requested = pd.Timestamp(_first_requested_start(session), unit="ms", tz="UTC")
    assert (NOW - requested) <= pd.Timedelta(days=45)
    assert (NOW - requested) > pd.Timedelta(days=40)


def test_all_history_does_not_affect_an_existing_file(tmp_path):
    """Re-running on an existing file still only appends the missing tail."""
    dest = tmp_path / "ohlcv.csv"
    _write_seed_file(dest, 5)
    session = FakeSession({"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]})

    result = update_local_file(make_client(session), dest, all_history=True)

    requested = pd.Timestamp(_first_requested_start(session), unit="ms", tz="UTC")
    assert requested > NOW - pd.Timedelta(days=2), "should resume, not refetch history"
    assert result.rows_written <= 2


def test_progress_reports_rows_and_a_total(tmp_path):
    session = FakeSession({"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]})
    seen = []

    update_local_file(
        make_client(session), tmp_path / "ohlcv.csv", initial_days=1,
        progress=lambda rows, cursor, total: seen.append((rows, total)),
    )

    assert seen, "progress callback was never invoked"
    rows, total = seen[-1]
    assert rows > 0
    assert total >= rows


def test_all_history_start_is_in_the_past():
    assert pd.Timestamp(ALL_HISTORY_START, tz="UTC") < pd.Timestamp("2017-01-01", tz="UTC")


# ======================================================================================
# amending an in-memory series (uploads and other non-file data)
# ======================================================================================
def _series(n: int, *, end_offset_steps: int = 3, interval: str = "15m") -> pd.DataFrame:
    """An in-memory OHLCV frame shaped like a loaded upload."""
    step = interval_to_millis(interval)
    base = NOW.value // 1_000_000
    idx = pd.DatetimeIndex(
        [pd.Timestamp(base - (end_offset_steps + (n - 1 - i)) * step, unit="ms", tz="UTC")
         for i in range(n)]
    )
    return pd.DataFrame(
        {
            "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0,
        },
        index=idx,
    )


def test_amend_appends_the_missing_tail():
    base = _series(5)
    tail = make_kline(NOW.value // 1_000_000 - 900_000, close=123.0)
    session = FakeSession({"rows": [tail]})

    result, merged = amend_frame(make_client(session), base, lookback_days=0)

    assert len(merged) == len(base) + 1
    assert merged.index[-1] == NOW - pd.Timedelta(minutes=15)
    assert merged["close"].iloc[-1] == 123.0
    assert result.rows_written == 1


def test_amend_overwrites_a_stored_bar_with_the_fresh_value():
    """The point of an overlap: a bar written while forming must be corrected."""
    base = _series(5)
    stale_time = int(base.index[-1].value // 1_000_000)
    corrected = make_kline(stale_time, close=999.0)
    session = FakeSession({"rows": [corrected, make_kline(stale_time + 900_000, close=1000.0)]})

    result, merged = amend_frame(make_client(session), base, lookback_days=1)

    assert merged["close"].loc[base.index[-1]] == 999.0, "stale bar was not replaced"
    assert result.rows_written == 1, "only the genuinely new bar should count as added"
    assert result.duplicates_removed == 1


def test_amend_does_not_mutate_the_callers_frame():
    base = _series(5)
    before = base.copy()
    session = FakeSession({"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]})

    amend_frame(make_client(session), base, lookback_days=0)

    pd.testing.assert_frame_equal(base, before)


def test_amend_reports_when_already_current():
    base = _series(3, end_offset_steps=1)
    # Last stored bar is one interval before the last complete bar, so nothing to add.
    result, merged = amend_frame(make_client(FakeSession()), base, lookback_days=0)

    assert result.rows_written == 0
    assert len(merged) == len(base)


def test_amend_preserves_the_original_start():
    base = _series(5)
    session = FakeSession({"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]})

    _, merged = amend_frame(make_client(session), base, lookback_days=1)

    assert merged.index[0] == base.index[0], "history before the overlap must survive"
    assert len(merged) > len(base)


def test_amend_requires_an_existing_series():
    with pytest.raises(ValueError, match="existing series"):
        amend_frame(make_client(FakeSession()), pd.DataFrame())


def test_amend_result_carries_the_market():
    base = _series(5)
    session = FakeSession({"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]})

    result, _ = amend_frame(make_client(session, market="futures"), base)

    assert result.market == "futures"


def test_amend_writes_nothing_to_disk(tmp_path):
    base = _series(5)
    session = FakeSession({"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]})
    before = set(p.name for p in tmp_path.iterdir())

    amend_frame(make_client(session), base)

    assert set(p.name for p in tmp_path.iterdir()) == before


def test_amend_result_is_writable_by_the_caller(tmp_path):
    """The UI hands the amended frame straight to the writer, so the shape must fit."""
    base = _series(5)
    session = FakeSession({"rows": [make_kline(NOW.value // 1_000_000 - 900_000)]})
    _, merged = amend_frame(make_client(session), base)

    from src.market_data import _write

    dest = tmp_path / "amended.parquet"
    _write(merged, dest)

    from src.data_loader import load_ohlcv

    reloaded, _ = load_ohlcv(dest, None)
    assert len(reloaded) == len(merged)
    assert reloaded.index[-1] == merged.index[-1]
