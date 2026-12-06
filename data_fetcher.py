import datetime
import json
import math
import os
import ssl
import threading
import time
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from logger import get_logger

logger = get_logger("DataFetcher")

ET = ZoneInfo("America/New_York")
LIVE_CACHE_TTL_SECONDS = 15 * 60          # live daily-bar cache refresh
HISTORY_CACHE_TTL_SECONDS = 20 * 3600     # backtest history refresh
HISTORY_START = "2019-01-01"              # long history so out-of-sample tests are possible


def _ssl_context():
    ctx = ssl.create_default_context()
    try:
        import certifi
        ctx.load_verify_locations(cafile=certifi.where())
    except Exception:
        pass
    return ctx


def fetch_yahoo_chart_history(ticker, range_str="2y", start_dt=None, end_dt=None):
    """
    Fetches daily OHLCV history from the Yahoo Finance v8 Chart API.
    All of Open/High/Low/Close are scaled by the split/dividend adjustment factor
    (adjclose / close) so every price column is on the same adjusted basis.
    """
    safe_ticker = urllib.parse.quote(str(ticker))
    if start_dt is not None and end_dt is not None:
        p1 = int(pd.Timestamp(start_dt, tz="UTC").timestamp())
        p2 = int(pd.Timestamp(end_dt, tz="UTC").timestamp())
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{safe_ticker}?period1={p1}&period2={p2}&interval=1d&events=history"
    else:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{safe_ticker}?range={range_str}&interval=1d&events=history"

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=12.0, context=_ssl_context()) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    result_list = payload.get("chart", {}).get("result")
    if not result_list:
        return pd.DataFrame()
    res = result_list[0]
    timestamps = res.get("timestamp", [])
    if not timestamps:
        return pd.DataFrame()

    quote = res.get("indicators", {}).get("quote", [{}])[0]
    adj = res.get("indicators", {}).get("adjclose", [{}])
    adj_close = adj[0].get("adjclose") if adj else None

    df = pd.DataFrame(
        {
            "Open": quote.get("open", []),
            "High": quote.get("high", []),
            "Low": quote.get("low", []),
            "Close": quote.get("close", []),
            "Volume": quote.get("volume", []),
        },
        index=pd.DatetimeIndex(
            [datetime.datetime.fromtimestamp(ts, ET).date() for ts in timestamps], name="Date"
        ),
        dtype="float64",
    )
    if adj_close and len(adj_close) == len(df):
        adj_series = pd.Series(adj_close, index=df.index, dtype="float64")
        factor = (adj_series / df["Close"]).where(lambda s: np.isfinite(s) & (s > 0))
        for col in ("Open", "High", "Low", "Close"):
            df[col] = df[col] * factor
    df = df.dropna(subset=["Close"])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def _read_csv(path):
    df = pd.read_csv(path, index_col="Date")
    df.index = pd.to_datetime(df.index).normalize()
    df.index.name = "Date"
    return df[~df.index.duplicated(keep="last")].sort_index()


def now_et():
    return datetime.datetime.now(ET)


def last_completed_session_date(now=None):
    """Latest date whose regular session has closed (weekends handled; holidays are
    handled implicitly because no bar exists for them)."""
    n = now or now_et()
    d = n.date()
    if n.weekday() >= 5 or n.time() < datetime.time(16, 5):
        d = d - datetime.timedelta(days=1)
    while d.weekday() >= 5:
        d = d - datetime.timedelta(days=1)
    return d


def drop_incomplete_bar(df, now=None):
    """Removes a partial (in-progress) daily bar so decisions use completed bars only."""
    if df is None or df.empty:
        return df
    cutoff = pd.Timestamp(last_completed_session_date(now))
    return df[df.index <= cutoff]


class StatArbDataFetcher:
    """
    Daily-bar data source for the live bot. Decisions are made on COMPLETED daily bars
    (the same information set the backtester uses), refreshed at most every 15 minutes.
    """

    def __init__(self, cache_dir="market_data_cache"):
        if not os.path.isabs(cache_dir):
            cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), cache_dir)
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        self._lock = threading.Lock()
        self.history_cache = {}  # {ticker: {'df': DataFrame, 'ts': float}}
        self._vix_cache = {"value": None, "ts": 0.0}

    def get_historical_dataframe(self, ticker, lookback_days=180, force_refresh=False, completed_only=True):
        now_mono = time.monotonic()
        with self._lock:
            cached = self.history_cache.get(ticker)
        if not force_refresh and cached and (now_mono - cached["ts"]) < LIVE_CACHE_TTL_SECONDS:
            df = cached["df"]
        else:
            csv_path = os.path.join(self.cache_dir, f"{ticker}.csv")
            df = None
            fresh_disk = os.path.exists(csv_path) and (time.time() - os.path.getmtime(csv_path)) < LIVE_CACHE_TTL_SECONDS
            if not force_refresh and fresh_disk:
                try:
                    df = _read_csv(csv_path)
                except Exception:
                    df = None
            if df is None or df.empty:
                try:
                    df = fetch_yahoo_chart_history(ticker, range_str="2y")
                    if df is not None and not df.empty:
                        df.to_csv(csv_path)
                except Exception as e:
                    logger.warning(f"Yahoo download failed for {ticker}: {e}")
            if (df is None or df.empty) and os.path.exists(csv_path):
                age_h = (time.time() - os.path.getmtime(csv_path)) / 3600.0
                logger.warning(f"Using STALE cached bars for {ticker} ({age_h:.1f}h old)")
                df = _read_csv(csv_path)
            if df is None or df.empty:
                return pd.DataFrame()
            with self._lock:
                self.history_cache[ticker] = {"df": df, "ts": now_mono}
        if completed_only:
            df = drop_incomplete_bar(df)
        return df.tail(lookback_days).copy()

    def get_aligned_pair_series(self, ticker_a, ticker_b, lookback_bars=126):
        df_a = self.get_historical_dataframe(ticker_a, lookback_days=lookback_bars + 60)
        df_b = self.get_historical_dataframe(ticker_b, lookback_days=lookback_bars + 60)
        if df_a.empty or df_b.empty:
            return None, None, []
        joined = pd.DataFrame({"A": df_a["Close"], "B": df_b["Close"]}).dropna()
        if len(joined) < 35:
            return None, None, []
        joined = joined.tail(lookback_bars)
        return (
            joined["A"].to_numpy(dtype=np.float64).copy(),
            joined["B"].to_numpy(dtype=np.float64).copy(),
            list(joined.index),
        )

    def get_vix_level(self):
        """^VIX level (15-minute cache). Returns None if unavailable (never a made-up default)."""
        now_mono = time.monotonic()
        with self._lock:
            if self._vix_cache["value"] is not None and (now_mono - self._vix_cache["ts"]) < 900.0:
                return self._vix_cache["value"]
        try:
            vix_df = fetch_yahoo_chart_history("^VIX", range_str="5d")
            if vix_df is not None and not vix_df.empty:
                val = float(vix_df["Close"].iloc[-1])
                with self._lock:
                    self._vix_cache = {"value": val, "ts": now_mono}
                return val
        except Exception as e:
            logger.warning(f"Failed to fetch ^VIX: {e}")
        return self._vix_cache["value"]


def load_backtest_history(ticker, cache_dir, start=HISTORY_START, end=None):
    """
    Long adjusted daily OHLCV history for backtests, cached as {ticker}_daily_full.csv and
    refreshed when older than 20 hours. Returns a DataFrame or None.
    """
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{ticker}_daily_full.csv")
    if os.path.exists(path) and (time.time() - os.path.getmtime(path)) < HISTORY_CACHE_TTL_SECONDS:
        try:
            return _read_csv(path)
        except Exception:
            pass
    end_dt = pd.Timestamp(end) + pd.Timedelta(days=5) if end else pd.Timestamp.now() + pd.Timedelta(days=1)
    try:
        df = fetch_yahoo_chart_history(ticker, start_dt=start, end_dt=end_dt.strftime("%Y-%m-%d"))
        if df is not None and not df.empty:
            df.to_csv(path)
            return df
    except Exception as e:
        logger.warning(f"History download failed for {ticker}: {e}")
    if os.path.exists(path):
        logger.warning(f"Using stale history file for {ticker}")
        return _read_csv(path)
    return None
