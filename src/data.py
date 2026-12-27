from __future__ import annotations

import logging
import time

import pandas as pd
import yfinance as yf

LOG = logging.getLogger(__name__)


def _extract_ticker_frame(downloaded: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if downloaded is None or downloaded.empty:
        return pd.DataFrame()
    if isinstance(downloaded.columns, pd.MultiIndex):
        for level in range(downloaded.columns.nlevels):
            values = downloaded.columns.get_level_values(level)
            if ticker in values:
                frame = downloaded.xs(ticker, axis=1, level=level, drop_level=True)
                if isinstance(frame.columns, pd.MultiIndex):
                    frame.columns = frame.columns.get_level_values(-1)
                return frame
        return pd.DataFrame()
    return downloaded.copy()


def download_history(
    tickers: list[str],
    period: str = "2y",
    interval: str = "1d",
    batch_size: int = 35,
    attempts: int = 3,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    histories: dict[str, pd.DataFrame] = {}
    failures: dict[str, str] = {}

    for start in range(0, len(tickers), batch_size):
        batch = tickers[start : start + batch_size]
        downloaded = None
        for attempt in range(1, attempts + 1):
            try:
                downloaded = yf.download(
                    tickers=batch,
                    period=period,
                    interval=interval,
                    auto_adjust=True,
                    actions=False,
                    repair=False,
                    group_by="ticker",
                    threads=True,
                    progress=False,
                    multi_level_index=True,
                    timeout=30,
                )
                break
            except Exception as exc:
                LOG.warning("Download batch failed (%s/%s): %s", attempt, attempts, exc)
                if attempt == attempts:
                    for ticker in batch:
                        failures[ticker] = f"batch download failed: {exc}"
                else:
                    time.sleep(2 * attempt)

        if downloaded is None or downloaded.empty:
            for ticker in batch:
                failures.setdefault(ticker, "Yahoo returned an empty batch")
            continue

        for ticker in batch:
            frame = _extract_ticker_frame(downloaded, ticker)
            if frame.empty:
                failures[ticker] = "No history returned"
                continue
            needed = ["Open", "High", "Low", "Close", "Volume"]
            if not set(needed).issubset(frame.columns):
                failures[ticker] = f"Missing OHLCV columns: {list(frame.columns)}"
                continue
            frame = frame[needed].copy()
            frame.index = pd.to_datetime(frame.index)
            if frame.index.tz is not None:
                frame.index = frame.index.tz_localize(None)
            frame = frame.dropna(subset=needed).sort_index()
            frame = frame[~frame.index.duplicated(keep="last")]
            if frame.empty:
                failures[ticker] = "History contained no valid OHLCV bars"
            else:
                histories[ticker] = frame

    return histories, failures


def download_benchmark(symbol: str, period: str = "2y", attempts: int = 3) -> pd.DataFrame:
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            df = yf.Ticker(symbol).history(
                period=period, interval="1d", auto_adjust=True, actions=False, repair=False
            )
            if not df.empty and "Close" in df:
                df.index = pd.to_datetime(df.index)
                if df.index.tz is not None:
                    df.index = df.index.tz_localize(None)
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().sort_index()
                return df[~df.index.duplicated(keep="last")]
            last_exc = RuntimeError(f"Empty benchmark response for {symbol}")
        except Exception as exc:
            last_exc = exc
        LOG.warning("Benchmark download failed (%s/%s): %s", attempt, attempts, last_exc)
        if attempt < attempts:
            time.sleep(2 * attempt)
    raise RuntimeError(f"Benchmark history unavailable for {symbol}: {last_exc}")


def fetch_earnings_guard(
    symbols: list[str],
    reference_date: str | None = None,
    blackout_days: int = 3,
) -> dict[str, dict[str, Any]]:
    """Lightweight, fail-safe upcoming earnings & ex-dividend guard via yfinance.

    Only called on top/shortlist candidates so full-universe scans stay fast.
    """
    from datetime import date as _date

    ref = _date.fromisoformat(reference_date[:10]) if reference_date else _date.today()
    out: dict[str, dict[str, Any]] = {}
    for sym in symbols:
        info_row: dict[str, Any] = {
            "next_earnings_date": None,
            "days_to_earnings": None,
            "earnings_blackout": False,
        }
        try:
            cal = yf.Ticker(sym).calendar
            dates = []
            if isinstance(cal, dict):
                raw = cal.get("Earnings Date") or cal.get("earningsDate")
                if isinstance(raw, (list, tuple)):
                    dates.extend(raw)
                elif raw is not None:
                    dates.append(raw)
            elif hasattr(cal, "loc") and "Earnings Date" in getattr(cal, "index", []):
                raw_vals = cal.loc["Earnings Date"]
                dates.extend(list(raw_vals) if hasattr(raw_vals, "__iter__") else [raw_vals])

            parsed_dates = []
            for d in dates:
                if hasattr(d, "date"):
                    parsed_dates.append(d.date())
                elif isinstance(d, _date):
                    parsed_dates.append(d)
                else:
                    try:
                        parsed_dates.append(_date.fromisoformat(str(d)[:10]))
                    except Exception:
                        pass
            future = sorted(d for d in parsed_dates if d >= ref)
            if future:
                nxt = future[0]
                delta = (nxt - ref).days
                info_row["next_earnings_date"] = nxt.isoformat()
                info_row["days_to_earnings"] = int(delta)
                info_row["earnings_blackout"] = bool(0 <= delta <= int(blackout_days))
        except Exception:
            pass
        out[sym] = info_row
    return out
