"""Free market data: the Yahoo Finance chart endpoint, no key, no card.

One HTTP call per ticker, cached to disk for the run, so a re-run costs nothing.
The endpoint returns timestamps plus OHLCV arrays; gaps are dropped.
"""
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional

ENDPOINT = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
USER_AGENT = "Mozilla/5.0 (compatible; QuantSwarm/1.0)"


@dataclass
class Series:
    ticker: str
    dates: List[str] = field(default_factory=list)
    opens: List[float] = field(default_factory=list)
    highs: List[float] = field(default_factory=list)
    lows: List[float] = field(default_factory=list)
    closes: List[float] = field(default_factory=list)
    volumes: List[float] = field(default_factory=list)
    source: str = "yahoo-chart"
    fetched_at: str = ""

    @property
    def n(self) -> int:
        return len(self.closes)

    @property
    def last(self) -> float:
        return self.closes[-1] if self.closes else 0.0

    def to_dict(self) -> dict:
        return {"ticker": self.ticker, "bars": self.n, "first": self.dates[0] if self.dates else None,
                "last_date": self.dates[-1] if self.dates else None, "last_close": self.last,
                "source": self.source, "fetched_at": self.fetched_at}


class MarketData:
    def __init__(self, cache_dir: str = "runs/cache", range_: str = "2y", interval: str = "1d"):
        self.cache_dir = cache_dir
        self.range = range_
        self.interval = interval
        os.makedirs(cache_dir, exist_ok=True)
        self.failures: Dict[str, str] = {}

    def _cache_path(self, ticker: str) -> str:
        safe = ticker.replace("/", "_")
        return os.path.join(self.cache_dir, f"{safe}-{self.range}-{self.interval}.json")

    def load(self, ticker: str) -> Optional[Series]:
        path = self._cache_path(ticker)
        payload = None
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    payload = json.load(handle)
            except Exception:
                payload = None
        if payload is None:
            url = ENDPOINT.format(ticker=urllib.parse.quote(ticker)) + "?" + urllib.parse.urlencode(
                {"range": self.range, "interval": self.interval})
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    payload = json.loads(response.read().decode("utf-8"))
            except Exception as exc:
                self.failures[ticker] = str(exc)[:160]
                return None
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
        try:
            result = payload["chart"]["result"][0]
            stamps = result.get("timestamp") or []
            quote = (result.get("indicators", {}).get("quote") or [{}])[0]
            closes = quote.get("close") or []
        except (KeyError, IndexError, TypeError) as exc:
            self.failures[ticker] = f"bad payload: {exc}"
            return None
        series = Series(ticker=ticker, fetched_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        for index, stamp in enumerate(stamps):
            close = closes[index] if index < len(closes) else None
            if close is None:
                continue
            series.dates.append(time.strftime("%Y-%m-%d", time.gmtime(stamp)))
            series.closes.append(float(close))
            series.opens.append(float(quote.get("open", [close] * (index + 1))[index] or close))
            series.highs.append(float(quote.get("high", [close] * (index + 1))[index] or close))
            series.lows.append(float(quote.get("low", [close] * (index + 1))[index] or close))
            series.volumes.append(float(quote.get("volume", [0] * (index + 1))[index] or 0.0))
        return series if series.n > 60 else None

    def load_many(self, tickers: List[str]) -> Dict[str, Series]:
        out: Dict[str, Series] = {}
        for ticker in tickers:
            series = self.load(ticker)
            if series is not None:
                out[ticker] = series
        return out


def slice_upto(series: Series, index: int) -> Series:
    """A copy of the series cut at `index` (inclusive), for walk-forward tests."""
    return Series(ticker=series.ticker, dates=series.dates[: index + 1], opens=series.opens[: index + 1],
                  highs=series.highs[: index + 1], lows=series.lows[: index + 1],
                  closes=series.closes[: index + 1], volumes=series.volumes[: index + 1],
                  source=series.source, fetched_at=series.fetched_at)
