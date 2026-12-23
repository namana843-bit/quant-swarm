"""The tool layer the reasoning agents call.

Five tools, all backed by free data (Yahoo chart API and the Hacker News Algolia
API), plus a tiny local backtester. Each call is executed, timed and logged, so
the run log can prove what an agent actually did rather than what it said.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Tuple

from quant import indicators as ind
from quant.data import MarketData, Series

MACRO_SERIES = {
    "us10y": "^TNX", "dollar": "DX-Y.NYB", "gold": "GC=F", "oil": "CL=F",
    "nifty": "^NSEI", "vix": "^VIX", "sp500": "^GSPC",
}
INDICATORS = ("rsi14", "sma50", "sma200", "vol60", "maxdd1y", "momentum6m", "atr14", "zscore20")


class ToolBox:
    def __init__(self, cache_dir: str = "runs/tool-cache", range_: str = "2y"):
        self.data = MarketData(cache_dir=cache_dir, range_=range_)
        self.range = range_

    # -- tools --------------------------------------------------------------
    def fetch_prices(self, ticker: str, range: str = "1y") -> Dict[str, Any]:
        market = MarketData(cache_dir=self.data.cache_dir, range_=range)
        series = market.load(ticker)
        if series is None:
            return {"ticker": ticker, "error": market.failures.get(ticker, "no data")}
        return {"ticker": ticker, "bars": series.n, "last_date": series.dates[-1],
                "last_close": round(series.last, 2), "first_close": round(series.closes[0], 2),
                "change": round(series.last / series.closes[0] - 1, 4)}

    def compute_indicator(self, name: str, ticker: str) -> Dict[str, Any]:
        if name not in INDICATORS:
            return {"error": f"unknown indicator {name}", "available": list(INDICATORS)}
        series = self.data.load(ticker)
        if series is None:
            return {"ticker": ticker, "error": self.data.failures.get(ticker, "no data")}
        closes, returns = series.closes, ind.rets(series.closes)
        values = {
            "rsi14": lambda: ind.rsi(closes, 14),
            "sma50": lambda: ind.sma(closes, 50),
            "sma200": lambda: ind.sma(closes, 200),
            "vol60": lambda: ind.ann_vol(returns, 60),
            "maxdd1y": lambda: ind.max_drawdown(closes[-252:]),
            "momentum6m": lambda: ind.pct_change(closes, 126),
            "atr14": lambda: ind.atr(series.highs, series.lows, closes, 14),
            "zscore20": lambda: ind.zscore(closes, 20),
        }[name]()
        return {"ticker": ticker, "indicator": name,
                "value": round(values, 4) if isinstance(values, float) else values}

    def get_news(self, ticker: str, limit: int = 4) -> Dict[str, Any]:
        query = ticker.replace(".NS", "").replace("-USD", "").replace("^", "")
        url = "https://hn.algolia.com/api/v1/search?" + urllib.parse.urlencode(
            {"query": query, "tags": "story", "hitsPerPage": str(limit)})
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "quant-swarm/1.0"})
            with urllib.request.urlopen(request, timeout=20) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            return {"ticker": ticker, "error": str(exc)[:120], "headlines": []}
        hits = [{"title": hit.get("title"), "points": hit.get("points"),
                 "comments": hit.get("num_comments"), "url": hit.get("url")}
                for hit in (payload.get("hits") or [])[:limit] if hit.get("title")]
        return {"ticker": ticker, "source": "hn-algolia", "headlines": hits}

    def get_macro_series(self, series_id: str) -> Dict[str, Any]:
        symbol = MACRO_SERIES.get(series_id, series_id)
        series = self.data.load(symbol)
        if series is None:
            return {"series_id": series_id, "error": self.data.failures.get(symbol, "no data")}
        return {"series_id": series_id, "symbol": symbol, "last": round(series.last, 3),
                "change_20d": round(ind.pct_change(series.closes, 20) or 0.0, 4),
                "change_60d": round(ind.pct_change(series.closes, 60) or 0.0, 4)}

    def run_backtest(self, strategy: str, ticker: str) -> Dict[str, Any]:
        series = self.data.load(ticker)
        if series is None:
            return {"ticker": ticker, "error": self.data.failures.get(ticker, "no data")}
        closes = series.closes
        if strategy not in ("momentum", "mean_reversion"):
            return {"error": f"unknown strategy {strategy}", "available": ["momentum", "mean_reversion"]}
        returns, position, trades = [], 0, 0
        for i in range(60, len(closes)):
            window = closes[: i + 1]
            if strategy == "momentum":
                signal = 1 if (ind.pct_change(window, 20) or 0) > 0 else -1
            else:
                z = ind.zscore(window, 20) or 0.0
                signal = -1 if z > 1 else (1 if z < -1 else 0)
            if signal != position:
                trades += 1
                position = signal
            if i + 1 < len(closes) and closes[i]:
                returns.append(position * (closes[i + 1] / closes[i] - 1))
        return {"strategy": strategy, "ticker": ticker, "trades": trades,
                "sharpe": round(ind.sharpe(returns), 3),
                "hit_rate": round(sum(1 for r in returns if r > 0) / max(len(returns), 1), 3),
                "bars": len(returns)}

    # -- execution ----------------------------------------------------------
    def call(self, agent_id: str, name: str, arguments: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        started = time.time()
        fn = getattr(self, name, None)
        if fn is None:
            result = {"error": f"unknown tool {name}"}
        else:
            try:
                result = fn(**arguments)
            except TypeError as exc:
                result = {"error": f"bad arguments: {exc}"}
            except Exception as exc:
                result = {"error": str(exc)[:160]}
        log = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "node": "tool",
               "agent_id": agent_id, "tool": name, "arguments": arguments,
               "ms": int((time.time() - started) * 1000), "ok": "error" not in result}
        return result, log


TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "fetch_prices",
        "description": "Daily OHLC prices for one ticker from the free Yahoo chart API.",
        "parameters": {"type": "object", "properties": {
            "ticker": {"type": "string", "description": "Yahoo symbol, e.g. AAPL or RELIANCE.NS"},
            "range": {"type": "string", "enum": ["6mo", "1y", "2y"], "description": "history window"}},
            "required": ["ticker"]}}},
    {"type": "function", "function": {
        "name": "compute_indicator",
        "description": "Compute one technical indicator for a ticker.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string", "enum": list(INDICATORS)},
            "ticker": {"type": "string"}}, "required": ["name", "ticker"]}}},
    {"type": "function", "function": {
        "name": "get_news",
        "description": "Recent headlines mentioning the ticker or company (Hacker News, free).",
        "parameters": {"type": "object", "properties": {
            "ticker": {"type": "string"},
            "limit": {"type": "integer", "description": "how many headlines, max 6"}},
            "required": ["ticker"]}}},
    {"type": "function", "function": {
        "name": "get_macro_series",
        "description": "Macro series: us10y, dollar, gold, oil, nifty, vix, sp500.",
        "parameters": {"type": "object", "properties": {
            "series_id": {"type": "string", "enum": list(MACRO_SERIES)}}, "required": ["series_id"]}}},
    {"type": "function", "function": {
        "name": "run_backtest",
        "description": "Quick backtest of one strategy on one ticker, returns Sharpe and hit rate.",
        "parameters": {"type": "object", "properties": {
            "strategy": {"type": "string", "enum": ["momentum", "mean_reversion"]},
            "ticker": {"type": "string"}}, "required": ["strategy", "ticker"]}}},
]
