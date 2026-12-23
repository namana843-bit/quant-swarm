"""Walk-forward check of the composite, on the same data the agents saw.

At each rebalance the desk only uses bars up to that date, ranks the universe by
the aggregate score, buys the top N equal-weight, and measures the next period's
return against a benchmark. It is a sanity check, not a track record: the
universe is today's liquid names, so it is survivorship-biased.
"""
from __future__ import annotations

from typing import Dict, List

from quant import indicators as ind
from quant.agents import SPECS
from quant.data import MarketData, Series, slice_upto
from quant.supervisor import decide


def run_walk_forward(data: Dict[str, Series], market: Series, periods: int = 10,
                     step: int = 21, top_n: int = 3, lookback: int = 252) -> dict:
    if not data or market.n < lookback + step * periods:
        return {"error": "not enough history for a walk-forward", "periods": []}
    last_index = market.n - 1
    results = []
    for k in range(periods, 0, -1):
        cut = last_index - step * k
        if cut < lookback:
            continue
        scores = []
        for ticker, series in data.items():
            if series.n <= cut:
                continue
            window = slice_upto(series, cut)
            from quant.agents import Context
            signals = [spec.run(Context(series=window, market=slice_upto(market, cut), peer={}))
                       for spec in SPECS]
            signals = [s for s in signals if s is not None]
            if signals:
                scores.append((ticker, decide(signals).score))
        scores.sort(key=lambda kv: -kv[1])
        picks = [ticker for ticker, _ in scores[:top_n]]
        if not picks:
            continue
        forward = []
        for ticker in picks:
            series = data[ticker]
            if series.n > cut + step:
                forward.append(series.closes[cut + step] / series.closes[cut] - 1)
        bench = market.closes[min(cut + step, market.n - 1)] / market.closes[cut] - 1
        if forward:
            results.append({"date": market.dates[cut], "picks": picks,
                            "return": ind.mean(forward), "benchmark": bench,
                            "excess": ind.mean(forward) - bench})
    if not results:
        return {"error": "no completed periods", "periods": []}
    excess = [row["excess"] for row in results]
    return {
        "periods": results,
        "period_count": len(results),
        "hit_rate": round(sum(1 for x in excess if x > 0) / len(excess), 3),
        "mean_excess": round(ind.mean(excess), 4),
        "mean_return": round(ind.mean([row["return"] for row in results]), 4),
        "mean_benchmark": round(ind.mean([row["benchmark"] for row in results]), 4),
        "note": "walk-forward, survivorship-biased universe, no costs; a sanity check, not a track record",
    }
