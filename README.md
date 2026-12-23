# quant-swarm

120 named quant agents across 20 categories, each with a different thesis, all
scoring the same universe of real tickers, feeding one allocator that returns a
single book.

No paid data, no API key, no card: prices come from Yahoo's public chart endpoint.

```
$ python -m quant run
120 agents x 26 tickers = 3119 signals in 28.4s
decisions: {'LONG': 6, 'NEUTRAL': 15, 'SHORT': 5}  book: 6 positions, gross 0.723
walk-forward: 10 periods, hit rate 50%, mean excess -0.24% vs SPY
```

## The roster: 120 agents, 20 categories

| category | agents | what they argue |
|---|---|---|
| momentum | 6 | 12-1, 6m, 3m, 1m, risk-adjusted momentum, 52-week high proximity |
| mean_reversion | 6 | 20d z-score, RSI-14, RSI-2, Bollinger stretch, 5-day reversal, gap fill |
| volatility | 6 | realised vol, vol expansion, ATR%, vol-of-vol, EWMA regime, downside deviation |
| options_proxy | 6 | IV term-structure proxy, skew proxy, gamma-squeeze proxy, vol carry, tail premium, vol mean reversion |
| stat_arb | 6 | beta-adjusted residual, correlation breakdown, cross-sectional z, peer-spread, dispersion, lead-lag |
| factor | 6 | value proxy, quality proxy, size proxy, low-vol, momentum blend, income proxy |
| risk | 6 | max drawdown, VaR95, CVaR95, ulcer index, beta, Sharpe |
| sizing | 6 | Kelly, 15% vol targeting, risk parity, drawdown governor, conviction scaling, liquidity cap |
| portfolio | 6 | inverse-vol weight, diversification, risk-budget fit, turnover penalty, correlation cluster, tail contribution |
| execution | 6 | ADV, slippage, gap risk, volume trend, range cost, stale-price check |
| event_driven | 6 | post-gap drift, event-window vol, momentum ignition, breakout, flow proxy, drawdown recovery |
| sentiment_proxy | 6 | OBV trend, volume-price divergence, dip-buying pressure, capitulation, news-shock, retail churn |
| macro_rates | 6 | rate sensitivity, dollar headwind, curve proxy, risk-on rotation, gold hedge, oil cost shock |
| crypto | 6 | BTC beta, cycle slope, weekend gaps, vol regime, stability, on-chain flow proxy |
| commodities | 6 | gold trend, oil momentum, carry proxy, inflation basket, supply-shock vol, real-asset diversifier |
| india_specific | 6 | NSE trend filter, FII flow proxy, rupee headwind, expiry pinning, midcap premium, domestic-demand proxy |
| backtest_validation | 6 | deflated Sharpe, out-of-sample split, parameter sensitivity, lookahead check, survivorship check, sample adequacy |
| data_quality | 6 | missing bars, zero-volume bars, outliers, split anomalies, price sanity, freshness |
| regime | 6 | trend, volatility, correlation, breadth, drawdown, liquidity regimes |
| supervisor | 6 | conviction aggregator, risk overlay, crowding, drawdown governor, liquidity gate, agreement bonus |

Agents marked `proxy` in `quant/agents.py` use a price-based stand-in for data
that is not free: implied vol, fundamentals, news sentiment, on-chain flows.
They say so in their rationale text, and `python -m quant agents --verbose`
prints the flag next to each one.

## Architecture

```
Yahoo chart API (free, no key)
        │
   quant/data.py        one cached series per ticker
        │
   quant/agents.py      120 agents, each a pure function over a Series
        │                returns (score -1..1, confidence 0..1, rationale)
   quant/supervisor.py  weighted aggregation -> Decision per ticker -> book
        │                data-quality agents gate the score, they do not vote
   quant/backtest.py    walk-forward: rank, buy top 3, measure next 21 days
        │
   runs/<id>/           report.json, signals.json, decisions.md, run.jsonl, cache/
```

- **Score** = Σ(category weight × confidence × agent score) / Σ(category weight × confidence),
  then multiplied by the mean data-quality score.
- **Action**: LONG above +0.12, SHORT below -0.12, otherwise NEUTRAL.
- **Book**: longs sized by score × inverse volatility, capped at 25% each, 80% gross.
- **Walk-forward**: at each rebalance only bars up to that date are used; the top
  three names are bought equal-weight and held 21 trading days.

## Re-run it

```bash
python -m quant agents --verbose     # the roster, with every thesis
python -m quant doctor               # checks three tickers against Yahoo
python -m quant run --universe default --out runs
```

Python 3.10+, standard library only. No pip install, no key, no card.

Optional flags: `--range 5y`, `--periods 20`, `--out <dir>`.

Outputs land in `runs/<timestamp>-default/`:

| file | what it holds |
|---|---|
| `decisions.md` | the book, the strongest signals, the walk-forward result |
| `report.json` | every agent, every decision, every category score, timings |
| `signals.json` | all 3,119 raw signals (agent, ticker, score, confidence, why) |
| `run.jsonl` | one line per event, including per-ticker scoring |
| `cache/` | the raw Yahoo payloads, so a re-run is instant and offline |

## What is real and what is not

Real: the prices, the 3,119 signals, the aggregation, the book and the
walk-forward. Every number in `decisions.md` was computed from the bars in
`cache/` on this run.

Not real, and stated as such in the code:

- **Proxies.** Implied vol, fundamentals, news sentiment and on-chain flow are
  not free. Those 40-odd agents use price-based stand-ins and are flagged.
- **No costs.** The walk-forward ignores commissions, slippage and taxes.
- **Survivorship.** The universe is today's liquid names, so the walk-forward is
  biased upward.
- **Sample.** Two years of daily bars is a short sample; `bt-06` says so in every
  decision it takes part in.

The walk-forward result on this run was **50% hit rate and -0.24% mean excess**
per 21-day period, which is the honest reading of a short, cost-free, biased
test: no demonstrated edge. It is a sanity check on the plumbing, not a strategy
to trade.

## Tests

```bash
python -m unittest discover -s tests -t .
```

Covers the indicator maths, agent contract (every agent returns a bounded score
and a rationale on synthetic data), the allocator, and a full offline run.
