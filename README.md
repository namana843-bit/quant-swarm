# quant-swarm

100 quant agents on LangGraph: each a distinct specialism, wired as a real graph
with a supervisor, an allocator, shared state, checkpointing, a tool layer the
reasoning agents call, and per-agent logging. Free data, free model, no key needed
for the prices.

```
$ python -m quant run
agents: 100 (10 used the model)
data:   26 tickers, 13476 bars
signals: 2600 in 50.3s
tool calls: 13 from 10 agents {'get_news': 2, 'compute_indicator': 3,
             'get_macro_series': 5, 'run_backtest': 2, 'fetch_prices': 1}
decisions: {'LONG': 6, 'NEUTRAL': 15, 'SHORT': 5}  book: 6 positions, gross 0.793
walk-forward: 8 periods, hit rate 38%, mean excess -0.98%
```

## The graph

```
START
  └─ load_data                    26 tickers from the Yahoo chart API, cached
      └─ dispatch (Send x 100)    one LangGraph branch per agent, same superstep
          └─ agent                each agent scores the whole universe
              └─ supervisor       weighted aggregation -> one decision per ticker
                  └─ risk_gate    drawdown and vol overlay cuts conviction
                      └─ allocator  score x inverse-vol sizing, 25% cap, 80% gross
                          └─ backtest   walk-forward, 8 rebalances of 21 days
                              └─ report
```

- **Shared state** (`quant/state.py`): one `SwarmState` typed dict. `signals`,
  `logs` and `model_calls` use an additive reducer so 100 parallel branches can
  write at once.
- **Checkpointing**: `MemorySaver` keyed by `thread_id`, so every superstep is
  recoverable; the CLI also writes the full state to `report.json`.
- **Per-agent logging**: each branch appends one log row (agent, category,
  tickers scored, whether it used the model, tool count, milliseconds). Tool
  calls get their own rows (agent, tool, arguments, latency, ok).

## The 100 agents, by category (5 each)

| category | agents |
|---|---|
| momentum | 12-1 momentum, 6-month momentum, 3-month momentum, 1-month momentum, risk-adjusted momentum |
| mean_reversion | 20-day z-score, RSI 14 reversal, RSI 2 exhaustion, Bollinger stretch, 5-day reversal |
| volatility | realised vol 20d, vol expansion, ATR percentage, vol-of-vol, EWMA vol regime |
| options_proxy | IV proxy: 30/90 vol ratio, skew proxy, gamma-squeeze proxy, vol carry proxy, tail-risk premium |
| stat_arb | beta-adjusted residual, correlation breakdown, cross-sectional z, pairs spread vs peer median, dispersion regime |
| factor | value proxy (long-term reversal), quality proxy (drawdown stability), size proxy (dollar volume), low-volatility factor, momentum factor blend |
| risk | max drawdown 1y, VaR 95, CVaR 95, ulcer index, beta to market |
| sizing | Kelly fraction, vol targeting 15%, risk parity contribution, drawdown governor, conviction scaling |
| portfolio | inverse-vol weight, diversification score, risk-budget fit, turnover penalty, correlation cluster |
| execution | ADV liquidity, slippage estimate, gap risk, volume trend, intraday range cost |
| event_driven | post-gap drift, earnings-window volatility, momentum ignition, breakout after consolidation, index inclusion proxy |
| sentiment_proxy | OBV trend, volume-price divergence, buy-the-dip pressure, capitulation check, news-shock proxy |
| macro_rates | rate sensitivity, dollar headwind, yield-curve proxy, risk-on rotation, gold-inflation hedge |
| crypto | BTC beta, halving-cycle proxy, weekend liquidity gap, crypto volatility regime, stablecoin-style stability |
| commodities | gold trend, oil momentum, commodity carry proxy, inflation hedge basket, supply-shock vol |
| india_specific | NSE trend filter, FII flow proxy, rupee headwind, expiry-week pinning, midcap risk premium |
| backtest_validation | deflated Sharpe, out-of-sample split, parameter sensitivity, lookahead check, survivorship check |
| data_quality | missing bars, zero-volume bars, outlier returns, split anomaly, price sanity |
| regime | trend regime, volatility regime, correlation regime, breadth proxy, drawdown regime |
| supervisor | conviction aggregator, risk overlay, crowding check, book drawdown governor, liquidity gate |

`python -m quant agents --verbose` prints every agent with its thesis and flags.

## Tools the agents actually call

`quant/tools.py` exposes five tools in OpenAI function-calling form, and the
reasoning agents call them through the graph:

| tool | what it returns |
|---|---|
| `fetch_prices(ticker, range)` | bars, last close, period change from the free Yahoo chart API |
| `compute_indicator(name, ticker)` | rsi14, sma50, sma200, vol60, maxdd1y, momentum6m, atr14, zscore20 |
| `get_news(ticker, limit)` | recent headlines and points from Hacker News' free Algolia API |
| `get_macro_series(series_id)` | us10y, dollar, gold, oil, nifty, vix, sp500 with 20d and 60d change |
| `run_backtest(strategy, ticker)` | momentum or mean-reversion backtest: trades, Sharpe, hit rate |

Every call is executed, timed and logged with agent, tool, arguments and
latency, and the report counts them by name. On the run above: 13 calls from 10
agents across all five tools.

## Where the model is used, and where it is not

- **Numeric signals: code only.** All 100 agents compute their score from the
  bars in Python. That keeps the run fast and reproducible.
- **Ten reasoning agents also call a model**: trend regime, drawdown regime, OBV
  flow, capitulation, conviction aggregator, risk overlay, deflated Sharpe, NSE
  trend, rate sensitivity, post-gap drift. Each one prefetches a tool result,
  may call more tools, then returns a regime read plus small score adjustments
  that are clamped to +/-0.3.
- **The model** is any OpenAI-compatible endpoint. Default in `.env.local` here is
  Gemini's free tier (`gemini-3.5-flash-lite`); set `SWARM_BASE_URL` /
  `SWARM_MODEL` / `SWARM_API_KEY` to point at Groq, OpenCode or a local server.
  The keyless fallback is Pollinations, which allows roughly one reply every 45
  seconds from one network, so it is slow but free.
- Responses are cached on disk (`runs/model-cache.json`), so a re-run costs
  nothing; `scripts/warm_model.py` fills that cache one call at a time.

## Re-run it

```bash
pip install -r requirements.txt      # langgraph
python -m quant agents --verbose     # the roster
python -m quant doctor               # checks Yahoo and the model endpoint
python -m quant run --out runs       # the full run
```

Outputs in `runs/<timestamp>-default/`:

| file | contents |
|---|---|
| `decisions.md` | book, strongest signals, model and tool use, walk-forward |
| `report.json` | every decision, agent, log row, tool call, model call, timing |
| `signals.json` | all 2,600 raw signals |
| `run.jsonl` | one line per node, agent, tool call and model call |
| `cache/` | Yahoo payloads, so a re-run is instant |

## Honest limits

- **The walk-forward is not a track record.** 8 rebalances of 21 days, top 3
  equal-weight, no costs, survivorship-biased universe of today's liquid names.
  On this run: **hit rate 38%, mean excess -0.98%** per period. That is a
  negative result and the README says so rather than dressing it up.
- **Proxies.** About 40 agents are flagged `proxy`: implied vol, fundamentals,
  news sentiment and on-chain flow are not free, so they use price-based
  stand-ins. `--verbose` prints the flag.
- **The model is a small free one.** Its adjustments are small and clamped; the
  book would look almost the same without it. That is deliberate.
- **Hacker News is not financial news.** `get_news` returns what the tech
  community discussed, not a newswire.

## Tests

```bash
python -m unittest discover -s tests -t .
```

Covers the indicator maths, the 100-agent roster (count, unique names, categories),
every agent returning a bounded score and a rationale on synthetic data, the
allocator caps, the tool schemas, and a full offline graph run with a stub model.
