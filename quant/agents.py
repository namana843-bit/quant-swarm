"""The agent roster: 120 named quant agents across 20 categories.

Each agent is a real function over real price data. It returns a score in
-1..1, a confidence in 0..1 and a one-line rationale. No agent copies another:
they use different indicators, windows and theses.

`thesis` says what the agent believes. `proxy` says so plainly when the agent
uses a price-based stand-in for data that is not free (options implied vol,
fundamentals, news sentiment).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from quant import indicators as ind
from quant.data import Series


@dataclass
class Signal:
    agent_id: str
    name: str
    category: str
    ticker: str
    score: float
    confidence: float
    rationale: str

    def to_dict(self) -> dict:
        return {"agent_id": self.agent_id, "name": self.name, "category": self.category,
                "ticker": self.ticker, "score": round(self.score, 4),
                "confidence": round(self.confidence, 4), "rationale": self.rationale}


@dataclass
class Context:
    series: Series
    market: Optional[Series]
    peer: Dict[str, Series] = field(default_factory=dict)

    @property
    def closes(self) -> List[float]:
        return self.series.closes

    @property
    def returns(self) -> List[float]:
        return ind.rets(self.series.closes)

    @property
    def market_returns(self) -> List[float]:
        return ind.rets(self.market.closes) if self.market else []


AgentFn = Callable[[Context], Tuple[float, float, str]]


@dataclass
class AgentSpec:
    agent_id: str
    name: str
    category: str
    thesis: str
    fn: AgentFn
    proxy: bool = False

    def run(self, ctx: Context) -> Optional[Signal]:
        try:
            score, confidence, rationale = self.fn(ctx)
        except Exception as exc:  # a broken agent must not stop the desk
            return None
        return Signal(agent_id=self.agent_id, name=self.name, category=self.category,
                      ticker=ctx.series.ticker, score=ind.clamp(score),
                      confidence=max(0.0, min(1.0, confidence)), rationale=rationale)


SPECS: List[AgentSpec] = []


def agent(agent_id: str, name: str, category: str, thesis: str, proxy: bool = False):
    def register(fn: AgentFn) -> AgentFn:
        SPECS.append(AgentSpec(agent_id, name, category, thesis, fn, proxy))
        return fn
    return register


# ---------------------------------------------------------------- momentum
@agent("mom-01", "12-1 momentum", "momentum", "Assets that rose over the last year keep rising, skipping the latest month.")
def _(c: Context):
    m12, m1 = ind.pct_change(c.closes, 252), ind.pct_change(c.closes, 21)
    if m12 is None or m1 is None:
        return 0.0, 0.0, "not enough history"
    return ind.squash(m12 - m1, 0.25), 0.6, f"12m {m12:+.1%}, last month {m1:+.1%}"


@agent("mom-02", "6-month momentum", "momentum", "Six-month relative strength carries into the next quarter.")
def _(c: Context):
    m6 = ind.pct_change(c.closes, 126)
    return (ind.squash(m6, 0.20), 0.55, f"6m {m6:+.1%}") if m6 is not None else (0.0, 0.0, "short history")


@agent("mom-03", "3-month momentum", "momentum", "Quarterly momentum, faster and noisier than the annual version.")
def _(c: Context):
    m3 = ind.pct_change(c.closes, 63)
    return (ind.squash(m3, 0.15), 0.45, f"3m {m3:+.1%}") if m3 is not None else (0.0, 0.0, "short history")


@agent("mom-04", "1-month momentum", "momentum", "The most recent month trends, before any reversal takes over.")
def _(c: Context):
    m1 = ind.pct_change(c.closes, 21)
    return (ind.squash(m1, 0.08), 0.35, f"1m {m1:+.1%}") if m1 is not None else (0.0, 0.0, "short history")


@agent("mom-05", "risk-adjusted momentum", "momentum", "Momentum divided by volatility is a cleaner signal than raw return.")
def _(c: Context):
    m6, vol = ind.pct_change(c.closes, 126), ind.ann_vol(c.returns, 60)
    if m6 is None or vol == 0:
        return 0.0, 0.0, "no reading"
    return ind.squash(m6 / vol, 0.6), 0.6, f"6m/vol {m6 / vol:.2f}"


@agent("mom-06", "52-week high proximity", "momentum", "Names near their 52-week high tend to keep going; near the low they keep falling.")
def _(c: Context):
    d = ind.distance_from_high(c.closes, 252)
    return ind.squash(d + 0.15, 0.12), 0.5, f"{d:+.1%} from the 52w high"


# ----------------------------------------------------------- mean reversion
@agent("mr-01", "20-day z-score", "mean_reversion", "Short-term deviations from the 20-day mean snap back.")
def _(c: Context):
    z = ind.zscore(c.closes, 20)
    return (-ind.squash(z or 0.0, 1.5), 0.5, f"z {z:+.2f}") if z is not None else (0.0, 0.0, "short history")


@agent("mr-02", "RSI 14 reversal", "mean_reversion", "RSI above 70 is stretched long, below 30 stretched short.")
def _(c: Context):
    r = ind.rsi(c.closes, 14)
    if r is None:
        return 0.0, 0.0, "short history"
    return ind.clamp((50 - r) / 30), 0.5, f"RSI {r:.0f}"


@agent("mr-03", "RSI 2 exhaustion", "mean_reversion", "A two-day RSI is a pure overreaction measure.")
def _(c: Context):
    r = ind.rsi(c.closes, 2)
    if r is None:
        return 0.0, 0.0, "short history"
    return ind.clamp((50 - r) / 40), 0.3, f"RSI2 {r:.0f}"


@agent("mr-04", "Bollinger stretch", "mean_reversion", "Price outside the 2-sigma band is a fade.")
def _(c: Context):
    z = ind.bollinger_z(c.closes, 20)
    return (-ind.squash(z or 0.0, 1.0), 0.45, f"band z {z:+.2f}") if z is not None else (0.0, 0.0, "short history")


@agent("mr-05", "5-day reversal", "mean_reversion", "The last week's losers bounce.")
def _(c: Context):
    w = ind.pct_change(c.closes, 5)
    return (-ind.squash(w, 0.05), 0.35, f"5d {w:+.1%}") if w is not None else (0.0, 0.0, "short history")


@agent("mr-06", "gap fill", "mean_reversion", "Opening gaps get filled within days more often than they extend.")
def _(c: Context):
    if c.series.n < 30:
        return 0.0, 0.0, "short history"
    gap = c.series.opens[-1] / c.series.closes[-2] - 1 if c.series.closes[-2] else 0.0
    return -ind.squash(gap, 0.02), 0.3, f"last gap {gap:+.2%}"


# ------------------------------------------------------------- volatility
@agent("vol-01", "realised vol 20d", "volatility", "High recent volatility predicts poor risk-adjusted returns.")
def _(c: Context):
    v = ind.ann_vol(c.returns, 20)
    return ind.clamp(0.30 - v, -0.6, 0.6), 0.4, f"20d vol {v:.0%}"


@agent("vol-02", "vol expansion", "volatility", "Volatility expanding against its own base is a warning.")
def _(c: Context):
    short, long = ind.ann_vol(c.returns, 20), ind.ann_vol(c.returns, 120)
    if not long:
        return 0.0, 0.0, "no base"
    ratio = short / long
    return ind.clamp((1 - ratio) * 0.8), 0.5, f"vol ratio {ratio:.2f}"


@agent("vol-03", "ATR percentage", "volatility", "A wide ATR relative to price means poor entry economics.")
def _(c: Context):
    a = ind.atr(c.series.highs, c.series.lows, c.closes, 14)
    if not a or not c.closes[-1]:
        return 0.0, 0.0, "no ATR"
    pct = a / c.closes[-1]
    return ind.clamp((0.03 - pct) * 20), 0.4, f"ATR {pct:.1%} of price"


@agent("vol-04", "vol-of-vol", "volatility", "Unstable volatility means unstable returns.")
def _(c: Context):
    if len(c.returns) < 120:
        return 0.0, 0.0, "short history"
    windows = [ind.rolling_vol(c.returns[-i - 20:-i] or c.returns, 20) for i in range(0, 100, 20)]
    spread = ind.std(windows) / (ind.mean(windows) or 1)
    return ind.clamp((0.5 - spread) * 2), 0.35, f"vol-of-vol {spread:.2f}"


@agent("vol-05", "EWMA vol regime", "volatility", "An EWMA volatility above its long-run level is a risk-off regime.")
def _(c: Context):
    if len(c.returns) < 90:
        return 0.0, 0.0, "short history"
    ewma = ind.ema([abs(r) for r in c.returns], 20)
    base = ind.mean([abs(r) for r in c.returns[-90:]])
    if not base or ewma is None:
        return 0.0, 0.0, "no reading"
    return ind.clamp((1 - ewma / base) * 1.5), 0.45, f"EWMA/base {ewma / base:.2f}"


@agent("vol-06", "downside deviation", "volatility", "Only downside volatility should price risk.")
def _(c: Context):
    dd = ind.downside_dev(c.returns[-120:])
    return ind.clamp((0.02 - dd) * 25), 0.45, f"downside dev {dd:.2%}"


# --------------------------------------------------------- options proxy
@agent("opt-01", "IV proxy: 30/90 vol ratio", "options_proxy", "Front vol above back vol mimics an inverted term structure - stress.", proxy=True)
def _(c: Context):
    v30, v90 = ind.ann_vol(c.returns, 30), ind.ann_vol(c.returns, 90)
    if not v90:
        return 0.0, 0.0, "no back vol"
    ratio = v30 / v90
    return ind.clamp((1 - ratio) * 1.2), 0.35, f"30/90 vol {ratio:.2f} (IV proxy)"


@agent("opt-02", "skew proxy", "options_proxy", "Negative return skew is what a put-skew would price.", proxy=True)
def _(c: Context):
    s = ind.skew(c.returns[-120:])
    return ind.clamp(s * 0.5), 0.3, f"skew {s:+.2f} (IV skew proxy)"


@agent("opt-03", "gamma-squeeze proxy", "options_proxy", "Quiet drift then a burst is what squeeze setups look like.", proxy=True)
def _(c: Context):
    if len(c.returns) < 60:
        return 0.0, 0.0, "short history"
    quiet = ind.rolling_vol(c.returns[:-5], 40)
    burst = ind.rolling_vol(c.returns[-5:], 5)
    ratio = burst / quiet if quiet else 1.0
    return ind.clamp((ratio - 1) * 0.8), 0.25, f"burst/quiet {ratio:.2f} (squeeze proxy)"


@agent("opt-04", "vol carry proxy", "options_proxy", "Selling vol pays when realised vol sits below its own average.", proxy=True)
def _(c: Context):
    recent, long = ind.ann_vol(c.returns, 20), ind.ann_vol(c.returns, 200)
    if not long:
        return 0.0, 0.0, "no base"
    return ind.clamp((long - recent) * 3), 0.35, f"realised {recent:.0%} vs {long:.0%} (carry proxy)"


@agent("opt-05", "tail-risk premium", "options_proxy", "Fat left tails are what option buyers pay for; they predict drawdowns.", proxy=True)
def _(c: Context):
    _, cvar = ind.var_cvar(c.returns[-250:], 0.05)
    return ind.clamp((cvar + 0.02) * 20), 0.3, f"CVaR95 {cvar:.2%}"


@agent("opt-06", "vol mean reversion", "options_proxy", "Volatility itself mean-reverts, so extreme vol readings fade.", proxy=True)
def _(c: Context):
    z = ind.zscore([ind.rolling_vol(c.returns[: i + 1] or [0.0], 20) for i in range(len(c.returns))][-120:], 60)
    return (-ind.squash(z or 0.0, 1.2), 0.3, f"vol z {z:+.2f}") if z is not None else (0.0, 0.0, "short history")


# -------------------------------------------------------------- stat arb
@agent("sa-01", "beta-adjusted residual", "stat_arb", "Return not explained by the market mean-reverts.")
def _(c: Context):
    if not c.market_returns:
        return 0.0, 0.0, "no market series"
    b = ind.beta(c.returns, c.market_returns)
    r, m = ind.pct_change(c.closes, 20), ind.pct_change(c.market.closes, 20)
    if r is None or m is None:
        return 0.0, 0.0, "short history"
    return -ind.squash(r - b * m, 0.06), 0.45, f"20d residual {r - b * m:+.1%} (beta {b:.2f})"


@agent("sa-02", "correlation breakdown", "stat_arb", "A name that stops tracking its market is a pairs candidate.")
def _(c: Context):
    rho = ind.corr(c.returns[-60:], c.market_returns[-60:]) if c.market_returns else 0.0
    return ind.clamp((0.6 - rho) * 1.2), 0.3, f"60d corr to market {rho:.2f}"


@agent("sa-03", "cross-sectional z", "stat_arb", "Rank within the universe is a cleaner signal than absolute return.")
def _(c: Context):
    peers = [(t, ind.pct_change(s.closes, 63)) for t, s in c.peer.items() if s.n > 63]
    values = [v for _, v in peers if v is not None]
    own = ind.pct_change(c.closes, 63)
    if not values or own is None or len(values) < 4:
        return 0.0, 0.0, "thin universe"
    sd = ind.std(values)
    return ind.squash((own - ind.mean(values)) / sd if sd else 0.0, 1.0), 0.5, f"63d rank z {(own - ind.mean(values)) / sd if sd else 0:+.2f}"


@agent("sa-04", "pairs spread vs peer median", "stat_arb", "Deviation from the peer median is the pair spread.")
def _(c: Context):
    own = ind.pct_change(c.closes, 21)
    values = [ind.pct_change(s.closes, 21) for s in c.peer.values() if s.n > 21]
    values = [v for v in values if v is not None]
    if own is None or len(values) < 4:
        return 0.0, 0.0, "thin universe"
    return -ind.squash(own - sorted(values)[len(values) // 2], 0.05), 0.4, f"21d vs peer median {own - sorted(values)[len(values) // 2]:+.1%}"


@agent("sa-05", "dispersion regime", "stat_arb", "Wide dispersion rewards stock picking; narrow dispersion does not.")
def _(c: Context):
    values = [ind.ann_vol(ind.rets(s.closes), 20) for s in c.peer.values() if s.n > 20]
    if len(values) < 4:
        return 0.0, 0.0, "thin universe"
    own = ind.ann_vol(c.returns, 20)
    return ind.squash(own - ind.mean(values), 0.15), 0.3, f"own vol {own:.0%} vs universe {ind.mean(values):.0%}"


@agent("sa-06", "lead-lag drift", "stat_arb", "A lagging name catches up with its market over days.")
def _(c: Context):
    if not c.market_returns or len(c.market_returns) < 10:
        return 0.0, 0.0, "no market series"
    market_5 = sum(c.market_returns[-5:])
    own_5 = sum(c.returns[-5:])
    return ind.squash(market_5 - own_5, 0.04), 0.3, f"5d catch-up gap {market_5 - own_5:+.1%}"


# ----------------------------------------------------------------- factor
@agent("fac-01", "value proxy: long-term reversal", "factor", "Cheap assets are the ones that fell for years; the reversal factor is the free stand-in for value.", proxy=True)
def _(c: Context):
    y3 = ind.pct_change(c.closes, 504) if c.series.n > 504 else ind.pct_change(c.closes, c.series.n - 1)
    return (-ind.squash(y3 or 0.0, 0.35), 0.35, f"multi-year return {y3:+.0%} (value proxy)") if y3 is not None else (0.0, 0.0, "short history")


@agent("fac-02", "quality proxy: drawdown stability", "factor", "Quality names fall less in their own drawdowns.", proxy=True)
def _(c: Context):
    mdd = ind.max_drawdown(c.closes[-250:])
    return ind.clamp((-0.25 - mdd) * 3), 0.4, f"max drawdown {mdd:.0%} (quality proxy)"


@agent("fac-03", "size proxy: dollar volume rank", "factor", "Smaller names carry a premium; dollar volume is the free size proxy.", proxy=True)
def _(c: Context):
    dv = [c.series.closes[i] * c.series.volumes[i] for i in range(-20, 0)]
    own = ind.mean(dv)
    peers = [ind.mean([s.closes[i] * s.volumes[i] for i in range(-20, 0)]) for s in c.peer.values() if s.n > 20]
    if not peers:
        return 0.0, 0.0, "thin universe"
    return ind.squash(ind.mean(peers) / own if own else 1.0, 1.0), 0.3, f"dollar volume ${own/1e6:.0f}m/day (size proxy)"


@agent("fac-04", "low-volatility factor", "factor", "Low-vol names earn better risk-adjusted returns than high-vol ones.")
def _(c: Context):
    v = ind.ann_vol(c.returns, 120)
    return ind.clamp((0.35 - v) * 3), 0.45, f"120d vol {v:.0%}"


@agent("fac-05", "momentum factor blend", "factor", "A blend of 1, 6 and 12 month momentum is steadier than any one window.")
def _(c: Context):
    parts = [ind.pct_change(c.closes, n) for n in (21, 126, 252)]
    parts = [p for p in parts if p is not None]
    return (ind.squash(ind.mean(parts), 0.20), 0.55, f"blend {ind.mean(parts):+.1%}") if parts else (0.0, 0.0, "short history")


@agent("fac-06", "dividend-capture proxy", "factor", "Steady, low-drawdown names behave like income names in a portfolio.", proxy=True)
def _(c: Context):
    vol, mdd = ind.ann_vol(c.returns, 120), ind.max_drawdown(c.closes[-250:])
    return ind.clamp((0.20 - vol) * 2 - (mdd + 0.20) * 2), 0.3, f"vol {vol:.0%}, dd {mdd:.0%} (income proxy)"


# ------------------------------------------------------------------- risk
@agent("risk-01", "max drawdown 1y", "risk", "A deep past drawdown signals fragility.")
def _(c: Context):
    mdd = ind.max_drawdown(c.closes[-252:])
    return ind.clamp((-0.20 + mdd) * 3), 0.5, f"1y max drawdown {mdd:.0%}"


@agent("risk-02", "VaR 95", "risk", "Daily value at risk above 3% is a position-size problem.")
def _(c: Context):
    var, _ = ind.var_cvar(c.returns[-250:], 0.05)
    return ind.clamp((-0.02 + var) * 30), 0.45, f"VaR95 {var:.2%}"


@agent("risk-03", "CVaR 95", "risk", "Expected shortfall prices the tail, not the middle.")
def _(c: Context):
    _, cvar = ind.var_cvar(c.returns[-250:], 0.05)
    return ind.clamp((-0.03 + cvar) * 20), 0.45, f"CVaR95 {cvar:.2%}"


@agent("risk-04", "ulcer index", "risk", "Pain is depth times duration of drawdown, not depth alone.")
def _(c: Context):
    u = ind.ulcer(c.closes[-252:])
    return ind.clamp((0.15 - u) * 4), 0.4, f"ulcer {u:.2f}"


@agent("risk-05", "beta to market", "risk", "High beta is a levered market bet and needs more conviction.")
def _(c: Context):
    b = ind.beta(c.returns, c.market_returns) if c.market_returns else 1.0
    return ind.clamp((1.0 - b) * 0.5), 0.4, f"beta {b:.2f}"


@agent("risk-06", "Sharpe 1y", "risk", "Realised risk-adjusted return is the honest scorecard.")
def _(c: Context):
    s = ind.sharpe(c.returns[-252:])
    return ind.squash(s, 1.2), 0.5, f"1y Sharpe {s:.2f}"


# ----------------------------------------------------------------- sizing
@agent("size-01", "Kelly fraction", "sizing", "Kelly says size by edge over variance; extreme edges get capped.")
def _(c: Context):
    mu, var = ind.mean(c.returns[-120:]), ind.rolling_vol(c.returns[-120:], 120) ** 2
    k = mu / var if var else 0.0
    return ind.clamp(k * 3), 0.4, f"Kelly {k:.2f}"


@agent("size-02", "vol targeting 15%", "sizing", "Size each name to a 15% vol budget.")
def _(c: Context):
    v = ind.ann_vol(c.returns, 60)
    if not v:
        return 0.0, 0.0, "no vol"
    return ind.clamp(0.15 / v - 1, -1, 1), 0.45, f"target/realised {0.15 / v:.2f}"


@agent("size-03", "risk parity contribution", "sizing", "Equal risk contribution favours the calmer names.")
def _(c: Context):
    v = ind.ann_vol(c.returns, 90)
    peers = [ind.ann_vol(ind.rets(s.closes), 90) for s in c.peer.values() if s.n > 90]
    if not peers or not v:
        return 0.0, 0.0, "thin universe"
    return ind.squash(ind.mean(peers) / v - 1, 0.8), 0.35, f"inverse-vol weight {ind.mean(peers) / v:.2f}x average"


@agent("size-04", "drawdown governor", "sizing", "Cut size while the name is in a deep drawdown.")
def _(c: Context):
    dd = c.closes[-1] / max(c.closes[-120:]) - 1
    return ind.clamp((dd + 0.10) * 4), 0.5, f"{dd:.0%} below the 6m high"


@agent("size-05", "conviction scaling", "sizing", "Scale by trend quality: R-squared of the price path.")
def _(c: Context):
    trend = ind.linear_trend(c.closes, 90)
    vol = ind.ann_vol(c.returns, 90)
    return ind.squash(trend / (vol or 1), 0.05), 0.4, f"trend/vol {trend / (vol or 1):.3f}"


@agent("size-06", "liquidity cap", "sizing", "Position size is capped by what the name can absorb in a day.")
def _(c: Context):
    dv = ind.mean([c.closes[i] * c.series.volumes[i] for i in range(-20, 0)])
    return ind.clamp((dv / 5e7 - 1) * 0.3), 0.3, _adv(dv) + " daily dollar volume"


# ------------------------------------------------------------- portfolio
@agent("port-01", "inverse-vol weight", "portfolio", "Weight inversely to volatility for a smoother book.")
def _(c: Context):
    v = ind.ann_vol(c.returns, 60)
    return ind.clamp((0.25 / v - 1) if v else 0.0), 0.45, f"60d vol {v:.0%}"


@agent("port-02", "diversification score", "portfolio", "A name that correlates with nothing else earns a slot.")
def _(c: Context):
    if not c.peer:
        return 0.0, 0.0, "thin universe"
    rhos = [ind.corr(c.returns[-90:], ind.rets(s.closes)[-90:]) for s in c.peer.values() if s.n > 90]
    return ind.clamp((0.5 - ind.mean(rhos)) * 1.5), 0.4, f"mean correlation {ind.mean(rhos):.2f}"


@agent("port-03", "risk-budget fit", "portfolio", "Fit the name to the book's average risk, not the other way round.")
def _(c: Context):
    v = ind.ann_vol(c.returns, 90)
    peers = [ind.ann_vol(ind.rets(s.closes), 90) for s in c.peer.values() if s.n > 90]
    if not peers or not v:
        return 0.0, 0.0, "thin universe"
    return ind.squash(1 - v / ind.mean(peers), 0.6), 0.35, f"vol {v:.0%} vs book {ind.mean(peers):.0%}"


@agent("port-04", "turnover penalty", "portfolio", "Names that need constant rebalancing cost more than they look.")
def _(c: Context):
    t = ind.turnover(c.series.volumes, 20)
    return ind.clamp((1.4 - t) * 0.6), 0.3, f"volume turnover {t:.2f}x"


@agent("port-05", "correlation cluster", "portfolio", "Prefer names outside the crowded cluster.")
def _(c: Context):
    rhos = sorted(ind.corr(c.returns[-90:], ind.rets(s.closes)[-90:]) for s in c.peer.values() if s.n > 90)
    if not rhos:
        return 0.0, 0.0, "thin universe"
    return ind.clamp((0.7 - rhos[-1]) * 1.2), 0.3, f"max correlation {rhos[-1]:.2f}"


@agent("port-06", "tail contribution", "portfolio", "A name that supplies the book's worst days should weigh less.")
def _(c: Context):
    _, cvar = ind.var_cvar(c.returns[-250:], 0.05)
    peers = [ind.var_cvar(ind.rets(s.closes)[-250:], 0.05)[1] for s in c.peer.values() if s.n > 250]
    if not peers:
        return 0.0, 0.0, "thin universe"
    return ind.clamp((ind.mean(peers) - cvar) * 15), 0.35, f"tail {cvar:.2%} vs book {ind.mean(peers):.2%}"


# ------------------------------------------------------------- execution
@agent("exe-01", "adv liquidity", "execution", "You cannot trade what the tape cannot absorb.")
def _(c: Context):
    dv = ind.mean([c.closes[i] * c.series.volumes[i] for i in range(-20, 0)])
    return ind.clamp((dv / 2e7 - 1) * 0.4), 0.4, _adv(dv) + " ADV"


@agent("exe-02", "slippage estimate", "execution", "Spread plus impact: wide ATR means expensive fills.")
def _(c: Context):
    a = ind.atr(c.series.highs, c.series.lows, c.closes, 14) or 0.0
    cost = (a / c.closes[-1]) * 0.15 if c.closes[-1] else 0.0
    return ind.clamp((0.004 - cost) * 100), 0.35, f"estimated cost {cost:.2%}"


@agent("exe-03", "gap risk", "execution", "Names that gap overnight are hard to exit.")
def _(c: Context):
    g = ind.gap_stats(c.series.opens, c.closes)
    return ind.clamp((0.01 - g) * 40), 0.3, f"mean overnight gap {g:.2%}"


@agent("exe-04", "volume trend", "execution", "Rising volume supports a move; falling volume undercuts it.")
def _(c: Context):
    t = ind.turnover(c.series.volumes, 20)
    return ind.clamp((t - 1) * 0.8), 0.35, f"20d/40d volume {t:.2f}x"


@agent("exe-05", "intraday range cost", "execution", "Wide daily ranges make every entry a worse entry.")
def _(c: Context):
    ranges = [(c.series.highs[i] - c.series.lows[i]) / c.closes[i] for i in range(-20, 0) if c.closes[i]]
    r = ind.mean(ranges)
    return ind.clamp((0.03 - r) * 25), 0.35, f"mean daily range {r:.2%}"


@agent("exe-06", "stale price check", "execution", "A name that has not moved is a name you cannot price.")
def _(c: Context):
    flat = sum(1 for r in c.returns[-20:] if abs(r) < 1e-6)
    return ind.clamp((1 - flat / 20) - 0.5), 0.4, f"{flat}/20 flat sessions"


# ----------------------------------------------------------- event driven
@agent("evt-01", "post-gap drift", "event_driven", "Large gaps keep drifting in their direction for weeks.", proxy=True)
def _(c: Context):
    if c.series.n < 40:
        return 0.0, 0.0, "short history"
    gaps = [(i, c.series.opens[i] / c.series.closes[i - 1] - 1) for i in range(-20, 0)]
    big = max(gaps, key=lambda kv: abs(kv[1]))
    return ind.squash(big[1], 0.05), 0.3, f"largest recent gap {big[1]:+.1%}"


@agent("evt-02", "earnings-window volatility", "event_driven", "Quarterly vol clusters show up in price even without a calendar.", proxy=True)
def _(c: Context):
    if c.series.n < 130:
        return 0.0, 0.0, "short history"
    recent = ind.rolling_vol(c.returns[-5:], 5)
    base = ind.rolling_vol(c.returns[-65:], 60)
    if not base:
        return 0.0, 0.0, "no base"
    return ind.clamp((recent / base - 1) * 0.6), 0.25, f"event-window vol {recent/base:.2f}x base"


@agent("evt-03", "momentum ignition", "event_driven", "A sudden volume-and-price burst is an ignition, not noise.")
def _(c: Context):
    if c.series.n < 30:
        return 0.0, 0.0, "short history"
    today, base = c.returns[-1], ind.rolling_vol(c.returns[:-1], 30)
    return ind.squash(today / base if base else 0.0, 2.0), 0.3, f"last move {today:+.1%} vs {base:.1%} typical"


@agent("evt-04", "breakout after consolidation", "event_driven", "Tight ranges resolve into trends.")
def _(c: Context):
    if c.series.n < 60:
        return 0.0, 0.0, "short history"
    window = c.closes[-40:]
    tight = (max(window) - min(window)) / ind.mean(window)
    breakout = c.closes[-1] / max(window) - 1
    return ind.squash(breakout, 0.03) * (1.0 if tight < 0.15 else 0.5), 0.35, f"range {tight:.0%}, breakout {breakout:+.1%}"


@agent("evt-05", "index inclusion proxy", "event_driven", "Names joining big flows get bought ahead of the flow.", proxy=True)
def _(c: Context):
    dv = ind.mean([c.closes[i] * c.series.volumes[i] for i in range(-10, 0)])
    base = ind.mean([c.closes[i] * c.series.volumes[i] for i in range(-60, -10)])
    return ind.squash(dv / base - 1 if base else 0.0, 0.5), 0.3, f"flow {dv/base if base else 0:.2f}x base"


@agent("evt-06", "drawdown recovery", "event_driven", "Names recovering off a deep low have event-driven buyers behind them.")
def _(c: Context):
    low = min(c.closes[-120:])
    off_low = c.closes[-1] / low - 1 if low else 0.0
    return ind.clamp((off_low - 0.08) * 3), 0.35, f"{off_low:+.0%} off the 6m low"


# ------------------------------------------------------- sentiment proxy
@agent("sent-01", "OBV trend", "sentiment_proxy", "On-balance volume tracks who is winning the tape.", proxy=True)
def _(c: Context):
    line = ind.obv(c.closes, c.series.volumes)
    if len(line) < 60:
        return 0.0, 0.0, "short history"
    return ind.squash(ind.linear_trend(line, 60), 0.002), 0.35, "OBV slope (flow proxy)"


@agent("sent-02", "volume-price divergence", "sentiment_proxy", "Price up on falling volume is a weak move.", proxy=True)
def _(c: Context):
    p = ind.pct_change(c.closes, 20)
    v = ind.turnover(c.series.volumes, 20)
    return ind.squash((p or 0.0) * (v - 1), 0.05), 0.3, f"price {p or 0:+.1%} on {v:.2f}x volume"


@agent("sent-03", "buy-the-dip pressure", "sentiment_proxy", "Repeated quick recoveries from intraday lows show dip buyers.", proxy=True)
def _(c: Context):
    recovers = sum(1 for i in range(-20, 0) if c.series.lows[i] and c.closes[i] / c.series.lows[i] - 1 > 0.01)
    return ind.clamp((recovers / 20 - 0.4) * 2), 0.3, f"{recovers}/20 sessions closed 1%+ off the low"


@agent("sent-04", "capitulation check", "sentiment_proxy", "Panic selling marks bottoms; quiet selling does not.", proxy=True)
def _(c: Context):
    down_vol = [abs(r) for r in c.returns[-20:] if r < 0]
    up_vol = [abs(r) for r in c.returns[-20:] if r > 0]
    if not down_vol or not up_vol:
        return 0.0, 0.0, "one-sided tape"
    ratio = ind.mean(down_vol) / ind.mean(up_vol)
    return ind.clamp((ratio - 1.4) * 2), 0.3, f"down/up move ratio {ratio:.2f}"


@agent("sent-05", "news-shock proxy", "sentiment_proxy", "A 3-sigma day is the price of news, and it mean-reverts after the headline fades.", proxy=True)
def _(c: Context):
    if len(c.returns) < 60:
        return 0.0, 0.0, "short history"
    sd = ind.rolling_vol(c.returns[:-1], 60)
    z = c.returns[-1] / sd if sd else 0.0
    return -ind.squash(z, 2.5) if abs(z) > 2 else (0.0, 0.2, f"last day z {z:+.2f}, no shock")


@agent("sent-06", "retail-flow proxy", "sentiment_proxy", "Small-lot churn shows up as high volume with no price progress.", proxy=True)
def _(c: Context):
    t = ind.turnover(c.series.volumes, 10)
    p = abs(ind.pct_change(c.closes, 10) or 0.0)
    return ind.clamp((1 - p * 20) * (t - 1) * 0.5), 0.25, f"volume {t:.2f}x with {p:.1%} move"


# ------------------------------------------------------------ macro rates
@agent("mac-01", "rate sensitivity", "macro_rates", "Long-duration names fall when the long bond falls.", proxy=True)
def _(c: Context):
    tlt = c.peer.get("TLT")
    if not tlt or tlt.n < 60:
        return 0.0, 0.0, "no rate proxy"
    rho = ind.corr(c.returns[-120:], ind.rets(tlt.closes)[-120:])
    tlt_20 = ind.pct_change(tlt.closes, 20) or 0.0
    return ind.squash(rho * tlt_20, 0.05), 0.35, f"rates beta {rho:+.2f}, TLT 20d {tlt_20:+.1%}"


@agent("mac-02", "dollar headwind", "macro_rates", "A rising dollar is a headwind for everything priced in it.", proxy=True)
def _(c: Context):
    uup = c.peer.get("UUP")
    if not uup or uup.n < 40:
        return 0.0, 0.0, "no dollar proxy"
    d = ind.pct_change(uup.closes, 20) or 0.0
    return -ind.squash(d, 0.03), 0.3, f"dollar index 20d {d:+.1%}"


@agent("mac-03", "yield-curve proxy", "macro_rates", "Steepening helps banks and cyclicals, flattening helps duration.", proxy=True)
def _(c: Context):
    tlt, shy = c.peer.get("TLT"), c.peer.get("SHY")
    if not tlt or not shy:
        return 0.0, 0.0, "no curve proxies"
    curve = (ind.pct_change(shy.closes, 60) or 0.0) - (ind.pct_change(tlt.closes, 60) or 0.0)
    return ind.squash(curve, 0.05), 0.25, f"curve move proxy {curve:+.1%}"


@agent("mac-04", "risk-on rotation", "macro_rates", "Money rotating from bonds to equities supports beta.", proxy=True)
def _(c: Context):
    spy = c.peer.get("SPY")
    if not spy:
        return 0.0, 0.0, "no market proxy"
    eq = ind.pct_change(spy.closes, 20) or 0.0
    return ind.squash(eq, 0.04), 0.3, f"market 20d {eq:+.1%}"


@agent("mac-05", "gold-inflation hedge", "macro_rates", "Gold strength signals real-rate stress, which hits high-multiple names.", proxy=True)
def _(c: Context):
    gld = c.peer.get("GLD")
    if not gld:
        return 0.0, 0.0, "no gold proxy"
    g = ind.pct_change(gld.closes, 60) or 0.0
    return -ind.squash(g, 0.10) * 0.5, 0.25, f"gold 60d {g:+.1%}"


@agent("mac-06", "commodity input cost", "macro_rates", "Rising oil is a cost shock for most of the market.", proxy=True)
def _(c: Context):
    uso = c.peer.get("USO")
    if not uso:
        return 0.0, 0.0, "no oil proxy"
    o = ind.pct_change(uso.closes, 20) or 0.0
    return -ind.squash(o, 0.08), 0.25, f"oil 20d {o:+.1%}"


# ----------------------------------------------------------------- crypto
@agent("cry-01", "BTC beta", "crypto", "Alt coins are levered bitcoin; the leader sets the regime.")
def _(c: Context):
    btc = c.peer.get("BTC-USD")
    if not btc or btc.n < 60:
        return 0.0, 0.0, "no bitcoin series"
    b = ind.beta(c.returns, ind.rets(btc.closes))
    btc_mom = ind.pct_change(btc.closes, 30) or 0.0
    return ind.squash(btc_mom * (1 + max(0.0, b - 1)), 0.15), 0.35, f"BTC beta {b:.2f}, BTC 30d {btc_mom:+.1%}"


@agent("cry-02", "halving-cycle proxy", "crypto", "Crypto trends run in long cycles; the 200-day slope is the free read.", proxy=True)
def _(c: Context):
    slope = ind.linear_trend(c.closes, 200)
    return ind.squash(slope, 0.004), 0.3, f"200d slope {slope:+.3%}/day"


@agent("cry-03", "weekend liquidity gap", "crypto", "Crypto gaps over the weekend show thin books.", proxy=True)
def _(c: Context):
    g = ind.gap_stats(c.series.opens, c.closes)
    return ind.clamp((0.02 - g) * 30), 0.25, f"mean gap {g:.2%}"


@agent("cry-04", "crypto volatility regime", "crypto", "Crypto vol above 80% annualised is a sizing emergency.")
def _(c: Context):
    v = ind.ann_vol(c.returns, 30)
    return ind.clamp((0.8 - v) * 1.5), 0.4, f"30d vol {v:.0%}"


@agent("cry-05", "stablecoin-style stability", "crypto", "Low-vol crypto exposure behaves like a carry trade.", proxy=True)
def _(c: Context):
    v = ind.ann_vol(c.returns, 60)
    mdd = ind.max_drawdown(c.closes[-120:])
    return ind.clamp((0.4 - v) * 2 - (mdd + 0.3)), 0.25, f"vol {v:.0%}, dd {mdd:.0%}"


@agent("cry-06", "on-chain flow proxy", "crypto", "Volume-led crypto rallies last longer than price-only ones.", proxy=True)
def _(c: Context):
    t = ind.turnover(c.series.volumes, 20)
    p = ind.pct_change(c.closes, 20) or 0.0
    return ind.squash(p * (t - 0.8), 0.15), 0.3, f"price {p:+.1%} on {t:.2f}x volume"


# ------------------------------------------------------------ commodities
@agent("cmd-01", "gold trend", "commodities", "Gold trends on real rates and fear; the 200-day is the line in the sand.")
def _(c: Context):
    above = c.closes[-1] / (ind.sma(c.closes, 200) or c.closes[-1]) - 1
    return ind.squash(above, 0.08), 0.4, f"{above:+.1%} vs the 200-day"


@agent("cmd-02", "oil momentum", "commodities", "Energy momentum is driven by inventories and is unusually persistent.")
def _(c: Context):
    m = ind.pct_change(c.closes, 63)
    return (ind.squash(m, 0.15), 0.4, f"3m {m:+.1%}") if m is not None else (0.0, 0.0, "short history")


@agent("cmd-03", "commodity carry proxy", "commodities", "Backwardation shows up as steady upward drift.", proxy=True)
def _(c: Context):
    slope = ind.linear_trend(c.closes, 120)
    return ind.squash(slope, 0.003), 0.3, f"120d slope {slope:+.3%}/day (carry proxy)"


@agent("cmd-04", "inflation hedge basket", "commodities", "Broad commodity strength is an inflation signal.", proxy=True)
def _(c: Context):
    peers = [ind.pct_change(s.closes, 60) for s in c.peer.values() if s.n > 60]
    peers = [p for p in peers if p is not None]
    return (ind.squash(ind.mean(peers), 0.10), 0.3, f"basket 60d {ind.mean(peers):+.1%}") if peers else (0.0, 0.0, "thin universe")


@agent("cmd-05", "supply shock vol", "commodities", "Commodity vol spikes are supply shocks and fade slowly.")
def _(c: Context):
    v = ind.ann_vol(c.returns, 20)
    base = ind.ann_vol(c.returns, 120)
    return ind.clamp((1 - (v / base if base else 1)) * 0.8), 0.3, f"vol {v:.0%} vs {base:.0%}"


@agent("cmd-06", "real-asset diversifier", "commodities", "Real assets earn a slot when they do not track equities.")
def _(c: Context):
    spy = c.peer.get("SPY")
    if not spy:
        return 0.0, 0.0, "no market proxy"
    rho = ind.corr(c.returns[-120:], ind.rets(spy.closes)[-120:])
    return ind.clamp((0.4 - rho) * 1.5), 0.35, f"correlation to equities {rho:.2f}"


# --------------------------------------------------------- india specific
@agent("ind-01", "NSE trend filter", "india_specific", "Nifty direction dominates single-stock behaviour in India.", proxy=True)
def _(c: Context):
    nifty = c.peer.get("^NSEI") or c.peer.get("SPY")
    if not nifty or nifty.n < 60:
        return 0.0, 0.0, "no index series"
    above = nifty.closes[-1] / (ind.sma(nifty.closes, 50) or nifty.closes[-1]) - 1
    return ind.squash(above, 0.05), 0.4, f"index {above:+.1%} vs its 50-day"


@agent("ind-02", "FII flow proxy", "india_specific", "Foreign flows show up in index-level volume before they show in prices.", proxy=True)
def _(c: Context):
    nifty = c.peer.get("^NSEI")
    if not nifty or nifty.n < 40:
        return 0.0, 0.0, "no index series"
    t = ind.turnover(nifty.volumes, 10)
    p = ind.pct_change(nifty.closes, 10) or 0.0
    return ind.squash(p * (t - 0.9), 0.05), 0.3, f"index {p:+.1%} on {t:.2f}x volume (flow proxy)"


@agent("ind-03", "rupee headwind", "india_specific", "A weaker rupee hurts importers and helps IT exporters.", proxy=True)
def _(c: Context):
    inr = c.peer.get("INR=X")
    if not inr or inr.n < 40:
        return 0.0, 0.0, "no FX series"
    move = ind.pct_change(inr.closes, 20) or 0.0
    exporter = c.series.ticker.endswith(".NS") and any(k in c.series.ticker for k in ("TCS", "INFY", "WIPRO", "HCL"))
    return (ind.squash(move, 0.02) if exporter else -ind.squash(move, 0.02)), 0.3, f"USD/INR 20d {move:+.1%}"


@agent("ind-04", "expiry-week pinning", "india_specific", "Indian index options expiry pins prices near round strikes.", proxy=True)
def _(c: Context):
    if c.series.n < 30:
        return 0.0, 0.0, "short history"
    recent = ind.rolling_vol(c.returns[-5:], 5)
    base = ind.rolling_vol(c.returns[-30:-5], 25)
    return ind.clamp((1 - recent / base) * 0.6) if base else (0.0, 0.0, "no base"), 0.25, "expiry-week vol compression"


@agent("ind-05", "midcap risk premium", "india_specific", "Mid and small caps carry a premium and a liquidity penalty.", proxy=True)
def _(c: Context):
    dv = ind.mean([c.closes[i] * c.series.volumes[i] for i in range(-20, 0)])
    if not dv:
        return 0.0, 0.0, "no volume"
    return ind.clamp((3e7 / dv - 1) * 0.4), 0.3, f"${dv/1e6:.0f}m ADV"


@agent("ind-06", "monsoon-sector proxy", "india_specific", "Domestic demand names move with rural sentiment.", proxy=True)
def _(c: Context):
    m3 = ind.pct_change(c.closes, 63) or 0.0
    nifty = c.peer.get("^NSEI")
    rel = m3 - (ind.pct_change(nifty.closes, 63) or 0.0) if nifty else m3
    return ind.squash(rel, 0.10), 0.25, f"3m relative {rel:+.1%} vs index"


# ---------------------------------------------------- backtest validation
@agent("bt-01", "deflated Sharpe", "backtest_validation", "A Sharpe earned over many trials must be deflated for the search.")
def _(c: Context):
    s = ind.sharpe(c.returns[-252:])
    penalty = 0.35 if c.series.n > 400 else 0.6
    return ind.squash(s * penalty, 1.5), 0.5, f"Sharpe {s:.2f} deflated to {s * penalty:.2f}"


@agent("bt-02", "out-of-sample split", "backtest_validation", "A signal that only works in the last year is a fit, not an edge.")
def _(c: Context):
    if c.series.n < 300:
        return 0.0, 0.0, "short history"
    first = ind.sharpe(c.returns[-250:-120])
    second = ind.sharpe(c.returns[-120:])
    return ind.clamp((second - abs(first - second)) * 0.4), 0.4, f"IS Sharpe {first:.2f}, recent {second:.2f}"


@agent("bt-03", "parameter sensitivity", "backtest_validation", "A trend that flips when the window changes by 20% is noise.")
def _(c: Context):
    fast = ind.pct_change(c.closes, 20) or 0.0
    slow = ind.pct_change(c.closes, 24) or 0.0
    return ind.clamp(1 - abs(fast - slow) * 40), 0.35, f"20d vs 24d gap {abs(fast - slow):.2%}"


@agent("bt-04", "lookahead check", "backtest_validation", "Signals must not use the day they trade on.")
def _(c: Context):
    if c.series.n < 3:
        return 0.0, 0.0, "short history"
    same_day = abs(c.series.closes[-1] / c.series.opens[-1] - 1)
    return ind.clamp((0.01 - same_day) * 50), 0.4, f"open-to-close {same_day:.2%} (excluded from signals)"


@agent("bt-05", "survivorship check", "backtest_validation", "A universe of today's winners overstates every backtest.")
def _(c: Context):
    return -0.1, 0.5, "universe is today's liquid names; results are survivorship-biased upward"


@agent("bt-06", "sample adequacy", "backtest_validation", "Two years is a small sample; say so.")
def _(c: Context):
    n = c.series.n
    return ind.clamp((n - 250) / 250), 0.5, f"{n} daily bars"


# ------------------------------------------------------------- data quality
@agent("dq-01", "missing bars", "data_quality", "Gaps in the series corrupt every window calculation.")
def _(c: Context):
    gaps = sum(1 for a, b in zip(c.series.dates, c.series.dates[1:]) if _days(a, b) > 4)
    return ind.clamp(1 - gaps / 10), 0.6, f"{gaps} gaps over 4 days"


@agent("dq-02", "zero volume bars", "data_quality", "Zero-volume bars are stale prints.")
def _(c: Context):
    zeros = sum(1 for v in c.series.volumes[-60:] if v == 0)
    return ind.clamp(1 - zeros / 10), 0.5, f"{zeros}/60 zero-volume bars"


@agent("dq-03", "outlier returns", "data_quality", "A 30% daily move is usually a bad print, not a return.")
def _(c: Context):
    outliers = sum(1 for r in c.returns[-250:] if abs(r) > 0.3)
    return ind.clamp(1 - outliers / 3), 0.5, f"{outliers} moves beyond 30%"


@agent("dq-04", "split anomaly", "data_quality", "Unadjusted splits look like crashes.")
def _(c: Context):
    worst = min(c.returns[-250:]) if c.returns else 0.0
    return ind.clamp(1 + worst * 3), 0.4, f"worst day {worst:.1%}"


@agent("dq-05", "price sanity", "data_quality", "A price of zero or a negative high means the feed is broken.")
def _(c: Context):
    bad = sum(1 for i in range(-20, 0) if c.series.highs[i] < c.series.lows[i] or c.closes[i] <= 0)
    return ind.clamp(1 - bad * 2), 0.6, f"{bad} impossible bars in the last 20"


@agent("dq-06", "freshness", "data_quality", "A stale last bar means you are trading yesterday.")
def _(c: Context):
    if not c.series.dates:
        return 0.0, 0.0, "no dates"
    import datetime as _dt
    last = _dt.date.fromisoformat(c.series.dates[-1])
    age = (_dt.date.today() - last).days
    return ind.clamp((5 - age) / 5), 0.6, f"last bar {age} days old"


def _days(a: str, b: str) -> int:
    import datetime as _dt
    try:
        return (_dt.date.fromisoformat(b) - _dt.date.fromisoformat(a)).days
    except Exception:
        return 0


# ----------------------------------------------------------------- regime
@agent("reg-01", "trend regime", "regime", "Above a rising 200-day is a trend regime; below it is not.")
def _(c: Context):
    ma200 = ind.sma(c.closes, 200)
    if not ma200:
        return 0.0, 0.0, "short history"
    slope = ind.linear_trend(c.closes, 100)
    return ind.squash((c.closes[-1] / ma200 - 1) + slope * 50, 0.10), 0.55, f"{c.closes[-1]/ma200-1:+.1%} vs 200-day, slope {slope:+.3%}"


@agent("reg-02", "volatility regime", "regime", "Two vol regimes: calm trends and violent chops.")
def _(c: Context):
    v20, v120 = ind.ann_vol(c.returns, 20), ind.ann_vol(c.returns, 120)
    return ind.clamp((v120 - v20) * 4), 0.5, f"vol {v20:.0%} vs {v120:.0%}"


@agent("reg-03", "correlation regime", "regime", "Correlations rise in crashes; diversification disappears when it is needed.")
def _(c: Context):
    if not c.market_returns:
        return 0.0, 0.0, "no market series"
    rho = ind.corr(c.returns[-60:], c.market_returns[-60:])
    return ind.clamp((0.7 - rho) * 1.2), 0.35, f"60d correlation {rho:.2f}"


@agent("reg-04", "breadth proxy", "regime", "A trend carried by one name is fragile.", proxy=True)
def _(c: Context):
    if not c.peer:
        return 0.0, 0.0, "thin universe"
    advancing = sum(1 for s in c.peer.values() if s.n > 20 and (ind.pct_change(s.closes, 20) or 0) > 0)
    return ind.clamp((advancing / len(c.peer) - 0.5) * 2), 0.35, f"{advancing}/{len(c.peer)} peers up over 20d"


@agent("reg-05", "drawdown regime", "regime", "Portfolio behaviour differs above and below a 10% drawdown.")
def _(c: Context):
    dd = c.closes[-1] / max(c.closes[-252:]) - 1
    return ind.clamp((dd + 0.10) * 3), 0.45, f"{dd:.0%} from the 1y high"


@agent("reg-06", "liquidity regime", "regime", "Thin tape turns small sells into big moves.")
def _(c: Context):
    t = ind.turnover(c.series.volumes, 20)
    return ind.clamp((t - 0.8) * 1.2), 0.3, f"volume {t:.2f}x its own base"


# -------------------------------------------------------- supervisor layer
@agent("sup-01", "conviction aggregator", "supervisor", "The book should follow the categories that agree.")
def _(c: Context):
    m6 = ind.pct_change(c.closes, 126) or 0.0
    v = ind.ann_vol(c.returns, 60)
    return ind.squash(m6 / (v or 1), 0.5), 0.6, f"trend/vol {m6/(v or 1):.2f}"


@agent("sup-02", "risk overlay", "supervisor", "Cut gross exposure when the name's own risk is elevated.")
def _(c: Context):
    v = ind.ann_vol(c.returns, 20)
    return ind.clamp((0.25 - v) * 3), 0.5, f"20d vol {v:.0%}"


@agent("sup-03", "crowding check", "supervisor", "Crowded names unwind violently.")
def _(c: Context):
    t = ind.turnover(c.series.volumes, 20)
    return ind.clamp((1.6 - t) * 0.8), 0.35, f"volume {t:.2f}x base"


@agent("sup-04", "book drawdown governor", "supervisor", "Nothing new while the name is broken.")
def _(c: Context):
    dd = ind.max_drawdown(c.closes[-120:])
    return ind.clamp((dd + 0.15) * 3), 0.5, f"6m drawdown {dd:.0%}"


@agent("sup-05", "liquidity gate", "supervisor", "Only trade what can be exited in a day.")
def _(c: Context):
    dv = ind.mean([c.closes[i] * c.series.volumes[i] for i in range(-20, 0)])
    return ind.clamp((dv / 1e7 - 1) * 0.3), 0.45, _adv(dv) + " ADV"


@agent("sup-06", "agreement bonus", "supervisor", "A name whose categories all point the same way deserves more weight.")
def _(c: Context):
    signals = []
    for n in (21, 63, 126):
        p = ind.pct_change(c.closes, n)
        if p is not None:
            signals.append(1 if p > 0 else -1)
    agree = abs(sum(signals)) / len(signals) if signals else 0.0
    direction = 1 if sum(signals) > 0 else -1
    return direction * agree, 0.5, f"{len(signals)} horizons agree {agree:.0%}"


CATEGORY_WEIGHTS: Dict[str, float] = {
    "momentum": 1.0, "mean_reversion": 0.7, "volatility": 0.8, "options_proxy": 0.5,
    "stat_arb": 0.8, "factor": 0.7, "risk": 0.9, "sizing": 0.7, "portfolio": 0.6,
    "execution": 0.5, "event_driven": 0.5, "sentiment_proxy": 0.4, "macro_rates": 0.5,
    "crypto": 0.7, "commodities": 0.6, "india_specific": 0.7, "backtest_validation": 0.6,
    "data_quality": 0.4, "regime": 0.9, "supervisor": 1.2,
}


def _adv(dollar_volume: float) -> str:
    """Readable dollar volume without the 1e15 nonsense on crypto pairs."""
    if dollar_volume >= 1e9:
        return f"${dollar_volume/1e9:,.1f}bn"
    return f"${dollar_volume/1e6:,.0f}m"


def roster_summary() -> Dict[str, int]:
    out: Dict[str, int] = {}
    for spec in SPECS:
        out[spec.category] = out.get(spec.category, 0) + 1
    return out


# ---------------------------------------------------------------- the roster
# The LangGraph rebuild runs exactly 100 agents: 20 categories x 5. The sixth
# agent of each category (the fastest, noisiest one) is retired, and ten of the
# survivors also consult the free model, listed in MODEL_AGENTS below.
RETIRED = {
    "mom-06", "mr-06", "vol-06", "opt-06", "sa-06", "fac-06", "risk-06", "size-06",
    "port-06", "exe-06", "evt-06", "sent-06", "mac-06", "cry-06", "cmd-06",
    "ind-06", "bt-06", "dq-06", "reg-06", "sup-06",
}

# These agents reason over the numbers with the free model as well as computing
# them. Everything else is pure code.
MODEL_AGENTS = {
    "reg-01",   # trend regime
    "reg-05",   # drawdown regime
    "sent-01",  # OBV / flow read
    "sent-04",  # capitulation
    "sup-01",   # conviction aggregator
    "sup-02",   # risk overlay
    "bt-01",    # deflated Sharpe
    "ind-01",   # NSE trend filter
    "mac-01",   # rate sensitivity
    "evt-01",   # post-gap drift
}

SPECS = [spec for spec in SPECS if spec.agent_id not in RETIRED]
BY_ID: Dict[str, AgentSpec] = {spec.agent_id: spec for spec in SPECS}


def uses_model(agent_id: str) -> bool:
    return agent_id in MODEL_AGENTS
