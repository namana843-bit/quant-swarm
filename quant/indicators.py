"""Indicator maths, standard library only.

Every function takes plain lists of floats and returns a float or a list. No
numpy, so the same code runs on a bare server.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence


def rets(closes: Sequence[float]) -> List[float]:
    out = []
    for i in range(1, len(closes)):
        prev = closes[i - 1]
        if prev:
            out.append(closes[i] / prev - 1.0)
    return out


def sma(values: Sequence[float], n: int) -> Optional[float]:
    if len(values) < n:
        return None
    window = values[-n:]
    return sum(window) / n


def ema(values: Sequence[float], n: int) -> Optional[float]:
    if len(values) < n:
        return None
    k = 2.0 / (n + 1)
    value = sum(values[:n]) / n
    for price in values[n:]:
        value = price * k + value * (1 - k)
    return value


def std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(var)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def zscore(values: Sequence[float], lookback: int) -> Optional[float]:
    if len(values) < lookback:
        return None
    window = list(values[-lookback:])
    sd = std(window)
    if sd == 0:
        return 0.0
    return (window[-1] - mean(window)) / sd


def pct_change(values: Sequence[float], n: int) -> Optional[float]:
    if len(values) <= n or not values[-1 - n]:
        return None
    return values[-1] / values[-1 - n] - 1.0


def rsi(closes: Sequence[float], n: int = 14) -> Optional[float]:
    if len(closes) <= n:
        return None
    gains, losses = 0.0, 0.0
    for i in range(len(closes) - n, len(closes)):
        delta = closes[i] - closes[i - 1]
        gains += max(delta, 0.0)
        losses += max(-delta, 0.0)
    if losses == 0:
        return 100.0
    rs = gains / losses
    return 100 - 100 / (1 + rs)


def atr(highs: Sequence[float], lows: Sequence[float], closes: Sequence[float], n: int = 14) -> Optional[float]:
    if len(closes) <= n:
        return None
    ranges = []
    for i in range(len(closes) - n, len(closes)):
        ranges.append(max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1])))
    return sum(ranges) / len(ranges)


def rolling_vol(returns: Sequence[float], n: int = 20) -> float:
    if len(returns) < n:
        return std(returns)
    return std(returns[-n:])


def ann_vol(returns: Sequence[float], n: int = 60) -> float:
    return rolling_vol(returns, n) * math.sqrt(252)


def max_drawdown(closes: Sequence[float]) -> float:
    peak, worst = -1e18, 0.0
    for price in closes:
        peak = max(peak, price)
        if peak > 0:
            worst = min(worst, price / peak - 1.0)
    return worst


def ulcer(closes: Sequence[float]) -> float:
    peak, total = -1e18, 0.0
    for price in closes:
        peak = max(peak, price)
        if peak > 0:
            total += (price / peak - 1.0) ** 2
    return math.sqrt(total / max(len(closes), 1))


def beta(asset: Sequence[float], market: Sequence[float]) -> float:
    n = min(len(asset), len(market))
    if n < 30:
        return 0.0
    a, m = asset[-n:], market[-n:]
    ma, mm = mean(a), mean(m)
    cov = sum((a[i] - ma) * (m[i] - mm) for i in range(n)) / (n - 1)
    var = sum((m[i] - mm) ** 2 for i in range(n)) / (n - 1)
    return cov / var if var else 0.0


def corr(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    if n < 10:
        return 0.0
    x, y = a[-n:], b[-n:]
    sx, sy = std(x), std(y)
    if not sx or not sy:
        return 0.0
    mx, my = mean(x), mean(y)
    return sum((x[i] - mx) * (y[i] - my) for i in range(n)) / ((n - 1) * sx * sy)


def sharpe(returns: Sequence[float], periods: int = 252) -> float:
    if len(returns) < 20:
        return 0.0
    sd = std(returns)
    return (mean(returns) / sd) * math.sqrt(periods) if sd else 0.0


def downside_dev(returns: Sequence[float]) -> float:
    neg = [min(r, 0.0) for r in returns]
    return math.sqrt(sum(r * r for r in neg) / max(len(neg), 1))


def var_cvar(returns: Sequence[float], level: float = 0.05):
    if len(returns) < 30:
        return 0.0, 0.0
    ordered = sorted(returns)
    index = max(0, int(len(ordered) * level) - 1)
    var = ordered[index]
    tail = ordered[: index + 1]
    return var, mean(tail)


def skew(returns: Sequence[float]) -> float:
    if len(returns) < 20:
        return 0.0
    m, sd = mean(returns), std(returns)
    if not sd:
        return 0.0
    return sum(((r - m) / sd) ** 3 for r in returns) / len(returns)


def kurtosis(returns: Sequence[float]) -> float:
    if len(returns) < 20:
        return 0.0
    m, sd = mean(returns), std(returns)
    if not sd:
        return 0.0
    return sum(((r - m) / sd) ** 4 for r in returns) / len(returns) - 3.0


def obv(closes: Sequence[float], volumes: Sequence[float]) -> List[float]:
    out = [0.0]
    for i in range(1, len(closes)):
        step = volumes[i] if closes[i] > closes[i - 1] else (-volumes[i] if closes[i] < closes[i - 1] else 0.0)
        out.append(out[-1] + step)
    return out


def bollinger_z(closes: Sequence[float], n: int = 20) -> Optional[float]:
    if len(closes) < n:
        return None
    window = list(closes[-n:])
    sd = std(window)
    if not sd:
        return 0.0
    mid = mean(window)
    return (closes[-1] - mid) / (2 * sd)


def gap_stats(opens: Sequence[float], closes: Sequence[float]) -> float:
    if len(closes) < 60:
        return 0.0
    gaps = [abs(opens[i] / closes[i - 1] - 1) for i in range(len(closes) - 60, len(closes)) if closes[i - 1]]
    return mean(gaps)


def turnover(volumes: Sequence[float], n: int = 20) -> float:
    if len(volumes) < n * 2:
        return 0.0
    recent, base = mean(volumes[-n:]), mean(volumes[-n * 2:-n])
    return recent / base if base else 1.0


def distance_from_high(closes: Sequence[float], n: int = 252) -> float:
    window = closes[-n:]
    high = max(window) if window else 0.0
    return closes[-1] / high - 1.0 if high else 0.0


def distance_from_low(closes: Sequence[float], n: int = 252) -> float:
    window = closes[-n:]
    low = min(window) if window else 0.0
    return closes[-1] / low - 1.0 if low else 0.0


def linear_trend(values: Sequence[float], n: int = 60) -> float:
    window = list(values[-n:])
    m = len(window)
    if m < 5:
        return 0.0
    xs = list(range(m))
    mx, my = mean(xs), mean(window)
    denom = sum((x - mx) ** 2 for x in xs)
    if not denom:
        return 0.0
    slope = sum((xs[i] - mx) * (window[i] - my) for i in range(m)) / denom
    return slope / my if my else 0.0


def clamp(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def squash(value: float, scale: float) -> float:
    """Map an unbounded reading into -1..1 without hard clipping artefacts."""
    if scale == 0:
        return 0.0
    return clamp(math.tanh(value / scale))
