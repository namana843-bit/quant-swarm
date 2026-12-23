import math
import unittest

from quant import indicators as ind
from quant.agents import SPECS, Context
from quant.data import Series
from quant.supervisor import build_book, decide


def make_series(ticker="TEST", n=400, drift=0.0006):
    closes, dates = [], []
    price = 100.0
    for i in range(n):
        price *= 1 + drift + 0.01 * math.sin(i / 7.0)
        closes.append(price)
        dates.append(f"2025-{(i // 28) % 12 + 1:02d}-{i % 28 + 1:02d}")
    return Series(ticker=ticker, dates=dates, opens=[c * 0.999 for c in closes],
                  highs=[c * 1.01 for c in closes], lows=[c * 0.99 for c in closes],
                  closes=closes, volumes=[1_000_000 + i for i in range(n)])


class IndicatorTests(unittest.TestCase):
    def test_returns_and_sma(self):
        self.assertEqual(ind.sma([1, 2, 3, 4], 2), 3.5)
        self.assertAlmostEqual(ind.rets([100, 110])[0], 0.1)

    def test_drawdown_negative(self):
        self.assertLess(ind.max_drawdown([100, 120, 60, 80]), -0.4)

    def test_rsi_bounds(self):
        value = ind.rsi([100 + i for i in range(20)], 14)
        self.assertGreaterEqual(value, 0)
        self.assertLessEqual(value, 100)


class AgentTests(unittest.TestCase):
    def test_roster_size_and_uniqueness(self):
        self.assertGreaterEqual(len(SPECS), 100)
        self.assertEqual(len({spec.agent_id for spec in SPECS}), len(SPECS))
        self.assertEqual(len({spec.name for spec in SPECS}), len(SPECS))
        self.assertGreaterEqual(len({spec.category for spec in SPECS}), 15)

    def test_every_agent_returns_a_bounded_signal(self):
        series = make_series()
        ctx = Context(series=series, market=make_series("MKT"), peer={"A": make_series("A"), "B": make_series("B"),
                                                                     "C": make_series("C"), "D": make_series("D")})
        fired = 0
        for spec in SPECS:
            signal = spec.run(ctx)
            if signal is None:
                continue
            fired += 1
            self.assertGreaterEqual(signal.score, -1.0)
            self.assertLessEqual(signal.score, 1.0)
            self.assertGreaterEqual(signal.confidence, 0.0)
            self.assertLessEqual(signal.confidence, 1.0)
            self.assertTrue(signal.rationale)
        self.assertGreaterEqual(fired, 110)


class SupervisorTests(unittest.TestCase):
    def test_decide_and_book(self):
        series = make_series()
        ctx = Context(series=series, market=make_series("MKT"), peer={})
        signals = [spec.run(ctx) for spec in SPECS]
        signals = [s for s in signals if s is not None]
        decision = decide(signals)
        self.assertEqual(decision.agents, len(signals))
        self.assertIn(decision.action, ("LONG", "SHORT", "NEUTRAL"))
        book = build_book([decision], {series.ticker: 0.2})
        self.assertLessEqual(sum(row["weight"] for row in book), 0.8 + 1e-9)


if __name__ == "__main__":
    unittest.main()
