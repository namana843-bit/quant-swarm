import math
import unittest

from quant import indicators as ind
from quant.agents import MODEL_AGENTS, SPECS, Context, roster_summary
from quant.data import Series
from quant.supervisor import build_book, decide
from quant.tools import TOOL_SCHEMAS, ToolBox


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


class RosterTests(unittest.TestCase):
    def test_exactly_one_hundred_agents(self):
        self.assertEqual(len(SPECS), 100)

    def test_ids_and_names_unique(self):
        self.assertEqual(len({s.agent_id for s in SPECS}), 100)
        self.assertEqual(len({s.name for s in SPECS}), 100)

    def test_twenty_categories_of_five(self):
        summary = roster_summary()
        self.assertEqual(len(summary), 20)
        self.assertTrue(all(count == 5 for count in summary.values()))

    def test_ten_agents_use_the_model(self):
        self.assertEqual(len(MODEL_AGENTS), 10)
        self.assertTrue(all(any(s.agent_id == a for s in SPECS) for a in MODEL_AGENTS))

    def test_every_agent_returns_a_bounded_signal(self):
        ctx = Context(series=make_series(), market=make_series("MKT"),
                      peer={"A": make_series("A"), "B": make_series("B"),
                            "C": make_series("C"), "D": make_series("D")})
        fired = 0
        for spec in SPECS:
            signal = spec.run(ctx)
            if signal is None:
                continue
            fired += 1
            self.assertGreaterEqual(signal.score, -1.0)
            self.assertLessEqual(signal.score, 1.0)
            self.assertTrue(signal.rationale)
        self.assertGreaterEqual(fired, 95)


class SupervisorTests(unittest.TestCase):
    def test_book_respects_caps(self):
        ctx = Context(series=make_series(), market=make_series("MKT"), peer={})
        signals = [s for s in (spec.run(ctx) for spec in SPECS) if s is not None]
        decision = decide(signals)
        book = build_book([decision], {"TEST": 0.2})
        self.assertLessEqual(sum(row["weight"] for row in book), 0.8 + 1e-9)
        self.assertTrue(all(row["weight"] <= 0.25 + 1e-9 for row in book))


class ToolTests(unittest.TestCase):
    def test_five_tools_are_declared(self):
        names = {tool["function"]["name"] for tool in TOOL_SCHEMAS}
        self.assertEqual(names, {"fetch_prices", "compute_indicator", "get_news",
                                 "get_macro_series", "run_backtest"})

    def test_unknown_tool_is_logged_as_a_failure(self):
        box = ToolBox(cache_dir="/tmp/quant-test-cache")
        result, log = box.call("agent-x", "no_such_tool", {})
        self.assertIn("error", result)
        self.assertFalse(log["ok"])
        self.assertEqual(log["agent_id"], "agent-x")


if __name__ == "__main__":
    unittest.main()
