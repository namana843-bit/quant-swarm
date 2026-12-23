"""The LangGraph wiring.

    START -> load_data -> (Send x 100) -> agent -> supervisor -> risk_gate
          -> allocator -> backtest -> END

`load_data` fetches the bars once and stores them in shared state. `dispatch`
fans out with LangGraph's Send API: one branch per agent, all 100 in a single
superstep. Each `agent` branch scores the whole universe, so the graph fans in
once at `supervisor`. A MemorySaver checkpoints every superstep, which is what
lets the run be inspected node by node.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from quant import indicators as ind
from quant.agents import BY_ID, MODEL_AGENTS, SPECS, Context, Signal, roster_summary
from quant.backtest import run_walk_forward
from quant.data import MarketData, Series
from quant.llm import LLM
from quant.state import SwarmState
from quant.supervisor import build_book, decide, summary
from quant.tools import TOOL_SCHEMAS, ToolBox

UNIVERSES = {
    "default": [
        "AAPL", "MSFT", "NVDA", "AMZN", "META", "TSLA", "JPM", "SPY", "QQQ",
        "XLE", "XLF", "XLV", "GLD", "SLV", "USO", "TLT", "SHY", "UUP",
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "^NSEI", "INR=X",
        "BTC-USD", "ETH-USD",
    ],
}
BENCHMARK = {"default": "SPY"}


def model_prompt(spec, numeric) -> str:
    """The exact prompt a reasoning agent sends. Shared with scripts/warm_model.py
    so a warmed cache is hit by the graph byte for byte."""
    ranked = sorted(numeric.values(), key=lambda s: s.score)
    facts = "\n".join(f"{s.ticker}: score {s.score:+.2f} ({s.rationale})" for s in (ranked[:5] + ranked[-5:]))
    return (
        f"You are the {spec.name} agent in a quant desk. Thesis: {spec.thesis}\n"
        f"Your numeric readings across the universe:\n{facts}\n\n"
        "Give a regime read and small adjustments for the names you have an opinion on. "
        'Reply with JSON only: {"regime":"one sentence","adjustments":{"TICKER":0.2},'
        '"rationale":"one sentence"}'
    )


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def build_graph(llm: LLM, cache_dir: str = "runs/cache", range_: str = "2y", universe_key: str = "default",
                periods: int = 10):
    # Every reasoning agent pulls one tool result of its own before it thinks:
    # that call goes through the same tool layer, is timed, and is logged.
    PREFETCH = {
        "reg-01": ("get_macro_series", {"series_id": "sp500"}),
        "reg-05": ("run_backtest", {"strategy": "momentum", "ticker": "SPY"}),
        "sent-01": ("get_news", {"ticker": "SPY", "limit": 4}),
        "sent-04": ("compute_indicator", {"name": "rsi14", "ticker": "SPY"}),
        "sup-01": ("fetch_prices", {"ticker": "SPY", "range": "1y"}),
        "sup-02": ("compute_indicator", {"name": "vol60", "ticker": "SPY"}),
        "bt-01": ("run_backtest", {"strategy": "mean_reversion", "ticker": "SPY"}),
        "ind-01": ("get_macro_series", {"series_id": "nifty"}),
        "mac-01": ("get_macro_series", {"series_id": "us10y"}),
        "evt-01": ("get_news", {"ticker": "NVDA", "limit": 4}),
    }
    universe = UNIVERSES[universe_key]
    benchmark = BENCHMARK.get(universe_key, "SPY")
    toolbox = ToolBox(cache_dir=os.path.join(cache_dir, "tools"), range_=range_)

    # -- nodes ---------------------------------------------------------------
    def load_data(state: SwarmState) -> dict:
        started = time.time()
        market = MarketData(cache_dir=cache_dir, range_=range_)
        bars = market.load_many(universe)
        logs = [{"ts": _now(), "node": "load_data", "tickers": len(bars),
                 "failed": market.failures, "ms": int((time.time() - started) * 1000)}]
        return {"bars": bars, "universe": list(bars.keys()), "logs": logs}

    def dispatch(state: SwarmState):
        return [Send("agent", {"agent_id": spec.agent_id, "bars": state["bars"],
                               "universe": state.get("universe", [])}) for spec in SPECS]

    def run_agent(payload: dict) -> dict:
        agent_id = payload["agent_id"]
        spec = BY_ID[agent_id]
        bars: Dict[str, Series] = payload["bars"]
        universe: List[str] = payload.get("universe", list(bars.keys()))
        market = bars.get(benchmark) or next(iter(bars.values()))
        started = time.time()
        signals: List[dict] = []
        numeric: Dict[str, Signal] = {}
        for ticker, series in bars.items():
            peer = {t: s for t, s in bars.items() if t != ticker}
            ctx = Context(series=series, market=market, peer=peer)
            signal = spec.run(ctx)
            if signal is None:
                continue
            numeric[ticker] = signal
            signals.append(signal.to_dict())
        model_note = None
        model_ms = 0
        tool_logs = []
        if agent_id in MODEL_AGENTS and numeric:
            prompt = model_prompt(spec, numeric)
            prefetch = PREFETCH.get(agent_id)
            if prefetch:
                tool_result, tool_log = toolbox.call(agent_id, prefetch[0], prefetch[1])
                tool_logs.append(tool_log)
                prompt += ("\n\nTool result (%s %s): %s"
                           % (prefetch[0], prefetch[1], json.dumps(tool_result)[:600]))
            model_started = time.time()
            messages = [{"role": "system", "content": "You are a quant research agent. Use the tools to check facts before answering."},
                        {"role": "user", "content": prompt}]
            reply = None
            for _round in range(3):
                message = llm.chat(messages, tools=TOOL_SCHEMAS, max_tokens=500)
                if not message:
                    break
                calls = message.get("tool_calls") or []
                if not calls:
                    text = (message.get("content") or "").strip()
                    start, end = text.find("{"), text.rfind("}")
                    if start != -1 and end != -1:
                        try:
                            reply = json.loads(text[start:end + 1])
                        except json.JSONDecodeError:
                            reply = None
                    break
                messages.append({"role": "assistant", "content": message.get("content") or "",
                                 "tool_calls": calls})
                for call in calls[:3]:
                    function = call.get("function") or {}
                    name = function.get("name") or ""
                    try:
                        arguments = json.loads(function.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        arguments = {}
                    result, tool_log = toolbox.call(agent_id, name, arguments)
                    tool_logs.append(tool_log)
                    messages.append({"role": "tool", "tool_call_id": call.get("id") or name,
                                     "content": json.dumps(result)[:900]})
            model_ms = int((time.time() - model_started) * 1000)
            if reply:
                regime = str(reply.get("regime", ""))[:200]
                rationale = str(reply.get("rationale", ""))[:200]
                model_note = f"{regime} {rationale}".strip()
                for ticker, delta in (reply.get("adjustments") or {}).items():
                    try:
                        shift = max(-0.3, min(0.3, float(delta)))
                    except (TypeError, ValueError):
                        continue
                    if ticker in numeric:
                        updated = numeric[ticker]
                        updated.score = ind.clamp(updated.score + shift)
                        updated.rationale = f"{updated.rationale}; model: {model_note[:80]}"
                signals = [numeric[t].to_dict() for t in numeric]
        log = {"ts": _now(), "node": "agent", "agent_id": agent_id, "category": spec.category,
               "tickers": len(signals), "used_model": agent_id in MODEL_AGENTS,
               "model_ok": bool(model_note), "model_ms": model_ms,
               "ms": int((time.time() - started) * 1000)}
        update = {"signals": signals, "logs": [log] + tool_logs}
        if agent_id in MODEL_AGENTS:
            update["model_calls"] = [{"agent_id": agent_id, "ok": bool(model_note),
                                      "ms": model_ms, "tools": len(tool_logs),
                                      "tool_names": sorted({t["tool"] for t in tool_logs}),
                                      "note": model_note or llm.last_error}]
        return update

    def supervisor(state: SwarmState) -> dict:
        started = time.time()
        by_ticker: Dict[str, List[Signal]] = {}
        for row in state.get("signals", []):
            signal = Signal(**{key: row[key] for key in ("agent_id", "name", "category", "ticker",
                                                          "score", "confidence", "rationale")})
            by_ticker.setdefault(signal.ticker, []).append(signal)
        decisions = [decide(signals) for _, signals in sorted(by_ticker.items())]
        log = {"ts": _now(), "node": "supervisor", "tickers": len(decisions),
               "signals": sum(len(v) for v in by_ticker.values()),
               "ms": int((time.time() - started) * 1000)}
        return {"decisions": [d.to_dict() for d in decisions], "logs": [log]}

    def risk_gate(state: SwarmState) -> dict:
        """A real overlay: names in a deep drawdown or with a high vol get their
        conviction cut before the allocator sees them."""
        started = time.time()
        bars: Dict[str, Series] = state["bars"]
        gated = []
        for decision in state.get("decisions", []):
            row = dict(decision)
            series = bars.get(row["ticker"])
            if series is not None and series.n > 60:
                drawdown = series.closes[-1] / max(series.closes[-120:]) - 1
                vol = ind.ann_vol(ind.rets(series.closes), 60)
                penalty = 1.0
                if drawdown < -0.20:
                    penalty *= 0.6
                if vol > 0.60:
                    penalty *= 0.7
                row["score"] = round(row["score"] * penalty, 4)
                row["gate"] = round(penalty, 2)
                row["action"] = "LONG" if row["score"] > 0.12 else ("SHORT" if row["score"] < -0.12 else "NEUTRAL")
            gated.append(row)
        log = {"ts": _now(), "node": "risk_gate", "tickers": len(gated),
               "ms": int((time.time() - started) * 1000)}
        return {"decisions": gated, "logs": [log]}

    def allocator(state: SwarmState) -> dict:
        started = time.time()
        bars: Dict[str, Series] = state["bars"]
        vols = {t: ind.ann_vol(ind.rets(s.closes), 60) for t, s in bars.items()}
        class _D:
            def __init__(self, row):
                self.ticker = row["ticker"]
                self.score = row["score"]
                self.action = row["action"]
                self.confidence = row.get("confidence", 0.0)
        book = build_book([_D(row) for row in state.get("decisions", [])], vols)
        log = {"ts": _now(), "node": "allocator", "positions": len(book),
               "ms": int((time.time() - started) * 1000)}
        return {"book": book, "logs": [log]}

    def backtest(state: SwarmState) -> dict:
        started = time.time()
        bars: Dict[str, Series] = state["bars"]
        market = bars.get(benchmark) or next(iter(bars.values()))
        result = run_walk_forward(bars, market, periods=periods, step=21, top_n=3)
        log = {"ts": _now(), "node": "backtest", "periods": result.get("period_count", 0),
               "hit_rate": result.get("hit_rate"), "ms": int((time.time() - started) * 1000)}
        return {"backtest": result, "logs": [log]}

    def report(state: SwarmState) -> dict:
        class _D:
            def __init__(self, row):
                self.ticker = row["ticker"]
                self.score = row["score"]
                self.action = row["action"]
                self.confidence = row.get("confidence", 0.0)
        result = summary([_D(row) for row in state.get("decisions", [])], state.get("book", []))
        tool_rows = [log for log in state.get("logs", []) if log.get("node") == "tool"]
        by_tool: Dict[str, int] = {}
        for row in tool_rows:
            by_tool[row.get("tool", "?")] = by_tool.get(row.get("tool", "?"), 0) + 1
        result["agents"] = len(SPECS)
        result["tool_calls"] = len(tool_rows)
        result["tool_calls_by_name"] = by_tool
        result["agents_that_used_tools"] = len({row.get("agent_id") for row in tool_rows})
        result["categories"] = roster_summary()
        result["model"] = {"endpoint": llm.base_url, "name": llm.model, "stats": llm.stats.snapshot()}
        return {"summary": result, "logs": [{"ts": _now(), "node": "report", "ms": 0}]}

    # -- wiring --------------------------------------------------------------
    graph = StateGraph(SwarmState)
    graph.add_node("load_data", load_data)
    graph.add_node("agent", run_agent)
    graph.add_node("supervisor", supervisor)
    graph.add_node("risk_gate", risk_gate)
    graph.add_node("allocator", allocator)
    graph.add_node("backtest", backtest)
    graph.add_node("report", report)

    graph.add_edge(START, "load_data")
    graph.add_conditional_edges("load_data", dispatch, ["agent"])
    graph.add_edge("agent", "supervisor")
    graph.add_edge("supervisor", "risk_gate")
    graph.add_edge("risk_gate", "allocator")
    graph.add_edge("allocator", "backtest")
    graph.add_edge("backtest", "report")
    graph.add_edge("report", END)

    return graph.compile(checkpointer=MemorySaver())
