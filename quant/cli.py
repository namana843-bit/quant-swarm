"""quant-swarm command line.

    python -m quant agents
    python -m quant doctor
    python -m quant run --universe default --out runs
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import List

from quant.agents import MODEL_AGENTS, SPECS, roster_summary
from quant.data import MarketData
from quant.graph import UNIVERSES, build_graph
from quant.llm import LLM


def cmd_agents(args: argparse.Namespace) -> int:
    print(f"{len(SPECS)} agents in {len(roster_summary())} categories "
          f"({len(MODEL_AGENTS)} of them also consult the model)")
    for category, count in roster_summary().items():
        names = [s.name for s in SPECS if s.category == category]
        print(f"  {category:<20} {count}  {', '.join(names)}")
    if args.verbose:
        for spec in SPECS:
            flags = []
            if spec.proxy:
                flags.append("proxy")
            if spec.agent_id in MODEL_AGENTS:
                flags.append("model")
            print(f"{spec.agent_id:<9} {spec.category:<20} {spec.name} [{', '.join(flags) or 'code'}]: {spec.thesis}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    data = MarketData(cache_dir=args.cache, range_="6mo")
    for ticker in ("SPY", "RELIANCE.NS", "BTC-USD"):
        series = data.load(ticker)
        if series is None:
            print(f"{ticker}: FAILED {data.failures.get(ticker, '')}")
            return 1
        print(f"{ticker}: {series.n} bars, last {series.dates[-1]} close {series.last:.2f}")
    llm = LLM()
    reply = llm.complete([{"role": "user", "content": "Reply with the single word: READY"}], max_tokens=12)
    if reply is None:
        print(f"model endpoint FAILED ({llm.base_url}): {llm.last_error}")
        return 1
    print(f"model ok at {llm.base_url} (model={llm.model}): {reply[:40]!r}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    started = time.time()
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + args.universe
    run_dir = os.path.join(args.out, run_id)
    os.makedirs(run_dir, exist_ok=True)

    llm = LLM()
    graph = build_graph(llm, cache_dir=os.path.join(run_dir, "cache"), range_=args.range,
                        universe_key=args.universe, periods=args.periods)
    config = {"configurable": {"thread_id": run_id}, "recursion_limit": 50}
    final = graph.invoke({"run_id": run_id, "signals": [], "logs": [], "model_calls": []}, config=config)
    elapsed = round(time.time() - started, 1)

    bars = final.get("bars", {})
    signals = final.get("signals", [])
    logs = final.get("logs", [])
    decisions = final.get("decisions", [])
    book = final.get("book", [])
    result = final.get("summary", {})
    backtest = final.get("backtest", {})

    report = {
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "graph": ["load_data", "agent x100 (Send fan-out)", "supervisor", "risk_gate",
                  "allocator", "backtest", "report"],
        "agents": len(SPECS),
        "model_agents": sorted(MODEL_AGENTS),
        "categories": roster_summary(),
        "universe": list(bars.keys()),
        "bars": {t: s.to_dict() for t, s in bars.items()},
        "signals_computed": len(signals),
        "decisions": decisions,
        "book": book,
        "summary": result,
        "backtest": backtest,
        "model": {"endpoint": llm.base_url, "name": llm.model, "stats": llm.stats.snapshot(),
                  "calls": final.get("model_calls", [])},
        "logs": logs,
        "elapsed_s": elapsed,
        "simulated": ("nothing: prices are real Yahoo daily bars and every numeric signal is "
                      "computed in code; 10 named agents additionally consult a free model"),
    }
    with open(os.path.join(run_dir, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1, ensure_ascii=False)
    with open(os.path.join(run_dir, "signals.json"), "w", encoding="utf-8") as handle:
        json.dump(signals, handle, indent=1, ensure_ascii=False)
    with open(os.path.join(run_dir, "run.jsonl"), "w", encoding="utf-8") as handle:
        for record in logs:
            handle.write(json.dumps(record) + "\n")
        for call in final.get("model_calls", []):
            handle.write(json.dumps({"node": "model", **call}) + "\n")
    with open(os.path.join(run_dir, "decisions.md"), "w", encoding="utf-8") as handle:
        handle.write(_markdown(report))

    print(f"agents: {len(SPECS)} ({len(MODEL_AGENTS)} used the model)")
    print(f"data:   {len(bars)} tickers, {sum(s.n for s in bars.values())} bars")
    print(f"signals: {len(signals)} in {elapsed}s")
    print(f"tool calls: {result.get('tool_calls', 0)} from {result.get('agents_that_used_tools', 0)} agents "
          f"{result.get('tool_calls_by_name', {})}")
    print(f"decisions: {result.get('counts')}  book: {len(book)} positions, gross {result.get('gross_exposure')}")
    if backtest.get("periods"):
        print(f"walk-forward: {backtest['period_count']} periods, hit rate {backtest['hit_rate']:.0%}, "
              f"mean excess {backtest['mean_excess']:+.2%}")
    print(f"report: {os.path.join(run_dir, 'report.json')}")
    return 0


def _markdown(report: dict) -> str:
    counts = report["summary"].get("counts", {})
    lines = [f"# Quant swarm decision - {report['run_id']}", "",
             f"{report['agents']} agents ({len(report['model_agents'])} consult the model), "
             f"{len(report['universe'])} tickers, {report['signals_computed']} signals, {report['elapsed_s']}s.", "",
             f"**Book:** {counts.get('LONG', 0)} long, {counts.get('SHORT', 0)} short, "
             f"{counts.get('NEUTRAL', 0)} neutral. Gross {report['summary'].get('gross_exposure', 0):.0%} "
             f"across {report['summary'].get('positions', 0)} positions.", "",
             "## Positions", "| ticker | weight | score | vol |", "|---|---|---|---|"]
    for row in report["book"]:
        lines.append(f"| {row['ticker']} | {row['weight']:.1%} | {row['score']:+.3f} | {row['vol']:.0%} |")
    lines += ["", "## Strongest signals"]
    for decision in sorted(report["decisions"], key=lambda d: -abs(d["score"]))[:5]:
        lines.append(f"### {decision['ticker']} - {decision['action']} ({decision['score']:+.3f})")
        for item in decision["top"][:3]:
            lines.append(f"- {item['name']} ({item['agent']}): {item['why']}")
        if decision.get("dissent"):
            worst = decision["dissent"][0]
            lines.append(f"- against: {worst['name']} ({worst['agent']}): {worst['why']}")
        lines.append("")
    model = report["model"]
    lines.append("## Model use")
    lines.append(f"{len(report['model_agents'])} of {report['agents']} agents called the model at "
                 f"{model['endpoint']} ({model['name']}): {model['stats']['calls']} calls, "
                 f"{model['stats']['failures']} failures.")
    lines.append(f"Tool calls: {report['summary'].get('tool_calls', 0)} from "
                 f"{report['summary'].get('agents_that_used_tools', 0)} agents "
                 f"{report['summary'].get('tool_calls_by_name', {})}.")
    lines.append("")
    bt = report["backtest"]
    lines.append("## Walk-forward check")
    if bt.get("periods"):
        lines.append(f"{bt['period_count']} rebalances of 21 trading days: hit rate {bt['hit_rate']:.0%}, "
                     f"mean excess {bt['mean_excess']:+.2%} vs benchmark, mean return {bt['mean_return']:+.2%}.")
        lines.append(f"\n_{bt['note']}_")
    else:
        lines.append(f"not run: {bt.get('error')}")
    return "\n".join(lines) + "\n"


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="quant", description="quant-swarm on LangGraph: 100 agents, one book")
    sub = parser.add_subparsers(dest="command", required=True)

    agents = sub.add_parser("agents")
    agents.add_argument("--verbose", action="store_true")
    agents.set_defaults(func=cmd_agents)

    doctor = sub.add_parser("doctor")
    doctor.add_argument("--cache", default="runs/cache")
    doctor.set_defaults(func=cmd_doctor)

    run = sub.add_parser("run")
    run.add_argument("--universe", default="default", choices=list(UNIVERSES))
    run.add_argument("--out", default="runs")
    run.add_argument("--range", default="2y")
    run.add_argument("--periods", type=int, default=10)
    run.set_defaults(func=cmd_run)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
