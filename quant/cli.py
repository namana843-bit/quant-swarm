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
from typing import Dict, List

from quant import indicators as ind
from quant.agents import SPECS, Context, roster_summary
from quant.backtest import run_walk_forward
from quant.data import MarketData, Series
from quant.supervisor import build_book, decide, summary

UNIVERSES = {
    "default": [
        # US mega cap and benchmarks
        "AAPL", "MSFT", "NVDA", "AMZN", "META", "TSLA", "JPM", "SPY", "QQQ",
        # sectors and macro proxies
        "XLE", "XLF", "XLV", "GLD", "SLV", "USO", "TLT", "SHY", "UUP",
        # India
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "^NSEI", "INR=X",
        # crypto
        "BTC-USD", "ETH-USD",
    ],
}
BENCHMARK = {"default": "SPY"}


class RunLog:
    def __init__(self, path: str):
        self.handle = open(path, "w", encoding="utf-8")

    def event(self, kind: str, **fields) -> None:
        record = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "kind": kind}
        record.update(fields)
        self.handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def cmd_agents(args: argparse.Namespace) -> int:
    print(f"{len(SPECS)} agents in {len(roster_summary())} categories")
    for category, count in roster_summary().items():
        print(f"  {category:<20} {count}")
    if args.verbose:
        for spec in SPECS:
            flag = " [proxy]" if spec.proxy else ""
            print(f"{spec.agent_id:<9} {spec.category:<20} {spec.name}{flag}: {spec.thesis}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    data = MarketData(cache_dir=args.cache, range_="6mo")
    for ticker in ("SPY", "RELIANCE.NS", "BTC-USD"):
        series = data.load(ticker)
        if series is None:
            print(f"{ticker}: FAILED {data.failures.get(ticker, '')}")
            return 1
        print(f"{ticker}: {series.n} bars, last {series.dates[-1]} close {series.last:.2f}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    started = time.time()
    universe = UNIVERSES[args.universe]
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + args.universe
    run_dir = os.path.join(args.out, run_id)
    os.makedirs(run_dir, exist_ok=True)
    log = RunLog(os.path.join(run_dir, "run.jsonl"))
    log.event("run_start", run_id=run_id, universe=args.universe, tickers=len(universe),
              agents=len(SPECS), range=args.range)

    data = MarketData(cache_dir=os.path.join(run_dir, "cache"), range_=args.range)
    series_map: Dict[str, Series] = data.load_many(universe)
    for ticker, series in series_map.items():
        log.event("data_loaded", ticker=ticker, bars=series.n, last_date=series.dates[-1],
                  last_close=round(series.last, 2))
    print(f"data: {len(series_map)}/{len(universe)} tickers loaded "
          f"({', '.join(f'{t}:{s.n}' for t, s in list(series_map.items())[:4])} ...)")
    if data.failures:
        print(f"data failures: {data.failures}")

    market = series_map.get(BENCHMARK.get(args.universe, "SPY")) or next(iter(series_map.values()))
    decisions = []
    all_signals = []
    for ticker, series in series_map.items():
        if ticker == market.ticker:
            peer = {t: s for t, s in series_map.items() if t != ticker}
        else:
            peer = {t: s for t, s in series_map.items() if t != ticker}
        ctx = Context(series=series, market=market, peer=peer)
        signals = [spec.run(ctx) for spec in SPECS]
        signals = [s for s in signals if s is not None]
        decision = decide(signals)
        decisions.append(decision)
        all_signals.extend(signals)
        log.event("ticker_scored", ticker=ticker, agents=len(signals),
                  score=round(decision.score, 4), action=decision.action)
        print(f"  {ticker:<12} {decision.action:<8} score {decision.score:+.3f} "
              f"({len(signals)} agents)")

    vols = {t: ind.ann_vol(ind.rets(s.closes), 60) for t, s in series_map.items()}
    book = build_book(decisions, vols)
    result = summary(decisions, book)

    backtest = run_walk_forward(series_map, market, periods=args.periods, step=21, top_n=3)
    elapsed = round(time.time() - started, 1)

    report = {
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "agents": len(SPECS),
        "categories": roster_summary(),
        "universe": universe,
        "data": {t: s.to_dict() for t, s in series_map.items()},
        "data_failures": data.failures,
        "signals_computed": len(all_signals),
        "decisions": [d.to_dict() for d in decisions],
        "summary": result,
        "book": book,
        "backtest": backtest,
        "elapsed_s": elapsed,
        "simulated": "nothing: every signal is computed from real Yahoo daily bars; agents marked [proxy] use a price-based stand-in for data that is not free",
    }
    with open(os.path.join(run_dir, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1, ensure_ascii=False)
    with open(os.path.join(run_dir, "signals.json"), "w", encoding="utf-8") as handle:
        json.dump([s.to_dict() for s in all_signals], handle, indent=1, ensure_ascii=False)
    with open(os.path.join(run_dir, "decisions.md"), "w", encoding="utf-8") as handle:
        handle.write(_markdown(report))
    log.event("run_end", elapsed_s=elapsed, signals=len(all_signals),
              long=result["counts"].get("LONG", 0), short=result["counts"].get("SHORT", 0),
              backtest_hit_rate=backtest.get("hit_rate"), backtest_mean_excess=backtest.get("mean_excess"))
    log.close()

    print(f"\n{len(SPECS)} agents x {len(series_map)} tickers = {len(all_signals)} signals in {elapsed}s")
    print(f"decisions: {result['counts']}  book: {len(book)} positions, gross {result['gross_exposure']}")
    if backtest.get("periods"):
        print(f"walk-forward: {backtest['period_count']} periods, hit rate {backtest['hit_rate']:.0%}, "
              f"mean excess {backtest['mean_excess']:+.2%} vs {BENCHMARK.get(args.universe)}")
    print(f"report: {os.path.join(run_dir, 'report.json')}")
    return 0


def _markdown(report: dict) -> str:
    lines = [f"# Quant swarm decision - {report['run_id']}", "",
             f"{report['agents']} agents, {len(report['data'])} tickers, {report['signals_computed']} signals, "
             f"{report['elapsed_s']}s.", ""]
    counts = report["summary"]["counts"]
    lines.append(f"**Book:** {counts.get('LONG', 0)} long, {counts.get('SHORT', 0)} short, "
                 f"{counts.get('NEUTRAL', 0)} neutral. Gross exposure "
                 f"{report['summary']['gross_exposure']:.0%} across {report['summary']['positions']} positions.")
    lines.append("")
    lines.append("## Positions")
    lines.append("| ticker | weight | score | vol |")
    lines.append("|---|---|---|---|")
    for row in report["book"]:
        lines.append(f"| {row['ticker']} | {row['weight']:.1%} | {row['score']:+.3f} | {row['vol']:.0%} |")
    lines.append("")
    lines.append("## Strongest signals")
    for decision in sorted(report["decisions"], key=lambda d: -abs(d["score"]))[:5]:
        lines.append(f"### {decision['ticker']} - {decision['action']} ({decision['score']:+.3f})")
        for item in decision["top"][:3]:
            lines.append(f"- {item['name']} ({item['agent']}): {item['why']}")
        if decision["dissent"]:
            worst = decision["dissent"][0]
            lines.append(f"- against: {worst['name']} ({worst['agent']}): {worst['why']}")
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
    parser = argparse.ArgumentParser(prog="quant", description="quant-swarm: 120 quant agents, one book")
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
