"""Warm the model cache for the reasoning agents.

The free tier allows about one reply every 45 seconds per network, and the graph
needs ten replies. This script sends the same prompts the graph sends, one every
--interval seconds, so a later run finds them cached and finishes in seconds.
Run it as many times as needed; it only asks for what is not cached yet.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant.agents import BY_ID, MODEL_AGENTS, Context
from quant.data import MarketData
from quant.graph import UNIVERSES, build_graph, model_prompt  # noqa: F401  (build_graph imported for parity)
from quant.llm import LLM


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="runs/warm-cache")
    parser.add_argument("--interval", type=float, default=46.0)
    parser.add_argument("--budget", type=int, default=2, help="network calls to attempt this pass")
    parser.add_argument("--range", default="2y")
    args = parser.parse_args()

    llm = LLM(min_interval_s=args.interval, max_retries=1)
    bars = MarketData(cache_dir=args.cache_dir, range_=args.range).load_many(UNIVERSES["default"])
    market = bars.get("SPY") or next(iter(bars.values()))
    done = 0
    for agent_id in sorted(MODEL_AGENTS):
        if done >= args.budget:
            break
        spec = BY_ID[agent_id]
        numeric = {}
        for ticker, series in bars.items():
            peer = {t: s for t, s in bars.items() if t != ticker}
            signal = spec.run(Context(series=series, market=market, peer=peer))
            if signal is not None:
                numeric[ticker] = signal
        prompt = model_prompt(spec, numeric)
        key = llm._key([{"role": "user", "content": prompt}])
        if key in llm._cache:
            print(f"{agent_id}: already cached")
            continue
        reply = llm.complete_json([{"role": "user", "content": prompt}], max_tokens=350)
        print(f"{agent_id}: {'ok' if reply else 'failed ' + llm.last_error}")
        done += 1
        time.sleep(2)
    print(f"cache size: {len(llm._cache)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
