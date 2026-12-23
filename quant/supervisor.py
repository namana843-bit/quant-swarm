"""The allocator: turns 120 agent opinions into one decision per name.

Score for a ticker = sum(weight_category * confidence * score) / sum(weight_category * confidence).
Confidence is the mean confidence of the agents that fired. The book then sizes
the longs by score and inverse volatility, with a cap.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from quant.agents import CATEGORY_WEIGHTS, Signal
from quant import indicators as ind


@dataclass
class Decision:
    ticker: str
    score: float
    confidence: float
    action: str
    agents: int
    by_category: Dict[str, float] = field(default_factory=dict)
    top: List[dict] = field(default_factory=list)
    dissent: List[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"ticker": self.ticker, "score": round(self.score, 4),
                "confidence": round(self.confidence, 3), "action": self.action,
                "agents": self.agents,
                "by_category": {k: round(v, 3) for k, v in self.by_category.items()},
                "top": self.top, "dissent": self.dissent}


NON_DIRECTIONAL = {"data_quality"}
# categories whose job is plumbing, not opinion: they never appear as "top signals"
STRUCTURAL = {"data_quality", "execution", "backtest_validation", "sizing", "portfolio"}


def decide(signals: List[Signal], long_threshold: float = 0.12) -> Decision:
    """Data-quality agents gate the score instead of voting on direction."""
    ticker = signals[0].ticker if signals else ""
    quality = [s.score for s in signals if s.category in NON_DIRECTIONAL]
    quality_multiplier = max(0.0, min(1.0, ind.mean(quality))) if quality else 1.0
    weighted, weight_sum = 0.0, 0.0
    by_category: Dict[str, List[float]] = {}
    for signal in signals:
        if signal.category in NON_DIRECTIONAL:
            by_category.setdefault(signal.category, []).append(signal.score)
            continue
        weight = CATEGORY_WEIGHTS.get(signal.category, 0.5) * max(signal.confidence, 0.05)
        weighted += weight * signal.score
        weight_sum += weight
        by_category.setdefault(signal.category, []).append(signal.score)
    score = (weighted / weight_sum if weight_sum else 0.0) * quality_multiplier
    confidence = ind.mean([s.confidence for s in signals]) if signals else 0.0
    action = "LONG" if score > long_threshold else ("SHORT" if score < -long_threshold else "NEUTRAL")
    directional = [s for s in signals if s.category not in STRUCTURAL]
    ranked = sorted(directional, key=lambda s: s.score)
    return Decision(
        ticker=ticker, score=score, confidence=confidence, action=action, agents=len(signals),
        by_category={k: ind.mean(v) for k, v in by_category.items()},
        top=[{"agent": s.agent_id, "name": s.name, "category": s.category,
              "score": round(s.score, 3), "why": s.rationale} for s in ranked[-4:][::-1]],
        dissent=[{"agent": s.agent_id, "name": s.name, "category": s.category,
                  "score": round(s.score, 3), "why": s.rationale} for s in ranked[:2]],
    )


def build_book(decisions: List[Decision], vols: Dict[str, float], max_weight: float = 0.25,
               gross: float = 0.8) -> List[dict]:
    longs = [d for d in decisions if d.action == "LONG"]
    raw = []
    for decision in longs:
        vol = vols.get(decision.ticker) or 0.3
        raw.append((decision, max(decision.score, 0.01) * (1.0 / max(vol, 0.05))))
    total = sum(weight for _, weight in raw)
    book = []
    for decision, weight in raw:
        w = min(max_weight, gross * weight / total) if total else 0.0
        book.append({"ticker": decision.ticker, "weight": round(w, 4), "score": round(decision.score, 3),
                     "vol": round(vols.get(decision.ticker, 0.0), 3)})
    book.sort(key=lambda row: -row["weight"])
    return book


def summary(decisions: List[Decision], book: List[dict]) -> dict:
    counts: Dict[str, int] = {}
    for decision in decisions:
        counts[decision.action] = counts.get(decision.action, 0) + 1
    longs = sorted([d for d in decisions if d.action == "LONG"], key=lambda d: -d.score)[:5]
    shorts = sorted([d for d in decisions if d.action == "SHORT"], key=lambda d: d.score)[:5]
    return {
        "counts": counts,
        "top_longs": [{"ticker": d.ticker, "score": round(d.score, 3), "confidence": round(d.confidence, 2)} for d in longs],
        "top_shorts": [{"ticker": d.ticker, "score": round(d.score, 3), "confidence": round(d.confidence, 2)} for d in shorts],
        "gross_exposure": round(sum(row["weight"] for row in book), 3),
        "positions": len(book),
    }
