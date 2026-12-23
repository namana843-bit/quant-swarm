"""Shared graph state.

LangGraph merges each node's partial update into this dict. Keys that collect
work from the 100 parallel agent nodes use an additive reducer so they cannot
clobber each other.
"""
from __future__ import annotations

from typing import Annotated, Any, Dict, List, TypedDict


def add(existing: List[Any], new: List[Any]) -> List[Any]:
    return (existing or []) + (new or [])


class SwarmState(TypedDict, total=False):
    run_id: str
    universe: List[str]
    bars: Dict[str, Any]
    signals: Annotated[List[dict], add]
    logs: Annotated[List[dict], add]
    model_calls: Annotated[List[dict], add]
    decisions: List[dict]
    book: List[dict]
    backtest: dict
    summary: dict
