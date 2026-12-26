"""Unified trace schema + JSONL store (ORPick §8 trace contract).

A trace must answer: what was the input, which formulation/recipe was chosen and *why*
(per-action risk upper bound p-bar and predicted utility), tool versions/params, when it
timed out, what certificate came back, and why verification passed/failed. These are the
reliable training signals for ORPick-Flow and ORPick-RSI.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ActionScore:
    recipe: str
    p_bar: float                        # calibrated failure-risk upper bound
    predicted_utility: float
    predicted_time: Optional[float] = None
    feasible_under_rho: bool = True


@dataclass
class Trace:
    instance_uid: str
    family: str
    rho: float
    budget_time: float
    candidates: List[ActionScore] = field(default_factory=list)
    chosen_recipe: Optional[str] = None
    escalated_to: Optional[str] = None
    abstained: bool = False
    status: Optional[str] = None
    objective: Optional[float] = None
    gap: Optional[float] = None
    solve_time: Optional[float] = None
    verify_passed: Optional[bool] = None
    danger: Dict[str, bool] = field(default_factory=dict)
    tool_versions: Dict[str, str] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TraceStore:
    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, trace: Trace) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")

    def read_all(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
