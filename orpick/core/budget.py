"""Budget accounting ledger: tracks consumption of (T, M, C) across a run or workflow.

Used by runners (single run) and by ORPick-Flow (multi-step orchestration, where the
*controller's own* overhead must also be charged against the same budget — ScoFlow §5).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

from .types import Budget


@dataclass
class BudgetLedger:
    """Append-only ledger of resource consumption against a Budget.

    Every charge records (label, time_s, memory_mb_peak, cost). `remaining_time` etc.
    are derived. This makes the "same budget" discipline of ScoFlow §5 auditable: the
    controller's decision/transfer/verify overheads are charged here too.
    """

    budget: Budget
    entries: List[Tuple[str, float, float, float]] = field(default_factory=list)

    def charge(self, label: str, time_s: float = 0.0, memory_mb: float = 0.0,
               cost: float = 0.0) -> None:
        self.entries.append((label, time_s, memory_mb, cost))

    @property
    def time_spent(self) -> float:
        return sum(e[1] for e in self.entries)

    @property
    def peak_memory(self) -> float:
        return max((e[2] for e in self.entries), default=0.0)

    @property
    def cost_spent(self) -> float:
        return sum(e[3] for e in self.entries)

    @property
    def remaining_time(self) -> float:
        return self.budget.time_s - self.time_spent

    def violated(self) -> bool:
        return (self.time_spent > self.budget.time_s + 1e-6
                or self.peak_memory > self.budget.memory_mb + 1e-6
                or self.cost_spent > self.budget.cost + 1e-9)
