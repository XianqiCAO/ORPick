"""Core data types shared by all five ORPick papers.

Maps directly onto the ORPick §3 formalization:

    Context    x = (q, d, b, rho)         natural language, instance data, budget, risk ceiling
    Action     a = (r, f, s, theta, v)    modeler, formulation family, solver, config, verifier  (a Recipe)
    Observation y = (z, g, t, m, c, e, cert)  objective, gap, time, mem, cost, error, certificate
    Utility    diagnostic task-conditioned quality minus prespecified resource costs
    Danger F = {semantic error} U {infeasible mis-report} U {budget violation}
               U {claimed-optimal-without-certificate}

Everything here is a plain, immutable-ish dataclass. No solver imports at this level so
the type layer stays cheap to import.
"""
from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple


class Sense(enum.Enum):
    """Objective sense of an optimization problem."""

    MIN = "min"
    MAX = "max"

    @property
    def sign(self) -> int:
        return 1 if self is Sense.MIN else -1


class ExitStatus(enum.Enum):
    """Terminal status reported by a solver run, normalized across backends."""

    OPTIMAL = "optimal"            # solver reports optimal; independent proof is separate
    FEASIBLE = "feasible"          # a feasible incumbent, not proven optimal (e.g., time limit)
    INFEASIBLE = "infeasible"      # proven infeasible
    UNBOUNDED = "unbounded"        # proven unbounded
    TIMEOUT = "timeout"            # cutoff reached without a solution
    MEMOUT = "memout"              # memory limit reached
    ERROR = "error"               # execution/compile error
    UNKNOWN = "unknown"


class ErrorType(enum.Enum):
    """Normalized error taxonomy (used by verifiers and the danger-event classifier)."""

    NONE = "none"
    SEMANTIC = "semantic"          # formulation does not match the problem's true semantics
    INFEASIBLE_MISREPORT = "infeasible_misreport"  # claimed infeasible but a feasible point exists (or vice versa)
    BUDGET_VIOLATION = "budget_violation"
    FALSE_OPTIMAL = "false_optimal"  # claimed optimal without a valid certificate
    COMPILE = "compile"
    RUNTIME = "runtime"
    NUMERIC = "numeric"
    TIMEOUT = "timeout"


# --------------------------------------------------------------------------------------
# Budget (b = (T, M, C))
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Budget:
    """Resource budget b = (T, M, C): wall-clock seconds, memory MB, monetary cost units."""

    time_s: float = 300.0
    memory_mb: float = 4096.0
    cost: float = math.inf          # API/license monetary units; inf == unconstrained

    def with_time(self, t: float) -> "Budget":
        return replace(self, time_s=t)


# --------------------------------------------------------------------------------------
# Instance / Solution
# --------------------------------------------------------------------------------------
@dataclass
class Instance:
    """A concrete OR problem instance with *constructive* gold semantics.

    For L1 (native) and L3 (reverse-synthesized) layers the gold constraints are known by
    construction, so semantic correctness is checkable without annotation noise. `data`
    holds the numeric payload; `gold` holds the canonical/reference description used by the
    independent verifier (constraint list, objective sense, known optimum when available).
    """

    family: str
    template: str                       # formulation-agnostic model template id (e.g. "cvrp")
    size: int                           # scalar size descriptor (n jobs / n nodes / ...)
    seed: int
    sense: Sense
    data: Dict[str, Any] = field(default_factory=dict)
    gold: Dict[str, Any] = field(default_factory=dict)   # reference semantics (constraints, optimum)
    meta: Dict[str, Any] = field(default_factory=dict)   # domain tag, generator params, provenance

    @property
    def uid(self) -> str:
        return f"{self.family}/{self.template}/n{self.size}/s{self.seed}"


@dataclass
class Solution:
    """A candidate solution: decision-variable assignment + reported objective/status."""

    assignment: Dict[str, Any] = field(default_factory=dict)
    objective: Optional[float] = None       # objective value as reported by the solver
    status: ExitStatus = ExitStatus.UNKNOWN
    bound: Optional[float] = None           # best dual/global bound (valid lower bound for MIN)
    gap: Optional[float] = None             # optimality gap in [0, inf)
    certificate: Dict[str, Any] = field(default_factory=dict)

    def is_claimed_optimal(self) -> bool:
        return self.status is ExitStatus.OPTIMAL


# --------------------------------------------------------------------------------------
# Context (x = (q, d, b, rho))
# --------------------------------------------------------------------------------------
@dataclass
class Context:
    """Routing context x = (q, d, b, rho).

    q : natural-language requirement (may be empty at L1, which has no NL)
    d : the Instance
    b : Budget
    rho : acceptable failure-risk ceiling in (0, 1)
    requires_certificate : task demands a proof-of-optimality / IIS certificate
    target_gap : acceptable optimality gap (None or negative == needs proven optimum)
    task_contract : feasibility / solution_quality / certification; None uses legacy flag
    proof_standard : solver_reported / independently_verified
    """

    q: str
    d: Instance
    b: Budget = field(default_factory=Budget)
    rho: float = 0.05
    requires_certificate: bool = False
    target_gap: Optional[float] = None
    task_contract: Optional[str] = None
    proof_standard: str = "solver_reported"

    @property
    def instance(self) -> Instance:
        return self.d


# --------------------------------------------------------------------------------------
# Observation (y) and Utility
# --------------------------------------------------------------------------------------
@dataclass
class Observation:
    """Execution observation y = (z, g, t, m, c, e, cert) plus the raw Solution.

    z : objective value   g : optimality gap   t : wall time (s)   m : peak memory (MB)
    c : monetary cost      e : ErrorType        cert : certificate payload
    """

    z: Optional[float]
    g: Optional[float]
    t: float
    m: float
    c: float
    e: ErrorType
    certificate: Dict[str, Any] = field(default_factory=dict)
    status: ExitStatus = ExitStatus.UNKNOWN
    solution: Optional[Solution] = None
    events: List["TraceEvent"] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class UtilityWeights:
    """Prespecified nonnegative weights for a training/diagnostic surrogate.

    Main reporting separates quality, time and proof. Zero defaults avoid silently
    asserting a universal exchange rate between objective quality and resources.
    """

    lam_t: float = 0.0      # per second; set only for an explicit task preference
    lam_m: float = 0.0      # per MB
    lam_c: float = 0.0      # per cost unit


def quality_score(obs: Observation, ctx: Context, best_known: Optional[float],
                  objective_scale: Optional[float] = None) -> float:
    """Objective quality only; self-reported gap never changes this score.

    Callers should provide the same objective_scale for every method on a task.
    Legacy callers use max(abs(reference), 1), an explicit unit-floor surrogate
    rather than a relative optimality gap. Missing reference earns no quality credit.
    Independent solution verification remains the caller's responsibility; matrix
    evaluation uses independently recomputed objectives instead of this raw view.
    """
    from .evaluation import finite_number, objective_quality

    if obs.solution is None or obs.status not in (ExitStatus.OPTIMAL, ExitStatus.FEASIBLE):
        return 0.0
    reference = finite_number(best_known)
    if reference is None:
        return 0.0
    scale = objective_scale if objective_scale is not None else max(abs(reference), 1.0)
    score = objective_quality(obs.z, reference, ctx.d.sense, scale)
    return score if score is not None else 0.0


def utility(obs: Observation, ctx: Context, best_known: Optional[float],
            w: UtilityWeights = UtilityWeights(),
            objective_scale: Optional[float] = None) -> float:
    """Task-conditioned training/diagnostic utility with explicit resource weights.

    Proof task failures cannot receive objective-quality credit. Success scores are
    floored at zero and failures start at -1 so a cheap failed run cannot outrank or
    tie a successful run merely due to cost penalties. Use matrix evaluation for
    independent verification and reporting.
    """
    from .evaluation import evaluate_row, finite_number, resolve_task_contract

    claimed_feasible = (obs.solution is not None
                        and obs.status in (ExitStatus.OPTIMAL, ExitStatus.FEASIBLE))
    row = {
        "task_contract": resolve_task_contract(ctx), "proof_standard": ctx.proof_standard,
        "target_gap": ctx.target_gap, "status": obs.status.value,
        "feasible": claimed_feasible, "objective": obs.z, "sense": ctx.d.sense.value,
        "bound": obs.solution.bound if obs.solution else None,
        "time": obs.t, "cutoff": ctx.b.time_s,
        "independent_proof_verified": obs.certificate.get("independent_proof_verified", False),
        "independent_bound_verified": obs.certificate.get("independent_bound_verified", False),
        "danger_semantic": obs.e is ErrorType.SEMANTIC,
        "danger_infeasible_misreport": obs.e is ErrorType.INFEASIBLE_MISREPORT,
        "danger_budget": obs.e is ErrorType.BUDGET_VIOLATION,
        "danger_false_optimal": obs.e is ErrorType.FALSE_OPTIMAL,
    }
    outcome = evaluate_row(row)
    penalty = 0.0
    for weight, resource in ((w.lam_t, obs.t), (w.lam_m, obs.m), (w.lam_c, obs.c)):
        numeric_weight = finite_number(weight)
        if numeric_weight is None or numeric_weight < 0:
            raise ValueError("Utility weights must be finite and nonnegative")
        if numeric_weight == 0:
            continue
        amount = finite_number(resource)
        if amount is None or amount < 0:
            return 0.0 if outcome["task_success"] else -1.0
        penalty += numeric_weight * amount
    if not outcome["task_success"]:
        return -1.0 - penalty
    base = (quality_score(obs, ctx, best_known, objective_scale)
            if outcome["task_contract"] == "solution_quality" else 1.0)
    return max(0.0, base - penalty)


# --------------------------------------------------------------------------------------
# Danger event F (ORPick §3; measurability tiers in §4.1a / §5.2)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DangerFlags:
    """The four danger components of F, each individually determinable where measurable."""

    semantic_error: bool = False          # only measurable where gold semantics exist (L2/L3)
    infeasible_misreport: bool = False    # auto-determinable
    budget_violation: bool = False        # auto-determinable
    false_optimal: bool = False           # auto-determinable (claimed optimal w/o valid cert)

    @property
    def any(self) -> bool:
        return (self.semantic_error or self.infeasible_misreport
                or self.budget_violation or self.false_optimal)

    @property
    def auto_determinable(self) -> bool:
        """The three components computable without gold semantics (ORPick §4.1a)."""
        return self.infeasible_misreport or self.budget_violation or self.false_optimal


@dataclass
class TraceEvent:
    """Structured solver event (shared by runners and the ORPick-Flow event bus)."""

    kind: str                       # RUN_STARTED, INCUMBENT_FOUND, BOUND_UPDATE, ...
    t: float                        # seconds since run start
    data: Dict[str, Any] = field(default_factory=dict)
