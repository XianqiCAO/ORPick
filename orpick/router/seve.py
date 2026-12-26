"""Select -> Execute -> Verify -> Escalate (<=1) loop (ORPick §4.4).

Runs the router's choice on the real instance, verifies with the independent verifier, and
escalates ONCE (to the next risk-feasible candidate) if verification fails, a required
certificate is missing, or the router abstained. Produces a full Trace (§8).
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from ..core.evaluation import evaluate_row, finite_number, resolve_task_contract
from ..core.types import Context, Observation
from ..recipes.recipe import get_recipe
from ..runners import run_recipe
from ..traces import ActionScore, Trace
from ..verifiers import VerifyResult, verify
from .policy import RiskConstrainedRouter


def _acceptable(obs: Observation, vr: VerifyResult, ctx: Context) -> bool:
    row = {
        "task_contract": resolve_task_contract(ctx), "proof_standard": ctx.proof_standard,
        "target_gap": ctx.target_gap, "sense": ctx.d.sense.value,
        "status": obs.status.value, "objective": vr.objective_recomputed,
        "reported_objective": obs.z, "feasible": vr.feasible,
        "solution_verified": vr.feasible and vr.objective_matches,
        "objective_matches": vr.objective_matches, "cert_valid": vr.certificate_valid,
        "bound": obs.solution.bound if obs.solution else None,
        "independent_proof_verified": obs.certificate.get("independent_proof_verified", False),
        "independent_bound_verified": obs.certificate.get("independent_bound_verified", False),
        "time": obs.t, "cutoff": ctx.b.time_s,
        "danger_semantic": vr.danger.semantic_error,
        "danger_infeasible_misreport": vr.danger.infeasible_misreport,
        "danger_budget": vr.danger.budget_violation,
        "danger_false_optimal": vr.danger.false_optimal,
    }
    return bool(evaluate_row(row)["task_success"])


def _better(a: Tuple[Observation, VerifyResult], b: Tuple[Observation, VerifyResult],
            ctx: Context) -> bool:
    """Is candidate a strictly better than b? Verified-acceptable beats not; then quality."""
    oa, va = a; ob, vb = b
    aok, bok = _acceptable(oa, va, ctx), _acceptable(ob, vb, ctx)
    if aok != bok:
        return aok
    za = finite_number(va.objective_recomputed) if va.feasible and va.objective_matches else None
    zb = finite_number(vb.objective_recomputed) if vb.feasible and vb.objective_matches else None
    if za is None or zb is None:
        return za is not None and zb is None
    return ctx.d.sense.sign * za < ctx.d.sense.sign * zb


def seve_route(router: RiskConstrainedRouter, ctx: Context, cutoff: float,
               isolated: bool = False) -> Tuple[Observation, Trace, str]:
    names, scores, costs = router._candidate_scores(ctx)
    smap = dict(zip(names, scores)); cmap = dict(zip(names, costs))
    feasible = [n for n in names if smap[n] <= router.lambda_hat]
    abstained = not feasible
    ranked = sorted(feasible, key=lambda n: cmap[n]) if feasible \
        else sorted(names, key=lambda n: smap[n])
    if not ranked:
        raise ValueError(f"No applicable recipe for {ctx.d.uid} under "
                         f"{resolve_task_contract(ctx)} / {ctx.proof_standard}")

    cand_scores = [ActionScore(n, float(smap[n]), float(-cmap[n]), float(cmap[n]),
                               smap[n] <= router.lambda_hat) for n in names]
    trace = Trace(instance_uid=ctx.d.uid, family=ctx.d.family, rho=router.rho,
                  budget_time=ctx.b.time_s, candidates=cand_scores, abstained=abstained)

    # Select + Execute
    first = ranked[0]
    obs = run_recipe(get_recipe(first), ctx.d, cutoff, isolated=isolated)
    vr = verify(ctx.d, obs, ctx)
    chosen = first

    # Escalate (<=1)
    need = (not _acceptable(obs, vr, ctx)) or abstained
    if need and len(ranked) > 1:
        second = ranked[1]
        obs2 = run_recipe(get_recipe(second), ctx.d, cutoff, isolated=isolated)
        vr2 = verify(ctx.d, obs2, ctx)
        trace.escalated_to = second
        if _better((obs2, vr2), (obs, vr), ctx):
            chosen, obs, vr = second, obs2, vr2

    trace.chosen_recipe = chosen
    trace.status = obs.status.value
    trace.objective = obs.z
    trace.gap = obs.g
    trace.solve_time = obs.t
    trace.verify_passed = vr.passed
    trace.danger = {
        "semantic": vr.danger.semantic_error,
        "infeasible_misreport": vr.danger.infeasible_misreport,
        "budget": vr.danger.budget_violation,
        "false_optimal": vr.danger.false_optimal,
    }
    trace.events = [{"kind": e.kind, "t": e.t, "data": e.data} for e in obs.events]
    return obs, trace, chosen
