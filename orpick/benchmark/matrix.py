"""Performance-matrix collection (ORPick §6.3).

Runs every applicable recipe on every context at a cutoff and preserves one structured
row per run. Repetitions must be evaluated before they are averaged: an incumbent from
one run and a proof from another run never form a single successful observation.

`derive_reference` adds the per-instance objective reference, task outcomes, evidence
metadata and diagnostic utility. `vbs_sbs` computes evaluation-panel oracle references.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import traceback
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..core.evaluation import (evaluate_row, finite_number, objective_quality,
                               resolve_task_contract)
from ..core.types import Context, ErrorType, ExitStatus, Observation, UtilityWeights
from ..recipes import recipes_for
from ..recipes.recipe import Recipe
from ..runners import run_recipe
from ..verifiers import verify


def _row(ctx: Context, recipe: Recipe, obs: Observation, cutoff: float,
         verification=None) -> Dict[str, Any]:
    vr = verification if verification is not None else verify(ctx.d, obs, ctx)
    feasible = vr.feasible
    optimal = obs.status is ExitStatus.OPTIMAL and vr.feasible and vr.objective_matches
    bound = obs.solution.bound if obs.solution else None
    incumbent_events = [e for e in obs.events if e.kind == "INCUMBENT_FOUND"]
    return {
        "layer": ctx.d.meta.get("layer", "L1"),
        "family": ctx.d.family, "template": ctx.d.template,
        "instance_uid": ctx.d.uid, "size": ctx.d.size, "seed": ctx.d.seed,
        "recipe": recipe.name, "strategy": recipe.name.split("@")[0],
        "solver": recipe.solver, "paradigm": recipe.paradigm, "fragile": bool(recipe.fragile),
        "status": obs.status.value, "feasible": bool(feasible), "optimal": bool(optimal),
        # solver-claimed (pre-independent-verification) view — what an execution-reward system
        # without an independent verifier would see; fragile recipes look successful here.
        "solver_feasible": obs.status.value in ("optimal", "feasible"),
        "solver_optimal": obs.status.value == "optimal",
        "objective": vr.objective_recomputed if feasible else None,
        "reported_objective": obs.z, "bound": bound,
        "gap": obs.g, "time": obs.t, "memory": obs.m, "cost": obs.c, "cutoff": cutoff,
        "sense": ctx.d.sense.value,
        "requires_cert": bool(ctx.requires_certificate),
        "target_gap": ctx.target_gap if ctx.target_gap is not None else -1.0,
        "task_contract": resolve_task_contract(ctx),
        "proof_standard": getattr(ctx, "proof_standard", "solver_reported"),
        "solution_verified": bool(feasible and vr.objective_matches),
        "objective_matches": bool(vr.objective_matches),
        # The existing verifier checks the incumbent, not a solver's proof object.
        "independent_proof_verified": False,
        "bound_direction": "lower" if ctx.d.sense.value == "min" else "upper",
        "bound_source": ("solver_reported" if recipe.paradigm in ("mip", "cp")
                         else "procedure_reported") if finite_number(bound) is not None else "missing",
        "bound_validity": "solver_reported" if finite_number(bound) is not None else "missing",
        "bound_validity_basis": "solver claim; independent check covers the incumbent only",
        "tool_applicable": True,
        "provides_certificate": bool(recipe.exact),
        "capability_can_prove": bool(recipe.exact),
        "objective_scale": ctx.d.meta.get("objective_scale"),
        "event_records_available": bool(obs.events),
        "incumbent_event_count": len(incumbent_events),
        "incumbent_trajectory_source": "solver_callback" if recipe.paradigm == "cp" else "terminal_sample",
        # Earlier incumbents are not independently rechecked; final runtime is not first-solution time.
        "first_feasible_time_available": False,
        "danger_semantic": vr.danger.semantic_error,
        "danger_infeasible_misreport": vr.danger.infeasible_misreport,
        "danger_budget": vr.danger.budget_violation,
        "danger_false_optimal": vr.danger.false_optimal,
        "danger_any": vr.danger.any,
        "cert_valid": vr.certificate_valid,
        "cert_valid_scope": "legacy_incumbent_consistency_check",
    }


def _json_value(value):
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    if hasattr(value, "item"):
        return _json_value(value.item())
    return None if isinstance(value, float) and not math.isfinite(value) else value


def write_batch_json(path: Path, value) -> None:
    """A saved record is visible only after the complete JSON has been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_json_value(value), ensure_ascii=False,
                                    allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def freeze_collection(batch_dir: Path, contexts: List[Context], cutoff: float,
                      n_runs: int, isolated: bool, configuration: dict) -> dict:
    """Freeze the full planned universe before the first invocation, never from results."""
    from ..runners.serialize import instance_to_dict

    if not isinstance(n_runs, int) or isinstance(n_runs, bool) or n_runs < 1:
        raise ValueError("n_runs must be a positive integer")
    if not contexts or len({c.d.uid for c in contexts}) != len(contexts):
        raise ValueError("A frozen batch requires a nonempty, unique instance universe")
    batch_dir.mkdir(parents=True, exist_ok=False)
    schedule, recipes, tasks = [], {}, []
    for ci, ctx in enumerate(contexts):
        tasks.append({"context_index": ci, "instance_uid": ctx.d.uid,
                      "task_contract": resolve_task_contract(ctx),
                      "requires_cert": bool(ctx.requires_certificate),
                      "target_gap": ctx.target_gap if ctx.target_gap is not None else -1.0,
                      "proof_standard": ctx.proof_standard, "budget": asdict(ctx.b)})
        for recipe in recipes_for(ctx.d.template):
            recipes[recipe.name] = {**asdict(recipe), "template": recipe.template,
                                    "paradigm": recipe.paradigm, "exact": recipe.exact}
            runs = n_runs if recipe.paradigm in ("cp", "heuristic") else 1
            schedule.extend([ci, ctx.d.uid, recipe.name, run] for run in range(runs))
    source_root = Path(__file__).resolve().parents[2]
    sources = {str(p.relative_to(source_root)): hashlib.sha256(p.read_bytes()).hexdigest()
               for tree in (source_root / "orpick", source_root / "experiments" / "configs")
               for p in sorted(tree.rglob("*.py"))}
    protocol = {"schema_version": "collection-v1", "name": batch_dir.name,
                "scale": configuration["name"], "configuration": configuration,
                "frozen_before_collection": True, "source_files_sha256": sources,
                "expected_instances": len(contexts),
                "expected_rows": len({(s[1], s[2]) for s in schedule}),
                "expected_raw_runs": len(schedule), "schedule": schedule,
                "effective_recipes": list(recipes.values()), "contexts": tasks,
                "isolated": isolated, "time": "Observation.t", "solver_cutoff_s": cutoff,
                "memory": "Existing runner process peak; no change to resource budget"}
    write_batch_json(batch_dir / "protocol.json", protocol)
    write_batch_json(batch_dir / "instances.json", [instance_to_dict(c.d) for c in contexts])
    return protocol


def collect_matrix(contexts: List[Context], cutoff: float = 10.0, n_runs: int = 1,
                   isolated: bool = False, verbose: bool = False,
                   batch_dir: Optional[Path] = None) -> pd.DataFrame:
    """Collect all planned terminal outcomes; durable collection requires a frozen plan.

    Unexpected exceptions remain unattributed and prevent later acceptance. File-write
    failures propagate, leaving the frozen plan available to identify the missing slot.
    """
    if batch_dir is not None:
        from ..runners.serialize import instance_to_dict, observation_to_dict
        protocol = json.loads((batch_dir / "protocol.json").read_text())
        planned = protocol["schedule"]
        frozen_instances = json.loads((batch_dir / "instances.json").read_text())
        frozen_tasks = protocol["contexts"]
        frozen_recipes = {r["name"]: r for r in protocol["effective_recipes"]}
        if (protocol["solver_cutoff_s"] != cutoff or protocol["isolated"] != isolated
                or protocol["configuration"]["n_runs"] != n_runs
                or len(frozen_instances) != len(contexts) or len(frozen_tasks) != len(contexts)):
            raise ValueError("Collection parameters differ from the frozen protocol")
    rows: List[Dict[str, Any]] = []
    invocation = 0
    for ci, ctx in enumerate(contexts):
        recs = recipes_for(ctx.d.template)
        for recipe in recs:
            # randomized solvers (CP-SAT / time-based heuristics) get n_runs; else 1
            runs = n_runs if recipe.paradigm in ("cp", "heuristic") else 1
            for run in range(runs):
                if batch_dir is not None:
                    if planned[invocation] != [ci, ctx.d.uid, recipe.name, run]:
                        raise ValueError("Invocation differs from the frozen collection schedule")
                    if _json_value(instance_to_dict(ctx.d)) != frozen_instances[ci]:
                        raise ValueError("Actual instance payload differs from the frozen instance")
                    actual_task = {"context_index": ci, "instance_uid": ctx.d.uid,
                                   "task_contract": resolve_task_contract(ctx),
                                   "requires_cert": bool(ctx.requires_certificate),
                                   "target_gap": ctx.target_gap if ctx.target_gap is not None else -1.0,
                                   "proof_standard": ctx.proof_standard, "budget": asdict(ctx.b)}
                    if _json_value(actual_task) != frozen_tasks[ci]:
                        raise ValueError("Actual task or budget differs from the frozen protocol")
                    if asdict(recipe) != {k: frozen_recipes[recipe.name][k] for k in asdict(recipe)}:
                        raise ValueError("Actual tool configuration differs from the frozen recipe")
                terminal = None
                try:
                    obs = run_recipe(recipe, ctx.d, cutoff, seed=run, isolated=isolated)
                except Exception:
                    if batch_dir is None:
                        raise
                    # No invented Observation.t or failure attribution for an interrupted call.
                    obs = Observation(z=None, g=None, t=float("nan"), m=float("nan"),
                                      c=0.0, e=ErrorType.RUNTIME, status=ExitStatus.ERROR)
                    terminal = {"origin": "unattributed", "state": "failed",
                                "time_measurement": "unavailable",
                                "evidence": {"exception": traceback.format_exc()}}
                vr = verify(ctx.d, obs, ctx) if batch_dir is not None else None
                row = (_row(ctx, recipe, obs, cutoff, verification=vr) if batch_dir is not None
                       else _row(ctx, recipe, obs, cutoff))
                row.update(run_index=run, n_runs=runs, repetition_observation="individual_run")
                if batch_dir is not None:
                    ended = any(e.kind == "RUN_TERMINATED" for e in obs.events)
                    if terminal is None:
                        terminal = {"origin": "tool" if ended else "unattributed",
                                    "state": "completed" if ended else "failed",
                                    "time_measurement": "Observation.t" if ended else "unavailable",
                                    "evidence": {"boundary": "run_recipe returned",
                                                 "run_terminated_event": ended}}
                    if terminal["time_measurement"] == "unavailable":
                        row["time"] = None
                    write_batch_json(batch_dir / "raw" / f"{invocation:05d}.json", {
                        "context_index": ci, "instance_uid": ctx.d.uid,
                        "recipe": recipe.name, "solver_seed": run, "run_index": run,
                        "observation": observation_to_dict(obs), "runner_raw": obs.raw,
                        "verification": asdict(vr), "terminal": terminal,
                        "instance_sha256": hashlib.sha256(json.dumps(frozen_instances[ci],
                            sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                        "effective_recipe": asdict(recipe), "passed": vr.passed})
                    write_batch_json(batch_dir / "rows" / f"{invocation:05d}.json", row)
                rows.append(row)
                invocation += 1
        if verbose and (ci + 1) % 10 == 0:
            print(f"  matrix: {ci + 1}/{len(contexts)} contexts")
    if batch_dir is not None and invocation != len(planned):
        raise ValueError("Collection stopped before every planned invocation was recorded")
    return pd.DataFrame(rows)


def derive_reference(df: pd.DataFrame, w: UtilityWeights = UtilityWeights()) -> pd.DataFrame:
    """Evaluate each run using a task contract and a shared objective reference.

    Missing/invalid self-reported gaps remain unknown. They never reduce solution quality.
    An observed-panel objective range is only a diagnostic normalization, explicitly tagged
    as such; raw and relative objective regret are retained alongside that score.
    """
    df = df.copy()
    if df.empty:
        return df
    defaults = {"fragile": False, "danger_any": False, "danger_semantic": False,
                "danger_infeasible_misreport": False, "danger_budget": False,
                "danger_false_optimal": False, "requires_cert": False,
                "target_gap": -1.0, "gap": None, "bound": None,
                "memory": 0.0, "cost": 0.0, "tool_applicable": True}
    for name, default in defaults.items():
        if name not in df:
            df[name] = default
    if "solver_feasible" not in df:
        df["solver_feasible"] = df["status"].isin(("optimal", "feasible"))
    if "solver_optimal" not in df:
        df["solver_optimal"] = df["status"].eq("optimal")
    if "reported_objective" not in df:
        df["reported_objective"] = df["objective"]
    if "optimal" not in df:
        df["optimal"] = df["status"].eq("optimal") & df["feasible"].map(_bool)
    if "solution_verified" not in df:
        df["solution_verified"] = df["feasible"].map(_bool)
        if "objective_matches" in df:
            df["solution_verified"] &= df["objective_matches"].map(_bool)
    if "run_index" not in df:
        df["run_index"] = 0
    if "n_runs" not in df:
        df["n_runs"] = 1
    if "repetition_observation" not in df:
        # Older files with n_runs>1 contain an unrecoverable pre-evaluation aggregate.
        df["repetition_observation"] = np.where(df["n_runs"].gt(1),
                                                 "legacy_aggregate", "individual_run")
    df["repetition_warning"] = np.where(df["repetition_observation"].eq("legacy_aggregate"),
        "per-run outcomes unavailable; descriptive reanalysis only, restore raw runs for claims", "")
    if "provides_certificate" not in df and "paradigm" in df:
        df["provides_certificate"] = ~df["paradigm"].eq("heuristic")
    if "capability_can_prove" not in df and "provides_certificate" in df:
        df["capability_can_prove"] = df["provides_certificate"]

    df["objective"] = df["objective"].map(finite_number)
    df["reported_objective"] = df["reported_objective"].map(finite_number)
    df["best_known"], df["objective_scale"], df["objective_scale_source"] = _references(df)
    df["objective_reference_source"] = "best_verified_feasible_in_evaluation_panel"
    df["objective_regret"] = df.apply(lambda r: _regret(r["objective"], r["best_known"], r["sense"])
                                       if _bool(r["feasible"]) else np.nan, axis=1)
    df["objective_relative_regret"] = df.apply(lambda r: _relative_regret(r["objective_regret"],
                                                                         r["best_known"]), axis=1)
    df["solution_quality"] = df.apply(lambda r: _quality(r["objective"], r["best_known"],
                                                         r["sense"], r["objective_scale"])
                                       if _bool(r["feasible"]) else 0.0, axis=1)

    # Compatibility field: a solution-checked SOLVER-REPORTED reference, not an independently
    # verified proof. Any better verified incumbent can contradict a claimed optimum.
    gold = {}
    for uid, grp in df.groupby("instance_uid"):
        candidates = grp[grp["optimal"].map(_bool) & grp["solution_verified"].map(_bool)
                         & ~grp["fragile"].map(_bool)]
        vals = candidates["objective"].dropna()
        gold[uid] = (vals.min() if grp["sense"].iloc[0] == "min" else vals.max()) if len(vals) else np.nan
    df["gold_optimum"] = df["instance_uid"].map(gold)
    df["gold_optimum_source"] = "solution_checked_solver_reported_optimal"
    wrong = df.apply(_contradicted_optimum, axis=1)
    df["reference_conflict"] = wrong
    for name in ("danger_false_optimal", "danger_any"):
        df.loc[wrong, name] = True
    # A better feasible witness disproves an optimality claim, but by itself does not identify
    # a semantic/modeling error rather than a solver or reporting error.
    outcomes = pd.DataFrame([evaluate_row(r) for r in df.to_dict("records")], index=df.index)
    for name in outcomes:
        df[name] = outcomes[name]
    df["utility"] = df.apply(lambda r: _task_utility(r, r["solution_quality"], w), axis=1)
    df["utility_definition"] = "task_contract_base_minus_explicit_costs"
    df["utility_lam_t"], df["utility_lam_m"], df["utility_lam_c"] = w.lam_t, w.lam_m, w.lam_c
    df["fail"] = df["task_non_success"].astype(int)

    # Ablation: only solver claims and predeclared requirements are visible. Its reference
    # and scale are recomputed from reported values, never from independent verification.
    obs_best, obs_scale, obs_source = _references(df, observed=True)
    df["observed_best"], df["observed_objective_scale"] = obs_best, obs_scale
    df["observed_objective_scale_source"] = obs_source
    df["observed_solution_quality"] = df.apply(lambda r: _quality(r["reported_objective"],
        r["observed_best"], r["sense"], r["observed_objective_scale"])
        if _bool(r["solver_feasible"]) else 0.0, axis=1)
    claims = [_claims_row(r) for r in df.to_dict("records")]
    observed = [evaluate_row(r) for r in claims]
    df["observed_fail"] = [int(r["task_non_success"]) for r in observed]
    df["observed_task_success"] = [r["task_success"] for r in observed]
    df["observed_proof_state"] = [r["proof_state"] for r in observed]
    df["observed_evidence_scope"] = "solver_claims_only"
    df["observed_utility"] = [_task_utility({**r, **out}, q, w)
        for r, out, q in zip(claims, observed, df["observed_solution_quality"])]
    return df


def _bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return False if value is None or pd.isna(value) else bool(value)


def _regret(value, reference, sense) -> float:
    value, reference = finite_number(value), finite_number(reference)
    if value is None or reference is None:
        return np.nan
    return max(0.0, (1 if sense == "min" else -1) * (value - reference))


def _relative_regret(regret, reference) -> float:
    regret, reference = finite_number(regret), finite_number(reference)
    # Relative regret is undefined at zero; never invent an epsilon denominator.
    return regret / abs(reference) if regret is not None and reference not in (None, 0) else np.nan


def _quality(value, reference, sense, scale) -> float:
    q = objective_quality(value, reference, sense, scale)
    return q if q is not None else np.nan


def _references(df: pd.DataFrame, observed: bool = False):
    best, scales, sources = {}, {}, {}
    value_col = "reported_objective" if observed else "objective"
    mask_col = "solver_feasible" if observed else "feasible"
    for uid, grp in df.groupby("instance_uid"):
        valid = grp[mask_col].map(_bool) & grp["tool_applicable"].map(_bool)
        vals = grp.loc[valid, value_col].dropna()
        best[uid] = (vals.min() if grp["sense"].iloc[0] == "min" else vals.max()) if len(vals) else np.nan
        declared = grp
        if "objective_scale_source" in grp:
            declared = grp[grp["objective_scale_source"].isna()
                           | grp["objective_scale_source"].eq("predeclared_shared_scale")]
        supplied = ([finite_number(v) for v in declared["objective_scale"]]
                    if "objective_scale" in declared else [])
        supplied = [v for v in supplied if v is not None]
        if supplied:
            if len(set(supplied)) != 1 or supplied[0] < 0:
                raise ValueError(f"objective_scale must be one shared nonnegative value for {uid}")
            scales[uid], sources[uid] = supplied[0], "predeclared_shared_scale"
        else:
            scales[uid] = float(vals.max() - vals.min()) if len(vals) else np.nan
            sources[uid] = "observed_panel_range_surrogate" if len(vals) else "unavailable"
    return tuple(df["instance_uid"].map(m) for m in (best, scales, sources))


def _contradicted_optimum(row) -> bool:
    regret = _regret(row["objective"], row["best_known"], row["sense"])
    reference = finite_number(row["best_known"])
    return (_bool(row["solution_verified"]) and row["status"] == "optimal"
            and reference is not None and np.isfinite(regret)
            and regret > 1e-4 * max(1.0, abs(reference)))


def _claims_row(row) -> Dict[str, Any]:
    # Explicit allow-list prevents verifier-derived outcome/evidence metadata leaking into
    # the no-verifier ablation, including normalized validity written by evaluate_row.
    keys = ("status", "sense", "requires_cert", "target_gap", "task_contract", "proof_standard",
            "bound", "bound_direction", "time", "memory", "cost", "cutoff", "tool_applicable",
            "provides_certificate", "capability_can_prove", "task_eligible")
    claims = {key: row[key] for key in keys if key in row}
    claims.update(feasible=_bool(row.get("solver_feasible")),
                  solution_verified=_bool(row.get("solver_feasible")),
                  objective=row.get("reported_objective"), objective_matches=True,
                  bound_source="solver_reported", bound_validity="solver_reported",
                  independent_proof_verified=False, independent_bound_verified=False)
    return claims


def _task_utility(row, quality, w) -> float:
    penalty = sum(weight * max(0.0, finite_number(row.get(name)) or 0.0)
                  for weight, name in ((w.lam_t, "time"), (w.lam_m, "memory"), (w.lam_c, "cost")))
    if not _bool(row.get("task_success")) or _bool(row.get("dangerous_error")):
        return -1.0 - penalty
    base = finite_number(quality) if row.get("task_contract") == "solution_quality" else 1.0
    return max(0.0, (base if base is not None else 0.0) - penalty)


def failure_label(row) -> int:
    """Contract non-success, distinct from the narrower dangerous-error event."""
    return int(evaluate_row(row)["task_non_success"])


def observed_failure_label(row) -> int:
    """Failure as seen WITHOUT an independent verifier (solver claims only). A fragile recipe
    that silently returns a wrong 'optimal' is NOT a failure here — the gap between this and
    `failure_label` is exactly the silent-semantic-failure RQ3 is about (§7.4 verifier ablation)."""
    return int(evaluate_row(_claims_row(row))["task_non_success"])


def vbs_sbs(df: pd.DataFrame) -> Dict[str, Any]:
    """Virtual Best (oracle per-instance) and Single Best (one strategy for everything).

    Repetitions are averaged before either strategy selection. These are evaluation-panel
    oracle references, not deployment scores. SBS uses one eligible strategy covering every
    instance; when none exists it is unavailable rather than silently becoming grouped SBS.
    """
    instances = list(df["instance_uid"].unique())
    n_inst = len(instances)
    inst_set = set(instances)
    eligible = df.copy()
    for field in ("tool_applicable", "task_eligible"):
        if field in eligible:
            eligible = eligible[eligible[field].map(_bool)]
    # Averaging the evaluated utility preserves run-specific verification/proof outcomes.
    scores = eligible.groupby(["strategy", "instance_uid"])["utility"].mean()
    vbs = scores.groupby("instance_uid").max() if len(scores) else pd.Series(dtype=float)
    vbs_by = {u: float(vbs.get(u, -1.0)) for u in instances}

    strat_util: Dict[str, Dict[str, float]] = {}
    strat_cover: Dict[str, set] = {}
    for (strat, uid), score in scores.items():
        strat_util.setdefault(strat, {})[uid] = float(score)
        strat_cover.setdefault(strat, set()).add(uid)

    all_family = [s for s, cov in strat_cover.items() if cov >= inst_set]
    best_strat, best_mean, best_by = None, -np.inf, {}
    for strat in sorted(all_family):
        umap = strat_util[strat]
        mean = sum(umap.get(u, 0.0) for u in instances) / max(1, n_inst)
        if mean > best_mean:
            best_strat, best_mean = strat, mean
            best_by = {u: umap.get(u, 0.0) for u in instances}
    return {"vbs_mean": float(np.mean(list(vbs_by.values()))) if n_inst else np.nan,
            "sbs_strategy": best_strat,
            "sbs_mean": float(best_mean) if best_strat is not None else np.nan,
            "vbs_by_instance": vbs_by, "sbs_by_instance": best_by,
            "all_family_strategies": sorted(all_family),
            "vbs_coverage": len(vbs) / n_inst if n_inst else 0.0,
            "selection_scope": "evaluation_oracle",
            "aggregation_weighting": "uniform_instances",
            "repetition_aggregation": "mean_of_evaluated_runs"}
