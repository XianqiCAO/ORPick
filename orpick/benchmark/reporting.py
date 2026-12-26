"""PAR10 runtime references, solution quality and reliability as separate panels.

Only scored per-run records are consumed. No solvers, predictors or calibration are
invoked. Existing task requirements and Observation.t remain unchanged.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from statistics import fmean

from ..core.evaluation import finite_number

REPORTING_VERSION = "par10-report-v1"
RUNTIME_CONTRACTS = ("feasibility", "certification")


def _true(value):
    return value is True or (not isinstance(value, str) and value == 1)


def runtime_success(row):
    t, cutoff = finite_number(row.get("time")), finite_number(row.get("cutoff"))
    return (_true(row.get("task_success")) and t is not None and cutoff is not None
            and 0 <= t <= cutoff and not _true(row.get("dangerous_error")))


def par10_cost(row):
    cutoff = finite_number(row.get("cutoff"))
    if cutoff is None or cutoff <= 0:
        raise ValueError("PAR10 requires a finite positive recorded cutoff")
    return finite_number(row["time"]) if runtime_success(row) else 10 * cutoff


def _quality_ok(row):
    t, cutoff = finite_number(row.get("time")), finite_number(row.get("cutoff"))
    return (_true(row.get("solution_verified")) and _true(row.get("feasible"))
            and finite_number(row.get("objective")) is not None
            and t is not None and cutoff is not None and 0 <= t <= cutoff
            and not _true(row.get("dangerous_error")))


def _rate(groups, field, claim=None):
    """Observed rate with explicit coverage; unknown evidence is never a zero."""
    means, known, positive, total = [], 0, 0, 0
    for runs in groups:
        population = [r for r in runs if claim is None or _true(r.get(claim))]
        values = [float(_true(r[field])) for r in population
                  if isinstance(r.get(field), (bool, int, float)) and r[field] in (0, 1)]
        known += len(values)
        positive += sum(values)
        total += len(population)
        if values:
            means.append(fmean(values))
    return {"value": fmean(means) if means else None, "positive": int(positive),
            "known": known, "total": total,
            "denominator": "equal observed instance/action rates; raw claim counts also shown"}


def _quality(groups):
    values, relative, raw, per_instance = [], [], [], []
    covered, observed = [], 0
    for runs in groups:
        ok = [r for r in runs if _quality_ok(r)]
        covered.append(len(ok) / len(runs))
        observed += len(ok)
        reference = finite_number(runs[0].get("best_known"))
        if any(finite_number(r.get("best_known")) != reference for r in runs):
            raise ValueError("Quality reference changed within an instance/action")
        direction = 1 if runs[0].get("sense", "min") == "min" else -1
        objective = fmean(float(r["objective"]) for r in ok) if ok else None
        regret = (direction * (objective - reference)
                  if objective is not None and reference is not None else None)
        rel = regret / abs(reference) if regret is not None and reference != 0 else None
        if objective is not None:
            raw.append(objective)
        if regret is not None:
            values.append(regret)
        if rel is not None:
            relative.append(rel)
        per_instance.append({"instance_uid": runs[0]["instance_uid"], "recipe": runs[0]["recipe"],
            "sense": runs[0].get("sense", "min"), "objective": objective,
            "reference": reference, "directional_regret": regret, "relative_regret": rel,
            "verified_in_budget_runs": len(ok), "observed_runs": len(runs),
            "feasible_coverage": len(ok) / len(runs)})
    return {"feasible_coverage": fmean(covered) if covered else None,
            "verified_in_budget_runs": observed, "observed_runs": sum(len(r) for r in groups),
            "objective": raw[0] if len(groups) == 1 and raw else None,
            "objective_scope": "raw objectives are per-instance; no cross-instance objective total",
            "directional_regret": fmean(values) if values else None,
            "relative_regret": fmean(relative) if relative else None,
            "relative_regret_instances": len(relative), "instance_actions": len(groups),
            "reference_source": "fixed accepted-matrix best_known; originally retrospective panel reference, not a certified optimum",
            "per_instance": per_instance}


def _reliability(groups):
    fields = ("danger_semantic", "danger_infeasible_misreport", "danger_false_optimal", "danger_budget")
    return {**{field: _rate(groups, field) for field in fields},
            "false_optimal_among_claims": _rate(groups, "danger_false_optimal", "solver_optimal"),
            "danger_among_claimed_feasible": _rate(groups, "dangerous_error", "solver_feasible")}


def _units(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["instance_uid"], r["recipe"])].append(r)
    for key, runs in groups.items():
        ids = [r.get("run_index", 0) for r in runs]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate run identities: {key}")
        expected = {int(r.get("n_runs", len(runs))) for r in runs}
        if len(expected) != 1 or expected.pop() != len(runs):
            raise ValueError(f"Incomplete repeated observations: {key}")
    return dict(groups)


def _runtime_unit(runs):
    cutoff = float(runs[0]["cutoff"])
    success = [runtime_success(r) for r in runs]
    return {"par10_s": fmean(par10_cost(r) for r in runs), "completion_rate": fmean(success),
            "successful_time_contribution_s": fmean(float(r["time"]) if ok else 0 for r, ok in zip(runs, success)),
            "failure_penalty_contribution_s": 10 * cutoff * (1 - fmean(success)),
            "observed_runs": len(runs), "successful_runs": sum(success),
            "missing_time_runs": sum(finite_number(r.get("time")) is None for r in runs)}


def _selected(units, choices, uids, cutoff):
    rows, missing = [], 0
    for uid in uids:
        runs = units.get((uid, choices.get(uid)))
        if runs:
            rows.append(_runtime_unit(runs))
        else:
            missing += 1
            rows.append({"par10_s": 10 * cutoff, "completion_rate": 0,
                "successful_time_contribution_s": 0, "failure_penalty_contribution_s": 10 * cutoff,
                "observed_runs": 0, "successful_runs": 0, "missing_time_runs": 0})
    if not rows:
        return None
    result = {k: fmean(r[k] for r in rows) for k in ("par10_s", "completion_rate",
              "successful_time_contribution_s", "failure_penalty_contribution_s")}
    result.update({k: sum(r[k] for r in rows) for k in ("observed_runs", "successful_runs", "missing_time_runs")})
    result.update(n_instances=len(uids), missing_choices=missing, observation_coverage=1-missing/len(uids),
                  choices={uid: choices.get(uid) for uid in uids},
                  weighting="equal instances; equal repeats within each instance/action")
    return result


def _runtime(rows, units, split, cutoff):
    uids = sorted({r["instance_uid"] for r in rows})
    eligible = {(uid, recipe): runs for (uid, recipe), runs in units.items()
                if all(_true(r.get("tool_applicable")) and _true(r.get("task_eligible")) for r in runs)}
    recipes = sorted({recipe for _, recipe in eligible})
    missing = {uid: [recipe for recipe in recipes if (uid, recipe) not in eligible] for uid in uids}
    missing = {uid: values for uid, values in missing.items() if values}
    if not recipes or missing:
        return {"status": "incomplete_common_action_pool", "missing_actions": missing,
                "recipes": recipes, "headroom": None, "development": None, "by_recipe": {}}
    costs = {(uid, recipe): _runtime_unit(runs)["par10_s"] for (uid, recipe), runs in eligible.items()}
    def fixed(ids):
        return min(recipes, key=lambda a: (fmean(costs[(u, a)] for u in ids), a)) if ids else None
    def oracle(ids):
        return {u: min(recipes, key=lambda a: (costs[(u, a)], a)) for u in ids}
    def score(ids, chosen):
        return _selected(eligible, chosen, ids, cutoff)
    sbs_recipe = fixed(uids)
    sbs, vbs = score(uids, dict.fromkeys(uids, sbs_recipe)), score(uids, oracle(uids))
    sbs["recipe"] = sbs_recipe
    gap = sbs["par10_s"] - vbs["par10_s"]
    headroom = {"scope": "same_panel_hindsight", "sbs": sbs, "vbs": vbs,
                "absolute_headroom_s": gap,
                "relative_headroom": gap / sbs["par10_s"] if sbs["par10_s"] else None,
                "not_learned_routing_gain": True}
    train = [u for u in uids if u in set(split.get("train", []))]
    test = [u for u in uids if u in set(split.get("test", []))]
    selected = fixed(train)
    development = {"scope": "development_test_training_frozen", "n_train_instances": len(train),
        "n_test_instances": len(test), "sbs_recipe": selected,
        "sbs": score(test, dict.fromkeys(test, selected)) if selected else None,
        "vbs": score(test, oracle(test)), "independent_test": False,
        "status": "available" if selected and test else "no_matched_training_or_test_instances"}
    return {"status": "complete", "recipes": recipes, "headroom": headroom, "development": development,
            "by_recipe": {a: score(uids, dict.fromkeys(uids, a)) for a in recipes}}


def report_metrics(rows, split=None):
    """Task/family/requirements/cutoff groups; never a cross-task total rank."""
    split = split or {}
    groups = defaultdict(list)
    uid_requirements = {}
    for r in rows:
        target = finite_number(r.get("target_gap"))
        target = target if target is not None and target >= 0 else None
        cutoff = finite_number(r.get("cutoff"))
        if cutoff is None or cutoff <= 0:
            raise ValueError("A positive original cutoff is required")
        key = (r["layer"], r["family"], r.get("template", r["family"]), r["task_contract"],
               r.get("proof_standard", "solver_reported"), target, cutoff, r.get("sense", "min"))
        if r["instance_uid"] in uid_requirements and uid_requirements[r["instance_uid"]] != key:
            raise ValueError("Inconsistent task metadata within an instance")
        uid_requirements[r["instance_uid"]] = key
        groups[key].append(r)
    panels = []
    for key, records in sorted(groups.items(), key=lambda item: repr(item[0])):
        layer, family, template, contract, proof, target, cutoff, sense = key
        units = _units(records)
        by_recipe = {a: [runs for (uid, recipe), runs in units.items() if recipe == a]
                     for a in sorted({r["recipe"] for r in records})}
        panels.append({"id": json.dumps(key, separators=(",", ":")), "layer": layer,
            "family": family, "template": template, "task_contract": contract, "proof_standard": proof,
            "target_gap": target, "cutoff": cutoff, "sense": sense,
            "n_instances": len({r["instance_uid"] for r in records}), "observed_runs": len(records),
            "runtime": _runtime(records, units, split, cutoff) if contract in RUNTIME_CONTRACTS else None,
            "quality": {"all": _quality(list(units.values())), "by_recipe": {a: _quality(g) for a, g in by_recipe.items()}},
            "reliability": {"all": _reliability(list(units.values())), "by_recipe": {a: _reliability(g) for a, g in by_recipe.items()}}})
    return {"version": REPORTING_VERSION, "primary_runtime_metric": "PAR10",
            "penalty_factor": 10, "time_field": "Observation.t", "no_new_solves": True,
            "independent_test": False, "panels": panels,
            "quality_scope": "verified in-budget objectives and fixed-reference deviations; coverage separate",
            "reliability_scope": "recorded error flags, known coverage and claim denominators; no new risk guarantee"}
