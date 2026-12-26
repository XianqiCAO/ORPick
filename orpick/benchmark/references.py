"""Frozen deployment references and explicitly retrospective oracle references.

Every recipe is evaluated over the same instance universe and family weights. Repeated
runs are averaged *before* choosing an action: an oracle cannot choose a lucky run seed.
Layers and task contracts are separate panels, never ingredients of a single total rank.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Mapping, Optional

import numpy as np
import pandas as pd

from ..core.evaluation import resolve_task_contract
from ..recipes import RECIPES, recipes_for


MISSING_UTILITY = -1.0
FALLBACK_STRATEGIES = ("arcmip_scip", "arcmip_cbc", "arcmip_highs", "cp_default",
                       "graph_exact", "lp_glop", "heuristic")
GROUP_FIELDS = ("layer", "template", "task_contract", "proof_standard", "target_gap")


def _bool(value: Any, default: bool = False) -> bool:
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
        return default
    if isinstance(value, str):
        return value.lower() in ("true", "1", "yes")
    return bool(value)


def _finite(value: Any, default: float = float("nan")) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Supply grouping metadata without inventing observations or success labels."""
    out = df.copy()
    if out.empty:
        return out
    if "strategy" not in out:
        out["strategy"] = out["recipe"].str.split("@").str[0]
    if "family" not in out:
        out["family"] = out.get("template", "__unknown_group__")
    for name, default in (("layer", "L1"), ("proof_standard", "solver_reported")):
        if name not in out:
            out[name] = default
        else:
            out[name] = out[name].fillna(default)
    out["task_contract"] = out.apply(resolve_task_contract, axis=1)
    if "target_gap" not in out:
        out["target_gap"] = None
    out["target_gap"] = out["target_gap"].map(
        lambda value: number if math.isfinite(number := _finite(value)) and number >= 0 else None)
    return out


def group_key(row: Mapping[str, Any]) -> tuple:
    """Proof standards and gap requirements cannot share an accidentally loose lookup."""
    target = _finite(row.get("target_gap"))
    return (str(row.get("layer", "L1")), str(row.get("template", "")),
            resolve_task_contract(row), str(row.get("proof_standard") or "solver_reported"),
            target if math.isfinite(target) and target >= 0 else None)


def row_eligible(row: Mapping[str, Any]) -> bool:
    """Use the same static task-capability mask as the deployed Tool Cards.

    Structural applicability and task eligibility stay distinct. A heuristic can still
    have a measured solution-quality value on a proof task while being ineligible for
    selection on that task. External proof tools need explicit declared eligibility.
    """
    if not _bool(row.get("tool_applicable", row.get("applicable", True)), True):
        return False
    if "task_eligible" in row and not pd.isna(row["task_eligible"]) and not _bool(row["task_eligible"]):
        return False
    name = row.get("recipe")
    if name in RECIPES:
        from ..cards import derive_static
        capability = derive_static(RECIPES.get(name))
        if row.get("template") and capability.supported_template != row["template"]:
            return False
        if resolve_task_contract(row) == "certification":
            if row.get("proof_standard", "solver_reported") == "independently_verified":
                return capability.provides_independent_proof
            target = _finite(row.get("target_gap"))
            return (capability.provides_certificate
                    or (math.isfinite(target) and target >= 0 and capability.provides_bound))
    elif resolve_task_contract(row) == "certification":
        return _bool(row.get("task_eligible"), False)
    return True


def aggregate_repeats(df: pd.DataFrame) -> pd.DataFrame:
    """One expected-performance row per (task, instance, recipe), never a best seed."""
    data = prepare_frame(df)
    if data.empty:
        return data
    keys = ["layer", "task_contract", "proof_standard", "target_gap", "instance_uid", "recipe"]
    rates = ("task_success", "solution_quality", "fail", "time", "memory", "cost",
             "feasible", "solution_verified", "optimal", "observed_utility", "danger_any", "dangerous_error",
             "proof_satisfied", "danger_false_optimal", "danger_semantic",
             "danger_infeasible_misreport", "danger_budget")
    rows = []
    for _, runs in data.groupby(keys, sort=False, dropna=False):
        row = runs.iloc[0].to_dict()
        row["n_observed_runs"] = len(runs)
        row["utility"] = float(np.mean([_finite(v, MISSING_UTILITY)
                                        for v in runs.get("utility", [MISSING_UTILITY])]))
        for name in rates:
            if name in runs:
                vals = pd.to_numeric(runs[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
                if name in ("task_success", "fail"):
                    vals = vals.fillna(1.0 if name == "fail" else 0.0)
                row[name] = float(vals.mean()) if vals.notna().any() else float("nan")
        row["tool_applicable"] = all(_bool(r.get("tool_applicable", r.get("applicable", True)), True)
                                     for _, r in runs.iterrows())
        row["task_eligible"] = all(row_eligible(r) for _, r in runs.iterrows())
        for name in ("time", "solution_quality", "dangerous_error", "proof_satisfied"):
            if f"{name}_coverage" in runs:
                row[f"{name}_coverage"] = float(pd.to_numeric(
                    runs[f"{name}_coverage"], errors="coerce").fillna(0).mean())
            else:
                row[f"{name}_coverage"] = float(np.mean([
                    math.isfinite(_finite(r.get(name))) for _, r in runs.iterrows()]))
        rows.append(row)
    return pd.DataFrame(rows)


def _weights(groups: Iterable[str], supplied: Optional[Mapping[str, float]]) -> Dict[str, float]:
    names = sorted(set(groups))
    if not names:
        return {}
    if supplied is None:
        return {g: 1.0 / len(names) for g in names}
    values = {str(g): _finite(w) for g, w in supplied.items()}
    if any(not math.isfinite(w) or w < 0 for w in values.values()):
        raise ValueError("group_weights must be finite and nonnegative")
    missing = set(names) - set(values)
    if missing:
        raise ValueError(f"group_weights omit evaluated groups: {sorted(missing)}")
    active = {g: values[g] for g in names}
    total = sum(active.values())
    if total <= 0:
        raise ValueError("evaluated group weights must have positive total mass")
    return {g: w / total for g, w in active.items()}


def evaluate_choices(df: pd.DataFrame, choice: Mapping[str, Optional[str]],
                     instance_uids: Optional[Iterable[str]] = None,
                     group_weights: Optional[Mapping[str, float]] = None,
                     group_col: str = "family") -> Dict[str, Any]:
    """Evaluate a policy with a fixed denominator; missing actions are non-successes.

    ``summary`` is the weighted average of within-group instance means. ``time`` and
    ``solution_quality`` are conditional on recorded values and have explicit coverage;
    a missing action always retains utility=-1, success=0, and fail=1 in the main means.
    Pass a single (layer, task_contract) panel. Use ``reference_report`` to split a matrix.
    """
    data = aggregate_repeats(df)
    if not data.empty and len(data[["layer", "task_contract"]].drop_duplicates()) > 1:
        raise ValueError("evaluate_choices requires one layer and task_contract panel")
    if not data.empty and any(len(rows[list(GROUP_FIELDS)].drop_duplicates()) > 1
                              for _, rows in data.groupby("instance_uid")):
        raise ValueError("an instance uid has conflicting task requirements within a panel")
    universe = list(dict.fromkeys(instance_uids if instance_uids is not None else
                                  list(data.get("instance_uid", [])) + list(choice)))
    meta = {uid: rows.iloc[0].to_dict() for uid, rows in data.groupby("instance_uid", sort=False)} \
        if not data.empty else {}
    lookup = {(r["instance_uid"], r["recipe"]): r.to_dict() for _, r in data.iterrows()}
    results = {}
    for uid in universe:
        selected = choice.get(uid)
        observed = lookup.get((uid, selected))
        info = meta.get(uid, {})
        group = str(info.get(group_col, "__missing_instance__"))
        reason = ("missing_choice" if selected is None else "missing_observation" if observed is None
                  else "tool_not_applicable" if not _bool(observed.get("tool_applicable", True), True)
                  else "task_ineligible" if not row_eligible(observed) else None)
        result = {"recipe": selected, "group": group, "missing_reason": reason,
                  "selection_coverage": float(selected is not None),
                  "observation_coverage": float(observed is not None),
                  "tool_applicable": float(observed is not None and _bool(
                      observed.get("tool_applicable", True), True)),
                  "task_eligible": float(observed is not None and row_eligible(observed))}
        if reason is not None:
            result.update(utility=MISSING_UTILITY, task_success=0.0, fail=1.0,
                          solution_quality=float("nan"), time=float("nan"), dangerous_error=float("nan"),
                          proof_satisfied=0.0, feasible=0.0, solution_verified=0.0)
            if observed is not None:
                # Task ineligibility is not a statement that an observed incumbent is bad.
                # Keep measured solution quality and runtime separate from task success.
                result.update({name: _finite(observed.get(name)) for name in
                               ("solution_quality", "time", "dangerous_error", "proof_satisfied",
                                "feasible", "solution_verified")})
        else:
            result.update({name: _finite(observed.get(name)) for name in
                           ("utility", "task_success", "fail", "solution_quality", "time",
                            "dangerous_error", "proof_satisfied", "feasible", "solution_verified")})
            result["utility"] = _finite(observed.get("utility"), MISSING_UTILITY)
            result["task_success"] = _finite(observed.get("task_success"), 0.0)
            result["fail"] = _finite(observed.get("fail"), 1.0)
        for name in ("time", "solution_quality", "dangerous_error", "proof_satisfied"):
            result[f"{name}_coverage"] = (_finite(observed.get(f"{name}_coverage"), float(
                math.isfinite(_finite(observed.get(name))))) if observed is not None else 0.0)
        results[uid] = result
    weights = _weights((r["group"] for r in results.values()), group_weights)
    numeric = ("utility", "task_success", "fail", "solution_quality", "time", "dangerous_error",
               "proof_satisfied", "selection_coverage", "observation_coverage",
               "tool_applicable", "task_eligible", "feasible", "solution_verified")
    groups = {}
    for group in weights:
        values = [r for r in results.values() if r["group"] == group]
        report = {"n_instances": len(values)}
        for name in numeric:
            vals = [_finite(r.get(name)) for r in values]
            known = [v for v in vals if math.isfinite(v)]
            report[name] = float(np.mean(known)) if known else float("nan")
            if name in ("time", "solution_quality", "dangerous_error", "proof_satisfied"):
                report[f"{name}_coverage"] = float(np.mean([
                    r[f"{name}_coverage"] for r in values]))
        groups[group] = report
    summary = {"n_instances": len(universe)}
    for name in tuple(numeric) + ("time_coverage", "solution_quality_coverage",
                                 "dangerous_error_coverage", "proof_satisfied_coverage"):
        vals = [(weights[g], _finite(r.get(name))) for g, r in groups.items()]
        summary[name] = (sum(w * v for w, v in vals) if vals and all(math.isfinite(v) for _, v in vals)
                         else float("nan"))
    summary["n_missing_actions"] = sum(r["missing_reason"] is not None for r in results.values())
    instance_weighted = {"n_instances": len(universe)}
    for name in numeric:
        vals = [_finite(r.get(name)) for r in results.values()]
        known = [v for v in vals if math.isfinite(v)]
        instance_weighted[name] = float(np.mean(known)) if known else float("nan")
        if name in ("time", "solution_quality", "dangerous_error", "proof_satisfied"):
            instance_weighted[f"{name}_coverage"] = float(np.mean([
                r[f"{name}_coverage"] for r in results.values()])) if vals else 0.0
    return {"summary": summary, "groups": groups, "per_instance": results,
            "group_weights": weights, "choices": dict(choice),
            "weighting": f"{group_col}_macro", "missing_utility": MISSING_UTILITY,
            "instance_weighted": instance_weighted,
            "risk_guarantee": "not_established_by_reanalysis"}


def fit_group_strategies(df: pd.DataFrame,
                         group_weights: Optional[Mapping[str, float]] = None,
                         group_col: str = "family") -> Dict[tuple, str]:
    """Fit one fixed strategy per training group with equal instance denominators."""
    data = aggregate_repeats(df)
    if data.empty:
        return {}
    grouped = {}
    for _, row in data.iterrows():
        grouped.setdefault(group_key(row), []).append(row.to_dict())
    table = {}
    for key, rows in grouped.items():
        uids = {r["instance_uid"] for r in rows}
        uid_groups = {r["instance_uid"]: str(r[group_col]) for r in rows}
        weights = _weights(uid_groups.values(), group_weights)
        strategies = sorted({r["strategy"] for r in rows if row_eligible(r)})
        lookup = {(r["instance_uid"], r["strategy"]): r for r in rows}
        def score(strategy):
            values = {uid: _finite(lookup[(uid, strategy)].get("utility"), MISSING_UTILITY)
                      if (uid, strategy) in lookup and row_eligible(lookup[(uid, strategy)])
                      else MISSING_UTILITY for uid in uids}
            return sum(weight * np.mean([values[uid] for uid in uids if uid_groups[uid] == group])
                       for group, weight in weights.items())
        if strategies:
            table[key] = max(strategies, key=lambda s: (score(s), s))
    return table


def capability_fallback(row: Mapping[str, Any], fallback_order=FALLBACK_STRATEGIES) -> Optional[str]:
    """Predeclared catalog-only fallback; no evaluation objective values are consulted."""
    template = str(row.get("template", ""))
    available = {r.name.split("@")[0]: r.name for r in recipes_for(template)}
    for strategy in fallback_order:
        name = available.get(strategy)
        if name is not None and row_eligible({**dict(row), "recipe": name,
                                             "task_eligible": None, "tool_applicable": True}):
            return name
    return None


def _oracle_choices(data: pd.DataFrame) -> Dict[str, Optional[str]]:
    choices = {}
    for uid, rows in data.groupby("instance_uid", sort=False):
        candidates = rows[rows.apply(row_eligible, axis=1)]
        choices[uid] = (candidates.loc[candidates["utility"].idxmax(), "recipe"]
                        if not candidates.empty else None)
    return choices


def reference_report(train: pd.DataFrame, test: pd.DataFrame,
                     instance_uids: Optional[Iterable[str]] = None,
                     group_weights: Optional[Mapping[str, float]] = None,
                     group_col: str = "family") -> Dict[str, Any]:
    """Train-frozen group SBS versus explicitly hindsight group/oracle references.

    Test labels never select the deployed group strategy or its unseen-group fallback.
    Universal SBS is absent when no strategy covers all training instances; a fallback
    mixture is never labelled as a fixed universal strategy.

    Custom weights must cover every observed training and evaluation group and provide
    positive mass in each fitted group. They are restricted and renormalized to observed
    training support for fitting; no utility is extrapolated for unseen test groups.
    """
    training, testing = aggregate_repeats(train), aggregate_repeats(test)
    table = fit_group_strategies(training, group_weights, group_col)
    supplied_uids = list(dict.fromkeys(instance_uids)) if instance_uids is not None else None
    panels = {}
    if testing.empty:
        return {"panels": {}, "evaluation_scope": "development_reanalysis",
                "unobserved_instance_uids": supplied_uids or []}
    all_known = set(testing["instance_uid"])
    for (layer, contract), panel in testing.groupby(["layer", "task_contract"], sort=True):
        train_panel = (training[(training["layer"] == layer) & (training["task_contract"] == contract)]
                       if not training.empty else training)
        uids = ([u for u in supplied_uids if u in set(panel["instance_uid"])]
                if supplied_uids is not None else list(panel["instance_uid"].unique()))
        if not uids:
            continue
        # Unknown instances have no layer/contract. Keep them in one explicit missing-data
        # panel below rather than silently changing a known task panel's composition.
        meta = {uid: rows.iloc[0].to_dict() for uid, rows in panel.groupby("instance_uid", sort=False)}
        frozen, unseen = {}, {}
        for uid in uids:
            row = meta[uid]
            strategy = table.get(group_key(row))
            name = f"{strategy}@{row['template']}" if strategy is not None else None
            if name is not None and row_eligible({**row, "recipe": name, "task_eligible": None,
                                                 "tool_applicable": True}):
                frozen[uid] = name
            else:
                frozen[uid] = capability_fallback(row)
                unseen[uid] = "unseen_training_group" if strategy is None else "frozen_strategy_ineligible"
        frozen_report = evaluate_choices(panel, frozen, uids, group_weights, group_col)
        weights = frozen_report["group_weights"]
        hindsight_table = fit_group_strategies(panel, group_weights, group_col)
        hindsight = {uid: f"{hindsight_table[group_key(row)]}@{row['template']}"
                     if group_key(row) in hindsight_table else None for uid, row in meta.items() if uid in uids}
        vbs = _oracle_choices(panel)
        universal = None
        universal_strategy = None
        if not train_panel.empty:
            train_uids = set(train_panel["instance_uid"])
            candidates = []
            for strategy, rows in train_panel.groupby("strategy"):
                eligible = rows[rows.apply(row_eligible, axis=1)]
                if set(eligible["instance_uid"]) >= train_uids:
                    # The universal strategy is trained using the same family-macro
                    # objective, not a different implicit instance-frequency weighting.
                    by_group = eligible.groupby(group_col)["utility"].mean()
                    training_weights = _weights(map(str, by_group.index), group_weights)
                    score = sum(training_weights[str(group)] * value
                                for group, value in by_group.items())
                    candidates.append((float(score), str(strategy)))
            if candidates:
                universal_strategy = max(candidates)[1]
                choices = {uid: f"{universal_strategy}@{row['template']}" for uid, row in meta.items() if uid in uids}
                universal = evaluate_choices(panel, choices, uids, weights, group_col)
                universal["selection_scope"] = "per_panel_training_only"
        missing_actions = {}
        for uid, row in meta.items():
            if uid not in uids:
                continue
            expected = {r.name for r in recipes_for(row["template"])
                        if row_eligible({**row, "recipe": r.name, "task_eligible": None,
                                         "tool_applicable": True})}
            expected |= set(panel.loc[(panel["template"] == row["template"])
                                      & panel.apply(row_eligible, axis=1), "recipe"])
            observed = set(panel.loc[panel["instance_uid"] == uid, "recipe"])
            missing = sorted(expected - observed)
            if missing:
                missing_actions[uid] = missing
        panels[f"{layer}::{contract}"] = {
            "layer": layer, "task_contract": contract, "group_weights": weights,
            "frozen_group_sbs": frozen_report,
            "hindsight_group_oracle": evaluate_choices(panel, hindsight, uids, weights, group_col),
            "vbs": evaluate_choices(panel, vbs, uids, weights, group_col),
            "universal_sbs": universal, "universal_sbs_strategy": universal_strategy,
            "universal_sbs_selection_scope": "per_panel_training_only",
            "training_weight_rule": "restrict_predeclared_weights_to_observed_training_groups_and_renormalize",
            "unseen_test_group_utility_extrapolated": False,
            "universal_sbs_status": "trained_universal_strategy" if universal is not None else "no_universal_training_strategy",
            "train_group_strategies": [{"key": list(key), "strategy": strategy}
                                       for key, strategy in table.items()
                                       if key[0] == layer and key[2] == contract],
            "test_unseen_group_count": len(unseen), "fallback_reasons": unseen,
            "fallback_order": list(FALLBACK_STRATEGIES),
            "oracle_action_coverage": {"complete": not missing_actions,
                                       "missing_actions": missing_actions,
                                       "action_universe_source": "catalog_plus_observed",
                                       "interpretation": "complete_action_oracle" if not missing_actions else "observed_action_oracle_only"},
        }
    unknown = [uid for uid in supplied_uids or [] if uid not in all_known]
    if unknown:
        panels["__missing_instances__"] = {"frozen_group_sbs": evaluate_choices(
            pd.DataFrame(), {}, unknown), "n_instances": len(unknown),
            "status": "layer_and_task_unknown_missing_observations"}
    return {"panels": panels, "evaluation_scope": "development_reanalysis",
            "unobserved_instance_uids": unknown,
            "oracle_warning": "hindsight_group_oracle and vbs use evaluation labels; they are not deployment scores"}
