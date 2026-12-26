"""Metrics (ORPick §7.3). Operate on the derived performance matrix and a policy's
chosen recipe per instance. Metrics are not averaged across layers (§7.3 discipline).
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd


def _number(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if np.isfinite(number) else float("nan")


def _flag(value) -> bool:
    if isinstance(value, str):
        return value.lower() in ("true", "1", "yes")
    number = _number(value)
    return bool(number) if np.isfinite(number) else False


def _chosen_rows(df: pd.DataFrame, choice: Dict[str, str],
                 expected_uids: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Select all repeat runs and retain one failure row for each missing choice.

    The default population is all matrix instances plus any additional choice keys.
    Callers evaluating a larger, predefined test population can pass ``expected_uids``.
    Repeat runs remain separate here: metrics first evaluate each run, then average
    within an instance, so a frequently repeated recipe never gets extra weight.
    """
    if expected_uids is None:
        population = list(df["instance_uid"].unique()) if "instance_uid" in df else []
        population += list(choice)
    else:
        population = list(expected_uids)
    population = list(dict.fromkeys(population))
    recs = []
    for uid in population:
        candidates = (df[df["instance_uid"] == uid] if "instance_uid" in df
                      else pd.DataFrame())
        recipe = choice.get(uid)
        chosen = (candidates[candidates["recipe"] == recipe]
                  if recipe and "recipe" in candidates else pd.DataFrame())
        if not chosen.empty:
            for record in chosen.to_dict("records"):
                record.update(_selection_missing=False, _observation_missing=False)
                recs.append(record)
            continue
        # Metadata remains available for stratified denominators even when a policy
        # abstains or selects an applicable recipe whose observation is missing.
        metadata = ("layer", "family", "template", "size", "seed", "sense", "requires_cert",
                    "target_gap", "task_contract", "proof_standard", "cutoff")
        record = ({key: candidates.iloc[0][key] for key in metadata if key in candidates}
                  if not candidates.empty else {})
        record.update(instance_uid=uid, recipe=recipe, status="missing_observation" if recipe
                      else "missing_selection", feasible=False, optimal=False,
                      solver_feasible=False, solver_optimal=False, task_success=False,
                      task_non_success=True, dangerous_error=False, danger_any=False,
                      danger_false_optimal=False, fail=1, utility=-1.0, time=np.nan,
                      memory=np.nan, objective=np.nan, reported_objective=np.nan,
                      gap=np.nan, gap_self=np.nan, solution_quality=np.nan,
                      first_feasible_time=np.nan, first_feasible_time_verified=False,
                      _selection_missing=not bool(recipe), _observation_missing=True)
        recs.append(record)
    columns = list(df.columns) + ["instance_uid", "recipe", "task_success", "fail", "time",
                                 "utility", "_selection_missing", "_observation_missing"]
    return pd.DataFrame(recs) if recs else pd.DataFrame(columns=list(dict.fromkeys(columns)))


def _instance_mean(rows: pd.DataFrame, values, *, observed_only: bool = False) -> float:
    """Equal instance weights, with equal repeat weights within each instance."""
    if rows.empty:
        return float("nan")
    values = np.asarray(values, dtype=float)
    if "instance_uid" not in rows:
        values = values[np.isfinite(values)] if observed_only else values
        return float(np.mean(values)) if len(values) else float("nan")
    frame = pd.DataFrame({"instance_uid": rows["instance_uid"].to_numpy(), "value": values})
    means = []
    for _, group in frame.groupby("instance_uid", sort=False, dropna=False):
        vals = group["value"].to_numpy()
        vals = vals[np.isfinite(vals)] if observed_only else vals
        if len(vals):
            means.append(float(np.mean(vals)))
    return float(np.mean(means)) if means else float("nan")


def _task_success(row) -> bool:
    if _flag(row.get("_observation_missing", False)):
        return False
    if np.isfinite(_number(row.get("task_success"))):
        return _flag(row["task_success"])
    # Preserve conservative support for old hand-built runtime tables containing
    # only optimal/time. Other legacy records use the shared contract inference.
    if not any(key in row for key in ("task_contract", "feasible", "requires_cert",
                                      "target_gap")):
        return _flag(row.get("optimal", False))
    from ..core.evaluation import evaluate_row
    return _flag(evaluate_row(row).get("task_success", False))


def _dangerous_error(row) -> float:
    flags = [_number(row.get(key)) for key in
             ("danger_semantic", "danger_infeasible_misreport", "danger_budget",
              "danger_false_optimal", "dangerous_error", "danger_any")]
    if any(np.isfinite(value) and value != 0 for value in flags):
        return 1.0
    if any(np.isfinite(_number(row.get(key))) for key in ("dangerous_error", "danger_any")):
        return 0.0
    return 0.0 if all(np.isfinite(value) for value in flags[:4]) else float("nan")


def _claimed_feasible(row) -> bool:
    return (_flag(row.get("solver_feasible")) or row.get("status") in ("optimal", "feasible"))


def _joint_failure(row) -> float:
    failure = _number(row.get("fail"))
    if np.isfinite(failure):
        return float(_flag(failure))
    if not _task_success(row):
        return 1.0
    return _dangerous_error(row)


def closed_gap(policy_util: float, sbs: float, vbs: float) -> float:
    """(policy - SBS) / (VBS - SBS); 1.0 == matches oracle VBS, 0 == matches SBS.

    Returns NaN when VBS == SBS (no gap to close), rather than a spurious large value.
    """
    denom = vbs - sbs
    if not all(np.isfinite(v) for v in (policy_util, sbs, vbs)) or denom <= 1e-9:
        return float("nan")
    return (policy_util - sbs) / denom


def par_k(df_chosen: pd.DataFrame, cutoff: float, k: int = 2) -> float:
    """PAR-k for task success; unsuccessful runs cost k*cutoff.

    Runtime is the existing Observation.t. Feasibility and solution-quality tasks do
    not acquire a proof requirement simply because this is a runtime metric.
    """
    vals = []
    for _, r in df_chosen.iterrows():
        runtime = _number(r.get("time"))
        if _task_success(r) and np.isfinite(runtime) and 0 <= runtime <= cutoff:
            vals.append(runtime)
        else:
            vals.append(k * cutoff)
    return _instance_mean(df_chosen, vals)


def success_at_budget(df_chosen: pd.DataFrame, budget: float) -> float:
    """Fraction satisfying their task contract within ``budget`` seconds."""
    ok = [float(_task_success(r) and np.isfinite(_number(r.get("time")))
                and 0 <= _number(r.get("time")) <= budget)
          for _, r in df_chosen.iterrows()]
    return _instance_mean(df_chosen, ok)


def risk_violation_rate(df_chosen: pd.DataFrame) -> float:
    """Joint task-non-success OR dangerous-error rate, with equal instance weights.

    This is the frozen ``fail`` event used by the risk gate, not the silent-error
    rate. An empty evaluated population has no estimable risk (NaN).
    """
    return _instance_mean(df_chosen, [_joint_failure(r) for _, r in df_chosen.iterrows()])


def false_optimal_rate(df: pd.DataFrame, choice: Dict[str, str],
                       expected_uids: Optional[Iterable[str]] = None) -> float:
    """Among chosen runs that CLAIM optimal, the fraction flagged false-optimal.

    Denominator = all claimed-optimal chosen runs (fixed, cannot be gamed by routing only
    to clean instances), per §7.3 pre-registered definition.
    """
    rows = _chosen_rows(df, choice, expected_uids)
    mask = [(_flag(r.get("solver_optimal")) or r.get("status") == "optimal")
            for _, r in rows.iterrows()]
    claimed = rows.loc[mask]
    if claimed.empty:
        return float("nan")
    return _instance_mean(claimed, [_number(r.get("danger_false_optimal"))
                                    for _, r in claimed.iterrows()])


def silent_failure_rate(df: pd.DataFrame, choice: Dict[str, str],
                       expected_uids: Optional[Iterable[str]] = None) -> float:
    """RQ3 headline: fraction of chosen runs the SOLVER claims succeeded (feasible) but the
    INDEPENDENT verifier flags as a true failure (danger). This is the silent semantic failure
    an execution-reward system cannot see; the risk gate is meant to drive it to zero.
    Denominator = chosen runs the solver claimed feasible."""
    rows = _chosen_rows(df, choice, expected_uids)
    claimed = rows.loc[[_claimed_feasible(r) for _, r in rows.iterrows()]]
    if claimed.empty:
        return float("nan")
    # An honest feasible result without a required proof is task non-success, not
    # an independently discovered dangerous error.
    return _instance_mean(claimed, [_dangerous_error(r) for _, r in claimed.iterrows()])


def conditional_coverage(df: pd.DataFrame, choice: Dict[str, str], by: str = "family",
                         expected_uids: Optional[Iterable[str]] = None
                         ) -> Dict[str, float]:
    """Legacy name for stratified joint failure; not a conditional guarantee."""
    rows = _chosen_rows(df, choice, expected_uids)
    if rows.empty or by not in rows.columns:
        return {}
    return {str(g): risk_violation_rate(gg) for g, gg in rows.groupby(by, dropna=False)}


def metric_counts(df: pd.DataFrame, choice: Dict[str, str],
                  expected_uids: Optional[Iterable[str]] = None) -> Dict[str, int]:
    """Explicit population and claim denominators accompanying policy metrics."""
    rows = _chosen_rows(df, choice, expected_uids)
    if rows.empty:
        return {key: 0 for key in ("expected_instances", "selected_instances",
                                  "observed_instances", "observed_runs",
                                  "claimed_feasible_runs", "claimed_optimal_runs")}
    observed = rows.loc[~rows["_observation_missing"].astype(bool)]
    selected = rows.loc[~rows["_selection_missing"].astype(bool)]
    return {"expected_instances": int(rows["instance_uid"].nunique()),
            "selected_instances": int(selected["instance_uid"].nunique()),
            "observed_instances": int(observed["instance_uid"].nunique()),
            "observed_runs": len(observed),
            "claimed_feasible_runs": sum(_claimed_feasible(r)
                                         for _, r in observed.iterrows()),
            "claimed_optimal_runs": sum(_flag(r.get("solver_optimal")) or
                                        r.get("status") == "optimal"
                                        for _, r in observed.iterrows())}


def selection_coverage(df: pd.DataFrame, choice: Dict[str, str],
                       expected_uids: Optional[Iterable[str]] = None) -> float:
    """Fraction of expected instances with a selected, observed recipe."""
    counts = metric_counts(df, choice, expected_uids)
    return (counts["observed_instances"] / counts["expected_instances"]
            if counts["expected_instances"] else float("nan"))


def improvement_vs_sbs(policy_util_by_inst: Dict[str, float],
                       sbs_by_inst: Dict[str, float]) -> float:
    diffs = [policy_util_by_inst.get(u, -1.0) - sbs_by_inst[u] for u in sbs_by_inst]
    return float(np.mean(diffs)) if diffs else float("nan")


def normalized_cost(df: pd.DataFrame, choice: Dict[str, str],
                    expected_uids: Optional[Iterable[str]] = None) -> float:
    """Mean observed terminal time; missing observations have no invented cost."""
    rows = _chosen_rows(df, choice, expected_uids)
    return _instance_mean(rows, [_number(r.get("time")) for _, r in rows.iterrows()],
                          observed_only=True)


def peak_memory(df: pd.DataFrame, choice: Dict[str, str],
                expected_uids: Optional[Iterable[str]] = None) -> float:
    rows = _chosen_rows(df, choice, expected_uids)
    vals = [_number(r.get("memory")) for _, r in rows.iterrows()]
    vals = [v for v in vals if np.isfinite(v)]
    return float(max(vals)) if vals else float("nan")


def time_to_first_feasible(df: pd.DataFrame, choice: Dict[str, str],
                          expected_uids: Optional[Iterable[str]] = None) -> float:
    """Mean genuine first verified-feasible event time, NaN without event evidence.

    A future collector may provide ``first_feasible_time`` together with
    ``first_feasible_time_verified=True`` after validating the event's solution.
    Final Observation.t alone cannot identify a first-solution time.
    """
    rows = _chosen_rows(df, choice, expected_uids)
    times = []
    for _, row in rows.iterrows():
        time = _number(row.get("first_feasible_time"))
        verified = _flag(row.get("first_feasible_time_verified"))
        times.append(time if verified and np.isfinite(time) and time >= 0 else float("nan"))
    return _instance_mean(rows, times, observed_only=True)


def terminal_time_feasible(df: pd.DataFrame, choice: Dict[str, str],
                           expected_uids: Optional[Iterable[str]] = None) -> float:
    """Mean terminal Observation.t for runs ending with verified feasible solutions."""
    rows = _chosen_rows(df, choice, expected_uids)
    feasible = rows.loc[[_flag(r.get("feasible")) for _, r in rows.iterrows()]]
    return _instance_mean(feasible, [_number(r.get("time")) for _, r in feasible.iterrows()],
                          observed_only=True)


def selection_regret_vs_vbs(policy_util_by_inst: Dict[str, float],
                            vbs_by_inst: Dict[str, float]) -> float:
    diffs = [vbs_by_inst[u] - policy_util_by_inst.get(u, -1.0) for u in vbs_by_inst]
    return float(np.mean(diffs)) if diffs else float("nan")


def policy_utility(df: pd.DataFrame, choice: Dict[str, str],
                   expected_uids: Optional[Iterable[str]] = None) -> Dict[str, float]:
    """Per-instance mean utility over all repeats, retaining missing-choice penalties."""
    rows = _chosen_rows(df, choice, expected_uids)
    return {uid: float(np.mean([_number(r.get("utility")) for _, r in group.iterrows()]))
            for uid, group in rows.groupby("instance_uid", sort=False)}


def pareto_hypervolume(points: List[tuple], ref: tuple = (0.0, 0.0)) -> float:
    """2D hypervolume for maximization objectives (quality, -cost) vs a reference point."""
    pts = sorted([p for p in points if p[0] >= ref[0] and p[1] >= ref[1]],
                 key=lambda p: p[0], reverse=True)
    hv = 0.0
    prev_y = ref[1]
    # Pareto front then rectangle sum
    front = []
    best_y = -np.inf
    for p in sorted(pts, key=lambda p: (-p[0], -p[1])):
        if p[1] > best_y:
            front.append(p)
            best_y = p[1]
    front.sort(key=lambda p: p[0])
    prev_x = ref[0]
    for (x, y) in front:
        hv += (x - prev_x) * (y - ref[1])
        prev_x = x
    return float(hv)


def brier_score(probs: List[float], outcomes: List[int]) -> float:
    p = np.asarray(probs, float); o = np.asarray(outcomes, float)
    return float(np.mean((p - o) ** 2)) if p.size else 0.0


def ece(probs: List[float], outcomes: List[int], n_bins: int = 10) -> float:
    p = np.asarray(probs, float); o = np.asarray(outcomes, float)
    if p.size == 0:
        return 0.0
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for i in range(n_bins):
        mask = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if mask.sum() == 0:
            continue
        e += mask.mean() * abs(p[mask].mean() - o[mask].mean())
    return float(e)


def risk_coverage_curve(scores: List[float], correct: List[int]) -> List[tuple]:
    """(coverage, risk) curve: accept the most-confident fraction, measure error rate."""
    order = np.argsort(-np.asarray(scores, float))
    c = np.asarray(correct, int)[order]
    out = []
    for k in range(1, len(c) + 1):
        cov = k / len(c)
        risk = 1.0 - c[:k].mean()
        out.append((float(cov), float(risk)))
    return out
