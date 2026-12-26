"""Risk-constrained two-stage router (ORPick §4.3–§4.4) with Learn-then-Test calibration.

Stage A (hard mask): Tool-Card static capabilities exclude recipes that cannot handle the
instance class or provide a required certificate (orpick.cards.applicable).

Stage B (risk-constrained Pareto): predict a failure score per candidate; the risk-feasible
set is {a : score(a) <= lambda_hat}; choose the lowest predicted-cost candidate in it. The
threshold lambda_hat is calibrated by Learn-then-Test so the DEPLOYED policy's marginal
failure rate R(pi) <= rho w.p. >= 1-delta (Proposition 1). Empty feasible set -> abstain
(degrade to the most-robust candidate and flag high risk).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..cards import CardStore
from ..core.evaluation import EVALUATION_VERSION, finite_number
from ..core.types import Context
from ..features import CandidateFeaturizer
from ..recipes import recipes_for
from .calibration import LTTResult, learn_then_test, per_action_upper_bounds
from .predictors import MultiHeadPredictor, build_training_table, current_failure_label


POLICY_OBJECTIVE = "minimum_predicted_time_within_risk_gate"


@dataclass
class RouteDecision:
    recipe: Optional[str]
    scores: Dict[str, float]
    costs: Dict[str, float]
    risk_feasible: List[str]
    abstained: bool
    policy_objective: str = POLICY_OBJECTIVE


class RiskConstrainedRouter:
    def __init__(self, predictor: MultiHeadPredictor, cards: CardStore,
                 featurizer: CandidateFeaturizer, rho: float = 0.05, delta: float = 0.1,
                 gate_mode: str = "ltt"):
        self.predictor = predictor
        self.cards = cards
        self.featurizer = featurizer
        self.rho = rho
        self.delta = delta
        self.gate_mode = gate_mode              # "ltt" | "per_action" (§5.1 building-block gate)
        self.lambda_hat: float = 1.0
        self.ltt: Optional[LTTResult] = None
        self.p_bar: Dict[str, float] = {}       # per-action marginal upper bounds (§5.1 L1)
        self.label_col: str = "fail"
        self.label_semantics_version: str = f"{EVALUATION_VERSION}:fail"
        self.policy_objective: str = POLICY_OBJECTIVE
        self.calibration_unit: str = "instance_uid"
        self.repetition_reduction = {"failure": "any_run_fails", "utility": "mean_runs"}

    @property
    def name(self) -> str:
        return f"ORPick(rho={self.rho},gate={self.gate_mode})"

    # ---- training + policy calibration ----
    def fit(self, train_contexts: List[Context], train_df: pd.DataFrame,
            calib_contexts: List[Context], calib_df: pd.DataFrame,
            lambda_grid: Optional[List[float]] = None,
            correction: str = "bonferroni", label_col: str = "fail") -> "RiskConstrainedRouter":
        self.label_col = label_col
        self.label_semantics_version = f"{EVALUATION_VERSION}:{label_col}"
        # New task requirements/labels require a fresh gate; do not retain an earlier
        # calibration if refitting fails partway through.
        self.ltt, self.p_bar, self.lambda_hat = None, {}, 0.0
        feats, meta = build_training_table(train_contexts, train_df, self.featurizer, label_col)
        self.predictor.fit(feats, meta)
        self._calibrate(calib_contexts, calib_df, lambda_grid, correction)
        return self

    def _candidate_scores(self, ctx: Context) -> Tuple[List[str], np.ndarray, np.ndarray]:
        recs = [r for r in recipes_for(ctx.d.template)
                if r.name in self.cards.applicable_recipes(ctx.d, ctx)]
        if not recs:
            return [], np.array([], dtype=float), np.array([], dtype=float)
        rows = self.featurizer.rows(ctx, recs)
        names = [n for n, _ in rows]
        pred = self.predictor.predict([d for _, d in rows])
        return names, pred["p_fail"], pred["cost"]

    def _choose_from(self, names: List[str], score_map: Dict[str, float],
                     cost_map: Dict[str, float], lam: float) -> RouteDecision:
        feasible = [n for n in names if score_map[n] <= lam]
        if feasible:
            chosen = min(feasible, key=lambda n: cost_map[n])
            return RouteDecision(chosen, score_map, cost_map, feasible, abstained=False)
        chosen = min(names, key=lambda n: score_map[n]) if names else None
        return RouteDecision(chosen, score_map, cost_map, [], abstained=True)

    def _choose_at(self, ctx: Context, lam: float) -> RouteDecision:
        names, scores, costs = self._candidate_scores(ctx)
        return self._choose_from(names, dict(zip(names, scores)),
                                 dict(zip(names, costs)), lam)

    def _calibrate(self, calib_contexts, calib_df, lambda_grid, correction) -> None:
        if lambda_grid is None:
            lambda_grid = [round(x, 3) for x in np.linspace(0.0, 1.0, 21)]
        # Each calibration instance contributes one Bernoulli task label. Repeated
        # executions are dependent observations, so use conservative any-run failure
        # and mean utility, never a final row or an inflated calibration sample size.
        fail_lut, util_lut = {}, {}
        for key, group in calib_df.groupby(["instance_uid", "recipe"], sort=False):
            records = group.to_dict("records")
            fail_lut[key] = max(current_failure_label(r, self.label_col) for r in records)
            values = [finite_number(r.get("utility")) for r in records]
            values = [v for v in values if v is not None]
            util_lut[key] = float(np.mean(values)) if values else 0.0
        # per-action marginal upper bounds p-bar_a (Clopper-Pearson, union delta/K_max) — §5.1 L1
        fail_by_recipe: Dict[str, List[int]] = {}
        for (_, recipe), failed in fail_lut.items():
            fail_by_recipe.setdefault(recipe, []).append(failed)
        self.p_bar = per_action_upper_bounds(fail_by_recipe, self.delta, len(fail_by_recipe))
        # featurize each calibration instance ONCE, then sweep lambda over the cached scores
        cached = []
        seen = set()
        for ctx in calib_contexts:
            if ctx.d.uid in seen:
                continue
            seen.add(ctx.d.uid)
            names, scores, costs = self._candidate_scores(ctx)
            cached.append((ctx, names, dict(zip(names, scores)), dict(zip(names, costs))))
        fail_by_lambda: Dict[float, List[int]] = {}
        util_by_lambda: Dict[float, float] = {}
        for lam in lambda_grid:
            fails, utils = [], []
            for ctx, names, smap, cmap in cached:
                dec = self._choose_from(names, smap, cmap, lam)
                if dec.recipe is None:
                    fails.append(1)
                    utils.append(0.0)
                    continue
                fails.append(fail_lut.get((ctx.d.uid, dec.recipe), 1))
                utils.append(util_lut.get((ctx.d.uid, dec.recipe), 0.0))
            fail_by_lambda[lam] = fails
            util_by_lambda[lam] = float(np.mean(utils)) if utils else 0.0
        self.ltt = learn_then_test(fail_by_lambda, util_by_lambda, self.rho, self.delta,
                                   correction=correction)
        self.lambda_hat = self.ltt.lambda_hat if self.ltt.lambda_hat is not None else 0.0

    # ---- deployment ----
    def decide(self, ctx: Context) -> RouteDecision:
        if self.gate_mode == "per_action":
            # §5.1 building-block gate: A_rho = {a : p-bar_a <= rho}, then min predicted cost
            names, scores, costs = self._candidate_scores(ctx)
            smap, cmap = dict(zip(names, scores)), dict(zip(names, costs))
            feasible = [n for n in names if self.p_bar.get(n, 1.0) <= self.rho]
            pb = {n: self.p_bar.get(n, 1.0) for n in names}
            if feasible:
                chosen = min(feasible, key=lambda n: cmap[n])
                return RouteDecision(chosen, pb, cmap, feasible, abstained=False)
            chosen = min(names, key=lambda n: pb[n]) if names else None
            return RouteDecision(chosen, pb, cmap, [], abstained=True)
        return self._choose_at(ctx, self.lambda_hat)

    def choose(self, ctx: Context) -> Optional[str]:
        return self.decide(ctx).recipe

    def choose_all(self, contexts: List[Context]) -> Dict[str, str]:
        out = {}
        for c in contexts:
            r = self.choose(c)
            if r is not None:
                out[c.d.uid] = r
        return out
