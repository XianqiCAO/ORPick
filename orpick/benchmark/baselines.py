"""Baseline routing policies (ORPick §7.2).

Every policy chooses a *strategy* per instance (then maps to that family's concrete recipe
`{strategy}@{template}`), so all policies share the exact same action space as ORPick.

  VBSPolicy        : oracle per-instance best (upper bound; uses test labels)
  SBSPolicy        : single globally-best strategy (algorithm-selection lower reference)
  SingleDefault    : a fixed strategy (e.g. arcmip_scip)  -> the "fixed default solver" baseline
  RandomPolicy     : random applicable recipe
  GroupSBSPolicy   : training-frozen strategy per template and task contract
  RulePolicy       : compatibility name for GroupSBSPolicy
  AutoFolioPolicy  : classic algorithm selection — HistGBDT on structural features -> strategy
                     (the strong non-LLM opponent ORPick must beat)

ORPick's own learned router lives in orpick.router, not here.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..core.types import Context
from ..core.evaluation import resolve_task_contract
from ..cards import CardStore
from ..recipes import RECIPES, recipes_for
from ..features.structural import structural_features
from .references import (FALLBACK_STRATEGIES, aggregate_repeats, fit_group_strategies,
                         group_key, row_eligible)


def _recipe_for(strategy: str, template: str) -> Optional[str]:
    name = f"{strategy}@{template}"
    return name if name in RECIPES else None


def applicable_recipes(ctx: Context):
    """All comparison policies share ORPick's static Tool-Card capability mask."""
    cards = CardStore()
    # Explicit contracts take precedence over the legacy requires_certificate flag.
    from dataclasses import replace
    masked_ctx = replace(ctx, requires_certificate=resolve_task_contract(ctx) == "certification")
    allowed = set(cards.applicable_recipes(ctx.d, masked_ctx))
    return [r for r in recipes_for(ctx.d.template) if r.name in allowed]


def _context_group(ctx: Context) -> tuple:
    return group_key({"layer": ctx.d.meta.get("layer", "L1"), "template": ctx.d.template,
                      "task_contract": resolve_task_contract(ctx),
                      "proof_standard": getattr(ctx, "proof_standard", "solver_reported"),
                      "target_gap": ctx.target_gap})


def _fallback(ctx: Context, order=FALLBACK_STRATEGIES) -> Optional[str]:
    candidates = {r.name.split("@")[0]: r.name for r in applicable_recipes(ctx)}
    return next((candidates[s] for s in order if s in candidates), None)


class Policy:
    name = "policy"

    def choose_all(self, contexts: List[Context]) -> Dict[str, Optional[str]]:
        return {c.d.uid: self.choose(c) for c in contexts}

    def choose(self, ctx: Context) -> Optional[str]:
        raise NotImplementedError


class VBSPolicy(Policy):
    name = "VBS"

    def __init__(self, df_eval: pd.DataFrame):
        data = aggregate_repeats(df_eval)
        self.best = {}
        if data.empty:
            return
        for uid, runs in data.groupby("instance_uid"):
            eligible = runs[runs.apply(row_eligible, axis=1)]
            self.best[uid] = (eligible.loc[eligible["utility"].idxmax(), "recipe"]
                              if not eligible.empty else None)

    def choose(self, ctx: Context) -> Optional[str]:
        chosen = self.best.get(ctx.d.uid)
        return chosen if chosen in {r.name for r in applicable_recipes(ctx)} else None


class SBSPolicy(Policy):
    """Single Best Solver: one strategy applied to every instance (no per-family adaptation).

    Chosen among strategies applicable to ALL instances in training (classic SBS reference).
    """

    name = "SBS"

    def __init__(self, df_train: pd.DataFrame):
        data = aggregate_repeats(df_train)
        if data.empty:
            self.sbs_strategy = None
            self.metadata = {"reference": "training_universal_strategy",
                             "selection_scope": "training_pool_all_contracts",
                             "status": "no_universal_training_strategy"}
            return
        instances = set(data["instance_uid"].unique())
        cover = {}
        util = {}
        for (strat, uid), g in data.groupby(["strategy", "instance_uid"]):
            g = g[g.apply(row_eligible, axis=1)]
            if g.empty:
                continue
            cover.setdefault(strat, set()).add(uid)
            util.setdefault(strat, []).append(float(g["utility"].mean()))
        universal = [s for s, c in cover.items() if c >= instances]
        def score(strategy):
            rows = data[(data["strategy"] == strategy) & data.apply(row_eligible, axis=1)]
            return float(rows.groupby("family")["utility"].mean().mean())
        self.sbs_strategy = max(universal, key=lambda s: (score(s), s)) if universal else None
        self.metadata = {"reference": "training_universal_strategy",
                         "selection_scope": "training_pool_all_contracts",
                         "status": "available" if universal else "no_universal_training_strategy"}

    def choose(self, ctx: Context) -> Optional[str]:
        r = _recipe_for(self.sbs_strategy, ctx.d.template) if self.sbs_strategy else None
        return r if r in {r.name for r in applicable_recipes(ctx)} else None


class SingleDefaultPolicy(Policy):
    def __init__(self, strategy: str, df_train: pd.DataFrame,
                 fallback_order=FALLBACK_STRATEGIES):
        self.strategy = strategy
        self.name = f"default:{strategy}"
        self.fallback_order = tuple(fallback_order)
        self.selection_metadata = {}
        self.metadata = {"requested_strategy": strategy, "fallback_order": list(self.fallback_order),
                         "fallback_uses_training_outcomes": False,
                         "interpretation": "fixed_strategy_with_declared_capability_fallback"}

    def choose(self, ctx: Context) -> Optional[str]:
        r = _recipe_for(self.strategy, ctx.d.template)
        if r in {candidate.name for candidate in applicable_recipes(ctx)}:
            reason = "fixed_strategy"
        else:
            r = _fallback(ctx, self.fallback_order)
            reason = "declared_capability_fallback"
        self.selection_metadata[ctx.d.uid] = {"recipe": r, "reason": reason}
        return r


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.RandomState(seed)

    def choose(self, ctx: Context) -> Optional[str]:
        recs = applicable_recipes(ctx)
        return recs[self.rng.randint(len(recs))].name if recs else None


class GroupSBSPolicy(Policy):
    """A deployment baseline: freeze one strategy per training task group.

    An unseen group uses a predeclared capability rule, never the evaluation outcomes.
    A lookup includes layer, template, contract, proof standard and requested gap.
    """

    name = "group_sbs"

    def __init__(self, df_train: pd.DataFrame, fallback_order=FALLBACK_STRATEGIES):
        self.table = fit_group_strategies(df_train)
        self.fallback_order = tuple(fallback_order)
        self.selection_metadata = {}
        self.metadata = {"fit_source": "training_data_only", "group_fields": [
            "layer", "template", "task_contract", "proof_standard", "target_gap"],
            "fallback_order": list(self.fallback_order),
            "fallback_uses_evaluation_outcomes": False}

    def choose(self, ctx: Context) -> Optional[str]:
        key = _context_group(ctx)
        strategy = self.table.get(key)
        recipe = _recipe_for(strategy, ctx.d.template) if strategy else None
        if recipe in {r.name for r in applicable_recipes(ctx)}:
            reason = "training_group_strategy"
        else:
            recipe = _fallback(ctx, self.fallback_order)
            reason = "unseen_training_group" if strategy is None else "frozen_strategy_ineligible"
        self.selection_metadata[ctx.d.uid] = {"recipe": recipe, "reason": reason,
                                             "group_key": list(key)}
        return recipe


class RulePolicy(GroupSBSPolicy):
    """Backward-compatible name for the now explicit train-frozen grouped SBS."""

    name = "rule_lookup"


class ExecutionRewardPolicy(Policy):
    """EVOM-style execution/objective-reward selector (ORPick §7.2): picks the recipe with
    the best SOLVER-CLAIMED (observed) quality, with no independent verifier. It is fooled by
    relaxation-type fragile recipes that report a better objective while being truly infeasible
    — the baseline whose true silent-failure rate ORPick's risk gate must beat (RQ3)."""

    name = "execution_reward"

    def __init__(self, df_eval: pd.DataFrame):
        # observed-optimal choice: the recipe an execution-reward system would select/produce
        data = aggregate_repeats(df_eval)
        self.best = {}
        if data.empty:
            return
        for uid, g in data.groupby("instance_uid"):
            eligible = g[g.apply(row_eligible, axis=1)]
            self.best[uid] = (eligible.loc[eligible["observed_utility"].idxmax(), "recipe"]
                              if not eligible.empty else None)

    def choose(self, ctx: Context) -> Optional[str]:
        chosen = self.best.get(ctx.d.uid)
        return chosen if chosen in {r.name for r in applicable_recipes(ctx)} else None


class AutoFolioPolicy(Policy):
    """Classic per-instance algorithm selection on structural features (HistGBDT)."""

    name = "autofolio"

    def __init__(self, df_train: pd.DataFrame, train_contexts: List[Context]):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.feature_extraction import DictVectorizer
        self.fallback = GroupSBSPolicy(df_train)
        # label each training instance by its best strategy
        data = aggregate_repeats(df_train)
        best = {}
        for uid, g in (data.groupby("instance_uid") if not data.empty else []):
            eligible = g[g.apply(row_eligible, axis=1)]
            if not eligible.empty:
                best[uid] = eligible.loc[eligible["utility"].idxmax(), "strategy"]
        feats, labels = [], []
        self._templates = {}
        for c in train_contexts:
            if c.d.uid in best:
                feats.append(structural_features(c.d))
                labels.append(best[c.d.uid])
                self._templates[c.d.uid] = c.d.template
        self.dv = DictVectorizer(sparse=False)
        self.clf = None
        if not feats:
            return
        X = self.dv.fit_transform(feats)
        self.clf = HistGradientBoostingClassifier(max_iter=200, random_state=0)
        self.clf.fit(X, labels)

    def choose(self, ctx: Context) -> Optional[str]:
        if self.clf is None:
            return self.fallback.choose(ctx)
        X = self.dv.transform([structural_features(ctx.d)])
        strat = self.clf.predict(X)[0]
        r = _recipe_for(strat, ctx.d.template)
        return r if r in {candidate.name for candidate in applicable_recipes(ctx)} else self.fallback.choose(ctx)


# --------------------------------------------------------------------------------------
# General LLM-router baselines reduced to the recipe action space (ORPick §7.2 item 7).
# All share the same recipes + three-view features; they differ only in the selection rule,
# and crucially NONE has ORPick's calibrated risk gate / independent-verifier danger signal.
# --------------------------------------------------------------------------------------
class LearnedRecipeScorer:
    """Shared learned scorer: predicts verified utility and cost per (instance, recipe) from
    the three-view features (HistGBDT). The reduction target for RouteLLM/FrugalGPT/Hybrid-LLM."""

    def __init__(self, train_contexts: List[Context], df_train: pd.DataFrame):
        from sklearn.ensemble import HistGradientBoostingRegressor
        from ..cards import CardStore
        from ..features import CandidateFeaturizer, FeatureConfig, FeatureSpace
        from ..router.predictors import build_training_table
        cards = CardStore(); cards.update_empirical(df_train.to_dict("records"))
        self.feat = CandidateFeaturizer(FeatureConfig(use_risk=False, risk_probe=False), cards)
        feats, meta = build_training_table(train_contexts, df_train, self.feat)
        self.fs = FeatureSpace().fit(feats)
        X = self.fs.transform(feats)
        self.util = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(
            X, meta["utility"].to_numpy())
        self.cost = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(
            X, np.log1p(meta["time"].to_numpy()))

    def score(self, ctx: Context, recipes) -> Dict[str, Dict[str, float]]:
        rows = self.feat.rows(ctx, recipes)
        X = self.fs.transform([d for _, d in rows])
        u = self.util.predict(X); c = np.expm1(self.cost.predict(X))
        return {n: {"utility": float(u[i]), "cost": float(c[i])}
                for i, (n, _) in enumerate(rows)}


class RouteLLMPolicy(Policy):
    """RouteLLM-style: a learned router scoring recipes by predicted quality (utility) and
    cost; pick argmax (utility - lam*cost). No risk gate (Ong et al. 2024, adapted)."""

    name = "routellm"

    def __init__(self, train_contexts: List[Context], df_train: pd.DataFrame, lam: float = 1e-3):
        self.scorer = LearnedRecipeScorer(train_contexts, df_train)
        self.lam = lam

    def choose(self, ctx: Context) -> str:
        recs = applicable_recipes(ctx)
        if not recs:
            return None
        s = self.scorer.score(ctx, recs)
        return max(s, key=lambda n: s[n]["utility"] - self.lam * s[n]["cost"])


class FrugalGPTPolicy(Policy):
    """FrugalGPT-style cascade: order recipes cheapest-first; accept the first whose learned
    acceptance score (predicted utility) clears a threshold, else escalate. The natural rival
    to SEVE — escalation is triggered by predicted ANSWER QUALITY, not by calibrated risk
    (Chen et al. 2023, adapted)."""

    name = "frugalgpt"

    def __init__(self, train_contexts: List[Context], df_train: pd.DataFrame, tau: float = 0.8):
        self.scorer = LearnedRecipeScorer(train_contexts, df_train)
        self.tau = tau

    def choose(self, ctx: Context) -> str:
        recs = applicable_recipes(ctx)
        if not recs:
            return None
        s = self.scorer.score(ctx, recs)
        order = sorted(s, key=lambda n: s[n]["cost"])          # cheapest first
        for n in order:
            if s[n]["utility"] >= self.tau:
                return n
        return max(s, key=lambda n: s[n]["utility"])           # none accepted -> best quality


class HybridLLMPolicy(Policy):
    """Hybrid-LLM-style: a quality-threshold router between a cheap and an expensive recipe.
    If the cheapest recipe's predicted quality clears the threshold use it, else use the
    highest-quality (expensive) recipe. The threshold is the rho-knob analogue (Ding et al. 2024)."""

    name = "hybridllm"

    def __init__(self, train_contexts: List[Context], df_train: pd.DataFrame, threshold: float = 0.9):
        self.scorer = LearnedRecipeScorer(train_contexts, df_train)
        self.threshold = threshold

    def choose(self, ctx: Context) -> str:
        recs = applicable_recipes(ctx)
        if not recs:
            return None
        s = self.scorer.score(ctx, recs)
        cheapest = min(s, key=lambda n: s[n]["cost"])
        if s[cheapest]["utility"] >= self.threshold:
            return cheapest
        return max(s, key=lambda n: s[n]["utility"])


class LLMSelectPolicy(Policy):
    """Zero/few-shot LLM recipe selector (ORPick §7.2 item 6). Requires a working LLM
    backend; raises LLMConfigError if none is configured (honest skip, never fabricated)."""

    name = "llm_select"

    def __init__(self, llm=None):
        from ..llm import LLMClient
        self.llm = llm or LLMClient()

    def choose(self, ctx: Context) -> str:
        recs = applicable_recipes(ctx)
        names = [r.name for r in recs]
        if not names:
            return None
        prompt = (f"Problem: {ctx.q or ctx.d.family}\nChoose the single best toolchain recipe "
                  f"from this list to solve it reliably and quickly. Reply with exactly one "
                  f"name.\nRecipes: {names}")
        reply = self.llm.complete(prompt, max_tokens=40).strip()
        for n in names:
            if n in reply:
                return n
        return names[0]
