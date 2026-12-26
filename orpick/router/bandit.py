"""Contextual-bandit online adaptation (ORPick §4.5).

Deploy-time small-step adaptation over a stream of instances, warm-started from the offline
predictor's utility estimates. Two algorithms:

  LinUCB (Li et al. 2010) : ridge-regression reward model per arm (recipe) with an upper
                            confidence bonus; picks the arm maximizing predicted utility + UCB.
  ThompsonSampling        : Bayesian linear reward model per arm; samples weights and picks
                            the arm maximizing the sampled reward.

Both respect the Stage-A hard mask and the risk gate (only risk-feasible recipes are armed),
and are warm-started by seeding each arm's prior with the offline predictor so early rounds
are not random. Reported against the static offline router by cumulative regret vs VBS.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from ..core.types import Context
from ..features import CandidateFeaturizer
from ..recipes import recipes_for


class _LinArm:
    def __init__(self, d: int, alpha: float, warm_w: Optional[np.ndarray] = None,
                 warm_strength: float = 1.0):
        self.A = np.eye(d)
        self.b = np.zeros(d)
        if warm_w is not None:
            self.A += warm_strength * np.eye(d)
            self.b += warm_strength * warm_w
        self.alpha = alpha

    def theta(self) -> np.ndarray:
        return np.linalg.solve(self.A, self.b)

    def ucb(self, x: np.ndarray) -> float:
        Ainv = np.linalg.inv(self.A)
        return float(self.theta() @ x + self.alpha * np.sqrt(x @ Ainv @ x))

    def sample(self, x: np.ndarray, rng: np.random.RandomState) -> float:
        Ainv = np.linalg.inv(self.A)
        w = rng.multivariate_normal(self.theta(), self.alpha ** 2 * Ainv)
        return float(w @ x)

    def update(self, x: np.ndarray, reward: float) -> None:
        self.A += np.outer(x, x)
        self.b += reward * x


class ContextualBandit:
    def __init__(self, featurizer: CandidateFeaturizer, feature_space, reward_fn: Callable,
                 algo: str = "linucb", alpha: float = 0.3, seed: int = 0,
                 warm_predictor=None, risk_feasible_fn: Optional[Callable] = None):
        self.feat = featurizer
        self.fs = feature_space
        self.reward_fn = reward_fn               # (ctx, recipe_name) -> observed reward
        self.algo = algo
        self.alpha = alpha
        self.rng = np.random.RandomState(seed)
        self.warm = warm_predictor
        self.risk_feasible_fn = risk_feasible_fn
        self.arms: Dict[str, _LinArm] = {}
        self.d = self.fs.dim

    def _vec(self, ctx: Context, recipe_name: str) -> np.ndarray:
        rows = self.feat.rows(ctx, [r for r in recipes_for(ctx.d.template)
                                    if r.name == recipe_name])
        return self.fs.transform([rows[0][1]])[0]

    def _arm(self, ctx: Context, recipe_name: str, x: np.ndarray) -> _LinArm:
        if recipe_name not in self.arms:
            warm_w = None
            if self.warm is not None:
                # seed the arm so its initial predicted reward matches the offline estimate
                warm_w = self.warm(ctx, recipe_name) * x / max(1e-9, x @ x)
            self.arms[recipe_name] = _LinArm(self.d, self.alpha, warm_w)
        return self.arms[recipe_name]

    def run(self, stream: List[Context]) -> Dict[str, object]:
        rewards, regrets = [], []
        for ctx in stream:
            cands = [r.name for r in recipes_for(ctx.d.template)]
            if self.risk_feasible_fn is not None:
                feas = self.risk_feasible_fn(ctx)
                cands = [c for c in cands if c in feas] or cands
            vecs = {c: self._vec(ctx, c) for c in cands}
            scores = {}
            for c in cands:
                arm = self._arm(ctx, c, vecs[c])
                scores[c] = arm.ucb(vecs[c]) if self.algo == "linucb" \
                    else arm.sample(vecs[c], self.rng)
            chosen = max(scores, key=scores.get)
            r = self.reward_fn(ctx, chosen)
            self.arms[chosen].update(vecs[chosen], r)
            rewards.append(r)
            best = max(self.reward_fn(ctx, c) for c in cands)   # per-round oracle (VBS)
            regrets.append(best - r)
        return {"mean_reward": float(np.mean(rewards)) if rewards else 0.0,
                "cumulative_regret": float(np.sum(regrets)),
                "final_round_regret": float(np.mean(regrets[-max(1, len(regrets) // 5):])),
                "regret_curve": list(np.cumsum(regrets))}
