"""Distribution-free calibration and risk control (ORPick §5).

  * Clopper-Pearson / Hoeffding : one-sided upper confidence bounds on a Bernoulli rate
                                  (the per-action marginal bound p-bar, §5.1 layer 1 — a
                                  building block, NOT a policy-level guarantee).
  * split_conformal_threshold   : a conformal failure-score threshold with coverage.
  * learn_then_test             : calibrates the DEPLOYED POLICY's internal threshold lambda
                                  via Learn-then-Test (Angelopoulos et al. 2021), giving the
                                  Proposition-1 guarantee that the selected policy's marginal
                                  failure rate R(pi) <= rho with probability >= 1 - delta.

The crucial point (§5.1 layer 2): per-action marginal bounds do NOT compose into a policy
bound (an adaptive policy can select an action exactly on the instances where it is bad).
LTT calibrates the decision rule itself, so it is the policy-level guarantee.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import binom


def clopper_pearson_upper(k: int, n: int, delta: float) -> float:
    """One-sided upper (1-delta) confidence bound on a binomial rate from k/n failures."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


def per_action_upper_bounds(fail_by_recipe: Dict[str, Sequence[int]], delta: float,
                            k_max: int) -> Dict[str, float]:
    """Per-action (per-recipe) marginal failure upper bounds p-bar_a via Clopper-Pearson with
    a union-bound budget delta/K_max (ORPick §5.1 layer 1).

    These are the interpretable *building blocks* for Stage-B filtering; the policy-level
    guarantee still comes from `learn_then_test` (§5.1 layer 2), since per-action marginal
    bounds do not compose into a policy bound.
    """
    out: Dict[str, float] = {}
    for recipe, fails in fail_by_recipe.items():
        arr = list(fails)
        out[recipe] = clopper_pearson_upper(int(sum(arr)), len(arr), delta / max(1, k_max))
    return out


def hoeffding_upper(k: int, n: int, delta: float) -> float:
    """Hoeffding one-sided upper bound on the mean of a [0,1] variable."""
    if n == 0:
        return 1.0
    mean = k / n
    return float(min(1.0, mean + np.sqrt(np.log(1.0 / delta) / (2.0 * n))))


def ltt_pvalue(k_fail: int, n: int, rho: float) -> float:
    """Valid p-value for H0: R >= rho (the policy is unsafe), given k failures in n trials.

    Under H0 (true rate >= rho), P(observe <= k failures) <= Binom(n, rho).cdf(k); a small
    value lets us reject H0 (declare the policy safe). This is a super-uniform valid p-value.
    """
    if n == 0:
        return 1.0
    return float(binom.cdf(k_fail, n, rho))


def split_conformal_threshold(cal_scores: Sequence[float], cal_fail: Sequence[int],
                              rho: float) -> float:
    """Largest score threshold tau such that accepting score<=tau keeps empirical risk <= rho.

    `cal_scores` are predicted failure probabilities; `cal_fail` the realized failure (1/0).
    Returns tau; accept a candidate iff its predicted failure score <= tau.
    """
    s = np.asarray(cal_scores, float)
    f = np.asarray(cal_fail, int)
    order = np.argsort(s)
    s, f = s[order], f[order]
    best_tau = 0.0
    for i in range(len(s)):
        tau = s[i]
        acc = s <= tau
        if acc.sum() == 0:
            continue
        risk = f[acc].mean()
        if risk <= rho:
            best_tau = tau
    return float(best_tau)


@dataclass
class LTTResult:
    lambda_hat: Optional[float]
    rejected: List[float]
    pvalues: Dict[float, float]
    realized_risk: Dict[float, float]
    utility: Dict[float, float]
    delta: float
    rho: float
    abstain: bool = False

    @property
    def guaranteed(self) -> bool:
        return self.lambda_hat is not None


def learn_then_test(fail_by_lambda: Dict[float, Sequence[int]],
                    util_by_lambda: Dict[float, float],
                    rho: float, delta: float,
                    correction: str = "bonferroni") -> LTTResult:
    """Learn-then-Test over a finite family of threshold policies {pi_lambda}.

    fail_by_lambda : for each candidate lambda, the per-calibration-instance failure
                     indicator (1/0) of the policy pi_lambda (looked up from the matrix).
    util_by_lambda : predicted/held-out utility of each policy (to pick among safe ones).

    Returns the selected lambda_hat whose policy is certified R(pi) <= rho w.p. >= 1-delta
    (FWER-controlled). If none is certified, abstains (lambda_hat None).
    """
    lambdas = sorted(fail_by_lambda)
    m = len(lambdas)
    pvals: Dict[float, float] = {}
    risks: Dict[float, float] = {}
    for lam in lambdas:
        arr = np.asarray(fail_by_lambda[lam], int)
        n = len(arr)
        k = int(arr.sum())
        pvals[lam] = ltt_pvalue(k, n, rho)
        risks[lam] = k / n if n else 1.0

    rejected: List[float] = []
    if correction == "bonferroni":
        thresh = delta / max(1, m)
        rejected = [lam for lam in lambdas if pvals[lam] <= thresh]
    elif correction == "fixed_sequence":
        # test lambdas from most permissive to least; stop at first non-rejection
        for lam in sorted(lambdas, key=lambda l: -util_by_lambda.get(l, 0.0)):
            if pvals[lam] <= delta:
                rejected.append(lam)
            else:
                break
    else:
        raise ValueError(f"unknown correction '{correction}'")

    lambda_hat = None
    if rejected:
        lambda_hat = max(rejected, key=lambda l: util_by_lambda.get(l, 0.0))
    return LTTResult(lambda_hat, rejected, pvals, risks, dict(util_by_lambda),
                     delta, rho, abstain=(lambda_hat is None))
