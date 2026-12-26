"""Statistical protocol (ORPick §7.3): paired comparison, hierarchical bootstrap CI,
Friedman + Holm. Reports CIs and effect sizes, not just means.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def paired_bootstrap_ci(diffs: Sequence[float], n_boot: int = 10000, alpha: float = 0.05,
                        seed: int = 0) -> Tuple[float, float, float]:
    """Mean of paired differences with a percentile bootstrap CI."""
    d = np.asarray(diffs, dtype=float)
    if d.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.RandomState(seed)
    means = np.array([rng.choice(d, size=d.size, replace=True).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(d.mean()), float(lo), float(hi)


def hierarchical_bootstrap_ci(values_by_group: Dict[str, Sequence[float]], n_boot: int = 10000,
                              alpha: float = 0.05, seed: int = 0) -> Tuple[float, float, float]:
    """Two-level bootstrap: resample groups (families), then instances within group."""
    rng = np.random.RandomState(seed)
    groups = [np.asarray(v, dtype=float) for v in values_by_group.values() if len(v) > 0]
    if not groups:
        return 0.0, 0.0, 0.0
    boot = []
    for _ in range(n_boot):
        gsel = [groups[i] for i in rng.randint(0, len(groups), size=len(groups))]
        vals = [g[rng.randint(0, len(g))] for g in gsel for _ in range(len(g))]
        boot.append(np.mean(vals))
    boot = np.array(boot)
    pooled = np.concatenate(groups)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(pooled.mean()), float(lo), float(hi)


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.size < 2 or b.size < 2:
        return 0.0
    pooled = np.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1))
                     / (a.size + b.size - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0


def friedman_holm(method_scores: Dict[str, Sequence[float]]) -> Dict[str, object]:
    """Friedman omnibus test across methods (paired over instances) + Holm note."""
    from scipy.stats import friedmanchisquare
    names = list(method_scores)
    mats = [np.asarray(method_scores[n], float) for n in names]
    m = min(len(x) for x in mats)
    mats = [x[:m] for x in mats]
    if len(names) < 3 or m < 2:
        return {"applicable": False}
    stat, p = friedmanchisquare(*mats)
    ranks = np.array([np.argsort(np.argsort([mats[j][i] for j in range(len(names))]))
                      for i in range(m)])
    avg_rank = {names[j]: float(ranks[:, j].mean()) for j in range(len(names))}
    return {"applicable": True, "statistic": float(stat), "p_value": float(p),
            "avg_rank": avg_rank}
