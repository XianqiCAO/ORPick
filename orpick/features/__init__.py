"""Late fusion + DeepSets-style set aggregation (ORPick §4.3).

For a context and its candidate recipes, build one feature dict per candidate:
  concat( structural view, risk view, semantic view, card/empirical features )
plus permutation-invariant *set* features (mean/max of card stats over the candidate pool)
so each candidate's representation can depend on which other candidates exist (DeepSets /
Set-Transformer intuition, implemented with numpy — no large model, per §4.3).

Each view is a separable block, so an ablation (drop a view) is `use_* = False` — this is
how RQ2 / §7.4 attribute gains to individual views. `FeatureSpace` wraps a sklearn
DictVectorizer + StandardScaler so heterogeneous dicts become fixed-length vectors.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler

from ..cards import CardStore, ToolCard
from ..core.types import Context
from ..llm import LLMClient
from ..recipes.recipe import Recipe
from .risk import risk_features
from .semantic import semantic_features, TfidfSemanticView
from .structural import structural_features


@dataclass
class FeatureConfig:
    use_structural: bool = True
    use_risk: bool = True
    use_semantic: bool = False          # requires LLM backend; off by default (L1 has no NL)
    use_card: bool = True
    use_set: bool = True                # DeepSets set aggregation
    risk_probe: bool = True
    semantic_mode: str = "llm"          # "llm" | "tfidf" (non-LLM, §7.4 ablation)


def card_features(card: ToolCard, family: str) -> Dict[str, float]:
    s = card.static
    f = {
        f"card_paradigm={s.paradigm}": 1.0,
        f"card_solver={s.solver}": 1.0,
        "card_provides_cert": 1.0 if s.provides_certificate else 0.0,
        "card_provides_bound": 1.0 if s.provides_bound else 0.0,
    }
    emp = card.empirical.get(family)
    if emp:
        f["card_emp_solve_rate"] = float(emp.get("solve_rate", 0.0) or 0.0)
        f["card_emp_fail_rate"] = float(emp.get("fail_rate", 0.0) or 0.0)
        if emp.get("time_median") is not None:
            f["card_emp_time_median"] = float(emp["time_median"])
        if emp.get("gap_mean") is not None:
            f["card_emp_gap_mean"] = float(emp["gap_mean"])
    return f


class CandidateFeaturizer:
    def __init__(self, cfg: FeatureConfig, card_store: CardStore,
                 llm: Optional[LLMClient] = None, tfidf: Optional[object] = None):
        self.cfg = cfg
        self.cards = card_store
        self.llm = llm
        self.tfidf = tfidf                       # a fitted TfidfSemanticView (semantic_mode="tfidf")

    def context_views(self, ctx: Context) -> Dict[str, float]:
        inst = ctx.d
        views: Dict[str, float] = {}
        if self.cfg.use_structural:
            views.update(structural_features(inst))
        if self.cfg.use_risk:
            views.update(risk_features(inst, probe=self.cfg.risk_probe))
        if self.cfg.use_semantic:
            if self.cfg.semantic_mode == "tfidf":
                if self.tfidf is not None:
                    views.update(self.tfidf.features(ctx))
            else:
                views.update(semantic_features(ctx, self.llm))
        return views

    def rows(self, ctx: Context, recipes: List[Recipe]) -> List[Tuple[str, Dict[str, float]]]:
        views = self.context_views(ctx)
        fam = ctx.d.family
        per: List[Tuple[str, Dict[str, float]]] = []
        card_blocks: List[Dict[str, float]] = []
        for r in recipes:
            cf = card_features(self.cards.get(r.name), fam) if self.cfg.use_card else {}
            card_blocks.append(cf)
            per.append((r.name, {**views, **cf}))
        if self.cfg.use_set and card_blocks:
            agg = _set_aggregate(card_blocks)
            for _, d in per:
                d.update(agg)
        return per


def _set_aggregate(blocks: List[Dict[str, float]]) -> Dict[str, float]:
    keys = set().union(*[set(b) for b in blocks]) if blocks else set()
    out: Dict[str, float] = {}
    for k in keys:
        vals = [b.get(k, 0.0) for b in blocks]
        out[f"set_mean_{k}"] = float(np.mean(vals))
        out[f"set_max_{k}"] = float(np.max(vals))
    out["set_n_candidates"] = float(len(blocks))
    return out


class FeatureSpace:
    """Fit a DictVectorizer + StandardScaler on training rows; transform to np arrays."""

    def __init__(self):
        self.dv = DictVectorizer(sparse=False)
        self.scaler = StandardScaler()
        self._fitted = False

    def fit(self, dicts: List[Dict[str, float]]) -> "FeatureSpace":
        X = self.dv.fit_transform(dicts)
        self.scaler.fit(X)
        self._fitted = True
        return self

    def transform(self, dicts: List[Dict[str, float]]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("FeatureSpace not fitted")
        X = self.dv.transform(dicts)
        X = self.scaler.transform(X)
        # constant (zero-variance) columns scale to NaN; map them (and any inf) to 0
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    @property
    def dim(self) -> int:
        return len(self.dv.get_feature_names_out())
