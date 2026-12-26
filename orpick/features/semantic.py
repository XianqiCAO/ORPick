"""Semantic view (ORPick §4.2 view 1): LLM-extracted problem semantics.

Hard dependency on the LLM backend (orpick.llm). Extracts a small structured summary of
the natural-language requirement q (problem class, #hard/soft constraints, objective
direction, certificate need, ambiguity) and returns it as numeric/categorical features.

No silent fallback: if q is non-empty and no LLM backend is configured, this raises. If q
is empty (L1 native layer has no NL, ORPick §6.1), it returns {} — that absence is the
RQ2 ablation point, not a fallback.
"""
from __future__ import annotations

from typing import Dict, Optional

from ..core.types import Context
from ..llm import LLMClient

_SYS = (
    "You are an operations-research modeling analyst. Given a natural-language optimization "
    "problem, extract a compact JSON object with these keys only: "
    "problem_class (one short string like 'routing','scheduling','assignment','knapsack',"
    "'covering','packing','facility','flow','inventory','other'); "
    "objective_direction ('min' or 'max'); n_hard_constraints (int estimate); "
    "n_soft_constraints (int estimate); needs_certificate (bool, whether a proof of "
    "optimality/infeasibility is demanded); ambiguity (float 0..1, how ambiguous the spec is); "
    "has_time_windows (bool); has_capacity (bool). Reply with JSON only."
)

_CLASS_VOCAB = ["routing", "scheduling", "assignment", "knapsack", "covering",
                "packing", "facility", "flow", "inventory", "other"]


def semantic_features(ctx: Context, client: Optional[LLMClient] = None) -> Dict[str, float]:
    q = (ctx.q or "").strip()
    if not q:
        return {}                                  # L1 has no NL — legitimate absence
    client = client or LLMClient()                 # raises loudly if no backend configured
    obj = client.complete_json(q, system=_SYS, max_tokens=300)
    f: Dict[str, float] = {}
    cls = str(obj.get("problem_class", "other")).lower()
    for c in _CLASS_VOCAB:
        f[f"sem_class={c}"] = 1.0 if c == cls else 0.0
    f["sem_obj_min"] = 1.0 if str(obj.get("objective_direction", "min")) == "min" else 0.0
    f["sem_n_hard"] = float(obj.get("n_hard_constraints", 0) or 0)
    f["sem_n_soft"] = float(obj.get("n_soft_constraints", 0) or 0)
    f["sem_needs_cert"] = 1.0 if obj.get("needs_certificate") else 0.0
    f["sem_ambiguity"] = float(obj.get("ambiguity", 0.0) or 0.0)
    f["sem_time_windows"] = 1.0 if obj.get("has_time_windows") else 0.0
    f["sem_capacity"] = 1.0 if obj.get("has_capacity") else 0.0
    return f


class TfidfSemanticView:
    """Non-LLM text view: TF-IDF over the natural-language requirement q (ORPick §7.4
    "LLM embedding -> TF-IDF" ablation). Fit on the training corpus, then transform per
    instance. Runs with no API key, so the semantic-increment ablation is always available."""

    def __init__(self, max_features: int = 64):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(max_features=max_features, stop_words="english")
        self._fitted = False

    def fit(self, corpus) -> "TfidfSemanticView":
        texts = [c.q or "" for c in corpus]
        if any(t.strip() for t in texts):
            self.vec.fit(texts)
            self._fitted = True
        return self

    def features(self, ctx: Context) -> Dict[str, float]:
        q = (ctx.q or "").strip()
        if not q or not self._fitted:
            return {}
        vals = self.vec.transform([q]).toarray()[0]
        names = self.vec.get_feature_names_out()
        return {f"tfidf_{names[i]}": float(vals[i]) for i in range(len(names)) if vals[i] > 0}
