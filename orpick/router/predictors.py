"""Multi-head predictor for the risk-constrained router (ORPick §4.3, §4.5).

For each (instance, recipe) candidate it predicts:
  * p_fail  : failure probability (HistGBDT classifier)  -> the gate signal
  * cost    : expected solve time (HistGBDT regressor on log-time)
  * gap     : expected optimality gap (HistGBDT regressor)
  * survival: a censoring-aware runtime model (lifelines Cox, right-censored at the cutoff)
              used for the §7.4 "timeout censoring vs =T" ablation.

Trained on the performance matrix. The gate's calibrated upper bound and the policy-level
Proposition-1 guarantee are applied in orpick.router.policy via Learn-then-Test.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from ..core.evaluation import evaluate_row, finite_number
from ..core.types import Context
from ..features import CandidateFeaturizer, FeatureSpace
from ..recipes import recipes_for


def build_training_table(contexts: List[Context], df: pd.DataFrame,
                         featurizer: CandidateFeaturizer, label_col: str = "fail"
                         ) -> Tuple[List[Dict[str, float]], pd.DataFrame]:
    """Join featurized (instance, recipe) rows with their matrix labels.

    `label_col` selects the failure label: "fail" (independent verifier, ORPick) or
    "observed_fail" (solver claims only, the no-independent-verifier ablation). Under the
    latter the semantic label is unavailable (0), modeling a system with no verifier.
    """
    use_sem = (label_col == "fail")
    # Repetitions are training observations, not a last-write-wins instance label.
    lut = {key: group.to_dict("records")
           for key, group in df.groupby(["instance_uid", "recipe"], sort=False)}
    feats: List[Dict[str, float]] = []
    meta_rows: List[Dict] = []
    for ctx in contexts:
        recs = recipes_for(ctx.d.template)
        rows = featurizer.rows(ctx, recs)
        for recipe_name, fdict in rows:
            key = (ctx.d.uid, recipe_name)
            if key not in lut:
                continue
            for m in lut[key]:
                g = finite_number(m.get("gap_self", m.get("gap")))
                feats.append(fdict.copy())
                meta_rows.append({
                    "instance_uid": ctx.d.uid, "recipe": recipe_name,
                    "run_index": m.get("run_index", 0),
                    "fail": current_failure_label(m, label_col), "time": float(m["time"]),
                    "gap": g if g is not None and g >= 0 else np.nan,
                    "sem": int(bool(m.get("danger_semantic", False))) if use_sem else 0,
                    "exec": int(m["status"] in ("error", "memout")),
                    "optimal": bool(m["optimal"]), "cutoff": float(m["cutoff"]),
                    "utility": float(m["utility"]),
                })
    return feats, pd.DataFrame(meta_rows)


def current_failure_label(row, label_col: str = "fail") -> int:
    """Rebuild task labels under the current contract rather than inheriting an old gate."""
    if label_col == "fail":
        return int(evaluate_row(row)["task_non_success"])
    if label_col == "observed_fail":
        from ..benchmark.matrix import observed_failure_label
        return observed_failure_label(row)
    return int(row[label_col])


@dataclass
class MultiHeadPredictor:
    feature_space: FeatureSpace = field(default_factory=FeatureSpace)
    use_survival: bool = False
    calibrate: bool = False           # isotonic calibration of classifier heads (L_calibration).
                                      # OFF by default: the gate needs well-RANKED scores, and
                                      # isotonic flattens ranking on small data (§7.4 ablation
                                      # "point-estimate vs calibrated" quantifies the tradeoff).
    _clf: Optional[object] = None
    _sem: Optional[object] = None
    _exec: Optional[object] = None
    _cost: Optional[HistGradientBoostingRegressor] = None
    _gap: Optional[HistGradientBoostingRegressor] = None
    _cox = None

    def _fit_classifier(self, X, y):
        """Fit a (optionally isotonic-calibrated) binary classifier head; constant if 1-class."""
        from sklearn.calibration import CalibratedClassifierCV
        if len(np.unique(y)) < 2:
            return _ConstantClf(float(y.mean()))
        base = HistGradientBoostingClassifier(max_iter=200, random_state=0)
        if self.calibrate and int(min(np.bincount(y.astype(int)))) >= 3:
            clf = CalibratedClassifierCV(base, method="isotonic", cv=3)
            clf.fit(X, y)
            return clf
        base.fit(X, y)
        return base

    def fit(self, feats: List[Dict[str, float]], meta: pd.DataFrame) -> "MultiHeadPredictor":
        if not feats or len(feats) != len(meta):
            raise ValueError("Predictor training needs one feature row per observed run")
        self.feature_space.fit(feats)
        X = self.feature_space.transform(feats)
        self._clf = self._fit_classifier(X, meta["fail"].to_numpy())
        self._sem = self._fit_classifier(X, meta["sem"].to_numpy())
        self._exec = self._fit_classifier(X, meta["exec"].to_numpy())
        # cost head (log time)
        self._cost = HistGradientBoostingRegressor(max_iter=200, random_state=0)
        self._cost.fit(X, np.log1p(meta["time"].to_numpy()))
        # A missing bound is unknown, not a measured 100% gap. This head learns only
        # from finite observed gaps and stays unavailable when no such labels exist.
        gaps = pd.to_numeric(meta["gap"], errors="coerce").to_numpy(dtype=float)
        has_gap = np.isfinite(gaps) & (gaps >= 0)
        self._gap = None
        if has_gap.any():
            self._gap = HistGradientBoostingRegressor(max_iter=200, random_state=0)
            self._gap.fit(X[has_gap], gaps[has_gap])
        if self.use_survival:
            self._fit_survival(X, meta)
        return self

    def _fit_survival(self, X, meta: pd.DataFrame) -> None:
        from lifelines import CoxPHFitter
        from sklearn.decomposition import PCA
        k = min(8, X.shape[1], max(2, X.shape[0] // 20))
        self._pca = PCA(n_components=k, random_state=0).fit(X)
        Z = self._pca.transform(X)
        dur = np.maximum(meta["time"].to_numpy(), 1e-3)
        event = meta["optimal"].astype(int).to_numpy()        # censored if not proved optimal
        d = pd.DataFrame(Z, columns=[f"z{i}" for i in range(k)])
        d["T"] = dur
        d["E"] = event
        self._cox = CoxPHFitter(penalizer=0.1)
        self._cox.fit(d, duration_col="T", event_col="E")

    def predict(self, feats: List[Dict[str, float]]) -> Dict[str, np.ndarray]:
        X = self.feature_space.transform(feats)
        out = {"p_fail": _proba(self._clf, X),
               "p_sem": _proba(self._sem, X),
               "p_exec": _proba(self._exec, X),
               "cost": np.expm1(self._cost.predict(X)),
               "gap": (self._gap.predict(X) if self._gap is not None
                       else np.full(X.shape[0], np.nan, dtype=float))}
        if self.use_survival and self._cox is not None:
            Z = self._pca.transform(X)
            d = pd.DataFrame(Z, columns=[f"z{i}" for i in range(Z.shape[1])])
            out["median_time"] = self._cox.predict_median(d).to_numpy()
        return out


def _proba(clf, X) -> np.ndarray:
    if hasattr(clf, "predict_proba"):
        return np.asarray(clf.predict_proba(X)[:, 1], float)
    return np.asarray(clf.predict(X), float)


class _ConstantClf:
    """Fallback for a degenerate (single-class) training set — predicts the base rate."""

    def __init__(self, p: float):
        self.p = float(np.clip(p, 0.0, 1.0))

    def predict_proba(self, X):
        n = X.shape[0]
        return np.column_stack([np.full(n, 1 - self.p), np.full(n, self.p)])
