"""Card store: build cards from the recipe catalog, update empirical stats from a
performance matrix, version them, and detect drift (ORPick §4.1 / §7.5).

Empirical performance is a *distribution* per family/size (survival of solve times, gap
distribution, failure rate), not a single mean. Updating from a new matrix bumps the card
version; `drift_report` compares two versions' empirical summaries (used in the unseen-solver
/ solver-upgrade stress test).
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..recipes import all_recipes, get_recipe
from .schema import ToolCard, derive_static, applicable


class CardStore:
    def __init__(self):
        self.cards: Dict[str, ToolCard] = {}
        for rec in all_recipes():
            self.cards[rec.name] = ToolCard(rec.name, rec.version, derive_static(rec))

    def get(self, recipe_name: str) -> ToolCard:
        return self.cards[recipe_name]

    def applicable_recipes(self, inst, ctx=None) -> List[str]:
        return [name for name, card in self.cards.items() if applicable(card, inst, ctx)]

    def update_empirical(self, rows: List[Dict[str, Any]]) -> None:
        """Fold a performance matrix into empirical card segments.

        Each row: {recipe, family, size, time, status, gap, feasible}. We summarize per
        (recipe, family) a solve-time survival summary, gap distribution and failure rate.
        """
        by_rc: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for r in rows:
            by_rc.setdefault(r["recipe"], {}).setdefault(r["family"], []).append(r)
        for recipe_name, fams in by_rc.items():
            if recipe_name not in self.cards:
                continue
            card = self.cards[recipe_name]
            for fam, rs in fams.items():
                times = [x["time"] for x in rs if x.get("feasible")]
                gaps = [x["gap"] for x in rs if x.get("gap") is not None]
                n = len(rs)
                fails = sum(1 for x in rs if not x.get("feasible"))
                card.empirical[fam] = {
                    "n": n,
                    "fail_rate": fails / n if n else 0.0,
                    "time_median": float(np.median(times)) if times else None,
                    "time_p90": float(np.percentile(times, 90)) if times else None,
                    "gap_mean": float(np.mean(gaps)) if gaps else None,
                    "solve_rate": (n - fails) / n if n else 0.0,
                }
            # a new empirical fold bumps the patch version
            maj, minr, patch = card.version.split(".")
            card.version = f"{maj}.{minr}.{int(patch) + 1}"

    def save(self, path: str) -> None:
        out = {name: {"recipe_name": c.recipe_name, "version": c.version,
                      "static": asdict(c.static), "empirical": c.empirical}
               for name, c in self.cards.items()}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)

    @staticmethod
    def drift_report(path_old: str, path_new: str) -> Dict[str, Any]:
        """Compare two saved card versions' empirical solve-rate / time (drift detection)."""
        a = json.load(open(path_old)); b = json.load(open(path_new))
        drift = {}
        for name in set(a) & set(b):
            for fam in set(a[name]["empirical"]) & set(b[name]["empirical"]):
                ea, eb = a[name]["empirical"][fam], b[name]["empirical"][fam]
                dsr = (eb.get("solve_rate", 0) or 0) - (ea.get("solve_rate", 0) or 0)
                if abs(dsr) > 0.1:
                    drift[f"{name}/{fam}"] = {"solve_rate_delta": round(dsr, 3)}
        return drift
