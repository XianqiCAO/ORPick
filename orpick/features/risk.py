"""Risk / cognitive view (ORPick §4.2 view 3): how trustworthy is this modeling attempt?

Signals: number of applicable recipes, build success of the MIP formulations, and
*formulation disagreement* — the dispersion of objectives obtained by quickly running the
cheap recipes (heuristic / graph / LP) at a tiny budget. High disagreement or build
failures mean low modeling confidence. This view is unique to ORPick.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from ..core.types import Instance
from ..formulations import get_formulation
from ..recipes import recipes_for
from ..recipes.recipe import Recipe


def risk_features(inst: Instance, probe_budget: float = 0.3,
                  probe: bool = True) -> Dict[str, float]:
    recs = recipes_for(inst.template)
    f: Dict[str, float] = {"n_applicable_recipes": float(len(recs))}

    # build success of MIP formulations (compile status)
    mip_recs = [r for r in recs if r.paradigm == "mip"]
    build_ok = 0
    for r in mip_recs[:3]:
        try:
            get_formulation(r.formulation).build_mip(inst, r.solver)
            build_ok += 1
        except Exception:
            pass
    f["build_ok_fraction"] = build_ok / max(1, len(mip_recs[:3]))

    if not probe:
        return f

    # formulation disagreement: quick objectives from cheap recipes
    from ..runners.execute import solve
    cheap = [r for r in recs if r.paradigm in ("heuristic", "graph") or r.solver == "GLOP"]
    objs: List[float] = []
    feas_any = 0
    for r in cheap[:4]:
        try:
            obs = solve(r, inst, probe_budget)
            indep = obs.certificate.get("independent") or {}
            if indep.get("feasible") and indep.get("objective") is not None:
                objs.append(float(indep["objective"]))
                feas_any = 1
        except Exception:
            pass
    f["quick_feasible"] = float(feas_any)
    f["n_quick_probes"] = float(len(objs))
    if len(objs) >= 2:
        m = float(np.mean(objs))
        f["formulation_disagreement"] = float(np.std(objs) / (abs(m) + 1e-9))
    else:
        f["formulation_disagreement"] = 0.0
    return f
