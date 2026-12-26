"""Structural view: deterministic instance features (SATzilla / mzn2feat style, no LLM).

Family-agnostic structure + family-specific numeric summaries. Returned as a flat dict;
`orpick.features.fusion` vectorizes it (sklearn DictVectorizer handles missing keys).
This view is the non-LLM baseline the semantic view must beat (ORPick RQ2 / §4.2).
"""
from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np

from ..core.types import Instance


def _stats(prefix: str, arr) -> Dict[str, float]:
    a = np.asarray(arr, dtype=float).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {}
    return {f"{prefix}_mean": float(a.mean()), f"{prefix}_std": float(a.std()),
            f"{prefix}_min": float(a.min()), f"{prefix}_max": float(a.max()),
            f"{prefix}_sum": float(a.sum())}


def structural_features(inst: Instance) -> Dict[str, float]:
    d = inst.data
    f: Dict[str, float] = {
        "size": float(inst.size),
        "log_size": math.log1p(inst.size),
        f"fam={inst.family}": 1.0,
        f"domain={inst.meta.get('domain', 'unknown')}": 1.0,
        "sense_min": 1.0 if inst.sense.value == "min" else 0.0,
    }
    if "dist" in d:
        dist = np.asarray(d["dist"], dtype=float)
        n = dist.shape[0]
        nz = dist[dist > 0]
        f["n_nodes"] = float(n)
        f.update(_stats("dist", nz))
        f["dist_density"] = float((dist > 0).mean())
    if "demand" in d:
        dem = [x for x in d["demand"] if x > 0]
        f.update(_stats("demand", dem))
        cap = d.get("capacity")
        if isinstance(cap, (int, float)) and cap:
            f["demand_cap_ratio"] = float(sum(dem) / max(1, cap))
            f["n_vehicles"] = float(d.get("n_vehicles", 0))
    if "weight" in d and "value" in d:
        w = np.asarray(d["weight"], float); v = np.asarray(d["value"], float)
        f.update(_stats("weight", w)); f.update(_stats("value", v))
        f["cap_ratio"] = float(d["capacity"] / max(1.0, w.sum()))
        f.update(_stats("ratio", v / np.maximum(w, 1e-9)))
    if "proc" in d:
        proc = np.asarray(d["proc"], float)
        f["n_jobs"] = float(d.get("n_jobs", proc.shape[0]))
        f["n_machines"] = float(d.get("n_machines", proc.shape[1] if proc.ndim > 1 else 0))
        f.update(_stats("proc", proc))
    if "sets" in d:
        sizes = [len(s) for s in d["sets"]]
        f["n_sets"] = float(d["n_sets"]); f["n_elems"] = float(d["n_elems"])
        f.update(_stats("setsize", sizes))
        f.update(_stats("setcost", d["cost"]))
    if "size" in d and "capacity" in d and inst.family == "binpacking":
        f.update(_stats("item", d["size"]))
        f["bin_cap"] = float(d["capacity"])
    if "cost" in d and inst.family == "assignment":
        f.update(_stats("cost", d["cost"]))
    if inst.family == "facility":
        f["n_fac"] = float(d["n_fac"]); f["n_cust"] = float(d["n_cust"])
        f.update(_stats("opencost", d["open_cost"]))
        f.update(_stats("fac_demand", d["demand"]))
    if inst.family == "mincostflow":
        f["n_src"] = float(d["n_src"]); f["n_snk"] = float(d["n_snk"])
        f.update(_stats("flowcost", list(d["cost"].values())))
    if inst.family == "lotsizing":
        f["T"] = float(d["T"]); f["setup_cost"] = float(d["setup_cost"])
        f["hold_cost"] = float(d["hold_cost"]); f["unit_cost"] = float(d["unit_cost"])
        f.update(_stats("ls_demand", d["demand"]))
    if inst.family == "vrptw":
        widths = [hi - lo for (lo, hi) in d["tw"]]
        f.update(_stats("tw_width", widths))
        f["horizon"] = float(d["horizon"])
    return f
