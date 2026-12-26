"""ORPickBench data layers (ORPick §6.1).

  L1 native   : instances with NO natural language (isolates solver/formulation selection;
                p_sem undefined here, per §4.1a).
  L3 synthetic: the same constructive instances wrapped in a faithful NL business narrative,
                so gold semantics are known by construction (the main p_sem testbed, §6.1).
  L2 text     : real NL->model datasets (NL4Opt / NLP4LP / IndustryOR). `load_l2` reads a
                JSONL path if provided; it does not fabricate text.
  L4 real      : a small set of hand-authored cases loaded from a path.

Narratives are generated deterministically from the instance (reverse-generation), giving
real text for the semantic view without requiring an LLM at data-build time.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from ..core.types import Budget, Context, Instance
from ..families import get_family


def _narrative(inst: Instance) -> str:
    d = inst.data
    fam = inst.family
    if fam == "tsp":
        return (f"A field technician starts at base and must visit all {d['n']} sites exactly "
                f"once before returning to base. Pairwise travel distances (km) are given. "
                f"Plan the visiting order that minimizes total travel distance.")
    if fam == "cvrp":
        return (f"A depot serves {d['n']} customers using up to {d['n_vehicles']} vehicles, each "
                f"with capacity {d['capacity']}. Each customer has a known demand and must be "
                f"visited exactly once by one vehicle; every route starts and ends at the depot. "
                f"Minimize total routing distance without exceeding vehicle capacity.")
    if fam == "vrptw":
        return (f"A depot serves {d['n']} customers with {d['n_vehicles']} capacitated vehicles "
                f"(capacity {d['capacity']}). Each customer has a demand, a service duration and "
                f"a time window during which service must begin (early arrival waits). Routes "
                f"start and end at the depot within the horizon {d['horizon']}. Minimize distance.")
    if fam == "jobshop":
        return (f"There are {d['n_jobs']} jobs and {d['n_machines']} machines. Each job must pass "
                f"through the machines in its own fixed order; each operation has a processing "
                f"time and a machine can run only one operation at a time. Minimize the makespan.")
    if fam == "flowshop":
        return (f"{d['n_jobs']} jobs are processed on {d['n_machines']} machines in the same "
                f"machine order; all machines process jobs in one shared sequence. Choose the job "
                f"sequence that minimizes the makespan.")
    if fam == "knapsack":
        return (f"Choose a subset of {d['n']} items to maximize total value without the total "
                f"weight exceeding the knapsack capacity {d['capacity']}.")
    if fam == "setcover":
        return (f"The universe has {d['n_elems']} elements and {d['n_sets']} candidate sets, each "
                f"with a cost. Choose a minimum-cost collection of sets whose union covers every "
                f"element.")
    if fam == "binpacking":
        return (f"Pack {d['n']} items of given sizes into bins of capacity {d['capacity']}, each "
                f"item in exactly one bin, using as few bins as possible.")
    if fam == "assignment":
        return (f"Assign {d['n']} agents to {d['n']} tasks one-to-one to minimize total "
                f"assignment cost given a full cost matrix.")
    if fam == "mincostflow":
        return (f"Ship goods through a network from {d['n_src']} supply nodes to {d['n_snk']} "
                f"demand nodes respecting arc capacities, minimizing total flow cost while meeting "
                f"all supplies and demands.")
    if fam == "facility":
        return (f"Decide which of {d['n_fac']} facilities to open (each with an opening cost and "
                f"capacity) and assign all {d['n_cust']} customers to open facilities, minimizing "
                f"opening plus assignment cost without exceeding capacities.")
    if fam == "lotsizing":
        return (f"Over {d['T']} periods with known demands, decide production (capacity "
                f"{d['capacity']}/period, unit cost {d['unit_cost']}, setup cost {d['setup_cost']} "
                f"when producing) and inventory (holding cost {d['hold_cost']}, no backlog) to "
                f"minimize total cost.")
    return f"Optimize the {fam} instance to meet all constraints at minimum/maximum objective."


def make_contexts(layer: str, families: List[str], sizes: List[int], seeds: List[int],
                  rho: float = 0.05, budget: Optional[Budget] = None) -> List[Context]:
    """Build L1 (no NL) or L3 (NL narrative) contexts over families x sizes x seeds."""
    if layer not in ("L1", "L3"):
        raise ValueError("make_contexts builds L1 or L3; use load_l2/load_l4 for L2/L4")
    budget = budget or Budget()
    out: List[Context] = []
    for fam in families:
        F = get_family(fam)
        for size in sizes:
            for seed in seeds:
                inst = F.generate(size, seed)
                inst.meta["layer"] = layer
                q = "" if layer == "L1" else _narrative(inst)
                out.append(Context(q=q, d=inst, b=budget, rho=rho))
    return out


def load_l2(path: str, budget: Optional[Budget] = None) -> List[Context]:
    """Load an L2 real-text dataset (JSONL). Requires a real dataset; does not fabricate.

    Each line: {"q": <nl>, "family": <name>, "size": <int>, "seed": <int>, "data": {...}}.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"L2 dataset not found at {path}. L2 requires a real NL->OR dataset "
            f"(NL4Opt/NLP4LP/IndustryOR); there is no synthetic fallback for L2."
        )
    budget = budget or Budget()
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        F = get_family(rec["family"])
        inst = F.generate(rec["size"], rec["seed"])
        inst.meta["layer"] = "L2"
        out.append(Context(q=rec["q"], d=inst, b=budget, rho=0.05))
    return out
