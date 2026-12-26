"""Scheduling families: job-shop and permutation flow-shop (minimize makespan).

Canonical solution spaces:
  jobshop  : {"start": start[j][o]}   start time of operation o of job j
  flowshop : {"order": [job permutation]}   processing order shared by all machines

Data layout:
  jobshop : machine[j][o] (which machine op o of job j uses), proc[j][o] (duration)
  flowshop: proc[j][m] (duration of job j on machine m, machines processed in order 0..M-1)
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from ..core.types import Instance, Sense
from .base import EvalResult, ProblemFamily


class JobShopFamily(ProblemFamily):
    name = "jobshop"
    domain = "scheduling"
    default_sense = Sense.MIN

    def generate(self, size: int, seed: int, n_machines: int = 0, **params: Any) -> Instance:
        rng = np.random.RandomState(seed)
        n_jobs = size
        m = n_machines if n_machines > 0 else max(3, size // 2)
        machine = []     # machine[j] = ordered list of machines for job j's ops
        proc = []
        for _ in range(n_jobs):
            order = list(rng.permutation(m))
            machine.append([int(x) for x in order])
            proc.append([int(x) for x in rng.randint(1, 10, size=m)])
        gold = {
            "constraints": [
                "operations of a job are processed in its given machine order (precedence)",
                "a machine processes at most one operation at a time (no overlap)",
                "operation start times are non-negative",
            ],
            "objective": "minimize the makespan (max completion time)",
            "sense": "min",
        }
        return Instance(
            family=self.name, template="jobshop", size=n_jobs, seed=seed, sense=Sense.MIN,
            data={"n_jobs": n_jobs, "n_machines": m, "machine": machine, "proc": proc},
            gold=gold, meta={"domain": self.domain},
        )

    def canonical_keys(self) -> List[str]:
        return ["start"]

    def evaluate(self, inst: Instance, assignment: Dict[str, Any]) -> EvalResult:
        machine = inst.data["machine"]
        proc = inst.data["proc"]
        n_jobs = inst.data["n_jobs"]
        m = inst.data["n_machines"]
        start = assignment.get("start")
        viol: List[str] = []
        if start is None or len(start) != n_jobs:
            return EvalResult(False, None, ["missing/ill-shaped start times"])
        makespan = 0.0
        # precedence + nonneg
        for j in range(n_jobs):
            if len(start[j]) != m:
                viol.append(f"job {j} wrong number of op starts")
                continue
            for o in range(m):
                if start[j][o] < -1e-9:
                    viol.append(f"negative start for ({j},{o})")
                if o > 0:
                    prev_end = start[j][o - 1] + proc[j][o - 1]
                    if start[j][o] < prev_end - 1e-9:
                        viol.append(f"precedence violated for job {j} op {o}")
                makespan = max(makespan, start[j][o] + proc[j][o])
        # machine no-overlap
        by_machine: Dict[int, List] = {k: [] for k in range(m)}
        for j in range(n_jobs):
            for o in range(min(m, len(start[j]))):
                mc = machine[j][o]
                by_machine[mc].append((start[j][o], start[j][o] + proc[j][o], j, o))
        for mc, ivs in by_machine.items():
            ivs.sort()
            for a, b in zip(ivs, ivs[1:]):
                if a[1] > b[0] + 1e-9:
                    viol.append(f"machine {mc} overlap between {a[2:]} and {b[2:]}")
        return EvalResult(len(viol) == 0, float(makespan), viol)


class FlowShopFamily(ProblemFamily):
    name = "flowshop"
    domain = "scheduling"
    default_sense = Sense.MIN

    def generate(self, size: int, seed: int, n_machines: int = 0, **params: Any) -> Instance:
        rng = np.random.RandomState(seed)
        n_jobs = size
        m = n_machines if n_machines > 0 else max(3, size // 2)
        proc = [[int(x) for x in rng.randint(1, 10, size=m)] for _ in range(n_jobs)]
        gold = {
            "constraints": [
                "all jobs follow the same machine order 0..M-1 (permutation flow shop)",
                "each machine processes jobs in a single shared sequence (no overlap)",
                "a job starts on machine m only after finishing machine m-1",
            ],
            "objective": "minimize the makespan",
            "sense": "min",
        }
        return Instance(
            family=self.name, template="flowshop", size=n_jobs, seed=seed, sense=Sense.MIN,
            data={"n_jobs": n_jobs, "n_machines": m, "proc": proc},
            gold=gold, meta={"domain": self.domain},
        )

    def canonical_keys(self) -> List[str]:
        return ["order"]

    @staticmethod
    def makespan(proc: List[List[int]], order: List[int]) -> float:
        m = len(proc[0])
        comp = [0.0] * m
        for job in order:
            comp[0] += proc[job][0]
            for k in range(1, m):
                comp[k] = max(comp[k], comp[k - 1]) + proc[job][k]
        return comp[-1]

    def evaluate(self, inst: Instance, assignment: Dict[str, Any]) -> EvalResult:
        n_jobs = inst.data["n_jobs"]
        proc = inst.data["proc"]
        order = assignment.get("order")
        if order is None or sorted(order) != list(range(n_jobs)):
            return EvalResult(False, None, ["order is not a permutation of jobs"])
        return EvalResult(True, float(self.makespan(proc, order)), [])


def register_all() -> None:
    JobShopFamily().register()
    FlowShopFamily().register()
