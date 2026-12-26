"""JSON (de)serialization for Instance and Observation across the subprocess boundary."""
from __future__ import annotations

from typing import Any, Dict

from ..core.types import (ErrorType, ExitStatus, Instance, Observation, Sense,
                          Solution, TraceEvent)


def instance_to_dict(inst: Instance) -> Dict[str, Any]:
    return {"family": inst.family, "template": inst.template, "size": inst.size,
            "seed": inst.seed, "sense": inst.sense.value, "data": inst.data,
            "gold": inst.gold, "meta": inst.meta}


def instance_from_dict(d: Dict[str, Any]) -> Instance:
    return Instance(family=d["family"], template=d["template"], size=d["size"],
                    seed=d["seed"], sense=Sense(d["sense"]), data=d["data"],
                    gold=d.get("gold", {}), meta=d.get("meta", {}))


def observation_to_dict(obs: Observation) -> Dict[str, Any]:
    sol = obs.solution
    return {
        "z": obs.z, "g": obs.g, "t": obs.t, "m": obs.m, "c": obs.c,
        "e": obs.e.value, "status": obs.status.value, "certificate": obs.certificate,
        "events": [{"kind": ev.kind, "t": ev.t, "data": ev.data} for ev in obs.events],
        "solution": None if sol is None else {
            "assignment": sol.assignment, "objective": sol.objective,
            "status": sol.status.value, "bound": sol.bound, "gap": sol.gap,
            "certificate": sol.certificate,
        },
    }


def observation_from_dict(d: Dict[str, Any]) -> Observation:
    sol = None
    if d.get("solution"):
        sd = d["solution"]
        sol = Solution(assignment=sd["assignment"], objective=sd["objective"],
                       status=ExitStatus(sd["status"]), bound=sd["bound"],
                       gap=sd["gap"], certificate=sd.get("certificate", {}))
    events = [TraceEvent(e["kind"], e["t"], e.get("data", {})) for e in d.get("events", [])]
    return Observation(z=d["z"], g=d["g"], t=d["t"], m=d["m"], c=d["c"],
                       e=ErrorType(d["e"]), certificate=d.get("certificate", {}),
                       status=ExitStatus(d["status"]), solution=sol, events=events)
