"""Formulations: multiple equivalent models per family across MIP / CP / graph / heuristic.

Importing this package registers every formulation in FORMULATIONS.
"""
from . import (routing_mip, scheduling_mip, selection_mip, network_mip,
               inventory_mip, cp, graph, heuristics, fragile)
from .base import (FORMULATIONS, Formulation, BuiltMIP, BuiltCP,
                   get_formulation, new_mip_solver)

routing_mip.register_all()
scheduling_mip.register_all()
selection_mip.register_all()
network_mip.register_all()
inventory_mip.register_all()
cp.register_all()
graph.register_all()
heuristics.register_all()
fragile.register_all()

__all__ = ["FORMULATIONS", "Formulation", "BuiltMIP", "BuiltCP",
           "get_formulation", "new_mip_solver"]
