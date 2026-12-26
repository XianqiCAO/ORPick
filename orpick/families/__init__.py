"""Problem families: 12 real OR generators with constructive gold semantics.

Importing this package registers every family in `orpick.families.base.FAMILIES`.
"""
from . import routing, scheduling, selection, network, inventory
from .base import FAMILIES, EvalResult, ProblemFamily, get_family, all_families

routing.register_all()
scheduling.register_all()
selection.register_all()
network.register_all()
inventory.register_all()

__all__ = ["FAMILIES", "EvalResult", "ProblemFamily", "get_family", "all_families"]
