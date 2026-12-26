"""Heuristic formulations — the heuristic paradigm (greedy + local search / LNS).

Real algorithms with a wall-clock budget:
  tsp_nn2opt     : nearest-neighbor + 2-opt local search until budget
  cvrp_savings   : Clarke-Wright savings
  flowshop_neh   : NEH construction
  knapsack_greedy: value/weight ratio greedy
  setcover_greedy: cost-effectiveness greedy
  binpacking_ffd : first-fit decreasing
  facility_greedy: greedy open + cheapest feasible assign
  lotsizing_lfl  : lot-for-lot (produce demand each period)
"""
from __future__ import annotations

import time
from typing import Any, Dict, List

from ..core.types import Instance
from .base import Formulation


class TSPNearestNeighbor2Opt(Formulation):
    name = "tsp_nn2opt"
    template = "tsp"
    paradigm = "heuristic"

    def run_procedure(self, inst: Instance, time_limit: float, seed: int = 0) -> Dict[str, Any]:
        deadline = time.perf_counter() + max(0.0, time_limit)
        n = inst.data["n"]
        dist = inst.data["dist"]
        depot = inst.data["depot"]
        unvisited = set(range(n)) - {depot}
        tour = [depot]
        cur = depot
        while unvisited:
            if time.perf_counter() >= deadline:
                # Always deliver a full permutation even when NN construction
                # consumes the search budget; its completion uses return reserve.
                tour.extend(sorted(unvisited))
                break
            nxt = min(unvisited, key=lambda j: dist[cur][j])
            tour.append(nxt)
            unvisited.discard(nxt)
            cur = nxt

        def length(t: List[int]) -> int:
            return sum(dist[t[k]][t[(k + 1) % n]] for k in range(n))

        improved = True
        best = length(tour)
        while improved and time.perf_counter() < deadline:
            improved = False
            for i in range(1, n - 1):
                for k in range(i + 1, n):
                    if time.perf_counter() >= deadline:
                        break
                    new_tour = tour[:i] + tour[i:k + 1][::-1] + tour[k + 1:]
                    nl = length(new_tour)
                    if nl < best:
                        tour, best, improved = new_tour, nl, True
        return {"tour": tour}


class CVRPSavings(Formulation):
    name = "cvrp_savings"
    template = "cvrp"
    paradigm = "heuristic"

    def run_procedure(self, inst: Instance, time_limit: float, seed: int = 0) -> Dict[str, Any]:
        n = inst.data["n"]
        dist = inst.data["dist"]
        demand = inst.data["demand"]
        cap = inst.data["capacity"]
        depot = 0
        routes = {c: [depot, c, depot] for c in range(1, n + 1)}
        route_of = {c: c for c in range(1, n + 1)}
        load = {c: demand[c] for c in range(1, n + 1)}
        savings = []
        for i in range(1, n + 1):
            for j in range(i + 1, n + 1):
                savings.append((dist[i][depot] + dist[depot][j] - dist[i][j], i, j))
        savings.sort(reverse=True)
        for _, i, j in savings:
            ri, rj = route_of.get(i), route_of.get(j)
            if ri is None or rj is None or ri == rj:
                continue
            Ri, Rj = routes[ri], routes[rj]
            # merge only if i is at tail of Ri and j is at head of Rj (endpoints next to depot)
            if Ri[-2] == i and Rj[1] == j and load[ri] + load[rj] <= cap:
                merged = Ri[:-1] + Rj[1:]
                routes[ri] = merged
                load[ri] += load[rj]
                for node in Rj[1:-1]:
                    route_of[node] = ri
                del routes[rj]
        return {"routes": list(routes.values())}


class FlowShopNEH(Formulation):
    name = "flowshop_neh"
    template = "flowshop"
    paradigm = "heuristic"

    def run_procedure(self, inst: Instance, time_limit: float, seed: int = 0) -> Dict[str, Any]:
        from .scheduling_mip import FlowShopPosition  # reuse makespan via family evaluator
        proc = inst.data["proc"]
        n = inst.data["n_jobs"]
        m = inst.data["n_machines"]

        def makespan(order: List[int]) -> float:
            comp = [0.0] * m
            for job in order:
                comp[0] += proc[job][0]
                for k in range(1, m):
                    comp[k] = max(comp[k], comp[k - 1]) + proc[job][k]
            return comp[-1]

        total = sorted(range(n), key=lambda j: -sum(proc[j]))
        order: List[int] = [total[0]]
        for job in total[1:]:
            best_pos, best_val = 0, None
            for pos in range(len(order) + 1):
                cand = order[:pos] + [job] + order[pos:]
                val = makespan(cand)
                if best_val is None or val < best_val:
                    best_pos, best_val = pos, val
            order.insert(best_pos, job)
        return {"order": order}


class KnapsackGreedy(Formulation):
    name = "knapsack_greedy"
    template = "knapsack"
    paradigm = "heuristic"

    def run_procedure(self, inst: Instance, time_limit: float, seed: int = 0) -> Dict[str, Any]:
        n = inst.data["n"]
        w = inst.data["weight"]
        v = inst.data["value"]
        cap = inst.data["capacity"]
        order = sorted(range(n), key=lambda i: v[i] / w[i], reverse=True)
        chosen, used = [], 0
        for i in order:
            if used + w[i] <= cap:
                chosen.append(i)
                used += w[i]
        return {"chosen": chosen}


class SetCoverGreedy(Formulation):
    name = "setcover_greedy"
    template = "setcover"
    paradigm = "heuristic"

    def run_procedure(self, inst: Instance, time_limit: float, seed: int = 0) -> Dict[str, Any]:
        sets = [set(s) for s in inst.data["sets"]]
        cost = inst.data["cost"]
        uncovered = set(range(inst.data["n_elems"]))
        chosen = []
        while uncovered:
            best, best_ratio = None, None
            for j in range(len(sets)):
                new = len(sets[j] & uncovered)
                if new == 0:
                    continue
                ratio = cost[j] / new
                if best_ratio is None or ratio < best_ratio:
                    best, best_ratio = j, ratio
            if best is None:
                break
            chosen.append(best)
            uncovered -= sets[best]
        return {"chosen": chosen}


class BinPackingFFD(Formulation):
    name = "binpacking_ffd"
    template = "binpacking"
    paradigm = "heuristic"

    def run_procedure(self, inst: Instance, time_limit: float, seed: int = 0) -> Dict[str, Any]:
        n = inst.data["n"]
        size = inst.data["size"]
        cap = inst.data["capacity"]
        order = sorted(range(n), key=lambda i: -size[i])
        bins_load: List[int] = []
        binof = [0] * n
        for i in order:
            placed = False
            for b in range(len(bins_load)):
                if bins_load[b] + size[i] <= cap:
                    bins_load[b] += size[i]
                    binof[i] = b
                    placed = True
                    break
            if not placed:
                binof[i] = len(bins_load)
                bins_load.append(size[i])
        return {"bin": binof}


class FacilityGreedy(Formulation):
    name = "facility_greedy"
    template = "facility"
    paradigm = "heuristic"

    def run_procedure(self, inst: Instance, time_limit: float, seed: int = 0) -> Dict[str, Any]:
        n_cust = inst.data["n_cust"]
        n_fac = inst.data["n_fac"]
        open_cost = inst.data["open_cost"]
        demand = inst.data["demand"]
        capacity = inst.data["capacity"]
        acost = inst.data["assign_cost"]
        opened: List[int] = []
        load = {k: 0 for k in range(n_fac)}
        assign = [-1] * n_cust
        order = sorted(range(n_cust), key=lambda c: -demand[c])
        for c in order:
            # best open facility with capacity
            best, best_cost = None, None
            for k in opened:
                if load[k] + demand[c] <= capacity[k]:
                    if best_cost is None or acost[c][k] < best_cost:
                        best, best_cost = k, acost[c][k]
            if best is None:
                # open the cheapest facility that can hold this customer
                cands = [k for k in range(n_fac) if k not in opened and capacity[k] >= demand[c]]
                if not cands:
                    cands = [k for k in range(n_fac) if k not in opened]
                k = min(cands, key=lambda k: open_cost[k] + acost[c][k])
                opened.append(k)
                best = k
            assign[c] = best
            load[best] += demand[c]
        return {"open": opened, "assign": assign}


class LotSizingLotForLot(Formulation):
    name = "lotsizing_lfl"
    template = "lotsizing"
    paradigm = "heuristic"

    def run_procedure(self, inst: Instance, time_limit: float, seed: int = 0) -> Dict[str, Any]:
        d = inst.data["demand"]
        return {"produce": list(d), "inventory": [0] * len(d)}


def register_all() -> None:
    TSPNearestNeighbor2Opt().register()
    CVRPSavings().register()
    FlowShopNEH().register()
    KnapsackGreedy().register()
    SetCoverGreedy().register()
    BinPackingFFD().register()
    FacilityGreedy().register()
    LotSizingLotForLot().register()
