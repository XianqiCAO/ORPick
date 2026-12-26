#!/usr/bin/env python3
"""Evaluate all 7 CPU-only non-LLM baselines on ORPick via a sub-millisecond local controller.

Baselines (Table 2 & Appendix B):
  1. default_exact     : Fixed compatible exact recipe (MILP_HIGHS -> MILP_SCIP -> exact fallback), single-pick.
  2. random_compatible : Uniform random compatible recipe per trial, single-pick.
  3. per_family_best   : Zero-leak per-(family, requirement) training lookup with Default Exact fallback on held-out families.
  4. linear_selector   : Zero-leak L2-regularized Ridge score predictor, single-pick.
  5. linear_rule       : Linear Selector + fixed-second stagnation switcher.
  6. gbdt_selector     : Zero-leak Gradient Boosted Decision Trees (50 trees, depth 3, lr=0.1), single-pick.
  7. gbdt_budget_rule  : GBDT Selector + budget-scaled stagnation switcher.

Example:
  python scripts/evaluate_non_llm.py \
      --policy gbdt_budget_rule \
      --membership data/eval_120/MEMBERSHIP.json \
      --q-reference data/eval_120/Q_REFERENCE.json \
      --output-dir runs/non_llm_gbdt_budget_rule \
      --limit 5
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from threading import Thread
import time

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.evaluate_agent import delivery_score, read_json, write_json

POLICIES = (
    "default_exact",
    "random_compatible",
    "per_family_best",
    "linear_selector",
    "linear_rule",
    "gbdt_selector",
    "gbdt_budget_rule",
)


def norm_fam(fam_str: str | None) -> str:
    p = str(fam_str or "").split("/")[0]
    for k, v in (
        ("CPMP", "cpmp"), ("cpmp", "cpmp"), ("sukp", "sukp"), ("SUKP", "sukp"),
        ("stprbh", "stprbh"), ("STPRBH", "stprbh"), ("hub", "hub"),
        ("robustswitch", "control"), ("control", "control"), ("gub", "gub"),
        ("clrp", "clrp"), ("mlclsp", "mlclsp"), ("MLCLSP", "mlclsp"),
        ("batch", "batch"), ("MWCS", "mwcs"), ("mwcs", "mwcs"),
        ("MMKP", "mmkp"), ("mmkp", "mmkp"), ("bayani2024", "qsap"), ("qsap", "qsap"),
        ("delage2022", "cut"), ("cut", "cut"),
    ):
        if k in p:
            return v
    return p


def default_config(cat_entry: dict) -> dict:
    cfg = {}
    props = ((cat_entry.get("configuration_schema") or {}).get("properties")) or {}
    for k, spec in props.items():
        if isinstance(spec, dict) and "default" in spec:
            cfg[k] = spec["default"]
    return cfg


def extract_pair_features(problem_card: dict, task_contract: str, budget_s: float, cat_entry: dict) -> dict[str, float]:
    """Extract zero-leak numeric instance + recipe capability features (Appendix B)."""
    rm = ((problem_card or {}).get("instance_facts") or {}).get("reference_model") or {}
    n_vars = float(rm.get("variables") or 0.0)
    n_cons = float(rm.get("constraints") or 0.0)
    n_nnz = float(rm.get("nonzero_linear_entries") or rm.get("stored_linear_entries") or 0.0)
    vdom = rm.get("variable_domains") or {}
    n_bin = float(vdom.get("binary") or 0.0)
    n_int = float(vdom.get("integer") or 0.0)
    n_cont = float(vdom.get("continuous") or 0.0)
    v_tot = max(1.0, n_vars, n_bin + n_int + n_cont)
    rs = rm.get("row_senses") or {}
    c_tot = max(1.0, n_cons, float(rs.get("<=") or 0) + float(rs.get(">=") or 0) + float(rs.get("==") or 0))
    nnz_row = rm.get("nonzeros_per_row") or {}
    coef = rm.get("stored_linear_coefficients") or {}
    c_min = float(coef.get("minimum") or 0.0)
    c_max = float(coef.get("maximum") or 0.0)

    log_v = math.log1p(max(0.0, n_vars))
    log_c = math.log1p(max(0.0, n_cons))
    log_nnz = math.log1p(max(0.0, n_nnz))
    log_b = math.log1p(max(0.0, float(budget_s or 60.0)))

    caps = cat_entry.get("capabilities") or {}
    can_bound = 1.0 if caps.get("can_report_original_global_bound") else 0.0
    can_wit = 1.0 if caps.get("can_deliver_original_witness") else 0.0
    has_ws = 1.0 if caps.get("initial_incumbent_mode") else 0.0
    form = str(cat_entry.get("formulation") or "")
    solver = str(cat_entry.get("solver") or "")
    proc = str(cat_entry.get("procedure") or "").lower()
    mid = str(cat_entry.get("method_id") or "")

    is_milp = 1.0 if ("MILP" in form.upper() or mid.startswith("MILP_")) else 0.0
    is_cp = 1.0 if ("CP" in form.upper() or "CP_SAT" in mid.upper() or "CPSAT" in mid.upper()) else 0.0
    is_heur = 1.0 if (
        can_bound == 0.0
        or any(w in proc for w in ("heur", "local", "meta", "tabu", "lns", "greedy", "ils", "sa", "ga", "alns"))
    ) else 0.0
    is_exact = 1.0 if can_bound > 0.5 else 0.0
    t = str(task_contract)

    return {
        "task_F": 1.0 if t == "F" else 0.0,
        "task_Q": 1.0 if t == "Q" else 0.0,
        "task_C": 1.0 if t == "C" else 0.0,
        "log_v": log_v / 10.0,
        "log_c": log_c / 10.0,
        "log_nnz": log_nnz / 15.0,
        "log_b": log_b / 6.0,
        "bin_ratio": n_bin / v_tot,
        "int_ratio": n_int / v_tot,
        "cont_ratio": n_cont / v_tot,
        "eq_ratio": float(rs.get("==") or 0.0) / c_tot,
        "le_ratio": float(rs.get("<=") or 0.0) / c_tot,
        "ge_ratio": float(rs.get(">=") or 0.0) / c_tot,
        "log_nnz_row_mean": math.log1p(max(0.0, float(nnz_row.get("mean") or 0.0))) / 5.0,
        "log_nnz_row_max": math.log1p(max(0.0, float(nnz_row.get("maximum") or 0.0))) / 10.0,
        "log_coef_span": math.log1p(max(0.0, abs(c_max) + abs(c_min))) / 15.0,
        "can_bound": can_bound,
        "can_wit": can_wit,
        "has_ws": has_ws,
        "is_milp": is_milp,
        "is_cp": is_cp,
        "is_heur": is_heur,
        "is_exact": is_exact,
        "is_scip": 1.0 if "scip" in solver.lower() else 0.0,
        "is_highs": 1.0 if "highs" in solver.lower() else 0.0,
        "is_cbc": 1.0 if "cbc" in solver.lower() else 0.0,
        "is_ortools": 1.0 if ("or-tools" in solver.lower() or "cp-sat" in solver.lower()) else 0.0,
        "is_minizinc": 1.0 if ("minizinc" in solver.lower() or "chuffed" in solver.lower()) else 0.0,
        "is_python": 1.0 if "python" in solver.lower() else 0.0,
        "is_general": 1.0 if mid in ("MILP_SCIP", "MILP_HIGHS", "MILP_CBC", "CP_SAT", "LB_SCIP", "QB_SCIP", "BD_SCIP_HIGHS", "CP_CHUFFED", "SD_GCG") else 0.0,
        "is_domain": 0.0 if mid in ("MILP_SCIP", "MILP_HIGHS", "MILP_CBC", "CP_SAT", "LB_SCIP", "QB_SCIP", "BD_SCIP_HIGHS", "CP_CHUFFED", "SD_GCG") else 1.0,
        "F_x_heur": (1.0 if t == "F" else 0.0) * is_heur,
        "F_x_domain": (1.0 if t == "F" else 0.0) * (0.0 if mid.startswith("MILP_") else 1.0),
        "Q_x_domain": (1.0 if t == "Q" else 0.0) * (0.0 if mid.startswith("MILP_") else 1.0),
        "C_x_bound": (1.0 if t == "C" else 0.0) * can_bound,
        "C_x_exact": (1.0 if t == "C" else 0.0) * is_exact,
        "logv_x_highs": (log_v / 10.0) * (1.0 if "highs" in solver.lower() else 0.0),
        "logv_x_cp": (log_v / 10.0) * is_cp,
        "logv_x_heur": (log_v / 10.0) * is_heur,
    }


def predict_linear(model: dict, fdict: dict[str, float]) -> float:
    names = model["feature_names"]
    means = model["means"]
    stds = model["stds"]
    weights = model["weights"]
    val = float(model["bias"])
    for nm, mu, sd, w in zip(names, means, stds, weights):
        val += float(w) * ((float(fdict.get(nm, 0.0)) - float(mu)) / max(float(sd), 1e-8))
    return val


def predict_gbdt(gbdt: dict, fdict: dict[str, float]) -> float:
    val = float(gbdt["init_pred"])
    lr = float(gbdt["learning_rate"])
    for node in gbdt["trees"]:
        cur = node
        while "leaf" not in cur:
            cur = cur["l"] if fdict.get(cur["f"], 0.0) <= cur["t"] else cur["r"]
        val += lr * float(cur["leaf"])
    return val


class NonLLMPolicy:
    def __init__(self, policy_name: str, seed: int, linear_model: dict | None, gbdt_bundle: dict | None):
        self.policy_name = policy_name
        self.seed = seed
        self.linear_model = linear_model
        self.gbdt = (gbdt_bundle or {}).get("gbdt")
        self.per_fam = (gbdt_bundle or {}).get("per_family_best") or {}
        self.reset("")

    def reset(self, condition_code: str):
        self.condition_code = condition_code
        self.tried_methods: list[str] = []
        self.ranked_catalog: list[tuple[float, dict]] = []
        self.stage_start_elapsed = 0.0

    @staticmethod
    def _exact_prio(c: dict):
        mid = str(c.get("method_id") or "")
        caps = c.get("capabilities") or {}
        can_b = bool(caps.get("can_report_original_global_bound"))
        is_milp = "MILP" in str(c.get("formulation") or "").upper() or mid.startswith("MILP_")
        if mid == "MILP_HIGHS":
            return (0, mid)
        if mid == "MILP_SCIP":
            return (1, mid)
        if can_b and is_milp:
            return (2, mid)
        if can_b:
            return (3, mid)
        return (4, mid)

    def _rank_catalog(self, obs: dict, budget_s: float) -> list[tuple[float, dict]]:
        catalog = obs.get("catalog") or []
        pcard = obs.get("problem_card") or {}
        task = ((obs.get("task_definition") or {}).get("task_contract")) or "Q"

        if self.policy_name == "default_exact":
            arr = sorted(catalog, key=self._exact_prio)
            return [(-float(i), c) for i, c in enumerate(arr)]
        if self.policy_name == "random_compatible":
            h = int.from_bytes(sha256(f"{self.seed}:{self.condition_code}".encode()).digest()[:4], "big")
            arr = list(catalog)
            random.Random(h).shuffle(arr)
            return [(-float(i), c) for i, c in enumerate(arr)]
        if self.policy_name == "per_family_best":
            fam = norm_fam(pcard.get("family") or pcard.get("instance_id"))
            tbl = self.per_fam.get(f"{fam}|{task}")
            if tbl:
                scored = [(float(tbl.get(c["method_id"], -1.0)), c) for c in catalog]
                scored.sort(key=lambda x: (-x[0], self._exact_prio(x[1])))
                return scored
            arr = sorted(catalog, key=self._exact_prio)
            return [(-float(i), c) for i, c in enumerate(arr)]
        if self.policy_name in ("linear_selector", "linear_rule"):
            scored = [(predict_linear(self.linear_model, extract_pair_features(pcard, task, budget_s, c)), c) for c in catalog]
            scored.sort(key=lambda x: (-x[0], str(x[1].get("method_id") or "")))
            return scored
        scored = [(predict_gbdt(self.gbdt, extract_pair_features(pcard, task, budget_s, c)), c) for c in catalog]
        scored.sort(key=lambda x: (-x[0], str(x[1].get("method_id") or "")))
        return scored

    def decide(self, obs: dict, budget_s: float) -> dict:
        state = obs.get("state") or {}
        vs = state.get("verified_state") or {}
        so = state.get("session_overview") or {}
        task = ((obs.get("task_definition") or {}).get("task_contract")) or "Q"
        rem = float(state.get("remaining_global_s") or 0.0)
        elapsed = float(so.get("as_of_elapsed_s") or 0.0)
        primal_ok = bool(vs.get("primal_valid"))
        req_met = bool(vs.get("requirement_met"))
        gap_met = bool((vs.get("gap_check") or {}).get("met"))
        has_bound = vs.get("global_bound") is not None
        worker_done = bool(state.get("worker_done"))
        active_recipe = state.get("recipe_id")

        if active_recipe is None:
            self.ranked_catalog = self._rank_catalog(obs, budget_s)
            _sc, top_cat = self.ranked_catalog[0]
            mid = top_cat["method_id"]
            self.tried_methods.append(mid)
            self.stage_start_elapsed = elapsed
            if self.policy_name == "gbdt_budget_rule":
                nr = max(5, min(int(round(0.20 * budget_s)), int(max(4.0, rem - 3.0))))
            elif self.policy_name == "linear_rule":
                nr = max(5, min(14 if task != "C" else 45, int(max(4.0, rem - 3.0))))
            else:
                nr = max(10, int(max(4.0, rem - 3.0)))
            return {"action": "start", "choice": {"method_id": mid, "configuration": default_config(top_cat)}, "next_review_s": nr}

        if task == "F" and primal_ok:
            return {"action": "submit"}
        if task == "C" and (req_met or gap_met):
            return {"action": "submit"}

        stage_age = max(0.0, elapsed - self.stage_start_elapsed)
        since_inc = so.get("seconds_since_verified_incumbent_improved")
        since_bnd = so.get("seconds_since_eligible_bound_improved")

        should_switch = False
        min_rem = 10.0
        if self.policy_name == "linear_rule":
            min_rem = 10.0 if task == "F" else (14.0 if task == "Q" else 45.0)
            if worker_done and rem >= min_rem:
                should_switch = True
            elif task == "F" and (not primal_ok) and stage_age >= 14.0:
                should_switch = True
            elif task == "Q" and ((not primal_ok and stage_age >= 15.0) or (primal_ok and since_inc is not None and float(since_inc) >= 16.0)):
                should_switch = True
            elif task == "C" and ((not has_bound and stage_age >= 45.0) or (stage_age >= 70.0 and (since_bnd is None or float(since_bnd) >= 70.0))):
                should_switch = True
        elif self.policy_name == "gbdt_budget_rule":
            min_rem = max(8.0, 0.20 * budget_s)
            if worker_done and not (task == "Q" and rem < min_rem):
                should_switch = True
            elif task == "F" and (not primal_ok) and stage_age >= max(10.0, 0.35 * budget_s):
                should_switch = True
            elif task == "Q":
                if (not primal_ok) and stage_age >= max(12.0, 0.35 * budget_s):
                    should_switch = True
                elif primal_ok and since_inc is not None and float(since_inc) >= max(15.0, 0.30 * budget_s) and stage_age >= max(15.0, 0.30 * budget_s):
                    should_switch = True
            elif task == "C":
                if (not has_bound) and stage_age >= max(30.0, 0.35 * budget_s):
                    should_switch = True
                elif stage_age >= 0.50 * budget_s and (since_bnd is None or float(since_bnd) >= 0.35 * budget_s) and (since_inc is None or float(since_inc) >= 0.35 * budget_s):
                    should_switch = True

        if should_switch and rem >= min_rem:
            untried = [(sc, c) for sc, c in self.ranked_catalog if c["method_id"] not in self.tried_methods]
            if task == "C" and (not has_bound):
                bound_cands = [(sc, c) for sc, c in untried if (c.get("capabilities") or {}).get("can_report_original_global_bound")]
                if bound_cands:
                    untried = bound_cands
            if untried:
                _sc, nxt = untried[0]
                mid = nxt["method_id"]
                self.tried_methods.append(mid)
                self.stage_start_elapsed = elapsed
                nr = max(5, min(int(round(0.20 * budget_s)), int(max(4.0, rem - 3.0))))
                return {"action": "switch", "choice": {"method_id": mid, "configuration": default_config(nxt)}, "next_review_s": nr}

        nr = max(4, min(int(round(0.15 * budget_s)) if self.policy_name in ("linear_rule", "gbdt_budget_rule") else 60, int(max(3.0, rem - 2.0))))
        return {"action": "wait", "next_review_s": nr}


def start_local_policy_server(policy: NonLLMPolicy):
    state = {"budget_s": 60.0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            obs = {}
            for msg in reversed(body.get("messages") or []):
                if msg.get("role") == "user" and isinstance(msg.get("content"), str):
                    try:
                        obs = json.loads(msg["content"])
                        break
                    except Exception:
                        pass
            action = policy.decide(obs, state["budget_s"])
            resp = {
                "id": f"nonllm-{int(time.time() * 1000)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", policy.policy_name),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps(action)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 16, "total_tokens": 16},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    return server, state


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", choices=POLICIES, required=True)
    ap.add_argument("--membership", type=Path, required=True)
    ap.add_argument("--q-reference", type=Path, required=True)
    ap.add_argument("--assets-dir", type=Path, default=ROOT_DIR / "assets")
    ap.add_argument("--linear-model", type=Path, default=ROOT_DIR / "data/non_llm_models/LINEAR_SELECTOR_MODEL.json")
    ap.add_argument("--gbdt-model", type=Path, default=ROOT_DIR / "data/non_llm_models/GBDT_SELECTOR_MODEL.json")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=35109)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    linear_m = read_json(args.linear_model) if args.linear_model.is_file() else None
    gbdt_m = read_json(args.gbdt_model) if args.gbdt_model.is_file() else None
    policy = NonLLMPolicy(args.policy, args.seed, linear_m, gbdt_m)
    server, srv_state = start_local_policy_server(policy)
    base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"

    rows = read_json(args.membership)["rows"]
    if args.conditions:
        want = set(args.conditions)
        rows = [r for r in rows if r["condition_code"] in want]
    if args.limit is not None:
        rows = rows[: args.limit]
    q_refs = read_json(args.q_reference).get("references", {})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    release_dir = args.output_dir / "_runtime_release"
    (release_dir / "assets").mkdir(parents=True, exist_ok=True)
    for asset_name in ("TOOL_CARDS.json", "TOOL_POOL.json", "TASK_CONTRACT.json", "TOOL_CALL_SCHEMA.json"):
        src = args.assets_dir / asset_name
        dst = release_dir / "assets" / asset_name
        if src.is_file() and not dst.exists():
            dst.write_bytes(src.read_bytes())

    data_root = args.membership.resolve().parent
    episodes = []
    try:
        for row in rows:
            code = row["condition_code"]
            policy.reset(code)
            srv_state["budget_s"] = float(row["budget_s"])
            ep_dir = args.output_dir / "requests" / code
            if ep_dir.exists():
                shutil.rmtree(ep_dir)
            ep_dir.mkdir(parents=True, exist_ok=True)
            out_json, work_dir = ep_dir / "DELIVERY.json", ep_dir / "work"
            cmd = [
                sys.executable, "-m", "orpick.agent.async_service",
                "--mode", "orpick-switch",
                "--mode-contract-version", "orpick-autonomous-v1",
                "--release", str(release_dir),
                "--input", str((data_root / row["input_path"]).resolve()),
                "--output", str(out_json),
                "--work-dir", str(work_dir),
                "--task", row["task"],
                "--budget-s", str(row["budget_s"]),
                "--observation-interval-s", str(row.get("observation_interval_s", 1)),
                "--publication-reserve-s", str(row.get("publication_reserve_s", 2)),
                "--model", args.policy,
                "--model-provider", "vllm",
                "--model-base-url", base_url,
            ]
            if row["task"] == "C":
                cmd += ["--gap", str(row.get("relative_gap", 0.001))]
            env = {**os.environ, "PYTHONPATH": str(ROOT_DIR), "ORPICK_LLM_API_KEY": "EMPTY"}
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=row["budget_s"] + 120)
            ack = read_json(work_dir / "DELIVERY_ACK.json") if (work_dir / "DELIVERY_ACK.json").is_file() else {}
            delivery = read_json(out_json) if out_json.is_file() else {}
            audit = {"accepted": proc.returncode == 0 and bool(ack.get("published_and_read_back")), "task_success": bool(ack.get("requirement_met"))}
            objective = (delivery.get("delivery") or {}).get("objective")
            q_ref = q_refs.get(row["task_id"]) if row["task"] == "Q" else None
            score = delivery_score(row, ack, audit, objective, q_ref)
            episodes.append({"condition_code": code, "task": row["task"], "family": row["family"], "accepted": audit["accepted"], "task_success": audit["task_success"], "score": score})
            write_json(args.output_dir / "RESULTS.json", {"policy": args.policy, "seed": args.seed, "episodes": episodes})
            print(f"[{args.policy}][{code}] {row['family']}/{row['task']} score={score}", flush=True)
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
