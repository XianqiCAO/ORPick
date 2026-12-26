#!/usr/bin/env python3
"""Portable ORPick benchmark evaluator for any OpenAI-compatible LLM or local vLLM server.

Supports:
  - Full autonomous multi-turn solver control (`orpick-autonomous-v1`) under a shared wall-clock budget.
  - Counterfactual single-pick evaluation (`--single-pick`) that freezes the agent's Turn-0 recipe.
  - Language and documentation ablations (`--obs-mode` in {full, anon_ids, no_docs, no_problem, state_only})
    implemented cleanly via a local loopback proxy without mutating the benchmark environment or verifier.

Example:
  python scripts/evaluate_agent.py \
      --membership data/eval_120/MEMBERSHIP.json \
      --q-reference data/eval_120/Q_REFERENCE.json \
      --assets-dir assets \
      --output-dir runs/eval_qwen35_9b \
      --model Qwen/Qwen3.5-9B \
      --base-url http://127.0.0.1:8000/v1 \
      --provider vllm \
      --obs-mode full \
      --limit 5
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from threading import Thread
import time
import urllib.request

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from orpick.agent.async_acceptance import audit_session
from orpick.evaluation.first_feasible import evaluate_first_feasible

OBS_MODES = ("full", "anon_ids", "no_docs", "no_problem", "state_only")


def read_json(path: Path):
    return json.loads(path.read_bytes())


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def delivery_score(row: dict, ack: dict, audit: dict, objective, q_ref: dict | None) -> float | None:
    """Compute canonical ORPick score in [0, 100] for F, Q, or C."""
    if not audit.get("accepted"):
        return None
    if not audit.get("task_success"):
        return 0.0
    if row["task"] == "F":
        return max(0.0, min(100.0, 100.0 * (1.0 - float(ack["delivered_elapsed_s"]) / float(row["budget_s"]))))
    if row["task"] == "C":
        return 100.0
    if q_ref is None:
        return None
    target = float(q_ref["objective"])
    sense = q_ref["objective_sense"]
    if type(objective) not in (int, float) or not math.isfinite(objective):
        return 0.0
    if (sense == "min" and objective <= target) or (sense == "max" and objective >= target):
        return 100.0
    if objective == 0 or target == 0 or (objective < 0) != (target < 0):
        return 0.0
    return max(0.0, 100.0 * (1.0 - abs(objective - target) / max(abs(objective), abs(target))))


def _replace_strings(obj, mapping: dict[str, str], pat: re.Pattern | None = None):
    if isinstance(obj, str):
        if obj in mapping:
            return mapping[obj]
        if pat is not None and len(obj) > 3:
            return pat.sub(lambda m: mapping[m.group(0)], obj)
        return obj
    if isinstance(obj, list):
        return [_replace_strings(x, mapping, pat) for x in obj]
    if isinstance(obj, dict):
        return {k: _replace_strings(v, mapping, pat) for k, v in obj.items()}
    return obj


def build_anon_maps(catalog: list[dict], condition_code: str):
    """Build deterministic per-task shuffled opaque IDs RECIPE_01..RECIPE_K."""
    real_ids = [c["method_id"] for c in catalog if isinstance(c, dict) and c.get("method_id")]
    seed_int = int.from_bytes(sha256(f"orpick_anon:{condition_code}".encode()).digest()[:4], "big")
    rng = random.Random(seed_int)
    shuffled = list(real_ids)
    rng.shuffle(shuffled)
    r2a = {rid: f"RECIPE_{i + 1:02d}" for i, rid in enumerate(shuffled)}
    a2r = {v: k for k, v in r2a.items()}
    tag2r = {}
    for i, rid in enumerate(shuffled):
        tag2r[f"FORM_{i + 1:02d}"] = rid
        tag2r[f"SOLVER_{i + 1:02d}"] = rid
        tag2r[f"PROC_{i + 1:02d}"] = rid
    return r2a, a2r, tag2r


def transform_observation(obs: dict, obs_mode: str, r2a: dict[str, str]) -> dict:
    """Apply Table 3 observation ablation while preserving structured numeric telemetry."""
    if obs_mode == "full":
        return obs
    obs = deepcopy(obs)
    strip_prob = obs_mode in ("no_problem", "state_only")
    anon_ids = obs_mode in ("anon_ids", "no_docs", "state_only")
    strip_recipe = obs_mode in ("no_docs", "state_only")

    if strip_prob:
        pc = obs.get("problem_card")
        if isinstance(pc, dict):
            pc["family"] = "UNKNOWN"
            pc["instance_id"] = "INSTANCE_REDACTED"
            pc.pop("mathematical_definition", None)
            pc.pop("interpretation", None)
            ifacts = pc.get("instance_facts")
            if isinstance(ifacts, dict):
                ifacts.pop("instance_structure", None)
            raw_d = pc.get("raw_data")
            if isinstance(raw_d, dict):
                raw_d.pop("field_catalog", None)
        if obs_mode == "state_only":
            td = obs.get("task_definition")
            if isinstance(td, dict):
                td.pop("goal", None)
                td.pop("evaluation_focus", None)

    if anon_ids and r2a:
        new_cat = []
        for entry in obs.get("catalog") or []:
            if not isinstance(entry, dict):
                continue
            rid = entry.get("method_id")
            aid = r2a.get(rid, rid)
            idx_num = int(aid.split("_")[1]) if isinstance(aid, str) and aid.startswith("RECIPE_") else 0
            e2 = deepcopy(entry)
            e2["method_id"] = aid
            if strip_recipe:
                e2["formulation"] = f"FORM_{idx_num:02d}"
                e2["solver"] = f"SOLVER_{idx_num:02d}"
                e2["procedure"] = f"PROC_{idx_num:02d}"
                caps = e2.get("capabilities")
                if isinstance(caps, dict):
                    caps.pop("legal_global_bound_route", None)
                cschema = e2.get("configuration_schema")
                if isinstance(cschema, dict) and isinstance(cschema.get("properties"), dict):
                    for pspec in cschema["properties"].values():
                        if isinstance(pspec, dict):
                            pspec.pop("description", None)
            new_cat.append(e2)
        new_cat.sort(key=lambda x: str(x.get("method_id") or ""))
        obs["catalog"] = new_cat
        if "state" in obs:
            pat = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(r2a, key=len, reverse=True)) + r")\b")
            obs["state"] = _replace_strings(obs["state"], r2a, pat)
    return obs


def reverse_map_content(content: str, a2r: dict[str, str], tag2r: dict[str, str]) -> str:
    """Translate opaque RECIPE_XX identifiers in model JSON actions back to real method IDs."""
    if not content or (not a2r and not tag2r):
        return content
    try:
        obj = json.loads(content)
    except Exception:
        return re.sub(r"RECIPE_\d{2}", lambda m: a2r.get(m.group(0), m.group(0)), content)
    if not isinstance(obj, dict):
        return content
    changed = False
    ch = obj.get("choice")
    if isinstance(ch, dict):
        mid = ch.get("method_id")
        if isinstance(mid, str) and mid in a2r:
            ch["method_id"] = a2r[mid]
            changed = True
        elif isinstance(ch.get("formulation"), str) and ch["formulation"] in tag2r:
            obj["choice"] = {"method_id": tag2r[ch["formulation"]], "configuration": ch.get("configuration") or {}}
            changed = True
    rid = obj.get("recipe_id")
    if isinstance(rid, str) and rid in a2r:
        obj["recipe_id"] = a2r[rid]
        changed = True
    return json.dumps(obj, ensure_ascii=False) if changed else content


class AblationProxy:
    """Local OpenAI-compatible HTTP proxy for observation ablations and telemetry logging."""

    def __init__(self, upstream_base_url: str, api_key: str, obs_mode: str, single_pick: bool):
        self.upstream = upstream_base_url.rstrip("/")
        self.api_key = api_key
        self.obs_mode = obs_mode
        self.single_pick = single_pick
        self.current_condition = ""
        self.r2a: dict[str, str] = {}
        self.a2r: dict[str, str] = {}
        self.tag2r: dict[str, str] = {}
        self.turn_latencies: list[float] = []
        self.server: ThreadingHTTPServer | None = None
        self.thread: Thread | None = None
        self.port: int = 0

    def reset_episode(self, condition_code: str):
        self.current_condition = condition_code
        self.r2a, self.a2r, self.tag2r = {}, {}, {}
        self.turn_latencies = []

    def start(self) -> str:
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                t0 = time.monotonic()

                # Transform user observations if obs_mode != full
                if proxy.obs_mode != "full" and isinstance(body.get("messages"), list):
                    for msg in body["messages"]:
                        if msg.get("role") != "user" or not isinstance(msg.get("content"), str):
                            continue
                        try:
                            obs = json.loads(msg["content"])
                        except Exception:
                            continue
                        if isinstance(obs, dict) and "catalog" in obs:
                            if not proxy.r2a:
                                proxy.r2a, proxy.a2r, proxy.tag2r = build_anon_maps(
                                    obs["catalog"], proxy.current_condition
                                )
                            msg["content"] = json.dumps(
                                transform_observation(obs, proxy.obs_mode, proxy.r2a),
                                ensure_ascii=False,
                            )

                # Single-pick mode: once a recipe has started, auto-wait until deadline
                turn_idx = len(proxy.turn_latencies)
                if proxy.single_pick and turn_idx >= 1:
                    resp_obj = {
                        "id": f"singlepick-{turn_idx}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": body.get("model", "single-pick"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": json.dumps({"action": "wait", "next_review_s": 300}),
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 0, "completion_tokens": 8, "total_tokens": 8},
                    }
                    proxy.turn_latencies.append(time.monotonic() - t0)
                    raw = json.dumps(resp_obj).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                req = urllib.request.Request(
                    f"{proxy.upstream}{self.path}",
                    data=json.dumps(body).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {proxy.api_key}",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=300) as resp:
                    resp_obj = json.loads(resp.read().decode("utf-8"))

                proxy.turn_latencies.append(time.monotonic() - t0)
                if proxy.a2r and resp_obj.get("choices"):
                    msg = resp_obj["choices"][0].get("message") or {}
                    if isinstance(msg.get("content"), str):
                        msg["content"] = reverse_map_content(msg["content"], proxy.a2r, proxy.tag2r)

                raw = json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.port}/v1"

    def stop(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--membership", type=Path, required=True, help="Path to MEMBERSHIP.json")
    ap.add_argument("--q-reference", type=Path, required=True, help="Path to Q_REFERENCE.json")
    ap.add_argument("--assets-dir", type=Path, default=ROOT_DIR / "assets", help="Directory containing TOOL_CARDS.json")
    ap.add_argument("--output-dir", type=Path, required=True, help="Output directory for episode artifacts & RESULTS.json")
    ap.add_argument("--model", required=True, help="Model name (e.g. Qwen/Qwen3.5-9B)")
    ap.add_argument("--provider", choices=("openai", "vllm", "anthropic"), default="vllm")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible API base URL")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    ap.add_argument("--thinking", choices=("enabled", "disabled"), default=None)
    ap.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh", "max"), default=None)
    ap.add_argument("--obs-mode", choices=OBS_MODES, default="full", help="Observation mode (Table 3 ablations)")
    ap.add_argument("--single-pick", action="store_true", help="Freeze Turn-0 recipe without mid-run switching")
    ap.add_argument("--conditions", nargs="*", default=None, help="Optional subset of condition_codes (e.g. OP-0001)")
    ap.add_argument("--limit", type=int, default=None, help="Optional max number of tasks to evaluate")
    args = ap.parse_args()

    membership = read_json(args.membership)
    rows = membership["rows"]
    if args.conditions:
        want = set(args.conditions)
        rows = [r for r in rows if r["condition_code"] in want]
    if args.limit is not None:
        rows = rows[: args.limit]
    q_refs = read_json(args.q_reference).get("references", {})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "RESULTS.json"
    results = read_json(results_path) if results_path.is_file() else {"episodes": []}
    done_codes = {e["condition_code"] for e in results["episodes"] if e.get("accepted")}

    # Prepare lightweight runtime directory pointing at assets/
    release_dir = args.output_dir / "_runtime_release"
    (release_dir / "assets").mkdir(parents=True, exist_ok=True)
    for asset_name in ("TOOL_CARDS.json", "TOOL_POOL.json", "TASK_CONTRACT.json", "TOOL_CALL_SCHEMA.json"):
        src = args.assets_dir / asset_name
        dst = release_dir / "assets" / asset_name
        if src.is_file() and not dst.exists():
            dst.write_bytes(src.read_bytes())

    proxy = AblationProxy(args.base_url, args.api_key, args.obs_mode, args.single_pick)
    proxy_url = proxy.start()
    data_root = args.membership.resolve().parent

    try:
        for row in rows:
            code = row["condition_code"]
            if code in done_codes:
                continue
            proxy.reset_episode(code)
            inp_path = (data_root / row["input_path"]).resolve()
            ep_dir = args.output_dir / "requests" / code
            out_json = ep_dir / "DELIVERY.json"
            work_dir = ep_dir / "work"
            if ep_dir.exists():
                import shutil
                shutil.rmtree(ep_dir)
            ep_dir.mkdir(parents=True, exist_ok=True)

            cmd = [
                sys.executable, "-m", "orpick.agent.async_service",
                "--mode", "orpick-switch",
                "--mode-contract-version", "orpick-autonomous-v1",
                "--release", str(release_dir),
                "--input", str(inp_path),
                "--output", str(out_json),
                "--work-dir", str(work_dir),
                "--task", row["task"],
                "--budget-s", str(row["budget_s"]),
                "--observation-interval-s", str(row.get("observation_interval_s", 1)),
                "--publication-reserve-s", str(row.get("publication_reserve_s", 2)),
                "--model", args.model,
                "--model-provider", args.provider,
                "--model-base-url", proxy_url,
            ]
            if row["task"] == "C":
                cmd += ["--gap", str(row.get("relative_gap", 0.001))]
            if args.thinking:
                cmd += ["--thinking", args.thinking]
            if args.reasoning_effort:
                cmd += ["--reasoning-effort", args.reasoning_effort]

            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT_DIR)
            env["ORPICK_LLM_API_KEY"] = args.api_key
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=row["budget_s"] + 120)
            ack = read_json(work_dir / "DELIVERY_ACK.json") if (work_dir / "DELIVERY_ACK.json").is_file() else {}
            delivery = read_json(out_json) if out_json.is_file() else {}
            audit = {
                "accepted": proc.returncode == 0 and bool(ack.get("published_and_read_back")),
                "task_success": bool(ack.get("requirement_met")),
            }
            objective = (delivery.get("delivery") or {}).get("objective")
            q_ref = q_refs.get(row["task_id"]) if row["task"] == "Q" else None
            score = delivery_score(row, ack, audit, objective, q_ref)
            ep_rec = {
                "condition_code": code,
                "task_id": row["task_id"],
                "family": row["family"],
                "task": row["task"],
                "budget_s": row["budget_s"],
                "obs_mode": args.obs_mode,
                "single_pick": args.single_pick,
                "accepted": audit["accepted"],
                "task_success": audit["task_success"],
                "score": score,
                "delivered_s": ack.get("delivered_elapsed_s"),
                "objective": objective,
                "turn_latencies_s": [round(x, 3) for x in proxy.turn_latencies],
                "returncode": proc.returncode,
            }
            results["episodes"].append(ep_rec)
            write_json(results_path, results)
            print(
                f"[{code}] {row['family']}/{row['task']} accepted={ep_rec['accepted']} "
                f"success={ep_rec['task_success']} score={score}",
                flush=True,
            )
    finally:
        proxy.stop()


if __name__ == "__main__":
    main()
