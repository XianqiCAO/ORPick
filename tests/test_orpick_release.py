"""Self-contained verification suite for the ORPick release package."""
from __future__ import annotations

import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_core_imports():
    import orpick
    import orpick.agent.async_acceptance
    import orpick.agent.async_service
    import orpick.agent.autonomous_actions
    import orpick.agent.autonomous_session
    import orpick.agent.entry
    import orpick.agent.ready_protocol
    import orpick.evaluation.first_feasible
    import orpick.llm
    import orpick.toolchains.registry
    import orpick.verifiers.independent

    assert orpick.__version__ == "1.0.0"


def test_assets_and_recipe_catalog():
    tc = json.loads((ROOT / "assets/TOOL_CARDS.json").read_bytes())
    assert tc["card_count"] >= 35
    method_ids = {c["method_id"] for c in tc["cards"]}
    for expected in ("MILP_SCIP", "MILP_HIGHS", "CP_SAT", "CUT_LBBD", "QSAP_CP_SAT", "CTRL_AUTOMATON"):
        assert expected in method_ids


def test_eval_and_train_split_disjointness_and_hashes():
    eval_dir = ROOT / "data/eval_120"
    member = json.loads((eval_dir / "MEMBERSHIP.json").read_bytes())
    qrefs = json.loads((eval_dir / "Q_REFERENCE.json").read_bytes())["references"]
    rows = member["rows"]
    assert len(rows) == 120
    assert sum(1 for r in rows if r["task"] == "F") == 57
    assert sum(1 for r in rows if r["task"] == "Q") == 53
    assert sum(1 for r in rows if r["task"] == "C") == 10
    assert len({r["family"] for r in rows}) == 13
    assert sum(1 for r in rows if r["family"] in {"cut", "qsap"}) == 21
    assert len(qrefs) == 53

    # Verify SHA-256 of every present input JSON (works for both full release and 13-sample ARR zip)
    present_inputs = 0
    for r in rows:
        p = eval_dir / r["input_path"]
        if p.is_file():
            present_inputs += 1
            raw = p.read_bytes()
            assert sha256(raw).hexdigest() == r["input_sha256"]
            obj = json.loads(raw)
            assert obj.get("schema_version") == "orpick-instance-v1"
    assert present_inputs >= 13

    # Verify strict zero-leakage vs train_136
    train_pool = json.loads((ROOT / "data/train_136/TRAIN_POOL.json").read_bytes())
    tconds = train_pool["conditions"]
    assert len(tconds) == 136
    assert not ({r["condition_code"] for r in rows} & {c["condition_code"] for c in tconds})
    assert not ({r["task_id"] for r in rows} & {c["task_id"] for c in tconds})
    assert not ({r["mother_id"] for r in rows} & {c["mother_id"] for c in tconds})
    assert not ({r["input_sha256"] for r in rows} & {c["input_sha256"] for c in tconds})
    assert not ({c["family"] for c in tconds} & {"cut", "qsap"})


def test_observation_ablation_roundtrip():
    from scripts.evaluate_agent import build_anon_maps, reverse_map_content, transform_observation

    obs = {
        "problem_card": {
            "family": "cut",
            "instance_id": "cut_01",
            "mathematical_definition": "Minimize setup cost.",
            "instance_facts": {"reference_model": {"variables": 100}, "instance_structure": {"patterns": 30}},
        },
        "task_definition": {"task_contract": "Q", "goal": "Minimize objective."},
        "catalog": [
            {"method_id": "MILP_SCIP", "formulation": "MILP", "solver": "SCIP", "procedure": "BnC", "capabilities": {"can_report_original_global_bound": True}},
            {"method_id": "CUT_LBBD", "formulation": "LBBD", "solver": "SCIP/HiGHS", "procedure": "Benders", "capabilities": {"can_report_original_global_bound": True}},
        ],
        "state": {"recipe_id": "MILP_SCIP"},
    }
    r2a, a2r, tag2r = build_anon_maps(obs["catalog"], "OP-0100")
    t_anon = transform_observation(obs, "anon_ids", r2a)
    assert t_anon["problem_card"]["family"] == "cut"
    assert all(c["method_id"].startswith("RECIPE_") for c in t_anon["catalog"])
    assert t_anon["state"]["recipe_id"] == r2a["MILP_SCIP"]

    t_struct = transform_observation(obs, "state_only", r2a)
    assert t_struct["problem_card"]["family"] == "UNKNOWN"
    assert "mathematical_definition" not in t_struct["problem_card"]
    assert "goal" not in t_struct["task_definition"]
    assert all(c["formulation"].startswith("FORM_") for c in t_struct["catalog"])

    mapped_back = json.loads(
        reverse_map_content(json.dumps({"action": "start", "choice": {"method_id": r2a["CUT_LBBD"], "configuration": {}}}), a2r, tag2r)
    )
    assert mapped_back["choice"]["method_id"] == "CUT_LBBD"


def test_tree_grpo_rewards_and_advantages():
    from scripts.build_tree_grpo_dataset import build_tree_dataset, compute_episode_reward

    # Verify certification reward shaping r_C
    assert compute_episode_reward({"accepted": True, "task": "C", "task_success": True, "turns": [1, 2]}, {}, True) == 100.0
    assert compute_episode_reward({"accepted": True, "task": "C", "task_success": False, "reason": "model_delivery", "turns": [1]}, {}, True) == -15.0
    assert compute_episode_reward({"accepted": True, "task": "C", "task_success": False, "reason": "deadline", "gap_check": {}, "turns": [1]}, {}, True) == -10.0

    # Verify 2-level Tree GRPO decouples Turn 0 from mid-run Turn 1
    root_eps = [
        {
            "episode_id": "e0", "condition_code": "OP-T1", "task": "F", "family": "batch", "budget_s": 60,
            "accepted": True, "task_success": True, "delivered_s": 30.0,
            "turns": [
                {"turn_idx": 0, "raw_action": "start", "prompt_token_ids": [1, 2], "completion_token_ids": [3, 4]},
                {"turn_idx": 1, "raw_action": "wait", "prompt_token_ids": [1, 2, 3], "completion_token_ids": [5]},
            ],
        },
        {
            "episode_id": "e1", "condition_code": "OP-T1", "task": "F", "family": "batch", "budget_s": 60,
            "accepted": True, "task_success": True, "delivered_s": 6.0,
            "turns": [{"turn_idx": 0, "raw_action": "start", "prompt_token_ids": [1, 2], "completion_token_ids": [6, 7]}],
        },
    ]
    branch_eps = [
        {
            "episode_id": "b0", "parent_episode_id": "e0", "branch_turn": 1,
            "condition_code": "OP-T1", "task": "F", "family": "batch", "budget_s": 60,
            "accepted": True, "task_success": True, "delivered_s": 12.0,
            "turns": [{"turn_idx": 1, "raw_action": "switch", "prompt_token_ids": [1, 2, 3], "completion_token_ids": [8, 9]}],
        }
    ]
    tree_samples, stats = build_tree_dataset(root_eps, branch_eps, {}, flat_all_turns=False)
    assert stats["root_groups_active"] == 1
    assert stats["branch_groups_active"] == 1
    by_id = {s["sample_id"]: s for s in tree_samples}
    assert by_id["b0:t1"]["advantage"] > 0.0
    assert by_id["e0:b1:parent"]["advantage"] < 0.0


def test_paired_bootstrap_and_sft_corpus_readable():
    from scripts.score_and_bootstrap import paired_bootstrap

    res = paired_bootstrap({"a": 80.0, "b": 70.0, "c": 90.0}, {"a": 60.0, "b": 70.0, "c": 50.0}, n_resamples=1000)
    assert res["delta"] == 20.0
    assert res["wlt"] == "2/0/1"

    sft_path = ROOT / "data/sft_trajectories/TRAJECTORIES_SFT.jsonl.gz"
    assert sft_path.is_file()
    with gzip.open(sft_path, "rt", encoding="utf-8") as f:
        first = json.loads(f.readline())
    assert first["schema"] == "orpick-agent-trajectory-v1"
    assert "steps" in first and len(first["steps"]) >= 1


def test_training_configs_readme_and_sft_balanced_selection():
    from scripts.train_sft import DEFAULT_LORA_TARGETS, select_sft_records

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "ORPick: Benchmarking LLM Agents for Real-Time Solver Control in Operations Research" in readme
    assert "Benchmarking and Post-Training" not in readme

    expected_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    assert DEFAULT_LORA_TARGETS == expected_targets

    for cfg_name in ("sft_qwen35_9b.json", "sft_llama8b.json"):
        cfg = json.loads((ROOT / "configs" / cfg_name).read_bytes())
        assert cfg["lora_targets"] == expected_targets
        assert cfg["max_length"] == 24576
        assert cfg["best_start_margin"] == 0.5
        assert cfg["max_per_condition"] == 8
        assert cfg["max_family_share"] == 0.22
        assert cfg["quality_recipe_select"] is True

    for cfg_name in ("tree_grpo_9b.json", "tree_grpo_llama8b.json"):
        cfg = json.loads((ROOT / "configs" / cfg_name).read_bytes())
        assert cfg["lora_targets"] == expected_targets
        assert cfg["max_length"] == 28672
        assert cfg["kl_beta"] == 0.06

    member = json.loads((ROOT / "data/eval_120/MEMBERSHIP.json").read_bytes())["rows"]
    sft_cfg = json.loads((ROOT / "configs/sft_qwen35_9b.json").read_bytes())
    samples, stats = select_sft_records(
        dataset_path=ROOT / sft_cfg["dataset"],
        official_codes={r["condition_code"] for r in member},
        official_mothers={r["mother_id"] for r in member},
        official_sources={r["source_sha256"] for r in member},
        config=sft_cfg,
        tokenizer=None,
    )
    assert len(samples) == stats["selected_turns"] > 0
    if stats["trajectories"] == 350:
        assert stats["raw_eligible_turns"] == 852
        assert stats["first_turn_masked_trajectories"] == 75
        assert stats["selected_turns"] == 639
        assert stats["unique_conditions"] == 126
        assert stats["by_task"] == {"F": 56, "Q": 475, "C": 108}
        assert stats["by_action"] == {"start": 207, "wait": 172, "submit": 167, "switch": 77, "read_data": 16}


def test_real_problem_card_and_solver_smoke():
    """Load an actual benchmark instance JSON, build its Problem Card, and run SCIP + verifier."""
    from orpick.agent.problem_card import make_problem_card
    from orpick.toolchains.inputs import prepare_instance
    from orpick.toolchains.registry import run as run_recipe

    eval_dir = ROOT / "data/eval_120"
    member = json.loads((eval_dir / "MEMBERSHIP.json").read_bytes())
    cands = [
        ((eval_dir / r["input_path"]).stat().st_size, r)
        for r in member["rows"]
        if (eval_dir / r["input_path"]).is_file() and "U01" in (r.get("applicable_recipe_ids") or [])
    ]
    cands.sort(key=lambda x: x[0])
    assert cands, "No SCIP-compatible benchmark instance present"
    sample_row = cands[0][1]
    raw_path = eval_dir / sample_row["input_path"]
    data = json.loads(raw_path.read_bytes())
    assert data["schema_version"] == "orpick-instance-v1"
    problem = prepare_instance(data)
    card = make_problem_card(
        data,
        problem,
        input_sha256=sample_row["input_sha256"],
        original_ir_sha256=sample_row["original_ir_sha256"],
    )
    assert card["instance_id"] == data["instance_id"]
    assert "instance_facts" in card
    outcome = run_recipe("U01", problem, time_s=5.0, seed=0)
    assert outcome is not None
    assert outcome.status in ("feasible", "optimal")
    assert outcome.errors == []
    assert isinstance(outcome.assignment, dict) and len(outcome.assignment) > 0
