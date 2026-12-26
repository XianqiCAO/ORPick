"""Whole-batch given-math admission. Pure audit; official entry is explicit.

The provisional helper alone never marks a comparison ready. Acceptance admits
complete evidence, including valid tool failures; it does not assert success.
"""
from collections import Counter
from pathlib import Path

from experiments.exp_frontier_compare import schema as S, worker as W, owned_call as O
from orpick.datasets.source_tasks.frontier_scale import comparison_adapter as A

VERSION="frontier-given-math-batch-acceptance-v1"
RECEIPT="frontier_acceptance.json"


def manifest(root):
    root=Path(root).resolve(); result={}
    for path in sorted(root.rglob("*")):
        S.require(not path.is_symlink(),"batch evidence symlink")
        if path.is_file() and path.relative_to(root).as_posix()!=RECEIPT:
            result[path.relative_to(root).as_posix()]=A.file_sha(path)
    return result


def _proof(root,plan,row,terminal,guard):
    proof=S.read(S.verify_artifact(terminal["native_proof"],parent=root))
    trace=S.verify_artifact(proof["trace"],parent=root)
    from experiments.exp_frontier_compare.nativeproof import scan_trace
    import gzip
    with gzip.open(trace,"rb") as stream: replay=scan_trace(stream,worker_pid=proof["worker_pid"],backend=row["backend_id"])
    S.require(all(proof[k]==v for k,v in replay.items()),"full lossless native trace replay differs from bounded projection")
    S.require(proof.get("schema")=="frontier-native-proof-v1" and proof["backend_id"]==row["backend_id"],"native proof backend/schema drift")
    S.require(type(proof["worker_pid"]) is int and (proof["worker_pid"]>0 or proof["level"]=="unknown" and proof["worker_pid"]==-1),"invalid worker PID proof")
    S.require(proof["parse_error_count"]==0 and not proof["event_counts"].get("observer_resolution_error"),"native trace parse/observer infrastructure gap")
    S.require(proof["foreign_native_event_count"]==0,"native event belongs to another process/call")
    numerical_phases={"highs_run_enter","highs_run_exit","callCbc_enter","callCbc_exit"}
    expected_phases={"highs":{"highs_run_enter","highs_run_exit"},"cbc":{"callCbc_enter","callCbc_exit"}}.get(row["backend_id"],set())
    S.require(not any(proof["event_counts"].get(k,0) for k in numerical_phases-expected_phases),"C observation belongs to another backend")
    if terminal["kind"]!="planned_na":
        S.require(proof["level"] in plan["protocol"]["native_proof_policy"]["allowed_levels"][row["backend_id"]],"native proof below frozen policy")
    S.require(proof["c_order_error_count"]==0,"native event clock/entry-exit order invalid")
    if proof["level"]=="c_layer_observed":
        S.require(proof["actual_native_execution_attested"] is True and type(proof["actual_c_layer_entry_count"]) is int and proof["actual_c_layer_entry_count"]>0,"C layer proof/count contradiction")
        enter,leave={"highs":("highs_run_enter","highs_run_exit"),"cbc":("callCbc_enter","callCbc_exit")}[row["backend_id"]]
        S.require(proof["actual_c_layer_entry_count"]==proof["event_counts"].get(enter,0) and proof["actual_c_layer_exit_count"]==proof["event_counts"].get(leave,0),"C count differs from full trace")
        if terminal["kind"]=="completed":S.require(proof["actual_c_layer_exit_count"]==proof["actual_c_layer_entry_count"] and proof["c_open_entry_depth"]==0,"completed native trace unbalanced")
    else:
        S.require(proof["actual_native_execution_attested"] is False and proof["actual_c_layer_entry_count"] is None and proof["actual_c_layer_exit_count"] is None,"inference cannot manufacture C counts")
    if terminal["python_entry"]:
        entry=S.read(S.verify_artifact(terminal["python_entry"],parent=root))
        S.require(entry["call_id"]==row["call_id"] and entry["pid"]==proof["worker_pid"] and entry["native_entry_claimed"] is False,"Python/native owner binding drift")
        mod,func=A._ENTRIES[row["backend_id"]]
        S.require(entry["backend_id"]==row["backend_id"] and entry["entry"]==A.__package__+"."+mod+"."+func and entry["code_sha256"]==row["code_pins"][A._PREFIX+mod+".py"],"owned Python entry/source binding drift")
    S.require(proof["python_owned_entry"]==bool(terminal["python_entry"]),"Python entry proof contradiction")
    S.require(not proof["owned_native_return_inference"] or proof["python_owned_entry"],"native return inference requires owned Python entry")
    if proof["level"]=="owned_native_return_inferred":S.require(proof["owned_native_return_inference"] is True,"missing native return inference")
    if proof["level"]=="python_entry_only":S.require(proof["python_owned_entry"] is True and proof["owned_native_return_inference"] is False,"Python-only proof upgraded")
    if proof["level"]=="unknown":S.require(proof["python_owned_entry"] is False and proof["owned_native_return_inference"] is False,"known evidence downgraded to unknown")
    return proof


def _completed(root,plan,row,plan_sha,terminal):
    raw=S.read(S.verify_artifact(terminal["result"],parent=root))
    S.require(raw["schema"]=="frontier-owned-result-v1" and raw["evaluation_mode"]==plan["protocol"]["evaluation_mode"],"result scope/schema drift")
    loaded=W.load_case(plan,row)
    S.require(loaded.status=="bound","source/profile/math replay not bound")
    case=loaded.case
    S.require(A.digest(vars(A.preflight(case,row["backend_id"])))==row["eligibility_sha256"] and row["eligibility"]["status"]=="applicable","completed preflight evidence drift")
    S.require(raw["binding"]==W.binding(plan_sha,row,case),"same-call model/profile/code binding drift")
    S.verify_artifact(raw["diagnostics"],parent=root)
    early=S.read(S.verify_artifact(raw["numerical_result"],parent=root))
    S.require(early["binding"]==raw["binding"] and early["vector"]==raw["vector"],"preverification numerical receipt/vector binding drift")
    values=O.read_vector(raw["vector"],parent=root)
    outcome=O.renormalize(case,row,early["native_outcome"]["receipt"],values,raw["entry_evidence"],execution_scope=plan["protocol"]["execution_scope"])
    S.require(A.digest(A._evidence_json({k:v for k,v in outcome.items() if k!="values"}))==A.digest(early["native_outcome"]),"native raw receipt normalization differs from cached status/candidate/objective")
    native_receipt=outcome["receipt"]
    inferred=(native_receipt.get("status") not in {"budget_exhausted_before_build","budget_exhausted_before_solve"}
              if row["backend_id"]=="highs" else native_receipt.get("termination")=="native_return")
    S.require(raw["entry_evidence"]["native_return_inferred"]==inferred,"owned native-return inference disagrees with same numerical receipt")
    numeric=A.NumericContract(**plan["protocol"]["numeric_contract"])
    replay=A._delivery(case,S.frozen_call(row),numeric,outcome,fixture=False,_preserve_ownership=True,
        _run_source_diagnostics=False,_diagnostic_reason="acceptance replays primary math only; original source diagnostics retained")
    keys=("ir_policy_verdict","native_source_objective_matches","numeric_policy_sha256","source_profile_sha256")
    S.require(A.digest({k:replay["verification"][k] for k in keys})==A.digest({k:raw["verification"][k] for k in keys}) and
              replay["delivery_status"]==raw["delivery_status"],"primary mathematical verdict replay differs")
    obs=replay["observation"]
    S.require(all(raw["observation"][k]==getattr(obs,k) for k in ("z","g","t")) and raw["observation"]["status"]==obs.status.value,"Observation.t/model objective/gap/status drift")
    S.require(A.digest({k:v for k,v in outcome.items() if k!="values"})==A.digest(raw["native_outcome"]),"postcheck normalized native metadata differs from original numerical replay")
    S.require(raw["actual_native_call_count"] is None and raw["actual_native_execution_attested"] is False,"worker result cannot self-attest C execution")
    O.assert_owned_case(case)


def _runtime(root,plan,row,terminal,guard,proof):
    if plan["protocol"]["execution_scope"] not in S.COMPANY_SCOPES:return
    protocol=plan["protocol"]
    S.verify_runtime_files(protocol)
    before=S.read(root/"private"/row["call_id"]/"RUNTIME_BEFORE.json")
    S.require(before["pid"]==proof["worker_pid"] and before["bridge_version"]==5 and before["runtime_contract_sha256"]==row["runtime_contract_sha256"],"worker runtime/owner identity drift")
    S.require(before["bridge_owner"]["sha256"]==protocol["runtime"]["bridge"]["sha256"] and before["bridge_owner"]["path"]==protocol["runtime"]["bridge"]["path"],"actual mapped bridge owner differs")
    S.verify_artifact(before["bridge_owner"]);S.verify_artifact(before["python_executable"])
    S.require(before["affinity"]==row["guard"]["affinity"] and all(before["kernel"][k]==protocol["container"][k] for k in ("cpu_cores","memory_bytes")),"observed worker container/affinity differs")
    launch=guard["launch"]
    S.require(launch["fresh_process"] is True and launch["launcher"]==protocol["runtime"]["launcher"] and launch["code_root"]==protocol["code_root"] and launch["requested_guard"]==row["guard"],"fresh authorized launcher/guard request evidence drift")
    cpu=guard["cpu_evidence"]
    S.require(cpu["requested_affinity"]==row["guard"]["affinity"] and cpu["samples"]>0 and not cpu["affinity_violations"],"missing guard CPU sampling or affinity violation")
    if terminal["kind"]=="completed":
        raw=S.read(S.verify_artifact(terminal["result"],parent=root));after=raw["runtime_after"]
        S.require(all(after[k]==before[k] for k in ("pid","affinity","bridge_version","bridge_owner","runtime_contract_sha256","python_executable")),"runtime changed during owned call")
        limits=lambda kernel:{k:v for k,v in kernel.items() if k!="cpu_usage_ns"}
        S.require(limits(after["kernel"])==limits(before["kernel"]),"kernel limits/membership changed during call")
        if "cpu_usage_ns" in before["kernel"] or "cpu_usage_ns" in after["kernel"]:
            S.require(type(before["kernel"].get("cpu_usage_ns")) is int and type(after["kernel"].get("cpu_usage_ns")) is int and
                after["kernel"]["cpu_usage_ns"]>=before["kernel"]["cpu_usage_ns"]>=0,"kernel CPU usage counter invalid")
        native=raw["entry_evidence"]
        before_paths={p["path"] for p in native["mapped_native_files_before_call"]}
        after_paths={p["path"] for p in after["mapped_native_files"]}
        S.require(native["principal_native_file"]["path"] in before_paths and before_paths<=after_paths,"mapped principal/native inventory missing or unloaded")
        for item in [native["principal_native_file"],*native["mapped_native_files_before_call"],*after["mapped_native_files"]]:
            S.verify_artifact(item);S.require(row["native_pins"].get(item["path"])==item["sha256"],"actual native DSO not in frozen inventory")
        for item in [*native["package_facts_before_call"]["code_files"],*after["package_facts"]["code_files"]]:
            S.verify_artifact(item);S.require(row["native_pins"].get(item["path"])==item["sha256"],"loaded solver package wrapper bytes not pinned")
        S.require(native["python_entry"] is True and native["native_return_inferred"]==proof["owned_native_return_inference"],"same-call native return metadata drift")


def audit_batch(batch):
    root=Path(batch).resolve(strict=True)
    report={"acceptance_version":VERSION,"accepted":False,"comparison_ready":False,"issues":[],"counts":{},"files_sha256":{},"data_version":None}
    try:
        plan,plan_sha=S.load_plan(root)
        before_manifest=manifest(root)
        completed=S.read(root/"COLLECTION_COMPLETED.json")
        S.require(completed["schema"]=="frontier-collection-completed-v1" and completed["plan_sha256"]==plan_sha,"collection completion drift")
        expected={r["call_id"]:r for r in plan["calls"]}
        paths=list((root/"terminals").glob("*.json"))
        S.require({p.stem for p in paths}==set(expected) and len(paths)==len(expected),"missing/extra terminal in full frozen denominator")
        for folder in ("private","collector"):
            directory=root/folder
            S.require(directory.is_dir() and {p.name for p in directory.iterdir()}==set(expected),"missing/extra private call evidence directories")
        S.require({p.stem for p in (root/"leases").glob("*.json")}==set(expected),"missing/extra call leases")
        S.require(completed["expected"]==completed["terminal"]==len(expected) and completed["terminals"]=={p.name:A.file_sha(p) for p in paths},"terminal completion seal differs")
        counts=Counter()
        for path in paths:
            terminal=S.read(path);row=expected[path.stem]
            S.require(terminal["schema"]==S.TERMINAL_SCHEMA and terminal["call_id"]==row["call_id"] and terminal["plan_sha256"]==plan_sha and terminal["call_sha256"]==A.digest(row),"terminal frozen identity drift")
            S.verify_artifact(terminal["lease"],parent=root)
            guard=S.read(S.verify_artifact(terminal["guard"],parent=root));proof=_proof(root,plan,row,terminal,guard)
            _runtime(root,plan,row,terminal,guard,proof)
            kind=terminal["kind"];counts[kind]+=1
            S.require(kind!="infrastructure_pending" and terminal["origin"]!="infrastructure","unresolved infrastructure/runtime NA must remain pending")
            if kind=="planned_na":
                S.require(row["eligibility"]["status"]=="not_applicable" and terminal["python_entry"] is None and terminal["result"] is None,"planned NA executed or hid runtime drift")
                S.require(guard["returncode"]==0 and guard["guard_reason"] is None and not guard.get("solve_clock"),"NA child did not complete cleanly before numerical phase")
                na=S.read(S.verify_artifact(terminal["planned_na"],parent=root))
                loaded=W.load_case(plan,row)
                S.require(loaded.status=="bound","NA source binding pending")
                eligibility=A.preflight(loaded.case,row["backend_id"])
                S.require(eligibility.status=="not_applicable" and eligibility.reason_code==row["eligibility"]["reason_code"]==na["reason_code"] and na["numerical_called"] is False,"NA independent preflight drift")
                S.require(A.digest(vars(eligibility))==row["eligibility_sha256"],"NA preflight frozen evidence drift")
                S.require(na["binding"]==W.binding(plan_sha,row,loaded.case) and proof["level"]=="unknown" and proof["python_owned_entry"] is False,"NA case binding/execution drift")
                S.require(not any(proof["event_counts"].get(k,0) for k in ("highs_run_enter","highs_run_exit","callCbc_enter","callCbc_exit")),"NA unexpectedly entered a native numerical backend")
            elif kind=="completed":
                S.require(row["eligibility"]["status"]=="applicable" and guard["returncode"]==0 and guard["guard_reason"] is None,"completed guard/applicability conflict")
                S.require(terminal["python_entry"] is not None and proof["python_owned_entry"] is True,"completed owned call lacks Python boundary evidence")
                S.require(not (root/"private"/row["call_id"]/"ERROR.json").exists(),"untriaged worker error alongside result")
                _completed(root,plan,row,plan_sha,terminal)
            else:
                from experiments.exp_frontier_compare.controller import terminal_kind
                S.require(kind in {"tool_timeout","tool_memory_limit","tool_crash"} and terminal_kind(row,None,guard,bool(terminal["python_entry"]))==kind,"unattributed failure is not a valid tool terminal")
                S.require(terminal["python_entry"] is not None,"failed call lacks owned numerical phase evidence")
                loaded=W.load_case(plan,row)
                S.require(loaded.status=="bound" and A.digest(vars(A.preflight(loaded.case,row["backend_id"])))==row["eligibility_sha256"],"failed numerical call model/preflight binding drift")
            if guard.get("cpu_evidence",{}).get("affinity_violations"):raise A.BindingError("guard CPU affinity violation")
        report["counts"]={"expected":len(expected),"terminal":len(paths),"kinds":dict(counts)}
        report["plan_sha256"]=plan_sha;report["files_sha256"]=manifest(root)
        S.require(report["files_sha256"]==before_manifest,"batch evidence mutated during acceptance replay")
        report["data_version"]=A.digest(report["files_sha256"])
        report["accepted"]=True
        report["execution_scope"]=plan["protocol"]["execution_scope"]
    except Exception as exc:
        report["issues"].append({"code":"frontier_batch_evidence_pending","exception_type":type(exc).__name__,"detail":str(exc)})
    return report


def accept_provisional(batch):
    """Review/debug audit only. Never emits the official receipt or ready flag."""
    result=audit_batch(batch);result["official_entry"]=False;result["comparison_ready"]=False
    return result


def _official_source(path):
    from . import acceptance
    import inspect
    expected=Path(acceptance.__file__).resolve()
    S.require(Path(path).resolve()==expected,"official acceptance entry source required")
    S.require(expected==Path(A.__file__).resolve().parents[4]/"orpick/evaluation/acceptance.py","official acceptance escaped owned code root")
    for name in ("accept_frontier_math_batch","require_frontier_math_accepted"):
        function=getattr(acceptance,name,None)
        S.require(inspect.isfunction(function) and inspect.getmodule(function) is acceptance and Path(function.__code__.co_filename).resolve()==expected,"owned official acceptance API not installed")
    return {"relative_path":"orpick/evaluation/acceptance.py","sha256":A.file_sha(expected),"bytes":expected.stat().st_size}


def _helper_source():
    path=Path(__file__).resolve()
    return {"relative_path":"orpick/evaluation/frontier_acceptance.py","sha256":A.file_sha(path),"bytes":path.stat().st_size}


def _accept_official(batch,*,official_source):
    result=audit_batch(batch)
    result["official_entry"]={"api":"orpick.evaluation.acceptance.accept_frontier_math_batch","source":_official_source(official_source)}
    result["helper_source"]=_helper_source()
    result["comparison_ready"]=result["accepted"] and result.get("execution_scope")=="company_cpu"
    S.write(Path(batch)/RECEIPT,result)
    return result


def _require_official(batch,*,official_source):
    root=Path(batch).resolve(strict=True);receipt=S.read(root/RECEIPT)
    S.require(receipt.get("acceptance_version")==VERSION and receipt.get("accepted") is True,"official frontier acceptance missing or rejected")
    S.require(receipt["official_entry"]=={"api":"orpick.evaluation.acceptance.accept_frontier_math_batch","source":_official_source(official_source)} and receipt["helper_source"]==_helper_source(),"official acceptance implementation/API drift")
    fresh=audit_batch(root)
    S.require(fresh["accepted"] and fresh["files_sha256"]==receipt["files_sha256"] and fresh["data_version"]==receipt["data_version"],"accepted whole-batch evidence changed")
    S.require(receipt["comparison_ready"]==(fresh.get("execution_scope")=="company_cpu"),"ready flag scope drift")
    expected={**fresh,"official_entry":receipt["official_entry"],"helper_source":receipt["helper_source"],
              "comparison_ready":fresh.get("execution_scope")=="company_cpu"}
    S.require(receipt==expected,"official receipt authoritative fields differ from fresh whole-batch audit")
    return receipt
