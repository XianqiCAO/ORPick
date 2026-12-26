"""Explicit optional runtimes: no substituting another solver on failure."""
from copy import deepcopy
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import time

from .core import NotApplicable, SB, complete, finish
from .parameters import setting
from .runtime import resolve_executable
from ..core.diagnostics import emit,native_log_paths
from .tasks import active,record_bound


def _external_process_birth(pid):
    """Best-effort Linux PID identity; no solver function is called."""
    try:
        if type(pid) is not int or pid <= 0:return None
        return Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[19]
    except (OSError,IndexError,ValueError):return None


def _publish_external_process_state(process, *, final_drain, birth=None, force=False):
    """Poll receipt only, distinct from an engine event or solution time."""
    try:
        from . import telemetry
        if not telemetry.enabled():return
        code=process.poll()
        sampled=time.monotonic()
        pid=getattr(process,'pid',None)
        telemetry.update(source='external process poll',force=force,
            external_engine_pid=pid,
            external_engine_birth=birth if birth is not None else _external_process_birth(pid),
            external_engine_alive_at_sample=code is None,
            external_engine_returncode=code,
            external_final_drain=bool(final_drain),
            external_process_poll_monotonic_s=sampled)
    except Exception:
        # A missing status observation must not change process waiting or the
        # legacy one-argument stdout callback's behavior.
        return


def _stream_wait(process, stdout, timeout_s, on_line):
    """Tail the local native output without consuming the final log reader."""
    end=time.monotonic()+max(.001,timeout_s)
    offset=0;pending=b''
    birth=None
    try:
        from . import telemetry
        if telemetry.enabled():birth=_external_process_birth(getattr(process,'pid',None))
    except Exception:pass
    last_process_observation=-math.inf
    def observe():
        nonlocal last_process_observation
        try:
            from . import telemetry
            if not telemetry.enabled():return
            now=time.monotonic()
            if now-last_process_observation < telemetry.sampling_interval_s():return
            _publish_external_process_state(process,final_drain=False,birth=birth,
                force=last_process_observation == -math.inf)
            last_process_observation=now
        except Exception:return
    def drain(final=False):
        nonlocal offset,pending
        # pread has its own offset; the native writer and final seek/read keep
        # their existing file position and complete output semantics.
        while True:
            chunk=os.pread(stdout.fileno(),65536,offset)
            if not chunk:break
            offset+=len(chunk);pending+=chunk
            while b'\n' in pending:
                line,pending=pending.split(b'\n',1)
                on_line(line.decode(errors='replace'))
            if len(pending)>16*1024*1024:
                from . import telemetry
                telemetry.update(source='native_stdout',monitoring_error='native_line_exceeds_16MiB')
                pending=b''
        if final and pending:
            on_line(pending.decode(errors='replace'));pending=b''
    while process.poll() is None:
        observe()
        drain()
        if time.monotonic()>=end:
            raise subprocess.TimeoutExpired(process.args,timeout_s)
        time.sleep(min(.03,max(.001,end-time.monotonic())))
    # A final stdout tail can still contain candidate/progress lines. Publish
    # the completed process state first, so their callback's "searching"
    # phase cannot be interpreted as evidence of a still-running CLI.
    _publish_external_process_state(process,final_drain=True,birth=birth,force=True)
    drain(final=True)
    return process.returncode


def _reported_number(text):
    text=text.strip().replace('%','')
    try:value=float(text)
    except (ValueError,TypeError):return None
    return value if math.isfinite(value) and abs(value)<1e19 else None


def _gcg_progress():
    """Displayed values are progress only, never registered proof evidence."""
    from . import telemetry
    header=[]
    def line(text):
        nonlocal header
        lower=text.lower()
        fields=[v.strip() for v in lower.split('|')]
        if 'dualbound' in fields and 'primalbound' in fields:
            header=fields;return
        metrics={'model_scope':'native_model','objective_units':'native_model',
                 'numeric_evidence':'displayed_report_only','live_solution_export':'terminal_only'}
        changed=False
        for label,key in [('primal bound','reported_objective'),('dual bound','reported_bound')]:
            match=re.search(label+r'\s*:\s*([^\s]+)',lower)
            if match:
                metrics[key]=_reported_number(match.group(1));changed=True
        if header and len(fields)==len(header):
            for label,key in [('primalbound','reported_objective'),('dualbound','reported_bound'),
                              ('gap','reported_gap_percent'),('node','nodes')]:
                if label in header:
                    value=_reported_number(fields[header.index(label)])
                    if value is not None:metrics[key]=value;changed=True
        if changed:telemetry.update('searching',source='GCG_native_display',**metrics)
    return line


def _native_crashed(code):
    faults={signal.SIGSEGV,signal.SIGABRT,signal.SIGFPE,signal.SIGILL,signal.SIGBUS}
    return code in {-s for s in faults}|{128+s for s in faults}


def minizinc_model(ir, *, max_integer=2**31-2):
    """Exact integer conversion with an INDEPENDENT conservative CP range gate."""
    from ..datasets.source_tasks.frontier_scale.cp_sat_backend import _linear_bridge
    _, plan, _ = _linear_bridge(ir)
    alias = {n: f"v{i}" for i, n in enumerate(plan.bounds)}
    if plan.empty_integer_domain:
        return 'constraint false;\nsolve satisfy;\n',list(alias),plan.summary()
    lines = []
    for name, (lb, ub) in plan.bounds.items():
        if max(abs(lb), abs(ub)) > max_integer:
            raise NotApplicable("MiniZinc backend domain exceeds independently checked signed-int32 range")
        lines.append(f"var {lb}..{ub}: {alias[name]};")

    def expression(coefficients, rhs=0):
        activity = sum(max(abs(c*plan.bounds[n][0]), abs(c*plan.bounds[n][1])) for n, c in coefficients.items())
        if max([abs(rhs), activity] + [abs(c) for c in coefficients.values()]) > max_integer:
            raise NotApplicable("MiniZinc backend coefficient/activity exceeds signed-int32 range")
        return " + ".join(f"({c})*{alias[n]}" for n, c in coefficients.items()) or "0"
    for r in plan.rows:
        relation = "=" if r["sense"] == "==" else r["sense"]
        lines.append(f"constraint {expression(r['coefficients'], r['rhs'])} {relation} {r['rhs']};")
    if plan.empty_integer_domain:
        lines.append("constraint false;")
    lines.append(f"solve {'minimize' if plan.sense == 'min' else 'maximize'} {expression(plan.objective)};")
    # Source names never appear in MiniZinc syntax; output is a fixed JSON array.
    lines.append('output ["@@[", ' + ', ",", '.join(f"show({a})" for a in alias.values()) + ', "]\\n"];')
    return "\n".join(lines)+"\n", list(alias), plan.summary()


def subprocess_run(args, deadline, *, cwd=None, graceful=False, on_stdout_line=None):
    """No shell, bounded execution, preserve stdout/stderr even after timeout."""
    from contextlib import ExitStack
    paths=native_log_paths()
    with ExitStack() as stack:
        stdout=stack.enter_context(paths[0].open('w+b') if paths else tempfile.TemporaryFile())
        stderr=stack.enter_context(paths[1].open('w+b') if paths else tempfile.TemporaryFile())
        process=subprocess.Popen(args,cwd=cwd,stdout=stdout,stderr=stderr,start_new_session=True)
        emit('native_process_start',native_pid=process.pid,graceful=graceful,
             stdout=paths[0].name if paths else None,stderr=paths[1].name if paths else None)
        timeout=False
        try:
            wait_s=max(.001,deadline.left*(.9 if graceful else 1))
            if on_stdout_line is None:
                process.wait(timeout=wait_s)
            else:
                _stream_wait(process,stdout,wait_s,on_stdout_line)
        except subprocess.TimeoutExpired:
            timeout=True
            if graceful:
                emit('native_interrupt_requested',native_pid=process.pid)
                try:os.killpg(process.pid,signal.SIGINT)
                except ProcessLookupError:pass
                try:process.wait(timeout=max(.001,deadline.recovery().left))
                except subprocess.TimeoutExpired:pass
            if process.poll() is None:
                emit('native_hard_stop',native_pid=process.pid)
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                process.wait(timeout=max(.001,deadline.hard_left))
        emit('native_process_end',native_pid=process.pid,returncode=process.returncode,timeout=timeout)
        if timeout and on_stdout_line is not None:
            _publish_external_process_state(process,final_drain=True,force=True)
        stdout.seek(0);stderr.seek(0)
        return process.returncode,stdout.read().decode(errors='replace'),stderr.read().decode(errors='replace'),timeout


def minizinc(problem, deadline, tool, *, executable=None, prepared_model=None):
    executable = executable or resolve_executable("minizinc")
    if not executable:
        raise NotApplicable("runtime_missing:minizinc")
    solver = "chuffed" if tool == "U12" else "gecode"
    if prepared_model is None:
        original=problem.ir
        if problem.family=='qsap':
            from .representations import qsap_ir
            original=qsap_ir(problem.data,quadratic=False)
        prepared_model=minizinc_model(original)
        reused=False
    else:reused=True
    source, names, conversion = prepared_model
    if active(deadline,'F'):
        # Generated model has exactly one solve item. Retain all constraints
        # and use satisfaction so every native first solution is terminal.
        source,count=re.subn(r'^solve (?:minimize|maximize) [^\n]*;$','solve satisfy;',source,flags=re.M)
        if count!=1:raise NotApplicable('Cannot bind first-satisfaction solve item')
    with tempfile.TemporaryDirectory(prefix="orpick-mzn-") as tmp:
        path = Path(tmp)/"model.mzn"
        path.write_text(source)
        # Reserve projection/recovery time for QSAP's alternative CP frontend.
        if problem.family=='qsap':
            subprocess_deadline=deadline.child(deadline.left*setting(deadline,'solve_fraction',.8))
        else:subprocess_deadline=deadline
        # The CLI must stop and flush its incumbent before its process guard.
        # Streaming incumbents also preserves evidence if the process times out.
        args = [executable, "--solver", solver, "--time-limit", str(max(1, int(.9*subprocess_deadline.left*1000))),
                "--intermediate-solutions", "--random-seed", str(deadline.seed), "--parallel", "8", str(path)]
        from . import telemetry
        if telemetry.enabled():
            last_candidate=[-math.inf]
            def candidate(line):
                match=re.fullmatch(r'@@(\[[^\n]+\])',line)
                if not match:return
                now=time.monotonic()
                if now-last_candidate[0]<telemetry.sampling_interval_s():return
                last_candidate[0]=now
                try:
                    vector=json.loads(match.group(1))
                    if len(vector)!=len(names) or any(type(v) is not int for v in vector):
                        raise ValueError('malformed_native_vector')
                    values=dict(zip(names,vector))
                    telemetry.update('searching',source='MiniZinc_intermediate_solution',
                        candidate_available=True,model_scope='native_model',candidate_verified=False)
                    if set(values)=={v['name'] for v in problem.ir['variables']}:
                        from .core import verify
                        verify(problem,values,deadline=deadline)
                    else:
                        telemetry.update(source='MiniZinc_intermediate_solution',
                            original_recovery='terminal_only')
                except Exception as exc:
                    telemetry.update(source='MiniZinc_intermediate_solution',
                        observation_error=type(exc).__name__)
            code,out,err,timeout=subprocess_run(args,subprocess_deadline,on_stdout_line=candidate)
        else:
            code, out, err, timeout = subprocess_run(args, subprocess_deadline)
    values = None
    for match in re.finditer(r"^@@(\[[^\n]+\])$", out, re.M):
        vector = json.loads(match.group(1))
        if len(vector) != len(names) or any(type(x) is not int for x in vector):
            raise ValueError("MiniZinc returned malformed original integer vector")
        values = dict(zip(names, vector))
    status = "optimal" if "==========" in out and code == 0 and not timeout else "timeout" if timeout else "unknown"
    if "=====UNSATISFIABLE=====" in out:
        status = "infeasible"
    if code not in (0, None):
        status = "timeout" if timeout and not _native_crashed(code) else "backend_error"
    if active(deadline,'F') and values is not None and status!='backend_error':status='feasible'
    if values is not None and problem.family=='qsap':
        from .representations import source_names
        mapping=source_names(problem)
        values=complete(problem,{mapping[n]:v for n,v in values.items() if n in mapping},deadline)
    return finish(tool, problem, deadline, values, status=status,
                  receipt={"backend": solver, "command": args, "returncode": code,
                           "model_preparation_reused": reused,
                           "stdout": out, "stderr": err, "exact_conversion": conversion,
                           "backend_range_limit": 2**31-2, "silent_fallback": False})


def gcg(problem, deadline, tool="U14", *, executable=None):
    executable = executable or resolve_executable("gcg")
    if not executable:
        raise NotApplicable("runtime_missing:gcg")
    normalized = SB.validate_ir(problem.ir)
    _linear_only(normalized)
    del normalized
    # Safe aliases survive MPS export and external solution import unchanged.
    ir = deepcopy(problem.ir)
    mapping = {v["name"]:f"v{i}" for i, v in enumerate(ir["variables"])}
    for v in ir["variables"]:
        v["name"] = v["source_name"] = mapping[v["name"]]
    for r in ir["constraints"]:
        r["expression"]["linear"] = {mapping[n]:c for n, c in r["expression"]["linear"].items()}
    ir["objective"]["expression"]["linear"] = {mapping[n]:c for n, c in ir["objective"]["expression"]["linear"].items()}
    with tempfile.TemporaryDirectory(prefix="orpick-gcg-") as tmp:
        root = Path(tmp)
        emit('gcg_export_start',variables=len(ir['variables']),rows=len(ir['constraints']))
        built = SB.build_model(ir)
        try:
            built.model.hideOutput()
            built.model.writeProblem(str(root/"model.mps"), verbose=False)
        finally:
            built.model.freeProb()
            del built,ir
        emit('gcg_export_end',export_model_released=True)
        if deadline.left<=0:
            return finish(tool,problem,deadline,status='timeout',receipt={'stopped_stage':'gcg_export'})
        native_limit=max(.001,deadline.left*.9)
        task_settings=['limits/solutions = 1'] if active(deadline,'F') else []
        (root/"settings.set").write_text("\n".join([
            f"limits/time = {native_limit}", f"detection/maxtime = {native_limit}",
            f"limits/memory = {deadline.memory_mb}",
            "misc/catchctrlc = TRUE",
            "parallel/maxnthreads = 8", "lp/threads = 1", f"limits/gap = {setting(deadline,'relative_gap',0)}",
            f"randomization/randomseedshift = {deadline.seed}"]+task_settings)+"\n")
        args = [executable, "-s", "settings.set", "-c", "read model.mps detect optimize write solution solution.sol quit"]
        emit('gcg_native_start',solve_limit_s=native_limit,detection_limit_s=native_limit)
        from . import telemetry
        if telemetry.enabled():
            telemetry.update('searching',source='GCG',live_solution_export='terminal_only',
                numeric_evidence='displayed_report_only')
            code,out,err,timeout=subprocess_run(args,deadline,cwd=tmp,graceful=True,on_stdout_line=_gcg_progress())
        else:
            code, out, err, timeout = subprocess_run(args, deadline, cwd=tmp,graceful=True)
        sol = (root/"solution.sol").read_text() if (root/"solution.sol").is_file() else ""
    values = None
    if "objective value:" in sol.lower():
        reverse = {v:k for k, v in mapping.items()}
        # SCIP solution files omit zero variables. Do not parse prose as values.
        values = {n:0.0 for n in mapping}
        for line in sol.splitlines():
            fields = line.split()
            if len(fields) >= 2 and fields[0] in reverse:
                values[reverse[fields[0]]] = float(fields[1])
    optimal = bool(re.search(r"problem is solved.*optimal solution found", out, re.I))
    crashed=_native_crashed(code)
    detected=re.search(r'Found (\d+) finished decompositions',out)
    chosen=re.search(r'Chosen structure has (\d+) blocks',out)
    applied=bool(re.search(r'A (Dantzig-Wolfe|Benders) reformulation is applied',out))
    global_bound=None
    if active(deadline,'C') and code==0 and not crashed:
        matches=re.findall(r'^\s*Dual Bound\s*:\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)',out,re.M)
        if matches:
            from decimal import Decimal
            text=matches[-1];shown=Decimal(text)
            # Text bounds have finite display precision. Round outwards so
            # printing cannot manufacture a smaller gap than the native one.
            unit=Decimal(10)**shown.as_tuple().exponent
            outward=shown-unit if problem.ir['objective']['sense']=='min' else shown+unit
            if abs(outward)<Decimal('1e19'):global_bound=float(outward)
        record_bound(problem,deadline,global_bound,scope='full_original',engine='GCG',origin='final original problem Dual Bound, outward text rounding')
    return finish(tool, problem, deadline, values, status="backend_error" if crashed else "timeout" if timeout else "optimal" if optimal and code == 0 else "backend_error" if code!=0 else "unknown",
                  bound=global_bound,
                  receipt={"returncode": code, "stdout": out, "stderr": err,
                           "decomposition_detection_requested": True,
                           "decomposition_success": True if applied else None,
                           "detected_decompositions":int(detected.group(1)) if detected else None,
                           "chosen_blocks":int(chosen.group(1)) if chosen else None,
                           "native_time_limit_s":native_limit,"detection_time_limit_s":native_limit,
                           "export_model_released":True,"graceful_cutoff_requested":timeout,
                           "reformulation_applied":applied,
                           "fallback_observation_requires_log_review": True, "silent_fallback": False})


def gurobi(problem, deadline, tool="U15"):
    try:
        import gurobipy as gp
    except ImportError as exc:
        raise NotApplicable("runtime_missing:gurobipy") from exc
    n = SB.validate_ir(problem.ir)
    _linear_only(n)
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()  # License failure remains an explicit backend error.
        with gp.Model(n["name"], env=env) as m:
            vv = {name:m.addVar(lb=-gp.GRB.INFINITY if v["lb"] is None else v["lb"],
                               ub=gp.GRB.INFINITY if v["ub"] is None else v["ub"],
                               vtype={"binary":gp.GRB.BINARY,"integer":gp.GRB.INTEGER,
                                      "continuous":gp.GRB.CONTINUOUS}[v["type"]], name=name)
                  for name, v in n["variables"].items()}
            def expr(e):
                return gp.LinExpr(list(e["linear"].values()), [vv[k] for k in e["linear"]])+e["constant"]
            for r in n["constraints"]:
                e = expr(r["expression"])
                m.addConstr(e <= r["rhs"] if r["sense"] == "<=" else e >= r["rhs"] if r["sense"] == ">=" else e == r["rhs"], name=r["name"])
            m.setObjective(expr(n["objective"]["expression"]), gp.GRB.MINIMIZE if n["objective"]["sense"] == "min" else gp.GRB.MAXIMIZE)
            settings = dict(Threads=1, TimeLimit=max(.001, deadline.left), MIPGap=setting(deadline,'relative_gap',0), Seed=deadline.seed,
                            SoftMemLimit=deadline.memory_mb/1024)
            for k, v in settings.items():
                m.setParam(k, v)
            if deadline.left <= 0:
                return finish(tool, problem, deadline, status="build_time_limit")
            m.setParam('TimeLimit',max(.001,deadline.left))
            m.optimize()
            values = {name:float(v.X) for name, v in vv.items()} if m.SolCount else None
            status = "optimal" if m.Status == gp.GRB.OPTIMAL else "infeasible" if m.Status == gp.GRB.INFEASIBLE else "unknown"
            bound = float(m.ObjBound) if math.isfinite(m.ObjBound) and abs(m.ObjBound) < gp.GRB.INFINITY else None
            return finish(tool, problem, deadline, values, status=status, bound=bound,
                          receipt={"version": gp.gurobi.version(), "native_parameters": {k:m.getParamInfo(k)[2] for k in settings},
                                   "native_status": m.Status, "silent_fallback": False})


def runtime_availability():
    """No solver or licensing request. A present module is not a license check."""
    out = {name:bool(importlib.util.find_spec(name)) for name in ("pyscipopt", "ortools", "highspy", "gurobipy")}
    out.update({name:resolve_executable(name) for name in ("minizinc", "gcg")})
    out["gurobi_license_verified"] = False
    return out


def _linear_only(normalized):
    expressions=[r['expression'] for r in normalized['constraints']]+[normalized['objective']['expression']]
    if (normalized['general_constraints'] or set(normalized['required_capabilities'])-{'linear'} or
            any(e.get('quadratic') or e.get('nonlinear') for e in expressions)):
        raise NotApplicable('external full-MILP adapter requires every original row/objective to be linear')
