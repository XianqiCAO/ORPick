"""Incumbent-only lazy separation through the bounded source AST interpreter.

This is a dedicated dynamic-model importer, not permission to drop callbacks
from an otherwise incomplete reference formulation.  A session binds the
source program, input, captured mathematical model and interpreted callback.
It supplies candidate values from SCIP, checks candidates without modifying
the model, and installs violated linear lazy rows during enforcement.

Only MIPSOL / cbGetSolution / cbLazy is supported here.  Fractional callbacks,
user cuts, pricing, lower-level optimization and arbitrary source execution
remain separate capabilities.  A matching API shape is not a semantic review
of a whole task.  Source decoding and independent business checks are required.
"""
from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
import math
import re
from typing import Mapping

from .ast_runtime import InterpretedFunction, Interpreter, SafeCallable, SafeObject


CALLBACK_VERSION = "frontier-incumbent-lazy-v1"
MIPSOL = 4
_SHA = re.compile(r"[0-9a-f]{64}\Z")


class CallbackError(ValueError):
    # A source try/except may handle its own ordinary numeric errors, but may
    # never hide a rejected mathematical capability or a broken callback binding.
    __frontier_fatal__ = True


class CallbackNotApplicable(CallbackError):
    pass


class CallbackExecutionError(CallbackError):
    """Any callback failure invalidates this dynamic solve, including its bound."""


def _digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise CallbackError(f"{label} must be a finite real number")
    return float(value)


def audit_callback_source(source, *, callback_name=None):
    """Inventory syntax only; a supported shape is not a task-fidelity claim."""
    tree = ast.parse(source)
    callback_apis = sorted({node.func.attr for node in ast.walk(tree)
                            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                            and node.func.attr.startswith("cb")})
    where_constants = sorted({node.attr for node in ast.walk(tree)
                              if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute)
                              and node.value.attr == "Callback"})
    model_names = {alias.asname or alias.name for node in ast.walk(tree)
                   if isinstance(node, ast.ImportFrom) and node.module == "gurobipy"
                   for alias in node.names if alias.name == "Model"}
    constructors = sum(isinstance(node, ast.Call) and (
        (isinstance(node.func, ast.Attribute) and node.func.attr == "Model") or
        (isinstance(node.func, ast.Name) and node.func.id in model_names)) for node in ast.walk(tree))
    optimizes = sum(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "optimize" for node in ast.walk(tree))
    reasons = []
    unknown_apis = set(callback_apis) - {"cbGetSolution", "cbLazy"}
    if unknown_apis:
        reasons.append("unsupported_callback_api:" + ",".join(sorted(unknown_apis)))
    unknown_where = set(where_constants) - {"MIPSOL"}
    if unknown_where:
        reasons.append("fractional_or_other_callback_phase:" + ",".join(sorted(unknown_where)))
    if "cbLazy" not in callback_apis or "cbGetSolution" not in callback_apis or "MIPSOL" not in where_constants:
        reasons.append("missing_incumbent_lazy_contract")
    if constructors != 1 or optimizes != 1:
        reasons.append("multiple_or_missing_model_solve_sites")
    if callback_name is not None:
        definitions = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                       and n.name == callback_name]
        if len(definitions) != 1 or isinstance(definitions[0], ast.AsyncFunctionDef):
            reasons.append("callback_definition_not_unique_sync_function")
        elif any(isinstance(target, ast.Attribute)
                 for node in ast.walk(definitions[0])
                 for target in (node.targets if isinstance(node, ast.Assign) else
                                [node.target] if isinstance(node, (ast.AnnAssign, ast.AugAssign)) else [])):
            reasons.append("callback_attribute_mutation_requires_review")
    return {"source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "callback_apis": callback_apis, "where_constants": where_constants,
            "model_constructor_sites": constructors, "optimize_sites": optimizes,
            "shape_supported": not reasons, "blocked_reasons": reasons,
            "scope": "AST API-shape screen only; not source-model completeness or lower-level semantic certification"}


def _context_value(value, model, seen=None):
    """Canonicalize only owned mathematical state, never arbitrary objects."""
    from .symbolic import Expr, Var
    seen = set() if seen is None else seen
    if value is None or type(value) in (bool, str): return [type(value).__name__, value]
    if type(value) is int: return ["int", value]
    if type(value) is float: return ["float", _finite(value, "callback field")]
    if isinstance(value, Var):
        if value.owner is not model: raise CallbackError("foreign variable in callback context")
        return ["variable", value.canonical_name]
    if isinstance(value, Expr):
        if value.owner not in (None, model): raise CallbackError("foreign expression in callback context")
        return ["expression", value.to_ir()]
    if isinstance(value, (dict, list, tuple, set, frozenset, range)):
        if id(value) in seen: raise CallbackNotApplicable("cyclic callback mathematical context")
        seen.add(id(value))
        try:
            if isinstance(value, dict):
                items = [[_context_value(k, model, seen), _context_value(v, model, seen)] for k, v in value.items()]
                items.sort(key=lambda x: json.dumps(x[0], sort_keys=True))
                return ["dict", items]
            items = [_context_value(v, model, seen) for v in value]
            if isinstance(value, (set, frozenset)): items.sort(key=lambda x: json.dumps(x, sort_keys=True))
            return [type(value).__name__, items]
        finally:
            seen.remove(id(value))
    # NumPy mathematical arrays are local numeric capabilities, never object
    # arrays / Python deserialization.  Canonical values bind shape and dtype.
    try:
        import numpy as np
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject: raise CallbackNotApplicable("object array in callback state")
            return ["ndarray", str(value.dtype), list(value.shape), _context_value(value.tolist(), model, seen)]
        if isinstance(value, np.generic): return _context_value(value.item(), model, seen)
    except ImportError:
        pass
    raise CallbackNotApplicable("unbound callback mathematical state type: " + type(value).__name__)


def _source_function_bindings(interpreter, callback, tree, model):
    """Bind the actual reachable source helpers, including injected overrides."""
    from .symbolic import GurobiAPI, _Constants
    definitions = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef): definitions.setdefault(node.name, []).append(node)
    pending, checked, identities, bindings, mathematics, capabilities = [callback], set(), {}, {}, {}, {}
    while pending:
        function = pending.pop()
        if id(function) in checked: continue
        checked.add(id(function))
        if function.name in identities and identities[function.name] is not function:
            raise CallbackNotApplicable("multiple closure instances of the same source helper require explicit workflow binding")
        identities[function.name] = function
        dumped = ast.dump(function.node, include_attributes=False)
        if not any(ast.dump(node, include_attributes=False) == dumped for node in definitions.get(function.name, [])):
            raise CallbackError("callback or source helper differs from bound source: " + function.name)
        bindings[function.name] = hashlib.sha256(dumped.encode()).hexdigest()
        mathematics[function.name + ":defaults"] = _digest(_context_value(
            [function.defaults, function.kw_defaults], model))
        parameters = {n.arg for n in function.node.args.posonlyargs + function.node.args.args + function.node.args.kwonlyargs}
        if function.node.args.vararg: parameters.add(function.node.args.vararg.arg)
        if function.node.args.kwarg: parameters.add(function.node.args.kwarg.arg)
        for name in {n.id for n in ast.walk(function.node) if isinstance(n, ast.Name)
                     and isinstance(n.ctx, ast.Load)} - parameters:
            try: actual = function.closure.get(name)
            except NameError: continue  # A function-local or candidate-local binding.
            if isinstance(actual, InterpretedFunction):
                if actual.interpreter is not interpreter:
                    raise CallbackError("callback helper belongs to a different interpreter")
                pending.append(actual)
            elif isinstance(actual, (SafeCallable, SafeObject, GurobiAPI, _Constants)) or isinstance(actual, type) and issubclass(actual, BaseException):
                capabilities[function.name + ":" + name] = actual
            elif actual is model:
                mathematics[function.name + ":" + name] = "captured_model"
            else:
                mathematics[function.name + ":" + name] = _digest(_context_value(actual, model))
        references = {n.id for n in ast.walk(function.node) if isinstance(n, ast.Name)
                      and isinstance(n.ctx, ast.Load) and n.id in definitions}
        locally_defined = {n.name for n in ast.walk(function.node) if isinstance(n, ast.FunctionDef) and n is not function.node}
        for name in references - locally_defined:
            try: actual = function.closure.get(name)
            except NameError: raise CallbackError("source helper unavailable in callback closure: " + name) from None
            if not isinstance(actual, InterpretedFunction) or actual.interpreter is not interpreter:
                raise CallbackError("callback source helper was externally overridden: " + name)
            pending.append(actual)
    return bindings, mathematics, capabilities


def _named_capability_paths(session, interpreter):
    """Stable allowlist paths distinguish sum/max even after source aliases."""
    paths = {}
    def visit(value, path, active):
        paths.setdefault(id(value), []).append(path)
        if id(value) in active: return
        if isinstance(value, SafeObject):
            for name, child in value._attributes.items(): visit(child, path + "." + name, active | {id(value)})
    for prefix, bindings in (("builtin", interpreter._initial_builtin_bindings),
                              ("factory", session._callback_factory_bindings),
                              ("import", session._callback_factory_imports)):
        for name, value in bindings.items(): visit(value, prefix + ":" + name, set())
    return {key: sorted(set(value)) for key, value in paths.items()}


def _bound_capability_paths(capabilities, paths):
    result = {}
    for name, value in capabilities.items():
        root = getattr(value, "_capability", value) if isinstance(value, SafeCallable) else value
        if id(root) not in paths:
            raise CallbackError("source callback capability is outside its named local allowlist: " + name)
        result[name] = paths[id(root)]
    return result


def _capture_binding(capture_session, *, _sealing=False):
    from .capture import CaptureSession
    from .symbolic import Model
    if not isinstance(capture_session, CaptureSession):
        raise CallbackError("callback session must originate from the owned source capturer")
    interpreter = capture_session.interpreter
    callback, model = capture_session.pending_callback, capture_session.pending_model
    if not isinstance(interpreter, Interpreter) or not isinstance(callback, InterpretedFunction) or not isinstance(model, Model):
        raise CallbackError("incomplete interpreted callback capture boundary")
    if callback.interpreter is not interpreter or len(capture_session.api.models) != 1 or capture_session.api.models[0] is not model:
        raise CallbackError("callback capture has a different interpreter or multiple models")
    raw = capture_session.source_bytes
    if not isinstance(raw, bytes): raise CallbackError("capturer source byte binding unavailable")
    source_sha = hashlib.sha256(raw).hexdigest()
    if source_sha != capture_session.source_sha: raise CallbackError("capturer source bytes changed")
    text = raw.decode("utf-8-sig")
    tree = ast.parse(text)
    if interpreter.module is None or ast.dump(interpreter.module, include_attributes=False) != ast.dump(tree, include_attributes=False):
        raise CallbackError("whole interpreted source module differs from bound program")
    source_audit = audit_callback_source(text, callback_name=callback.name)
    if not source_audit["shape_supported"]:
        raise CallbackNotApplicable("; ".join(source_audit["blocked_reasons"]))
    fields = model.callback_attributes()
    payload = capture_session.inputs[capture_session.input_path].encode()
    helpers, free_math, capabilities = _source_function_bindings(interpreter, callback, tree, model)
    capability_paths = _bound_capability_paths(capabilities, _named_capability_paths(capture_session, interpreter))
    if _sealing:
        capture_session._callback_capability_objects = capabilities
    else:
        previous = getattr(capture_session, "_callback_capability_objects", {})
        if set(previous) != set(capabilities) or any(previous[name] is not value for name, value in capabilities.items()):
            raise CallbackError("callback trusted capability binding changed")
    return {"source_sha256": source_sha, "instance_semantic_payload_sha256": _digest(json.loads(payload)),
            "instance_ordered_payload_sha256": hashlib.sha256(payload).hexdigest(),
            "module_ast_sha256": hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest(),
            "callback_name": callback.name, "source_helper_ast_sha256": helpers,
            "callback_free_mathematics_sha256": free_math,
            "trusted_capability_names": sorted(capabilities),
            "trusted_capability_paths": capability_paths,
            "model_ir_sha256": _digest(model.to_ir()),
            "callback_context_sha256": _digest(_context_value(fields, model))}


def seal_callback_capture(capture_session):
    """Seal at the capturer boundary before exposing mutable objects to callers."""
    if hasattr(capture_session, "callback_capture_binding"):
        raise CallbackError("callback capture can only be sealed once")
    result = _capture_binding(capture_session, _sealing=True)
    capture_session._callback_capture_seal_sha256 = _digest(result)
    capture_session.callback_capture_binding = json.loads(json.dumps(result))
    return json.loads(json.dumps(result))


def _native_status_code(status):
    # Retain a limit/interruption as such. A returned incumbent never changes
    # the native termination into an optimality certificate.
    if status == "optimal": return 2
    if status == "timelimit": return 9
    if status == "userinterrupt": return 11
    if status in {"nodelimit", "totalnodelimit", "stallnodelimit", "memlimit", "gaplimit",
                  "sollimit", "bestsollimit", "restartlimit", "primallimit", "duallimit"}: return 13
    raise CallbackError("unsupported native incumbent termination for source replay: " + str(status))


def _capability_identities(values):
    """Collect local allowlist identities, including nested namespaces."""
    pending, seen = list(values), set()
    while pending:
        value = pending.pop()
        if id(value) in seen: continue
        seen.add(id(value))
        if isinstance(value, SafeObject): pending.extend(value._attributes.values())
        # Interpreter imports may upgrade a locally owned safe callable to its
        # fatal wrapper. The underlying capability must still be sealed.
        if isinstance(value, SafeCallable) and hasattr(value, "_capability"):
            pending.append(value._capability)
    return frozenset(seen)


def seal_callback_capability_factory(session, capabilities):
    """Called only by make_capabilities before returning its owned allowlist."""
    from .capture import CaptureSession
    if not isinstance(session, CaptureSession) or hasattr(session, "_callback_factory_roots"):
        raise CallbackError("source capability factory can only be sealed once")
    session._callback_factory_roots = _capability_identities(
        [*capabilities.values(), *session.allowed_imports.values()])
    session._callback_factory_bindings = dict(capabilities)
    session._callback_factory_imports = dict(session.allowed_imports)


def seal_callback_replay_runtime(replay_session, replay_interpreter):
    """Seal the decoder's fresh local capabilities before loading source AST."""
    from .capture import CaptureSession
    if not isinstance(replay_session, CaptureSession) or not isinstance(replay_interpreter, Interpreter):
        raise CallbackError("decoder runtime must use the owned capturer and interpreter")
    if replay_interpreter.module is not None or hasattr(replay_session, "_callback_replay_roots"):
        raise CallbackError("decoder capabilities must be sealed once before source load")
    if set(replay_interpreter.allowed_imports) != set(replay_session.allowed_imports) or any(
            replay_interpreter.allowed_imports[name] is not value for name, value in replay_session.allowed_imports.items()):
        raise CallbackError("decoder imports differ from its local capability allowlist")
    factory = getattr(replay_session, "_callback_factory_roots", None)
    builtins = getattr(replay_interpreter, "_initial_builtin_objects", None)
    builtin_bindings = getattr(replay_interpreter, "_initial_builtin_bindings", None)
    if factory is None or builtins is None or builtin_bindings is None:
        raise CallbackError("decoder requires factory-sealed capabilities and original interpreter builtins")
    expected = {**builtin_bindings, **replay_session._callback_factory_bindings}
    if set(expected) != set(replay_interpreter.globals) or any(
            replay_interpreter.globals[name] is not value for name, value in expected.items()):
        raise CallbackError("decoder named capabilities changed before source replay seal")
    if set(replay_session.allowed_imports) != set(replay_session._callback_factory_imports) or any(
            replay_session.allowed_imports[name] is not value
            for name, value in replay_session._callback_factory_imports.items()):
        raise CallbackError("decoder named imports changed before source replay seal")
    permitted = factory | _capability_identities(builtins)
    actual = _capability_identities([*replay_interpreter.globals.values(), *replay_session.allowed_imports.values()])
    if not actual <= permitted:
        raise CallbackError("decoder capabilities changed before source replay seal")
    replay_session._callback_replay_roots = actual
    replay_session._callback_replay_named_paths = _named_capability_paths(replay_session, replay_interpreter)
    replay_session._callback_replay_interpreter = replay_interpreter


def validate_decoder_replay(captured, callback_session, replay_model, replay_callback,
                            replay_interpreter, *, replay_session, assignments, snapshot):
    """Validate a candidate-only original-program replay without mutating it.

    A fresh model reaches optimize before Model adds its callback runtime flag.
    Normalize only those two documented flags; every mathematical component,
    source helper, free closure value and original input must match the sealed
    dynamic capture. Native completion and its final lazy check are mandatory.
    """
    from .capture import CaptureResult, CaptureSession
    from .symbolic import Model
    if not isinstance(callback_session, ASTLazySession) or not isinstance(captured, CaptureResult):
        raise CallbackError("callback decoder requires an owned callback capture and session")
    callback_session.validate_for_ir(captured.model_ir)
    original = callback_session._capture_session
    if captured.complete or captured.session is not original or captured.model is not callback_session.symbolic_model:
        raise CallbackError("decoder callback session does not own this incomplete capture")
    if not callback_session.installed or callback_session._consumed_candidate is None:
        raise CallbackError("callback decoder requires a consumed native solve candidate")
    credential = callback_session._consumed_candidate
    if not credential["mandatory_source_lazy_check_passed"] or credential["canonical_assignment_sha256"] != _digest(
            {key: _finite(value, "decoder assignment") for key, value in assignments.items()}):
        raise CallbackError("decoder candidate differs from the native lazy-checked candidate")
    if not isinstance(snapshot, Mapping) or Model._status_code(snapshot.get("status")) != credential["snapshot"]["status_code"]:
        raise CallbackError("decoder status differs from the actual native termination")
    expected_snapshot = credential["snapshot"]
    if snapshot.get("values") is not None and _digest({key: _finite(value, "snapshot assignment")
            for key, value in snapshot["values"].items()}) != credential["canonical_assignment_sha256"]:
        raise CallbackError("decoder snapshot contains a different candidate vector")
    for key in ("objective", "reported_objective", "bound", "gap", "runtime", "node_count"):
        if snapshot.get(key) is not None and snapshot[key] != expected_snapshot.get(key):
            raise CallbackError("decoder snapshot metadata differs from native completion: " + key)
    if snapshot.get("duals") or snapshot.get("reduced_costs"):
        raise CallbackNotApplicable("callback candidate replay does not certify duals or reduced costs")
    if not isinstance(replay_session, CaptureSession) or not isinstance(replay_model, Model) or not isinstance(replay_interpreter, Interpreter):
        raise CallbackError("decoder replay must use the owned mathematical runtime")
    if (replay_session is original or replay_session.interpreter is not replay_interpreter
            or getattr(replay_session, "_callback_replay_interpreter", None) is not replay_interpreter
            or len(replay_session.api.models) != 1 or replay_session.api.models[0] is not replay_model):
        raise CallbackError("decoder model/interpreter differs from its sealed fresh runtime")
    if not isinstance(replay_callback, InterpretedFunction) or replay_callback.interpreter is not replay_interpreter:
        raise CallbackError("decoder callback is not a fresh source AST closure")
    if (getattr(replay_session, "source_bytes", None) != original.source_bytes
            or getattr(replay_session, "source_sha", None) != original.source_sha
            or getattr(replay_session, "source_text", None) != original.source_text
            or replay_session.input_path != original.input_path or replay_session.output_path != original.output_path
            or replay_session.inputs[replay_session.input_path] != original.inputs[original.input_path]):
        raise CallbackError("decoder source or instance differs from original callback capture")
    tree = ast.parse(original.source_text)
    if (replay_interpreter.module is None or replay_interpreter.injected_function_overrides
            or ast.dump(replay_interpreter.module, include_attributes=False) != ast.dump(tree, include_attributes=False)):
        raise CallbackError("decoder whole source module differs from original program")
    helpers, free_math, capabilities = _source_function_bindings(replay_interpreter, replay_callback, tree, replay_model)
    binding = callback_session.capture_binding
    if (replay_callback.name != binding["callback_name"] or helpers != binding["source_helper_ast_sha256"]
            or free_math != binding["callback_free_mathematics_sha256"]
            or sorted(capabilities) != binding["trusted_capability_names"]):
        raise CallbackError("decoder callback helpers or mathematical closure differ from sealed source")
    roots = replay_session._callback_replay_roots
    for capability in capabilities.values():
        if id(capability) not in roots and id(getattr(capability, "_capability", None)) not in roots:
            raise CallbackError("decoder callback capability was not in the sealed local allowlist")
    if _bound_capability_paths(capabilities, replay_session._callback_replay_named_paths) != binding["trusted_capability_paths"]:
        raise CallbackError("decoder callback named capability changed from the original source binding")
    if _digest(_context_value(replay_model.callback_attributes(), replay_model)) != binding["callback_context_sha256"]:
        raise CallbackError("decoder callback mathematical fields differ from original capture")
    ir = replay_model.to_ir()
    original_ir = callback_session.bound_ir
    expected_capabilities = [value for value in original_ir["required_capabilities"] if value != "callback"]
    if ir.get("required_capabilities") != expected_capabilities or ir.get("construction_complete") is not True:
        raise CallbackError("decoder callback runtime flags differ from the single-solve boundary")
    normalized = {**ir, "required_capabilities": list(original_ir["required_capabilities"]), "construction_complete": False}
    if _digest(normalized) != callback_session.model_ir_sha256:
        raise CallbackError("decoder model mathematics differ from the sealed dynamic formulation")
    callback_session.validate_for_ir(captured.model_ir)
    return normalized


class LazyCallbackContext:
    """An ephemeral source-visible candidate capability, never a native model."""

    def __init__(self, symbolic_model, values, *, fields=None, max_container=2_000_000,
                 max_lazy_rows=100_000):
        from .symbolic import Model
        if not isinstance(symbolic_model, Model):
            raise CallbackError("callback candidate requires the captured symbolic model")
        if type(max_container) is not int or max_container < 1 or type(max_lazy_rows) is not int or max_lazy_rows < 1:
            raise CallbackError("callback construction guards must be positive integers")
        expected = {variable.canonical_name for variable in symbolic_model.variables}
        if not isinstance(values, Mapping) or set(values) != expected:
            raise CallbackError("candidate must provide all and only captured variables")
        self._symbolic_model = symbolic_model
        self._values = {name: _finite(value, "candidate") for name, value in values.items()}
        self._fields = dict(fields or {})
        if any(not isinstance(name, str) or name.startswith("__") or name in {"cbGetSolution", "cbLazy"}
               for name in self._fields):
            raise CallbackError("invalid or reserved source callback field")
        self._max_container, self._max_lazy_rows = max_container, max_lazy_rows
        self.rows = []

    def cbGetSolution(self, variables):
        from .symbolic import Var
        if isinstance(variables, Var):
            if variables.owner is not self._symbolic_model or variables.canonical_name not in self._values:
                raise CallbackError("callback variable belongs to a different model")
            return self._values[variables.canonical_name]
        if isinstance(variables, dict):
            if len(variables) > self._max_container:
                raise CallbackError("callback value container guard exceeded")
            return {key: self.cbGetSolution(value) for key, value in variables.items()}
        if isinstance(variables, (list, tuple)):
            if len(variables) > self._max_container:
                raise CallbackError("callback value container guard exceeded")
            result = [self.cbGetSolution(value) for value in variables]
            return tuple(result) if isinstance(variables, tuple) else result
        raise CallbackNotApplicable("cbGetSolution accepts captured variables and explicit variable containers only")

    def cbLazy(self, constraint):
        from .symbolic import Expr, TempConstr
        if len(self.rows) >= self._max_lazy_rows:
            raise CallbackError("callback lazy-row guard exceeded")
        if not isinstance(constraint, TempConstr) or not isinstance(constraint.expression, Expr):
            raise CallbackNotApplicable("cbLazy requires an explicit linear symbolic comparison")
        if constraint.expression.owner not in (None, self._symbolic_model) or constraint.expression.quadratic:
            raise CallbackNotApplicable("cbLazy cannot import a foreign or quadratic row")
        if not set(constraint.expression.linear) <= set(self._values):
            raise CallbackError("unknown variable in callback lazy row")
        self.rows.append({"expression": constraint.expression.to_ir(), "sense": constraint.sense, "rhs": 0.0})

    def __safe_getattr__(self, name):
        if name in {"cbGetSolution", "cbLazy"}:
            return SafeCallable(getattr(self, name), name=name)
        if name.startswith("__") or name not in self._fields:
            raise CallbackNotApplicable(f"source callback attribute unavailable: {name}")
        return self._fields[name]

    __frontier_safe_getattr__ = __safe_getattr__


class ASTLazySession:
    """Source-bound dynamic constraint session; all source calls stay in AST."""

    def __init__(self, interpreter, callback, symbolic_model, *, source,
                 source_sha256, instance_sha256, context_fields=None, _capture_session=None,
                 max_lazy_rows_per_call=100_000, max_added_rows=1_000_000,
                 max_duplicate_recovery_rounds=3):
        from .symbolic import Model
        if not isinstance(interpreter, Interpreter) or not isinstance(callback, InterpretedFunction):
            raise CallbackError("production callbacks must be interpreted source functions")
        if callback.interpreter is not interpreter or not isinstance(symbolic_model, Model):
            raise CallbackError("callback/interpreter/captured model mismatch")
        if _capture_session is None:
            raise CallbackError("production callback binding requires ASTLazySession.from_capture(result)")
        sealed = getattr(_capture_session, "callback_capture_binding", None)
        seal_sha = getattr(_capture_session, "_callback_capture_seal_sha256", None)
        if not sealed or _digest(sealed) != seal_sha or _digest(_capture_binding(_capture_session)) != seal_sha:
            raise CallbackError("callback capture changed after its sealed boundary")
        if (interpreter is not _capture_session.interpreter or callback is not _capture_session.pending_callback
                or symbolic_model is not _capture_session.pending_model):
            raise CallbackError("callback/interpreter/model is not the sealed capture")
        if not isinstance(source_sha256, str) or not isinstance(instance_sha256, str) or not _SHA.fullmatch(source_sha256) or not _SHA.fullmatch(instance_sha256):
            raise CallbackError("source and instance SHA256 bindings are required")
        raw = source if isinstance(source, bytes) else source.encode()
        if hashlib.sha256(raw).hexdigest() != source_sha256 or source_sha256 != sealed["source_sha256"]:
            raise CallbackError("callback source program hash mismatch")
        source = raw.decode("utf-8-sig")
        if instance_sha256 != sealed["instance_semantic_payload_sha256"]:
            raise CallbackError("callback instance payload differs from captured input")
        self.audit = audit_callback_source(source, callback_name=callback.name)
        if not self.audit["shape_supported"]:
            raise CallbackNotApplicable("; ".join(self.audit["blocked_reasons"]))
        if type(max_added_rows) is not int or max_added_rows < 1:
            raise CallbackError("added-row construction guard must be positive")
        if type(max_duplicate_recovery_rounds) is not int or max_duplicate_recovery_rounds < 1:
            raise CallbackError("duplicate-row recovery guard must be positive")
        self.interpreter, self.callback, self.symbolic_model = interpreter, callback, symbolic_model
        self._capture_session = _capture_session
        self.capture_binding = json.loads(json.dumps(sealed))
        self._capture_binding_sha256 = seal_sha
        self.source_sha256, self.instance_sha256 = source_sha256, instance_sha256
        self.callback_ast_sha256 = hashlib.sha256(ast.dump(callback.node, include_attributes=False).encode()).hexdigest()
        definition = next(node for node in ast.walk(ast.parse(source))
                          if isinstance(node, ast.FunctionDef) and node.name == callback.name)
        if ast.dump(definition, include_attributes=False) != ast.dump(callback.node, include_attributes=False):
            raise CallbackError("interpreted callback differs from its hash-bound source definition")
        self.bound_ir = symbolic_model.to_ir()
        self.model_ir_sha256 = _digest(self.bound_ir)
        if "callback" not in self.bound_ir.get("required_capabilities", []):
            raise CallbackError("captured model must explicitly retain its callback requirement")
        actual_fields = symbolic_model.callback_attributes()
        if context_fields is not None and _digest(_context_value(context_fields, symbolic_model)) != sealed["callback_context_sha256"]:
            raise CallbackError("callback fields cannot override captured mathematical state")
        context_fields = actual_fields
        self.context_fields = dict(context_fields)
        self.max_lazy_rows_per_call, self.max_added_rows = max_lazy_rows_per_call, max_added_rows
        self.calls = Counter()
        self.error = None
        self.added_fingerprints = set()
        self._installed_lazy_rows = {}
        self._seen_lazy_rows = {}
        self._duplicate_recovery_states = set()
        self._duplicate_recovery_rounds = Counter()
        self.max_duplicate_recovery_rounds = max_duplicate_recovery_rounds
        self.lazy_diagnostics = []
        self.installed = False
        self._native = None
        self._variables = None
        self._consumed_candidate = None

    @classmethod
    def from_capture(cls, result, **guards):
        """Consume an exact pending single-model callback capture, never a fixture closure."""
        from .capture import CaptureResult
        if not isinstance(result, CaptureResult) or result.complete or result.session is None:
            raise CallbackError("expected an incomplete owned callback CaptureResult")
        session = result.session
        binding = getattr(session, "callback_capture_binding", None)
        if not binding or result.model is not session.pending_model:
            raise CallbackError("capturer must seal its callback boundary before native binding")
        if result.provenance.get("source_code_sha256") != binding["source_sha256"] or result.provenance.get("instance_semantic_payload_sha256") != binding["instance_semantic_payload_sha256"]:
            raise CallbackError("capture provenance differs from callback source/input binding")
        if result.provenance.get("instance_ordered_payload_sha256") != binding["instance_ordered_payload_sha256"]:
            raise CallbackError("capture ordered-input provenance differs from callback binding")
        return cls(session.interpreter, session.pending_callback, session.pending_model,
                   source=session.source_bytes, source_sha256=binding["source_sha256"],
                   instance_sha256=binding["instance_semantic_payload_sha256"], _capture_session=session, **guards)

    def validate_for_ir(self, ir):
        self.raise_if_failed()
        if (_digest(_capture_binding(self._capture_session)) != self._capture_binding_sha256
                or _digest(self.capture_binding) != self._capture_binding_sha256
                or _digest(self._capture_session.callback_capture_binding) != self._capture_binding_sha256):
            raise CallbackError("captured callback helper, input or mathematical state changed")
        if _digest(_context_value(self.context_fields, self.symbolic_model)) != self.capture_binding["callback_context_sha256"]:
            raise CallbackError("bound callback context fields changed")
        if _digest(ir) != self.model_ir_sha256 or _digest(self.symbolic_model.to_ir()) != self.model_ir_sha256:
            raise CallbackError("lazy callback closure is not bound to this exact unchanged IR")
        return {"callback_version": CALLBACK_VERSION, "callback_name": self.callback.name,
                "callback_ast_sha256": self.callback_ast_sha256, "source_sha256": self.source_sha256,
                "instance_sha256": self.instance_sha256, "model_ir_sha256": self.model_ir_sha256,
                "supported_phase": "incumbent_only", "source_calls_interpreted": True,
                "source_business_verification_still_required": True}

    def separate(self, values):
        """Return actual source-generated rows for a candidate, without native IO."""
        self.raise_if_failed()
        self.validate_for_ir(self.bound_ir)
        context = LazyCallbackContext(self.symbolic_model, values, fields=self.context_fields,
                                      max_lazy_rows=self.max_lazy_rows_per_call)
        self.interpreter.invoke(self.callback, context, MIPSOL)
        self.validate_for_ir(self.bound_ir)
        self.calls["source_callback_invocations"] += 1
        self.calls["source_lazy_rows_emitted"] += len(context.rows)
        return context.rows

    def raise_if_failed(self):
        if self.error is not None:
            raise CallbackExecutionError("source lazy callback failed: " + self.error["message"])

    def receipt(self):
        # Failure evidence must remain exportable after the mandatory result
        # gate has rejected the solve.  Do not call raise_if_failed here.
        return {"callback_version": CALLBACK_VERSION, "callback_name": self.callback.name,
                "callback_ast_sha256": self.callback_ast_sha256, "source_sha256": self.source_sha256,
                "instance_sha256": self.instance_sha256, "model_ir_sha256": self.model_ir_sha256,
                "capture_binding": json.loads(json.dumps(self.capture_binding)),
                "supported_phase": "incumbent_only", "source_calls_interpreted": True,
                "source_business_verification_still_required": True, "installed": self.installed,
                "calls": dict(self.calls), "native_rows_added": len(self.added_fingerprints),
                "lazy_lifecycle": {"new_constraints_initial": True,
                    "source_rows_seen": len(self._seen_lazy_rows),
                    "pending_native_rows": len(set(self._seen_lazy_rows) - self.added_fingerprints),
                    "duplicate_recovery": "actual forced LP row; never duplicate global constraint",
                    "max_recovery_rounds_per_row_node_candidate": self.max_duplicate_recovery_rounds,
                    "max_recovery_rows": self.max_added_rows,
                    "recent_diagnostics": json.loads(json.dumps(self.lazy_diagnostics))},
                "failure": self.error, "requires_postsolve_failure_gate": True,
                "native_solve_consumed": self._consumed_candidate is not None,
                "consumed_candidate": None if self._consumed_candidate is None else json.loads(json.dumps(self._consumed_candidate)),
                "scope": "Dynamic source lazy-row separation; independent source output validation remains required"}

    def consume_native_candidate(self, built, solution, assignments, *, raw_status, snapshot_metadata=None):
        """Bind a returned native incumbent only after its actual lazy check.

        Called by the owned backend after Optimize and complete extraction. A
        merely installed handler, manually separated vector or partial model is
        insufficient. The final check uses the same native solution and SCIP
        feasibility tolerances as the installed handler; it never adds a row.
        """
        self.validate_for_ir(self.bound_ir)
        if self._consumed_candidate is not None:
            raise CallbackError("native callback candidate can only be consumed once")
        if not self.installed or built.model is not self._native or built.variables is not self._variables:
            raise CallbackError("native completion belongs to a different installed callback model")
        if solution is None or self._native.getStage() != 10:
            raise CallbackError("callback decoder requires a returned native solve and actual solution")
        if str(self._native.getStatus()) != raw_status:
            raise CallbackError("native completion status differs from actual solve")
        status = _native_status_code(raw_status)
        # getBestSol creates a fresh Python wrapper in PySCIPOpt, so identity
        # comparison with a caller's wrapper is not meaningful. Re-read the
        # actual current best solution ourselves and bind its original vector.
        solution = self._native.getBestSol()
        if solution is None: raise CallbackError("native completion has no actual best solution")
        actual = self.handler._values(solution)
        if not isinstance(assignments, Mapping) or _digest(actual) != _digest({k: _finite(v, "assignment") for k, v in assignments.items()}):
            raise CallbackError("native completion assignments differ from the actual solution")
        try:
            checked = self.handler.conscheck([], solution, True, True, False, True)
            self.raise_if_failed()
            if checked != {"result": self.handler._frontier_result_codes.FEASIBLE}:
                raise CallbackExecutionError("returned native incumbent fails mandatory source lazy constraints")
            self.validate_for_ir(self.bound_ir)
        except BaseException as error:
            if self.error is None: self._failed(error, "postsolve_candidate_check")
            raise
        from .scip_backend import evaluate_expression, _native_scalar, _native_node_count
        metadata = dict(snapshot_metadata or {})
        expected = {"status_code": status,
                    "objective": evaluate_expression(self.bound_ir["objective"]["expression"], actual)}
        queries = {"reported_objective": _native_scalar(self._native, "getSolObjVal", solution),
                   "reported_bound": _native_scalar(self._native, "getDualbound"),
                   "reported_gap": _native_scalar(self._native, "getGap"),
                   "scip_solve_clock_s": _native_scalar(self._native, "getSolvingTime"),
                   "node_count": _native_node_count(self._native)}
        for target, source in (("reported_objective", "reported_objective"), ("bound", "reported_bound"),
                               ("gap", "reported_gap"), ("runtime", "scip_solve_clock_s"), ("node_count", "node_count")):
            value = queries[source]["value"]
            if metadata.get(source) is not None and metadata[source] != value:
                raise CallbackError("native completion metadata differs from actual native query: " + source)
            if value is not None:
                if target == "node_count":
                    if type(value) is not int or value < 0: raise CallbackError("native node count must be a nonnegative integer")
                    expected[target] = value
                else: expected[target] = _finite(value, "native snapshot " + target)
        compat_reason, configured_gap = None, None
        if raw_status == "gaplimit":
            try: configured_gap = _finite(self._native.getParam("limits/gap"), "configured relative gap")
            except Exception: pass
            if configured_gap is not None and 0 <= configured_gap < 1 and expected.get("gap") is not None and 0 <= expected["gap"] <= configured_gap:
                expected["status_code"], compat_reason = 2, "configured_gap_reached"
        self.calls["postsolve_candidate_checks"] += 1
        self._consumed_candidate = {"canonical_assignment_sha256": _digest(actual),
                                    "raw_status": raw_status, "snapshot": expected,
                                    "source_compat_reason": compat_reason,
                                    "configured_relative_gap": configured_gap,
                                    "native_queries": queries,
                                    "native_solver_reported_optimal": raw_status == "optimal",
                                    "independent_optimality_verified": False,
                                    "mandatory_source_lazy_check_passed": True,
                                    "native_stage": 10, "model_ir_sha256": self.model_ir_sha256}
        return json.loads(json.dumps(self._consumed_candidate))

    def _failed(self, exc, phase):
        if self.error is None:
            self.error = {"phase": phase, "type": type(exc).__name__, "message": str(exc)}
            if self.lazy_diagnostics:
                self.error["last_lazy_diagnostic"] = json.loads(json.dumps(self.lazy_diagnostics[-1]))
        self.calls["callback_failures"] += 1
        try:
            self._native.interruptSolve()
        except Exception:
            # The caller must still run raise_if_failed before exporting any result.
            self.calls["native_interrupt_failed"] += 1

    def install_on(self, built, *, conshdlr_base=None, result_codes=None):
        """Install before optimize; callers must check raise_if_failed afterwards."""
        if self.installed:
            raise CallbackError("a callback session cannot be installed twice")
        self.validate_for_ir(self.bound_ir)
        if built.metadata.get("ir_sha256") != self.model_ir_sha256:
            raise CallbackError("native model provenance differs from callback IR binding")
        expected = {v["name"] for v in self.bound_ir["variables"]}
        if set(built.variables) != expected:
            raise CallbackError("native variable mapping differs from callback model")
        self._native, self._variables = built.model, built.variables
        handler = make_constraint_handler(self, conshdlr_base=conshdlr_base, result_codes=result_codes)
        self._native.includeConshdlr(handler, "frontier_lazy", "Source-bound incumbent lazy separator",
                                    enfopriority=-10, chckpriority=-10, sepafreq=-1, propfreq=-1,
                                    eagerfreq=1, needscons=True)
        constraint = self._native.createCons(handler, "frontier_source_lazy", initial=False,
                                             separate=False, enforce=True, check=True, propagate=False,
                                             local=False, modifiable=False, dynamic=False, removable=False)
        self._native.addPyCons(constraint)
        self.installed = True
        self.handler = handler
        return self.receipt()


def _row_value(row, values):
    from .scip_backend import evaluate_expression
    return evaluate_expression(row["expression"], values)


def make_constraint_handler(session, *, conshdlr_base=None, result_codes=None):
    """Create a real handler or a puremock-compatible equivalent for tests."""
    if conshdlr_base is None or result_codes is None:
        from pyscipopt import Conshdlr, SCIP_RESULT
        conshdlr_base = conshdlr_base or Conshdlr
        result_codes = result_codes or SCIP_RESULT

    class SourceLazyHandler(conshdlr_base):
        _frontier_result_codes = result_codes
        def _values(self, solution):
            native = session._native
            return {name: _finite(native.getSolVal(solution, variable), "native candidate")
                    for name, variable in session._variables.items()}

        def _integral(self, values):
            native = session._native
            return all(record["type"] == "continuous" or native.isFeasIntegral(values[record["name"]])
                       for record in session.bound_ir["variables"])

        def _violated(self, row, values):
            native, value, rhs = session._native, _row_value(row, values), row["rhs"]
            if row["sense"] == "<=": return not native.isFeasLE(value, rhs)
            if row["sense"] == ">=": return not native.isFeasGE(value, rhs)
            return not native.isFeasEQ(value, rhs)

        def _violated_lazy_rows(self, values):
            # Gurobi cbLazy declares a global mathematical row, including when
            # encountered while checking a heuristic. CONSCHECK must not mutate
            # native SCIP constraints, but its source rows remain mandatory for
            # every later candidate even if a traversal does not re-emit them.
            for row in session.separate(values):
                fingerprint = _digest(row)
                if fingerprint not in session._seen_lazy_rows:
                    if len(session._seen_lazy_rows) >= session.max_added_rows:
                        raise CallbackError("source lazy-row mathematical cache guard exceeded")
                    session._seen_lazy_rows[fingerprint] = json.loads(json.dumps(row))
            return {fingerprint: row for fingerprint, row in session._seen_lazy_rows.items()
                    if self._violated(row, values)}

        def _progress(self):
            native = session._native
            node = native.getCurrentNode()
            number = None if node is None else node.getNumber()
            lps = native.getNLPs()
            if (number is not None and (type(number) is not int or number < 0)) or type(lps) is not int or lps < 0:
                raise CallbackError("native lazy-row progress counters are unavailable")
            return {"node_number": number, "lp_count": lps}

        def _diagnose(self, phase, reason, row, values, *, progress=None, **details):
            activity = _row_value(row, values)
            residual = (activity - row["rhs"] if row["sense"] == "<=" else
                        row["rhs"] - activity if row["sense"] == ">=" else abs(activity - row["rhs"]))
            linear = row["expression"]["linear"]
            # Retain full ordinary separator rows and a bounded prefix/hash for
            # exceptionally wide rows. Diagnostics never duplicate full vectors.
            saved = json.loads(json.dumps(row))
            if len(linear) > 128:
                saved["expression"]["linear"] = dict(sorted(linear.items())[:128])
            event = {"phase": phase, "reason": reason, "candidate_sha256": _digest(values),
                     "candidate_prefix": dict(sorted(values.items())[:12]), "candidate_variables": len(values),
                     "row_sha256": _digest(row), "row": saved, "row_linear_terms": len(linear),
                     "row_truncated": len(linear) > 128, "activity": activity,
                     "signed_violation": residual, "native_progress": progress, **details}
            session.lazy_diagnostics.append(event)
            if len(session.lazy_diagnostics) > 32: del session.lazy_diagnostics[0]
            return event

        def _recover_existing_rows(self, rows, values, phase):
            """Force real LP rows once per unchanged native/candidate state.

            SCIP permits SEPARATED only after an actual cut submission. A
            repeated old incumbent is ordinary INFEASIBLE in conscheck; in
            enforcement an unchanged LP after our forced row is a diagnosed
            lack of progress, rather than permission to accept or duplicate it.
            """
            native, progress = session._native, self._progress()
            candidate = _digest(values)
            submitted = False
            for fingerprint, row in rows.items():
                if fingerprint not in session.added_fingerprints:
                    raise CallbackError("lazy LP recovery requires an already installed source constraint")
                state = (phase, progress["node_number"], progress["lp_count"], candidate, fingerprint)
                rounds = (progress["node_number"], candidate, fingerprint)
                if state in session._duplicate_recovery_states:
                    self._diagnose(phase, "no_lp_progress_after_forced_row", row, values, progress=progress)
                    raise CallbackExecutionError("lazy enforcement stalled without LP progress after a forced row")
                if session._duplicate_recovery_rounds[rounds] >= session.max_duplicate_recovery_rounds:
                    self._diagnose(phase, "duplicate_recovery_round_guard", row, values, progress=progress)
                    raise CallbackExecutionError("lazy enforcement duplicate-row recovery guard exceeded")
                if session.calls["duplicate_lp_rows_submitted"] >= session.max_added_rows:
                    self._diagnose(phase, "duplicate_recovery_total_guard", row, values, progress=progress)
                    raise CallbackExecutionError("lazy LP-row recovery construction guard exceeded")
                self._diagnose(phase, "attempting_existing_source_row", row, values, progress=progress)
                expression = row["expression"]
                if expression.get("quadratic"):
                    raise CallbackNotApplicable("lazy LP recovery requires a linear source row")
                bound = _finite(row["rhs"] - expression["constant"], "lazy LP row bound")
                cut = native.createEmptyRowUnspec(
                    name=f"frontier_lazy_recovery_{session.calls['duplicate_lp_rows_submitted']}",
                    lhs=bound if row["sense"] in {">=", "=="} else None,
                    rhs=bound if row["sense"] in {"<=", "=="} else None,
                    local=False, modifiable=False, removable=False)
                try:
                    for name, coefficient in expression["linear"].items():
                        native.addVarToRow(cut, session._variables[name], coefficient)
                    cutoff = native.addCut(cut, forcecut=True)
                    if type(cutoff) is not bool:
                        raise CallbackError("native lazy cut must report local-bound infeasibility explicitly")
                finally:
                    native.releaseRow(cut)
                session._duplicate_recovery_states.add(state)
                session._duplicate_recovery_rounds[rounds] += 1
                session.calls["duplicate_lp_rows_submitted"] += 1
                self._diagnose(phase, "forced_existing_source_row", row, values, progress=progress,
                               forced_cut_submitted=True, local_bounds_infeasible=cutoff,
                               recovery_round=session._duplicate_recovery_rounds[rounds])
                if cutoff: return {"result": result_codes.CUTOFF}
                submitted = True
            if not submitted: raise CallbackError("lazy recovery cannot claim separation without submitting a row")
            return {"result": result_codes.SEPARATED}

        def _base_feasible(self, values):
            native = session._native
            for record in session.bound_ir["variables"]:
                value = values[record["name"]]
                if record["lb"] is not None and not native.isFeasGE(value, record["lb"]): return False
                if record["ub"] is not None and not native.isFeasLE(value, record["ub"]): return False
            if any(self._violated(row, values) for row in session.bound_ir["constraints"]): return False
            for row in session.bound_ir.get("general_constraints", []):
                if row.get("kind") != "indicator":
                    raise CallbackNotApplicable("callback base-feasibility gate requires owned general-constraint semantics")
                active = 1.0 if row["active"] else 0.0
                if native.isFeasEQ(values[row["binvar"]], active) and self._violated(row, values): return False
            return True

        def _enforce(self, solution, phase, pseudo=False):
            try:
                session.raise_if_failed()
                session.calls[phase] += 1
                values = self._values(solution)
                if not self._integral(values):
                    return {"result": result_codes.SOLVELP if pseudo else result_codes.FEASIBLE}
                # A Gurobi MIPSOL callback assumes a base-model feasible
                # candidate.  Never call it on an arbitrary pseudo/relaxation
                # point and promote its conditional separator into a global row.
                if not self._base_feasible(values):
                    session.calls["base_infeasible_not_separated"] += 1
                    return {"result": result_codes.FEASIBLE}
                rows = self._violated_lazy_rows(values)
                if not rows:
                    return {"result": result_codes.FEASIBLE}
                from .scip_backend import constraint_to_scip
                added = 0
                for fingerprint, row in rows.items():
                    if fingerprint in session.added_fingerprints:
                        continue
                    if len(session.added_fingerprints) >= session.max_added_rows:
                        raise CallbackError("native lazy-row construction guard exceeded")
                    named = {**row, "name": f"frontier_lazy_{len(session.added_fingerprints)}"}
                    self._diagnose(phase, "installing_initial_source_row", row, values)
                    session._native.addCons(constraint_to_scip(named, session._variables), name=named["name"],
                                            initial=True, separate=True, enforce=True, check=True,
                                            local=False, dynamic=False, removable=False)
                    session.added_fingerprints.add(fingerprint)
                    session._installed_lazy_rows[fingerprint] = json.loads(json.dumps(row))
                    added += 1
                if not added:
                    session.calls["duplicate_lazy_enforcements"] += 1
                    return self._recover_existing_rows(rows, values, phase)
                return {"result": result_codes.CONSADDED}
            except BaseException as exc:
                session._failed(exc, phase)
                return {"result": result_codes.CUTOFF}

        def conscheck(self, constraints, solution, checkintegrality, checklprows, printreason, completely, **kwargs):
            try:
                session.raise_if_failed()
                session.calls["conscheck"] += 1
                values = self._values(solution)
                if not self._integral(values) or not self._base_feasible(values):
                    return {"result": result_codes.INFEASIBLE}
                violated_rows = self._violated_lazy_rows(values)
                violated = bool(violated_rows)
                if violated:
                    session.calls["lazy_candidate_rejections"] += 1
                    fingerprint, row = next(iter(violated_rows.items()))
                    self._diagnose("conscheck", "candidate_violates_source_lazy_row", row, values,
                                   row_already_installed=fingerprint in session.added_fingerprints)
                return {"result": result_codes.INFEASIBLE if violated else result_codes.FEASIBLE}
            except BaseException as exc:
                session._failed(exc, "conscheck")
                return {"result": result_codes.INFEASIBLE}

        def consenfolp(self, constraints, nusefulconss, solinfeasible):
            if solinfeasible: return {"result": result_codes.FEASIBLE}
            return self._enforce(None, "consenfolp")

        def consenfops(self, constraints, nusefulconss, solinfeasible, objinfeasible):
            # Pseudo solutions need not satisfy the LP/base formulation.  They
            # are not incumbent events, even when all variable values are integer.
            session.calls["pseudo_requested_lp"] += 1
            return {"result": result_codes.SOLVELP}

        def consenforelax(self, solution, constraints, nusefulconss, solinfeasible):
            if solinfeasible: return {"result": result_codes.FEASIBLE}
            return self._enforce(solution, "consenforelax")

        def conslock(self, constraint, locktype, nlockspos, nlocksneg):
            # Unknown source lazy rows can involve every original variable in
            # either direction.  Both rounding directions must remain locked.
            count = nlockspos + nlocksneg
            for variable in session._variables.values():
                session._native.addVarLocksType(variable, locktype, count, count)

    return SourceLazyHandler()
