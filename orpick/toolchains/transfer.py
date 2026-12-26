"""Verified original-space incumbents for opt-in, cross-recipe sessions.

This transfers a feasible assignment, never a search tree or a global bound.
Legacy calls without an incumbent reference do not read files or change search.
"""
from copy import deepcopy
import gzip
import hashlib
import io
import json
import math
from pathlib import Path


MAX_ASSIGNMENT_BYTES = 64 * 1024 * 1024


def note_transfer(deadline, status, reason, **details):
    root = deadline._root
    if not getattr(root, 'initial_incumbent_ref', None):
        return
    record = getattr(root, 'transfer_receipt', None)
    if record is None:
        record = {'requested': True, 'status': 'pending', 'mode': 'pending', 'events': []}
        root.transfer_receipt = record
    event = {'status': status, 'reason': reason, 'at_s': deadline.elapsed, **details}
    record['events'].append(event)
    # A later restricted subproblem cannot undo an earlier successful import.
    if record['status'] != 'accepted' or status == 'accepted':
        record.update({k: v for k, v in event.items() if k != 'at_s'})
        record['mode'] = 'initial_incumbent' if status == 'accepted' else (
            'pending' if status in {'pending', 'validated'} else 'cold_start')


def initial_values(problem, deadline):
    """Return a defensive copy of a bound, freshly verified original assignment.

    Rejected artifacts cause an explicit cold start; no source decision is
    repaired. The cache belongs to this problem identity and original model.
    """
    from .core import verify
    from .tasks import model_digest, TaskSatisfied

    root = deadline._root
    reference = getattr(root, 'initial_incumbent_ref', None)
    if not reference:
        return None
    reference_identity = json.dumps(reference, sort_keys=True, separators=(',', ':'), default=str)
    identity = (id(problem), model_digest(problem), problem.metadata.get('instance_id'), reference_identity)
    if getattr(root, '_initial_incumbent_identity', None) == identity:
        values = getattr(root, 'initial_incumbent_values', None)
        return dict(values) if values is not None else None
    if getattr(root, '_initial_incumbent_identity', None) is not None:
        root.transfer_receipt = {'requested': True, 'status': 'pending', 'mode': 'pending', 'events': []}
    root._initial_incumbent_identity = identity
    root.initial_incumbent_values = None
    satisfied = None
    try:
        if not isinstance(reference, dict):
            raise ValueError('reference_must_be_an_object')
        required = {'path', 'sha256', 'original_ir_sha256', 'instance_id'}
        if not required.issubset(reference):
            raise ValueError('missing_incumbent_binding')
        if reference['original_ir_sha256'] != identity[1]:
            raise ValueError('original_model_binding_mismatch')
        if not identity[2] or reference['instance_id'] != identity[2]:
            raise ValueError('instance_binding_mismatch')
        if deadline.hard_left <= 0:
            raise ValueError('incumbent_read_budget_exhausted')
        path = Path(reference['path'])
        if not path.is_file() or path.stat().st_size > MAX_ASSIGNMENT_BYTES:
            raise ValueError('incumbent_file_missing_or_too_large')
        with path.open('rb') as stream:
            raw = stream.read(MAX_ASSIGNMENT_BYTES + 1)
        if len(raw) > MAX_ASSIGNMENT_BYTES:
            raise ValueError('incumbent_file_too_large')
        if hashlib.sha256(raw).hexdigest() != reference['sha256']:
            raise ValueError('incumbent_sha256_mismatch')
        if path.suffix == '.gz':
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
                blob = stream.read(MAX_ASSIGNMENT_BYTES + 1)
        else:
            blob = raw
        if len(blob) > MAX_ASSIGNMENT_BYTES:
            raise ValueError('incumbent_decoded_assignment_too_large')
        values = json.loads(blob)
        if not isinstance(values, dict) or any(
                not isinstance(k, str) or type(v) not in (int, float) or not math.isfinite(v)
                for k, v in values.items()):
            raise ValueError('incumbent_assignment_must_be_finite_numeric_object')
        # Check the declared objective before verify() can cache or early-stop F.
        if 'objective' in reference:
            from .core import SB
            declared = reference['objective']
            objective = SB.evaluate_expression(problem.ir['objective']['expression'], values) / problem.objective_scale
            if type(declared) not in (int, float) or not math.isfinite(declared) or not math.isclose(
                    declared, objective, rel_tol=1e-9, abs_tol=1e-7):
                raise ValueError('incumbent_objective_binding_mismatch')
        try:
            check = verify(problem, values, deadline=deadline)
        except TaskSatisfied as exc:
            cached = deadline.cached(problem, values)
            if cached is None:
                raise
            check = cached['check']
            satisfied = exc
        if not check.get('accepted'):
            raise ValueError('incumbent_original_verification_rejected')
        root.initial_incumbent_values = dict(values)
        note_transfer(deadline, 'validated', 'complete_original_assignment_verified',
                      original_ir_sha256=identity[1], instance_id=identity[2],
                      objective=check['objective'] / problem.objective_scale)
    except TaskSatisfied:
        raise
    except Exception as exc:
        note_transfer(deadline, 'rejected', str(exc)[:300])
        return None
    if satisfied is not None:
        # The imported witness alone meets F; registry owns its normal early stop.
        note_transfer(deadline, 'accepted', 'imported_assignment_satisfies_task')
        raise satisfied
    return dict(root.initial_incumbent_values)


def scip_initial_observer(problem, deadline, ir, initial_mapper=None):
    """Install an incumbent only in an explicitly compatible SCIP model."""
    if not getattr(deadline._root, 'initial_incumbent_ref', None):
        return None
    if ir is not problem.ir and initial_mapper is None:
        return None

    def install(built):
        values = initial_values(problem, deadline)
        if values is None:
            return
        try:
            mapped = initial_mapper(dict(values)) if initial_mapper is not None else values
            if not isinstance(mapped, dict) or set(mapped) != set(built.variables):
                note_transfer(deadline, 'unsupported', 'target_variable_space_requires_mapping')
                return
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in mapped.values()):
                note_transfer(deadline, 'rejected', 'target_mapping_contains_nonfinite_values')
                return
            if initial_mapper is not None:
                from .core import Problem, verify
                target = Problem('initial_incumbent_target', ir)
                # The target is matrix-only and cannot replace the original
                # witness cache, but its validation still uses the shared clock.
                target_check = verify(target, mapped, deadline=deadline)
                if target_check.get('budget_interrupted'):
                    note_transfer(deadline, 'rejected', 'target_mapping_verification_budget_exhausted')
                    return
                if not target_check.get('matrix_feasible'):
                    note_transfer(deadline, 'rejected', 'mapped_initial_solution_violates_target_model')
                    return
            if deadline.hard_left <= 0:
                note_transfer(deadline, 'rejected', 'initial_solution_import_budget_exhausted')
                return
            model = built.model
            solution = model.createSol()
            for name, variable in built.variables.items():
                model.setSolVal(solution, variable, float(mapped[name]))
            accepted = bool(model.addSol(solution))
            note_transfer(deadline, 'accepted' if accepted else 'rejected',
                          'scip_initial_solution_accepted' if accepted else 'scip_initial_solution_not_stored',
                          mechanism='SCIP.addSol', mapped=initial_mapper is not None)
        except Exception as exc:
            note_transfer(deadline, 'rejected', 'scip_initial_solution_error:' + str(exc)[:250])

    return install


def receipt(deadline):
    """Finalize an honest cold/import receipt without exposing the assignment."""
    root = deadline._root
    if not getattr(root, 'initial_incumbent_ref', None):
        return None
    current = getattr(root, 'transfer_receipt', None)
    if current is None or current.get('status') in {'pending', 'validated'}:
        note_transfer(deadline, 'cold_start', 'recipe_did_not_import_initial_incumbent')
    return deepcopy(root.transfer_receipt)


def note_native_import(deadline, record, target):
    """Record API acceptance of an initial solution, not solver adoption."""
    if not getattr(deadline._root, 'initial_incumbent_ref', None):
        return
    record = dict(record or {})
    status = record.get('status', 'unavailable')
    note_transfer(deadline, 'accepted' if status == 'accepted' else 'rejected',
                  'native_initial_solution_' + status, target=target,
                  mechanism=record.get('mode', 'initial_solution'),
                  native_adoption_confirmed=record.get('native_adoption_confirmed', False),
                  native_receipt=record)
