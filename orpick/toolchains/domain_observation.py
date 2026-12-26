"""Cheap domain progress and throttled, already-complete original witnesses.

This bridge never completes a partial witness by starting another solver.  A
recipe may supply a lazy encoder only when its current state already determines
the complete original assignment.  Legacy calls do no observation work.
"""
import math
import time

from . import telemetry


def _verification_interval(root, state, base):
    # Q targets 5% steady-state observation duty from measured attempt cost.
    # First and terminal checks are mandatory; this is not a hard cost ceiling.
    attempts = state.get('encoding_attempts', 0)
    cost = state.get('encoding_wall_s', 0.) + state.get('verification_wall_s', 0.)
    mean_cost = cost / attempts if attempts else 0.
    quality_task = getattr(getattr(root, 'task', None), 'kind', None) == 'Q'
    interval = max(base, mean_cost / .05) if quality_task else base
    return interval, mean_cost / interval


def _publish_cost(root, state, base, *, source='domain_observation_cost'):
    if not telemetry.enabled():
        return
    interval, duty = _verification_interval(root, state, base)
    target = ({'domain_verification_duty_target_fraction': .05}
              if getattr(getattr(root, 'task', None), 'kind', None) == 'Q' else {})
    telemetry.update(source=source,
                     domain_encoding_wall_s=state.get('encoding_wall_s', 0.),
                     domain_verification_wall_s=state.get('verification_wall_s', 0.),
                     domain_original_checks=state.get('original_checks', 0),
                     domain_encoding_attempts=state.get('encoding_attempts', 0),
                     domain_verification_effective_interval_s=interval,
                     domain_verification_estimated_duty=duty, **target)


def report(problem, deadline, tool, *, phase='searching', objective=None,
           iterations=None, values_factory=None, **metrics):
    if not telemetry.enabled():
        return False
    root = deadline._root
    states = getattr(root, '_domain_observation_states', None)
    if states is None:
        states = root._domain_observation_states = {}
    state = states.setdefault(tool, {})
    default_interval = getattr(telemetry, 'sampling_interval_s', lambda: 1.)()
    base_interval = max(.05, float(getattr(root, 'observation_interval_s', default_interval)))
    interval, duty = _verification_interval(root, state, base_interval)
    fields = dict(metrics)
    fields.update(domain_verification_effective_interval_s=interval,
                  domain_verification_estimated_duty=duty)
    if getattr(getattr(root, 'task', None), 'kind', None) == 'Q':
        fields['domain_verification_duty_target_fraction'] = .05
    if objective is not None and math.isfinite(float(objective)):
        fields['reported_objective'] = float(objective)
    if iterations is not None:
        fields['iterations'] = iterations
    telemetry.update(phase=phase, source='domain:' + tool, **fields)
    if values_factory is None or objective is None:
        return False
    now = time.monotonic()
    sign = 1 if problem.ir['objective']['sense'] == 'min' else -1
    previous = state.get('objective')
    if previous is not None and sign * (float(objective) - previous) >= -1e-9:
        return False
    if now - state.get('attempted_at', -math.inf) < interval:
        return False
    state['attempted_at'] = now
    if deadline.hard_left <= 0:
        return False
    state['encoding_attempts'] = state.get('encoding_attempts', 0) + 1
    started = time.monotonic()
    values = values_factory()
    state['encoding_wall_s'] = state.get('encoding_wall_s', 0.) + time.monotonic() - started
    if values is None:
        _publish_cost(root, state, base_interval)
        return False
    # Deliberately do not catch TaskSatisfied: F/C's existing early-delivery
    # contract must continue to reach the registered recipe boundary.
    from .core import verify
    started = time.monotonic()
    try:
        checked = verify(problem, values, deadline=deadline)
    finally:
        state['verification_wall_s'] = state.get('verification_wall_s', 0.) + time.monotonic() - started
        state['original_checks'] = state.get('original_checks', 0) + 1
        _publish_cost(root, state, base_interval)
    if checked.get('accepted'):
        state['objective'] = float(checked['objective']) / problem.objective_scale
        # verify() owns checkpoint publication.  Do not overwrite its complete
        # artifact reference with a second scalar-only "verified" record.
        telemetry.update(source='domain_original_checker',
                         verified_objective=state['objective'], original_check_accepted=True)
        return True
    return False
