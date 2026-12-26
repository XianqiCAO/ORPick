"""Decision-facing observations; full evidence remains in canonical snapshots/logs."""
from copy import deepcopy

from ..toolchains.method_ids import model_recipe_view


def _fields(value, names):
    return {key: deepcopy(value[key]) for key in names if key in value}


def compact_observation(observation):
    """Keep numerical/state semantics; omit audit identifiers and group provenance.

    No rounding, sample removal, stale-value filling or verification promotion.
    Metric ages remain relative to freshness.parent_sampled_monotonic_s.
    """
    result = _fields(observation, ('stage_id', 'recipe_id', 'monotonic_s', 'elapsed_s',
        'remaining_s', 'worker_alive', 'process_tree_exited', 'done', 'resources'))
    reported = observation.get('reported')
    if reported is None:
        result['reported'] = None
    else:
        report = _fields(reported, ('phase', 'publication_seq', 'monitoring_errors'))
        freshness = reported.get('freshness') or {}
        ages = freshness.get('reported_metric_ages_s') or {}
        values, costs, cost_samples = {}, {}, []
        for key, metric in reported.get('metrics', {}).items():
            if key in ('recipe', 'native_model_sha256'):
                continue  # Method/instance identities are already bound by the harness.
            if key.startswith('domain_'):
                costs[key] = deepcopy(metric.get('value'))
                metadata = _fields(metric, ('source', 'observed_monotonic_s'))
                group = next((s for s in cost_samples if {k: v for k, v in s.items()
                                                         if k != 'fields'} == metadata), None)
                if group is None:
                    group = {**metadata, 'fields': []}
                    cost_samples.append(group)
                group['fields'].append(key)
            else:
                item = _fields(metric, ('value', 'source'))
                if key in ages:
                    item['age_s'] = deepcopy(ages[key])
                if (key not in ages or ages[key] is None) and 'observed_monotonic_s' in metric:
                    item['observed_monotonic_s'] = metric['observed_monotonic_s']
                values[key] = item
        report['metrics'] = values
        if costs:
            report['observation_cost'] = {'metrics': costs, 'samples': cost_samples}
        marker = reported.get('verified')
        report['verified_checkpoint'] = (_fields(marker,
            ('objective', 'global_bound', 'observed_monotonic_s')) if marker is not None else None)
        if 'freshness' in reported:
            report['freshness'] = _fields(freshness, ('parent_sampled_monotonic_s',
                'process_sample_age_s', 'native_report_age_s',
                'no_new_reported_metric_sample_for_s', 'phase_observation_age_s',
                'verified_marker_age_s', 'external_native_display_age_s',
                'native_report_terminal', 'new_native_measurement'))
        if 'telemetry_cost' in reported:
            report['telemetry_cost'] = deepcopy(reported['telemetry_cost'])
        result['reported'] = report
    verified = observation.get('verified')
    if verified is None:
        result['verified'] = None
    else:
        state = _fields(verified, ('primal_valid', 'requirement_met',
            'objective', 'global_bound', 'verification_status',
            'delivery_status', 'failure_reasons'))
        if 'gap_check' in verified:
            # Contract/targets remain in the enclosing task and current state.
            state['gap_check'] = {k: deepcopy(v) for k, v in verified['gap_check'].items()
                                  if k not in ('definition', 'target_relative_gap', 'target_absolute_gap')}
        source = verified.get('artifact_source')
        state['artifact_source'] = (_fields(source, ('stage_id', 'recipe_id'))
                                    if source is not None else None)
        bound = verified.get('bound_evidence')
        state['bound_evidence'] = (None if bound is None else {
            **_fields(bound, ('stage_id', 'recipe_id')),
            'evidence': _fields(bound.get('evidence') or {}, ('value', 'units', 'scope',
                'engine', 'evidence_standard', 'independently_verified'))})
        result['verified'] = state
    return result


def model_state_view(snapshot):
    """Only the detailed history is compacted; its canonical hash is unchanged."""
    state = model_recipe_view(snapshot)
    if 'recent_history' in state:
        state['recent_history'] = [compact_observation(o) for o in state['recent_history']]
    return state
