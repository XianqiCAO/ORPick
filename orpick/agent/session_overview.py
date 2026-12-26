"""Causal, factual episode memory; no optimizer, model call or history-read tool."""
from copy import deepcopy
import math


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _duration(intervals):
    end, total = -math.inf, 0.
    for left, right in sorted(intervals):
        total += max(0., right - max(left, end))
        end = max(end, right)
    return total


class SessionOverview:
    """Reduce only observations already received by the controller.

    Verification milestones use controller receipt time, not a worker's older
    timestamp. Native reports remain distinct from accepted original evidence.
    All compact actions/stages/improvement events survive the detailed window.
    """

    def __init__(self, start, deadline):
        self.start, self.deadline = start, deadline
        self.stages, self.actions, self.milestones = {}, [], []
        self.best, self.bound = None, None
        self.first_verified_s = self.last_primal_s = self.last_bound_s = None

    def stage_started(self, stage_id, recipe_id, at, *, parameters=None,
                      initial_incumbent_requested=False):
        stage = self.stages.setdefault(stage_id, {
            'stage_id': stage_id, 'recipe_id': recipe_id,
            'started_elapsed_s': at - self.start, 'end_observed_elapsed_s': None,
            'parameters': {}, 'initial_incumbent_requested': False,
            'terminal_status': None, 'end_reason': None,
            'best_verified_global_objective_contributed': None,
            'best_eligible_global_bound_contributed': None, 'latest_reported': None})
        if parameters is not None:
            stage['parameters'] = deepcopy(parameters)
        stage['initial_incumbent_requested'] |= initial_incumbent_requested

    def event(self, event):
        kind, uid = event['kind'], event.get('stage_id')
        if kind == 'recipe_started':
            self.stage_started(uid, event['recipe_id'], event['monotonic_s'],
                initial_incumbent_requested=event.get('initial_incumbent_requested', False))
        elif uid in self.stages:
            stage = self.stages[uid]
            if kind == 'recipe_terminated' or (kind == 'switch_exit_barrier'
                                              and event.get('process_tree_exited')):
                if stage['end_observed_elapsed_s'] is None:
                    stage['end_observed_elapsed_s'] = event['elapsed_s']
                stage['end_reason'] = ('policy_switch' if kind == 'switch_exit_barrier'
                                       else stage['end_reason'] or event.get('guard_reason') or 'worker_completed')
            elif kind in ('recipe_collection_error', 'checkpoint_pin_error'):
                stage['last_error'] = {k: deepcopy(event[k]) for k in
                    ('kind', 'elapsed_s', 'error_type', 'message') if k in event}

    def decision(self, record):
        raw = record.get('raw_action')
        action = raw if isinstance(raw, dict) else {}
        item = {k: deepcopy(record[k]) for k in
                ('action_index', 'outcome', 'applied', 'error') if k in record}
        item.update(action=action.get('action'),
                    started_elapsed_s=record['started_monotonic_s'] - self.start,
                    finished_elapsed_s=(record['finished_monotonic_s'] - self.start
                        if _finite(record.get('finished_monotonic_s')) else None),
                    recorded_elapsed_s=record['revalidated_monotonic_s'] - self.start)
        item.update({k: deepcopy(action[k]) for k in
            ('reason', 'recipe_id', 'parameters', 'next_review_s') if k in action})
        if action.get('action') == 'read_data':
            item['query'] = deepcopy(action.get('query'))
            result = record.get('result') or {}
            item['read_result_summary'] = {k: deepcopy(result[k]) for k in
                ('ok', 'error', 'path', 'returned_range', 'total_items', 'has_more',
                 'output_limited', 'value_type') if k in result}
        if 'error' in action:
            item['action_error'] = action['error']
        self.actions.append(item)

    def observe(self, observation):
        """Accept the same compact inputs from a recorded sample or a snapshot."""
        at = observation['elapsed_s']
        stage = self.stages.get(observation.get('stage_id'))
        report = observation.get('reported')
        if stage is not None and report is not None:
            metrics = report.get('metrics') or {}
            summary = {k: deepcopy(report[k]) for k in
                       ('phase', 'phase_observed_monotonic_s', 'published_monotonic_s') if k in report}
            for key in ('reported_objective', 'reported_bound', 'reported_gap', 'solver_time_s', 'nodes'):
                if key in metrics:
                    summary[key] = deepcopy(metrics[key])
            stage['latest_reported'] = summary
            terminal = metrics.get('terminal_status', {}).get('value')
            if terminal is not None:
                stage['terminal_status'] = terminal
        terminal = observation.get('worker_terminal')
        if stage is not None and terminal:
            stage['terminal_status'] = terminal.get('status')
            stage['terminal_errors'] = deepcopy(terminal.get('errors', []))
        verified = observation.get('verified') or {}
        sense = verified.get('objective_sense', 'min')
        sign = 1 if sense == 'min' else -1
        primal, bound = verified.get('objective'), verified.get('global_bound')
        if verified.get('primal_valid') and _finite(primal) and (
                self.best is None or sign * primal < sign * self.best):
            self.best, self.last_primal_s = primal, at
            if self.first_verified_s is None:
                self.first_verified_s = at
            source = verified.get('artifact_source') or {}
            uid = source.get('stage_id')
            if uid in self.stages:
                self.stages[uid]['best_verified_global_objective_contributed'] = primal
            self.milestones.append({'kind': 'verified_incumbent_improved',
                'observed_elapsed_s': at, 'objective': primal,
                'source': deepcopy(source)})
        if _finite(bound) and (self.bound is None or sign * bound > sign * self.bound):
            self.bound, self.last_bound_s = bound, at
            evidence = verified.get('bound_evidence') or {}
            uid = evidence.get('stage_id')
            if uid in self.stages:
                self.stages[uid]['best_eligible_global_bound_contributed'] = bound
            self.milestones.append({'kind': 'eligible_global_bound_improved',
                'observed_elapsed_s': at, 'bound': bound, 'stage_id': uid,
                'recipe_id': evidence.get('recipe_id')})

    def snapshot(self, now):
        elapsed = now - self.start
        stages = deepcopy(list(self.stages.values()))
        for stage in stages:
            end = stage['end_observed_elapsed_s']
            stage['active_wall_s_until_end_observed'] = max(0.,
                (elapsed if end is None else end) - stage['started_elapsed_s'])
            report = stage['latest_reported']
            if report is not None:
                published = report.get('published_monotonic_s')
                report['publication_age_s'] = max(0., now - published) if _finite(published) else None
                for key in ('reported_objective', 'reported_bound', 'reported_gap', 'solver_time_s', 'nodes'):
                    if key in report:
                        sampled = report[key].get('observed_monotonic_s')
                        report[key]['sample_age_s'] = max(0., now - sampled) if _finite(sampled) else None
        worker = [(s['started_elapsed_s'], min(elapsed,
                   s['end_observed_elapsed_s'] if s['end_observed_elapsed_s'] is not None else elapsed))
                  for s in stages]
        decisions = [(a['started_elapsed_s'], min(elapsed, a['finished_elapsed_s']))
                     for a in self.actions if a['finished_elapsed_s'] is not None]
        overlaps = [(max(a, c), min(b, d)) for a, b in worker for c, d in decisions
                    if min(b, d) > max(a, c)]
        return {'schema': 'orpick-session-overview-v1',
            'as_of_elapsed_s': elapsed, 'remaining_global_s': max(0., self.deadline-now),
            'coverage': 'all compact actions and stages; improvements received at recorded observation or decision-snapshot boundaries',
            'stages': stages, 'actions': deepcopy(self.actions),
            'verification_milestones': deepcopy(self.milestones),
            'first_verified_incumbent_observed_elapsed_s': self.first_verified_s,
            'seconds_since_verified_incumbent_improved': (
                elapsed-self.last_primal_s if self.last_primal_s is not None else None),
            'seconds_since_eligible_bound_improved': (
                elapsed-self.last_bound_s if self.last_bound_s is not None else None),
            'timing': {'completed_decision_wall_s': _duration(decisions),
                'stage_active_wall_s_until_end_observed': _duration(worker),
                'decision_stage_overlap_wall_s': _duration(overlaps),
                'additive': False}}
