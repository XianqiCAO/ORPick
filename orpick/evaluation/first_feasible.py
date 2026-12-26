"""Future F policy: speed and coverage of the first usable feasible delivery.

Call only after whole-run collection acceptance. Each normalized record joins a
bound F DELIVERY payload and its earliest usable DELIVERY_ACK to SERVICE_RESULT:
``request_id``, ``task='F'``, ``task_success``, ``primal_valid``,
``published_and_read_back``, and ``delivered_elapsed_s``. The elapsed time is the
end-to-end publication acknowledgement, never a solver event or final teardown.
Missing planned records stay in the denominator. This module neither changes
historical policies nor evaluates Q/C; objective values are intentionally unused.
"""
from bisect import bisect_right
import math
from statistics import median


POLICY_ID = 'orpick-f-first-usable-feasible-v1'
AUC_POLICY_ID = 'orpick-f-normalized-delivery-auc-v1'


def _finite_nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def evaluate_first_feasible(records, *, planned_request_ids, budget_s,
                            time_points_s=None, score_auc=False):
    """Aggregate one frozen F population at one common end-to-end budget.

    All records must use the normalized fields described above. An optional
    ``task_deadline_s`` must equal ``budget_s``. Missing or invalid delivery
    evidence cannot count as success, even if a solver returned a feasible point.
    Absent planned records also count as non-deliveries; the caller must resolve
    collection gaps before using this computation for a formal comparison.

    By default the curve contains every successful delivery time and endpoints
    0 and B. Custom reporting points must lie in [0, B]; endpoints are retained.
    Successful-time statistics are explicitly conditional and are not a ranking
    over the whole population. With ``score_auc``, the full step curve's area
    divided by the budget gives a 0–100 score. AUC requires a complete collection.
    """
    if not _finite_nonnegative(budget_s) or budget_s <= 0:
        raise ValueError('budget_s must be positive and finite')
    planned = list(planned_request_ids)
    if not planned or any(not isinstance(x, str) or not x for x in planned):
        raise ValueError('planned_request_ids must contain nonempty strings')
    if len(set(planned)) != len(planned):
        raise ValueError('Duplicate planned request ID')
    expected = set(planned)
    observed = {}
    for row in records:
        request_id = row.get('request_id')
        if request_id not in expected:
            raise ValueError('Record is outside the frozen F population')
        if request_id in observed:
            raise ValueError('Duplicate observed request ID')
        if row.get('task') != 'F':
            raise ValueError('Only normalized F records are accepted')
        if 'task_deadline_s' in row and (
                not _finite_nonnegative(row['task_deadline_s']) or
                row['task_deadline_s'] != budget_s):
            raise ValueError('Mixed end-to-end task budgets')
        observed[request_id] = row

    if score_auc and len(observed) != len(planned):
        raise ValueError('F AUC requires all planned request records')

    delivered = []
    for request_id in planned:
        row = observed.get(request_id, {})
        elapsed = row.get('delivered_elapsed_s')
        verified_delivery = (
            row.get('primal_valid') is True
            and row.get('published_and_read_back') is True
            and _finite_nonnegative(elapsed)
            and elapsed <= budget_s
        )
        if row.get('task_success') is True and verified_delivery:
            delivered.append(float(elapsed))
        elif score_auc and row.get('task_success') is True:
            raise ValueError('Successful F request lacks a valid on-time delivery: ' + request_id)
    delivered.sort()
    requested_points = delivered if time_points_s is None else list(time_points_s)
    if any(not _finite_nonnegative(t) or t > budget_s for t in requested_points):
        raise ValueError('Curve points must be finite and lie in [0, B]')
    points = set(requested_points)
    points.update([0., float(budget_s)])
    total = len(planned)
    successes = len(delivered)
    auc_score = None
    if score_auc:
        auc_score = 100. * math.fsum((budget_s - t) / budget_s for t in delivered) / total
    curve = []
    for t in sorted(points):
        count = bisect_right(delivered, t)
        curve.append({'time_s': float(t), 'delivered_requests': count,
                      'planned_requests': total, 'delivery_rate': count / total})
    return {
        'policy_id': AUC_POLICY_ID if score_auc else POLICY_ID,
        'task': 'F',
        'budget_s': float(budget_s),
        'planned_requests': total,
        'observed_records': len(observed),
        'missing_records': total - len(observed),
        'successful_requests': successes,
        'unsuccessful_requests': total - successes,
        'success_at_budget': successes / total,
        'success_vs_time': curve,
        'successful_delivery_time_s': {
            'scope': 'conditional_on_valid_on_time_delivery',
            'n': successes,
            'min': delivered[0] if delivered else None,
            'median': median(delivered) if delivered else None,
            'max': delivered[-1] if delivered else None,
        },
        'objective_role': 'descriptive_only_not_used_in_evaluation',
        'scalar_ranking': auc_score,
    }
