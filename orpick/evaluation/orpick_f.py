"""Score the F contract from a complete admitted ORPick collection (offline).

Run with ``python -m orpick.evaluation.orpick_f --plan PLAN.json
--requests-dir REQUESTS [REQUESTS ...]`` to replay per-attempt audits. Pass
``--collection COLLECTION`` to reuse a previously admitted collection. The accepted raw-file hashes bind
the dispatch version, original-model verdict and usable publication time.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

from ..agent.async_acceptance import audit_session
from ..toolchains.artifacts import sha
from ..toolchains.inputs import prepare_instance
from ..toolchains.pool import AUTONOMOUS_CONTRACT
from ..toolchains.tasks import model_digest
from .acceptance import ACCEPTANCE_VERSION, RECEIPT, _digest, _manifest
from .first_feasible import AUC_POLICY_ID, evaluate_first_feasible


def _bound_json(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'Evidence hash mismatch: {path}')
    return json.loads(raw)


def _by_request(rows):
    result = {}
    cells = set()
    for row in rows:
        rid = row['request_id']
        if not isinstance(rid, str) or not rid or Path(rid).name != rid or rid == '..' or rid in result:
            raise ValueError(f'Invalid or duplicate request ID: {rid!r}')
        cell = (row['method_id'], row['run_mode'], row['task_id'], row['repeat_id'])
        if cell in cells:
            raise ValueError(f'Duplicate planned method, condition and repeat: {cell}')
        cells.add(cell)
        result[rid] = row
    return result


def _delivery_record(request, row, proof, request_dirs):
    rid = request['request_id']
    candidates = [root / rid for root in request_dirs if (root / rid).is_dir()]
    # Recovery phases can retain an earlier failed attempt under the same ID.
    # Only the manifest pinned by the accepted evidence index is eligible.
    for folder in candidates:
        path = folder / 'ORIGINAL_ARTIFACTS_SHA256.json'
        if path.is_file():
            manifest_bytes = path.read_bytes()
            if hashlib.sha256(manifest_bytes).hexdigest() == proof['raw_manifest_sha256']:
                files = json.loads(manifest_bytes)['files_sha256']
                break
    else:
        raise ValueError(f'No bound raw evidence for F request {rid}')
    if type(row['on_time_primal']) is not bool:
        raise ValueError(f'Accepted F result lacks an on-time verdict: {rid}')
    return _published_result(request, row['task_success'], folder, files, on_time_primal=row['on_time_primal'])


def _published_result(request, success, folder, files, *, on_time_primal=None, work_name='work'):
    rid = request['request_id']
    intent_name = 'delivery.outer_guard/INTENT.json'
    intent = _bound_json(folder / intent_name, files[intent_name])
    if intent['run_mode'] != request['run_mode'] or intent['budget_s'] != request['budget_s']:
        raise ValueError(f'Dispatch differs from frozen F request {rid}')
    if request['run_mode'] == 'orpick-switch' and intent['mode_contract_version'] != AUTONOMOUS_CONTRACT:
        raise ValueError(f'Historical Switch dispatch requires its frozen evaluator: {rid}')
    ack_name = f'{work_name}/DELIVERY_ACK.json'
    record = dict(request_id=rid, task='F', task_success=success,
                  primal_valid=False, published_and_read_back=False, delivered_elapsed_s=None)
    if ack_name in files:
        ack = _bound_json(folder / ack_name, files[ack_name])
        name = 'delivery/DELIVERY.json'
        payload = _bound_json(folder / name, files[name])
        if (ack['publication']['published'] is not True
                or ack['publication']['files_sha256'].get('DELIVERY.json') != files[name]):
            raise ValueError(f'Publication does not bind the delivered F result: {rid}')
        record.update(primal_valid=payload['delivery']['primal_valid'],
                      published_and_read_back=ack['published_and_read_back'],
                      delivered_elapsed_s=ack['delivered_elapsed_s'])
    elapsed = record['delivered_elapsed_s']
    delivered = (record['primal_valid'] is True and record['published_and_read_back'] is True
                 and type(elapsed) in (int, float) and math.isfinite(elapsed)
                 and 0 <= elapsed <= request['budget_s'])
    if type(success) is not bool or (on_time_primal is not None and delivered is not on_time_primal):
        raise ValueError(f'F receipt contradicts accepted result: {rid}')
    return record


def evaluate_collection(plan_path, collection, request_dirs):
    """Return primary F-AUC and ancillary deadline coverage for each method/mode."""
    collection = Path(collection)
    receipt = json.loads((collection / RECEIPT).read_bytes())
    files = receipt['files_sha256']
    if (receipt.get('acceptance_version') != ACCEPTANCE_VERSION or receipt.get('accepted') is not True
            or receipt.get('status') != 'accepted' or receipt.get('issues') != []
            or not receipt.get('kind', '').endswith('dataset') or _digest(files) != receipt['data_version']
            or _manifest(collection) != files):
        raise ValueError('A complete accepted ORPick dataset with current evidence hashes is required')
    plan = _bound_json(Path(plan_path), receipt['plan_sha256'])
    planned = _by_request(plan['requests'])
    results = _by_request(_bound_json(collection / 'REQUEST_RESULTS.json', files['REQUEST_RESULTS.json']))
    index = _bound_json(collection / 'SOURCE_EVIDENCE_INDEX.json', files['SOURCE_EVIDENCE_INDEX.json'])
    if planned.keys() != results.keys() or planned.keys() != index.keys():
        raise ValueError('Accepted results must cover the whole frozen plan')
    roots = [Path(root) for root in request_dirs]
    groups = defaultdict(lambda: defaultdict(list))
    for rid, request in planned.items():
        row = results[rid]
        if any(request[key] != row[key] for key in ('task', 'task_id', 'method_id', 'run_mode', 'budget_s', 'repeat_id')):
            raise ValueError(f'Accepted result disagrees with planned request {rid}')
        if request['task'] == 'F':
            record = _delivery_record(request, row, index[rid], roots)
            groups[request['method_id'], request['run_mode']][request['budget_s']].append(record)
    return _score(groups, receipt['plan_sha256'], receipt['data_version'])


def _score(groups, plan_hash, data_version):
    if not groups:
        raise ValueError('The frozen plan contains no F requests')
    methods = []
    for (method, mode), strata in sorted(groups.items()):
        budgets = []
        for budget, rows in sorted(strata.items()):
            budgets.append(evaluate_first_feasible(rows, planned_request_ids=[r['request_id'] for r in rows],
                                                   budget_s=budget, score_auc=True))
        total = sum(b['planned_requests'] for b in budgets)
        successes = sum(b['successful_requests'] for b in budgets)
        methods.append({'method_id': method, 'run_mode': mode, 'planned_requests': total,
                        'f_auc': math.fsum(b['scalar_ranking'] * b['planned_requests'] for b in budgets) / total,
                        'successful_requests': successes, 'success_at_budget': successes / total,
                        'by_budget': budgets})
    return {'policy_id': AUC_POLICY_ID, 'plan_sha256': plan_hash,
            'collection_data_version': data_version, 'methods': methods}



def _snapshot(folder, work_name):
    files = {}
    for name in (work_name, 'delivery', 'delivery.outer_guard'):
        directory = folder / name
        if directory.is_symlink():
            raise ValueError(f'Symlink in request evidence: {directory}')
        for path in sorted(directory.rglob('*')):
            if path.is_symlink():
                raise ValueError(f'Symlink in request evidence: {path}')
            if path.is_file():
                files[path.relative_to(folder).as_posix()] = sha(path)
    return files


def evaluate_requests(plan_path, request_dirs, *, request_ids=None):
    """Reaudit every planned attempt and bind it to its original instance before scoring F.

    Each request lives at REQUESTS/<request_id> with --output delivery and the
    default delivery.work or an explicit --work-dir work.
    A frozen row supplies task_id, method_id, repeat_id, run_mode, task, budget_s,
    input_path and input_sha256. LLM rows also supply requested_model or reference
    a model_profiles entry. Paths in the plan may be relative to the plan file.
    Recovery may select explicit IDs while binding each attempt to its original plan.
    """
    plan_path = Path(plan_path)
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    requests = _by_request(plan['requests'])
    if request_ids is not None:
        selected = set(request_ids)
        if not selected or not selected.issubset(requests):
            raise ValueError('Selected request IDs must belong to the frozen plan')
        requests = {rid: row for rid, row in requests.items() if rid in selected}
    folders = {}
    for root in map(Path, request_dirs):
        for path in root.iterdir():
            if path.is_dir():
                if request_ids is not None and path.name not in requests:
                    continue
                if path.is_symlink() or path.name in folders:
                    raise ValueError(f'Ambiguous request directory: {path}')
                folders[path.name] = path
    if requests.keys() != folders.keys():
        raise ValueError('Request directories must match the whole frozen plan')
    groups = defaultdict(lambda: defaultdict(list))
    evidence = {}
    inputs = {}
    dispatches = set()
    for rid, request in requests.items():
        folder = folders[rid]
        if (folder / 'work').is_dir() and (folder / 'delivery.work').is_dir():
            raise ValueError(f'Ambiguous work directory for request {rid}')
        work_name = 'work' if (folder / 'work').is_dir() else 'delivery.work'
        files = _snapshot(folder, work_name)
        audit = audit_session(folder / work_name, folder / 'delivery', folder / 'delivery.outer_guard')
        if audit['accepted'] is not True:
            raise ValueError(f'Unresolved request {rid}: {audit["status"]} {audit["issues"]}')
        def artifact(name):
            return _bound_json(folder / name, files[name])

        intent = artifact('delivery.outer_guard/INTENT.json')
        method = artifact(f'{work_name}/METHOD.json')
        session = artifact(f'{work_name}/session/SESSION_PLAN.json')
        card = artifact(f'{work_name}/INSTANCE_CARD.json')
        # A second copy of an admitted run cannot stand in for another repeat.
        token = intent['family_token']
        if not token or token in dispatches:
            raise ValueError(f'Duplicate or missing dispatch identity: {rid}')
        dispatches.add(token)
        input_key = (request['input_path'], request['input_sha256'])
        if input_key not in inputs:
            source = _bound_json(plan_path.parent / request['input_path'], request['input_sha256'])
            inputs[input_key] = model_digest(prepare_instance(source))
        if (card['raw_data']['input_sha256'] != request['input_sha256']
                or session['original_ir_sha256'] != inputs[input_key]
                or session['task']['kind'] != request['task']
                or intent['budget_s'] != request['budget_s'] or intent['run_mode'] != request['run_mode']
                or intent['entry_point'] != 'orpick.agent.entry'):
            raise ValueError(f'Input, contract or dispatch differs from frozen request {rid}')
        if any(k in request and session['task'][k] != request[k] for k in ('relative_gap', 'absolute_gap')):
            raise ValueError(f'Task tolerance differs from frozen request {rid}')
        if plan.get('candidate_prepared_sha256', method['release_sha256']) != method['release_sha256']:
            raise ValueError(f'Release differs from the plan for request {rid}')
        if ('cpu_limit_policy' in plan
                and method.get('cpu_limit_policy', 'fixed-affinity-8-v1') != plan['cpu_limit_policy']):
            raise ValueError(f'CPU enforcement differs from the frozen plan for request {rid}')
        profile = plan.get('model_profiles', {}).get(request.get('model_profile'), {})
        if audit['routing_mode'] == 'LLM':
            configuration = method['model_configuration']
            expected = request.get('requested_model') or profile.get('model')
            if not expected or configuration['model'] != expected:
                raise ValueError(f'Model differs from frozen request {rid}')
            for key in ('model', 'provider', 'base_url'):
                if key in profile and profile[key] != configuration[key]:
                    raise ValueError(f'Model profile differs from frozen request {rid}: {key}')
            options = configuration['generation_options']
            matching_options = (
                ('reasoning_effort' not in profile or options.get('reasoning_effort') == profile['reasoning_effort'])
                and ('thinking' not in profile
                     or options.get('extra_body', {}).get('thinking', {}).get('type') == profile['thinking']
                     or options.get('extra_body', {}).get('chat_template_kwargs', {}).get('enable_thinking')
                     is (profile['thinking'] != 'disabled')))
            if (not matching_options or
                    ('temperature' in profile and options.get('temperature', 0.) != profile['temperature'])):
                raise ValueError(f'Generation options differ from frozen request {rid}')
        elif audit['routing_mode'] != 'blind_expert_r1' or request['method_id'] != 'BlindExpertR1':
            raise ValueError(f'Unbound routing method in request {rid}')
        if _snapshot(folder, work_name) != files:
            raise ValueError(f'Request evidence changed during audit: {rid}')
        evidence[rid] = _digest(files)
        if request['task'] == 'F':
            record = _published_result(request, audit['task_success'], folder, files, work_name=work_name)
            groups[request['method_id'], request['run_mode']][request['budget_s']].append(record)
    report = _score(groups, hashlib.sha256(plan_bytes).hexdigest(), _digest(evidence))
    report['audited_request_evidence_sha256'] = evidence
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--collection', type=Path, help='Reuse an admitted collection instead of reauditing raw requests.')
    parser.add_argument('--requests-dir', required=True, nargs='+', type=Path)
    args = parser.parse_args()
    report = (evaluate_collection(args.plan, args.collection, args.requests_dir) if args.collection
              else evaluate_requests(args.plan, args.requests_dir))
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
