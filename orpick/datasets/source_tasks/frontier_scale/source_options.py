"""Private, source-hash-pinned construction capabilities for reviewed releases.

No dataset-wide random seed or optimizer permission is inferred. Returning an
option is never source verification or numerical admission. Original program
and auxiliary module assets stay outside routing inputs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
import time
from typing import Any, Callable

from .capture import PreprocessingOptimizer, potthoff_source_module, scipy_lap_capability
from .release_contracts import POTTHOFF_RELEASE_CONTRACT_SHA256

SOURCE_REVISION = '609a71b64f33942ba2392a4835f05d56503961c2'
REVIEWED_SOURCE_SHA256 = {
    'potthoff2010': 'c64ba679304c36859de757b48ca207f200a5210b5a232c79396a5ea9431d7e10',
    'lai2021': '745b732eebde0c70f2fa77fa8e670f85443022483f29231089adeb0a09dfb627',
    'bettinelli2017': '05a89332450ee779a1946648f9c55924fd5c288bfb514c3a2d498f0ae283dc6b',
    'wangy2020': 'd2c309c97f4e9d786e2c7c37fb34455f52305dbfaf80ff3be0ab0c02da8596fe',
    'gualandi2012': '90ba3587e2946bbb5bfd107d21a168933b145321e6b53da0a0399a308b600e78',
}
WANGY_LAP_REVIEW = '''Wangy2020, original gurobi_code SHA d2c309c97f4e9d786e2c7c37fb34455f52305dbfaf80ff3be0ab0c02da8596fe.
Source solve_lap_bounds computes exact assignment minima/maxima for A_prime and B_prime (normally four calls), then builds its MILP2 mathematical formulation.
When L_b==U_b the source makes a fifth assignment optimization and returns a final LAP solution with no Gurobi model; that branch is not a complete static capture.
Only trusted scipy.optimize.linear_sum_assignment is granted as an explicit finite bounded numeric matrix primitive, with exact matrix bytes, implementation/version, this review SHA, call outcome and elapsed-time receipts.
Production calls additionally bind the actual scipy.optimize._lsap native implementation artifact SHA, not merely a package version. Pure test fixtures remain explicitly labelled and cannot establish production admission.
All actual primitive attempts count toward construction/chain cost, including source direct-solution branches and later construction failures. They must never be reported as zero optimization calls.
Enablement requires company_cpu context and explicit enable_reviewed_preprocessing_optimizers=True; default disabled. Local tests inject fake providers only. Source Python imports/exec are still prohibited.
Decoder replays exactly source-bound captured results after input/model checks and does not call the optimizer again. This permission does not grant ready status, feasibility, optimality, or source checker acceptance.'''
WANGY_LAP_REVIEW_SHA256 = hashlib.sha256(WANGY_LAP_REVIEW.encode()).hexdigest()


class SourceOptionsError(ValueError):
    pass


@dataclass
class SourceCaptureOptions:
    limits: dict
    capture_kwargs: dict = field(default_factory=dict)
    private_bindings: dict = field(default_factory=dict)
    post_capture_validator: Callable | None = None

    def validate_capture(self, instance: dict, captured: Any) -> dict:
        """Additional formulation review only; never a source checker verdict."""
        if self.post_capture_validator is None:
            return {'required': False, 'status': 'not_required', 'validated': None,
                    'source_verified': False, 'numerical_ready': False}
        if not captured.complete:
            return {'required': True, 'status': 'pending', 'validated': False,
                    'reason': 'complete_static_model_required', 'source_verified': False,
                    'numerical_ready': False}
        return self.post_capture_validator(instance, captured)


def _source_sha(row):
    reference = row.get('reference_ast')
    if isinstance(reference, dict):
        digest = reference.get('sha256')
    else:
        digest = row.get('reference_and_checker', {}).get('reference_code', {}).get('sha256')
    if not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None:
        raise SourceOptionsError('original source SHA binding is required for reviewed options')
    return digest


def _read_pinned(root, relative, expected_sha256, *, max_bytes=16 * 1024**2):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size > max_bytes:
        raise SourceOptionsError('reviewed source asset is missing, escapes its root or exceeds its explicit limit')
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise SourceOptionsError('reviewed source asset raw SHA mismatch: ' + relative)
    return payload


def _validate_bettinelli(instance, captured):
    if (captured.provenance.get('source_code_sha256') != REVIEWED_SOURCE_SHA256['bettinelli2017']
            or captured.provenance.get('preprocessing_seed_chosen') != 0):
        return {'required': True, 'status': 'failed', 'validated': False,
                'reason': 'reviewed_source_and_seed_binding_changed',
                'source_verified': False, 'numerical_ready': False}
    try:
        from . import reviewed_preprocessing
    except ImportError as exc:
        return {'required': True, 'status': 'pending', 'validated': False,
                'reason': 'independent_clique_ir_review_unavailable', 'detail': str(exc),
                'source_verified': False, 'numerical_ready': False}
    try:
        receipt = reviewed_preprocessing.validate_bettinelli_clique_ir(instance, captured.model_ir)
    except reviewed_preprocessing.ReviewedPreprocessingPending as exc:
        return {'required': True, 'status': 'pending', 'validated': False,
                'reason': type(exc).__name__, 'detail': str(exc),
                'source_verified': False, 'numerical_ready': False}
    except reviewed_preprocessing.ReviewedPreprocessingError as exc:
        return {'required': True, 'status': 'failed', 'validated': False,
                'reason': type(exc).__name__, 'detail': str(exc),
                'source_verified': False, 'numerical_ready': False}
    if (receipt.get('validated') is not True or receipt.get('exact_binary_feasible_set') is not True
            or receipt.get('objective_identical') is not True):
        return {'required': True, 'status': 'failed', 'validated': False,
                'reason': 'independent_clique_review_contract_not_satisfied', 'review_receipt': receipt,
                'source_verified': False, 'numerical_ready': False}
    return {**receipt, 'required': True, 'status': 'passed', 'validated': True,
            'validator_implementation_sha256': hashlib.sha256(Path(reviewed_preprocessing.__file__).read_bytes()).hexdigest(),
            'source_verified': False, 'numerical_ready': False}


def _validate_gualandi(instance, captured):
    """Private certificate derivation plus independent complete-IR review."""
    started=time.monotonic()
    certificates=None
    try:
        from . import coloring_decode
        if (captured.provenance.get('source_code_sha256') != REVIEWED_SOURCE_SHA256['gualandi2012']
                or captured.provenance.get('preprocessing_seed_chosen') != 0):
            raise coloring_decode.ColoringDecodeError('reviewed Gualandi source/seed binding changed')
        derive=getattr(coloring_decode,'derive_gualandi_bound_witnesses',None)
        if derive is None:
            raise coloring_decode.ColoringDecodePending('reviewed private bound derivation capability unavailable')
        certificates=derive(instance,seed=0)
        if not isinstance(certificates,dict) or not {'lower_bound_clique','upper_bound_coloring'}<=set(certificates):
            raise coloring_decode.ColoringDecodePending('bounded private graph certificates unavailable')
        receipt=coloring_decode.review_gualandi_capture(instance,captured,
            lower_bound_clique=certificates['lower_bound_clique'],
            upper_bound_coloring=certificates['upper_bound_coloring'])
        if receipt.get('validated') is not True or receipt.get('chromatic_optimum_preserved') is not True:
            raise coloring_decode.ColoringDecodeError('independent coloring proof contract not satisfied')
        result={**receipt,'required':True,'status':'passed','validated':True}
    except ImportError as exc:
        result={'required':True,'status':'pending','validated':False,
                'reason':'independent_coloring_review_unavailable','detail':str(exc)}
    except coloring_decode.ColoringDecodePending as exc:
        result={'required':True,'status':'pending','validated':False,
                'reason':type(exc).__name__,'detail':str(exc),
                'failed_preprocessing_operations':getattr(exc,'operations',None),
                'failed_preprocessing_elapsed_s':getattr(exc,'elapsed_s',None)}
    except coloring_decode.ColoringDecodeError as exc:
        result={'required':True,'status':'failed','validated':False,
                'reason':type(exc).__name__,'detail':str(exc)}
    result.update(private_bound_certificates=certificates,
                  elapsed_s=max(0.0,time.monotonic()-started),
                  timing_scope='Private isolated-seed bound certificate derivation plus full captured-IR/bound proof review; preparation/chain cost',
                  native_optimizer_calls=0,source_verified=False,numerical_ready=False,ready_for_comparison=False)
    if 'coloring_decode' in locals():
        result['validator_implementation_sha256']=hashlib.sha256(Path(coloring_decode.__file__).read_bytes()).hexdigest()
    return result


def source_capture_options(inventory_row, raw_source_root, limits=None, *, context='local',
                           enable_reviewed_preprocessing_optimizers=False,
                           optimizer_factory=None) -> SourceCaptureOptions:
    """Return explicit capture kwargs, limits and private capability provenance.

    `context` is the trusted launcher's declared execution context, not evidence
    that a host is remote. The bulk plan must bind the context, enable boolean
    and WANGY_LAP_REVIEW_SHA256; the launcher independently records its host.
    `optimizer_factory` is for trusted injected providers (pure fake in tests).
    """
    if not isinstance(inventory_row, dict) or not isinstance(limits or {}, dict):
        raise SourceOptionsError('source options require an inventory row and a limits mapping')
    if type(enable_reviewed_preprocessing_optimizers) is not bool:
        raise SourceOptionsError('optimizer enablement must be an explicit boolean')
    task = inventory_row.get('source_task_id')
    if not isinstance(task, str) or re.fullmatch(r'[A-Za-z0-9_-]+', task) is None:
        raise SourceOptionsError('invalid source task identifier')
    configured = dict(limits or {})
    if 'preprocessing_seed' in configured and task not in ('lai2021', 'bettinelli2017', 'gualandi2012'):
        raise SourceOptionsError('a global preprocessing seed is not a reviewed source option')
    result = SourceCaptureOptions(configured, private_bindings={
        'source_options_version': 'frontier-source-options-v2', 'source_task_id': task,
        'declared_execution_context': context,
        'enable_reviewed_preprocessing_optimizers': enable_reviewed_preprocessing_optimizers,
        'source_asset_sha256': {}, 'source_verified': False, 'numerical_ready': False,
    })
    if task not in REVIEWED_SOURCE_SHA256:
        return result
    expected = REVIEWED_SOURCE_SHA256[task]
    if _source_sha(inventory_row) != expected:
        raise SourceOptionsError('task source differs from the exact reviewed source revision')
    relative = f'tasks/{task}/gurobi_code.py'
    _read_pinned(raw_source_root, relative, expected)
    result.private_bindings['source_asset_sha256'][relative] = expected
    result.private_bindings['source_revision'] = SOURCE_REVISION
    if task == 'potthoff2010':
        relative = f'tasks/{task}/release_contract.py'
        raw = _read_pinned(raw_source_root, relative, POTTHOFF_RELEASE_CONTRACT_SHA256, max_bytes=1024**2)
        translated = potthoff_source_module(raw, POTTHOFF_RELEASE_CONTRACT_SHA256)
        result.capture_kwargs['source_modules'] = {'release_contract': translated}
        result.private_bindings['source_asset_sha256'][relative] = POTTHOFF_RELEASE_CONTRACT_SHA256
        result.private_bindings['local_translation_sha256'] = translated.implementation_sha256
        result.private_bindings['formulation_scope'] = 'exact released finite-completion set-covering contract; full source checker remains separate'
    elif task in ('lai2021', 'bettinelli2017'):
        if configured.get('preprocessing_seed', 0) != 0:
            raise SourceOptionsError('this reviewed source option pins preprocessing seed 0')
        configured['preprocessing_seed'] = 0
        result.private_bindings.update(preprocessing_seed=0, python_hash_seed_required='0')
        from . import reviewed_preprocessing
        result.private_bindings['seed0_permission']=reviewed_preprocessing.reviewed_seed0_permission(task,expected,seed=0)
        result.private_bindings['seed0_review_implementation_sha256']=hashlib.sha256(Path(reviewed_preprocessing.__file__).read_bytes()).hexdigest()
        if task == 'lai2021':
            result.private_bindings['review_scope'] = 'source shuffle only prepares variable Start values; original distances/objective/constraints and native instance data unchanged'
        else:
            result.private_bindings['review_scope'] = 'source randomized true-clique cover: binary feasible set and objective require independent post-capture edge/domain/row/objective review'
            result.private_bindings['post_capture_review_required'] = 'validate_bettinelli_clique_ir'
            result.post_capture_validator = _validate_bettinelli
    elif task == 'gualandi2012':
        if configured.get('preprocessing_seed',0)!=0:
            raise SourceOptionsError('this reviewed source option pins preprocessing seed 0')
        from . import coloring_decode
        configured['preprocessing_seed']=0
        result.private_bindings.update(preprocessing_seed=0,python_hash_seed_required='0',
            seed0_permission=coloring_decode.gualandi_seed0_permission(expected,seed=0),
            seed0_review_implementation_sha256=hashlib.sha256(Path(coloring_decode.__file__).read_bytes()).hexdigest(),
            post_capture_review_required='derive_gualandi_bound_witnesses + review_gualandi_capture',
            review_scope='Private proper-coloring/clique certificates must prove captured bounds; chromatic optimum preserved, source/model incumbent objectives remain distinct',
            candidate_output_decoder='coloring_decode.decode_gualandi_candidate; generic duplicate source-name export remains unavailable')
        result.post_capture_validator=_validate_gualandi
    elif task == 'wangy2020':
        result.private_bindings['preprocessing_optimizer_review_sha256'] = WANGY_LAP_REVIEW_SHA256
        if enable_reviewed_preprocessing_optimizers:
            if context != 'company_cpu':
                raise SourceOptionsError('reviewed LAP optimization requires explicit company_cpu context')
            factory = optimizer_factory or scipy_lap_capability
            primitive = factory(review_sha256=WANGY_LAP_REVIEW_SHA256)
            if not isinstance(primitive, PreprocessingOptimizer) or primitive.review_sha256 != WANGY_LAP_REVIEW_SHA256:
                raise SourceOptionsError('reviewed LAP factory returned an unbound primitive')
            if optimizer_factory is None and primitive.test_fixture_only:
                raise SourceOptionsError('production LAP factory returned a test fixture')
            result.capture_kwargs['preprocessing_optimizers'] = {'linear_sum_assignment': primitive}
            result.private_bindings['preprocessing_optimizer'] = {
                'implementation': primitive.implementation, 'version': primitive.version,
                'implementation_sha256': primitive.implementation_sha256,
                'implementation_artifact': primitive.implementation_artifact,
                'test_fixture_only': primitive.test_fixture_only,
                'review_sha256': primitive.review_sha256, 'all_actual_calls_must_be_costed': True,
                'direct_LAP_solution_branch_is_not_static_model': True,
            }
        else:
            result.private_bindings['preprocessing_optimizer'] = {'enabled': False, 'default_closed': True}
    return result
