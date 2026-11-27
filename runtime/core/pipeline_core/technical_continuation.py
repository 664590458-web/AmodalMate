import copy
from pathlib import Path

from .storage import digest, read


POLICY = 'case_technical_continuation_v1'
CATEGORY = 'case_technical_pause'
SHARED = frozenset(('shared_storage', 'shared_authentication', 'workspace_isolation',
    'missing_dependency', 'engineering_preflight', 'worker_launch', 'shared_service',
    'version_integrity', 'experience_isolation'))


def binding():
    directory = Path(__file__).parent
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)),
        engineering_sha256=digest(directory / 'engineering.py'),
        queue_sha256=digest(directory / 'queue.py'),
        entrypoint_sha256=digest(directory / 'entrypoint.py'))


def enabled(record):
    value = record.get(POLICY)
    if value is None:
        return False
    if value != binding():
        raise ValueError('Technical continuation requires its exact frozen binding')
    return True


def shared_failure(value):
    if not isinstance(value, dict):
        return False
    if (value.get('scope') == 'batch' or value.get('category') in SHARED
            or value.get('errno') in (28, 122)
            or value.get('error_type') in ('PermissionError', 'ImportError', 'ModuleNotFoundError',
                'OSError', 'IOError', 'MemoryError', 'ConnectionError', 'TimeoutError')):
        return True
    text = ' '.join(str(value.get(key, '')) for key in ('reason', 'stop_reason', 'executor_log_tail')).lower()
    if any(marker in text for marker in ('no space left', 'disk quota', 'out of memory', 'cuda error',
            'cuda unavailable', 'driver error', 'hash mismatch', 'binding changed', 'isolation violation')):
        return True
    admission = value.get('capacity_admission')
    if isinstance(admission, dict) and admission.get('passed') is False:
        return True
    return any(shared_failure(item) for item in value.values() if isinstance(item, dict))


def classify_result(directory, state, result):
    directory = Path(directory)
    spec = read(directory / 'spec.json')
    if not enabled(spec):
        return result
    if result.get('completion') or result.get('retryable') or result.get('scope') == 'batch':
        return result
    if result.get('category') not in ('execution_error', 'program_error', 'technical_recovery_unresolved'):
        return result
    records = state.get('transactions', []) + state.get('attempts', []) + state.get('diagnostics', [])
    if any(row.get('status') in ('reserved', 'started', 'running', 'uncertain') for row in records):
        return dict(result, scope='batch', category='uncertain_execution')
    fault = state.get('engineering_fault') or state.get('execution_failure') or {}
    fault = framework_source_fault(spec, state, fault)
    evidence = fault.get('evidence', {})
    from .technical_revision import POLICY as revision_policy, binding as revision_binding
    revised = spec.get(revision_policy) is not None
    if revised and spec[revision_policy] != revision_binding():
        raise ValueError('Technical fault classification lost its revision binding')
    if shared_failure(fault) or shared_failure(result):
        return dict(result, scope='batch', technical_failure=fault)
    if state.get('status') == 'paused_engineering_fault':
        local = fault.get('category') in ('worker_execution', 'worker_output_contract', 'workload_exceeded')
        if revised:
            local = bool(fault.get('agent_correction')) or fault.get('category') == 'workload_exceeded'
        if fault.get('category') == 'missing_input_or_tool':
            local = False
        if not local or evidence.get('resource_observation', {}).get('stop_reason'):
            return dict(result, scope='batch', technical_failure=fault)
    elif state.get('status') == 'paused_evidence_delivery':
        reason = state.get('stop_reason', '')
        if not ('[Errno 2]' in reason and str(directory) + '/' in reason):
            return dict(result, scope='batch')
    elif revised and state.get('status') == 'paused_rule_delivery':
        return dict(result, scope='batch', technical_failure=fault)
    else:
        return result
    return dict(result, category=CATEGORY, original_category=result.get('category'), scope='case',
        retryable=False, geometry_verdict='not_established', technical_failure=fault,
        continuation_policy=POLICY, automatic_replay=False)


def framework_source_fault(spec, state, fault):
    from . import agent_quality
    evidence = fault.get('evidence', {})
    source = Path(agent_quality.__file__).resolve()
    attempt = next((row for row in state.get('attempts', []) if row.get('id') == fault.get('attempt')), {})
    if (state.get('status') != 'paused_engineering_fault' or fault.get('category') != 'worker_execution'
            or fault.get('location') != 'mm' or attempt.get('stage') != 'mm'
            or attempt.get('operation') != 'geometry_prior'
            or attempt.get('status') != 'technical_blocked'
            or evidence.get('error_type') != 'PermissionError'
            or evidence.get('reason') != 'Geometry-prior file access denied: ' + str(source)
            or spec.get(agent_quality.POLICY) != agent_quality.binding()):
        return fault
    normalized = copy.deepcopy(fault)
    normalized['evidence'].update(error_type='FrameworkVersionReadError',
        underlying_error_type='PermissionError', denied_framework_source=str(source),
        verified_source_sha256=spec[agent_quality.POLICY]['implementation_sha256'])
    if shared_failure(normalized):
        return fault
    normalized['framework_fault_classification'] = 'verified_self_source_read_denied'
    return normalized


def isolated(result, record):
    return (result.get('category') == CATEGORY and isinstance(record, dict) and enabled(record)
        and result.get('scope') == 'case' and result.get('retryable') is False
        and not shared_failure(result))
