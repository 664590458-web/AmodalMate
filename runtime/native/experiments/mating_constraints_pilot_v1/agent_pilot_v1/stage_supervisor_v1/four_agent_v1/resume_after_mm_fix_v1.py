from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import copy
import math
from pathlib import Path
import subprocess
import time
from contextlib import contextmanager
from unittest.mock import patch

from common import HERE, digest, object_hash, read, save, verify
from execution_reliability_v1 import LOCK
from resource_budget import validate
from state import State
import legacy_runtime_recovery_v1 as legacy
import mm_review_efficiency_v1 as review
import reliable_transport_v1 as transport


POLICY = 'resume_after_mm_fix_v1'
FILES = ('resume_after_mm_fix_v1.py', 'resume_after_mm_fix_worker_v1.py',
    )
WORKERS = ('stability_runtime_worker_v1.py', 'legacy_runtime_worker_v1.py', 'mm_review_worker_v1.py')
INSTRUCTIONS = '''The user explicitly authorized continuing this unfinished v1 example after the runtime/MM fixes.
Use existing accepted upstream artifacts; no generation is requested just because execution allowance was added.
Keep all original usage, rejected attempts and independent geometry/body/assembly checks. The additional request,
reported-token and active-time allowance is bounded and recorded separately. Generation ceilings are unchanged.
The deferred-validation execution path now uses the SAME repair-tools failure-reference contract scope used at
approval and execution. An earlier mismatch caused by checking outside that scope is not a changed approved
region and does not require remeshing or a new repair approval. Actual plan, region, failure-reference or artifact
changes still fail. Only the consulted assembly agent may resolve supported unknown checks, and global still
must approve the final handoff. This execution correction itself is not experimental progress or acceptance.
For genuine unresolved geometry, choose a materially different supported action or pause this example; do not
spend the extra allowance repeating the same failed action or regenerating already accepted upstream outputs.'''


ARCHIVED_DRIVER = 'ops/continue_after_mm_fix_v1.py'
ARCHIVED_SHA256 = '56f9e37062a6a1260ffbc9be59ba4af1cc9160227e642f8dcdfa7c16fd91eef1'


def archived_driver(required=False):
    path = HERE / ARCHIVED_DRIVER
    if required or path.exists() or path.is_symlink():
        if path.is_symlink() or not path.is_file() or digest(path) != ARCHIVED_SHA256:
            raise ValueError('Missing or changed historical continuation driver: ' + ARCHIVED_DRIVER)
    return {ARCHIVED_DRIVER: ARCHIVED_SHA256}


def binding():
    return dict(version=POLICY, workflow_version='v1', legacy=legacy.binding(), mm_review=review.policy_binding(),
        archived_driver=archived_driver(), sources={name: digest(HERE / name) for name in FILES}, geometry_thresholds_changed=False,
        automatic_acceptance=False, generation_allowance_added=False, additional_retry_statuses=[520])


def record_directory(directory):
    return HERE / 'reports' / Path(directory).name / POLICY


def base_info(directory):
    directory = Path(directory)
    if (review.record_directory(directory) / 'authorization.json').exists():
        review.verify_binding(directory)
        authorization = read(review.record_directory(directory) / 'authorization.json')
        previous = review.record_directory(directory) / 'activation.json'
        family = 'review_' + authorization['family']
    else:
        legacy.verify_binding(directory)
        previous = legacy.record_directory(directory) / 'activation.json'
        family = 'legacy'
    if not previous.is_file():
        raise ValueError('Only a previously activated, explicitly authorized continuation can be resumed')
    return dict(family=family, activation=str(previous), activation_sha256=digest(previous),
        limits=read(previous)['effective_limits'])


def eligible(state):
    if (state.data['status'] not in ('paused_needs_evidence', 'paused_resource_budget', 'paused_external_service')
            or (state.directory / 'storage_archive.json').exists()):
        raise ValueError('Only an unfinished reconciled, unarchived run may continue')
    reconciled = {row['transaction_id'] for row in failed_metadata_transactions(state)}
    if any(row['status'] in ('reserved', 'started', 'uncertain') and row.get('id') not in reconciled
            for row in state.data['transactions']):
        raise ValueError('An uncertain transaction cannot be replayed')
    if any(row['status'] == 'running' for row in state.data['attempts']):
        raise ValueError('A running attempt must be reconciled before continuation')
    if state.data['status'] == 'paused_external_service' and not safely_failed_request(state):
        raise ValueError('Only an explicitly failed pre-dispatch request may be resumed')


def failed_metadata_transactions(state):
    records = []
    for transaction in state.data['transactions']:
        if (transaction.get('status') != 'started' or transaction.get('role') != 'assembly'
                or transaction.get('action') != 'return_advice'
                or 'deferred_validation' not in transaction.get('arguments', {})):
            continue
        matches = [dict(index=index, record=row) for index, row in enumerate(state.data.get('histories', {}).get('assembly', []))
            if row.get('action') == 'return_advice' and row.get('arguments') == transaction['arguments']
            and row.get('result') == dict(status='rejected_by_controller',
                reason='Approved repair region or execution contract changed', error_type='ValueError')]
        subsequent = any(row.get('id', -1) > transaction['id'] and row['status'] == 'completed'
            for row in state.data['transactions'])
        if len(matches) == 1 and subsequent:
            records.append(dict(transaction_id=transaction['id'], history_index=matches[0]['index'],
                history_sha256=object_hash(matches[0]['record']), result=copy.deepcopy(matches[0]['record']['result'])))
    return records


def safely_failed_request(state):
    transactions = state.data.get('transactions', [])
    if not transactions or transactions[-1]['status'] != 'failed' or transactions[-1].get('action') is not None:
        return False
    path = state.directory / 'agents' / transactions[-1]['role'] / 'api_ledger.json'
    ledger = read(path) if path.is_file() else []
    return bool(ledger and ledger[-1].get('status') == 'failed' and ledger[-1].get('tool_executed') is False
        and (ledger[-1].get('http_status') in (*transport.RETRY_STATUSES, 520) or ledger[-1].get('retry_exhausted')))


@contextmanager
def decision_scope():
    import runtime
    original_hash = runtime.object_hash

    def execution_hash(value):
        if (isinstance(value, list) and len(value) == 5 and value[0] == 'v11_engaged_slab_validation'
                and value[3] == 'return_advice' and isinstance(value[4], dict) and 'deferred_validation' in value[4]):
            return original_hash([POLICY, value])
        return original_hash(value)

    with LOCK, patch.object(transport, 'RETRY_STATUSES', tuple(sorted(set(transport.RETRY_STATUSES) | {520}))), \
            patch.object(runtime, 'object_hash', execution_hash):
        yield


def validate_allowance(allowance):
    if (not isinstance(allowance, dict) or set(allowance) != {'model_requests', 'reported_tokens', 'elapsed_seconds'}
            or any(type(value) is not int or value <= 0 for value in allowance.values())):
        raise ValueError('Exactly three positive, bounded non-generation allowances are required')
    ceilings = dict(model_requests=120, reported_tokens=4000000, elapsed_seconds=10800)
    if any(allowance[key] > ceilings[key] for key in ceilings):
        raise ValueError('Additional allowance must not exceed one original single-case window')
    return dict(allowance)


def authorize(directory, statement, allowance):
    archived_driver(required=True)
    directory = Path(directory)
    if not isinstance(statement, str) or not statement.strip():
        raise ValueError('Explicit user authorization required')
    allowance = validate_allowance(allowance)
    state = State(directory)
    eligible(state)
    base = base_info(directory)
    for side, hashes in read(directory / 'inputs.json').items():
        verify(directory / ('input_' + side), hashes)
    destination = record_directory(directory)
    if (destination / 'authorization.json').exists():
        raise FileExistsError('This bounded continuation is one-shot; never overwrite its authorization')
    record = dict(run=str(directory.resolve()), user_authorization=statement, binding=binding(),
        spec_sha256=digest(directory / 'spec.json'), release_sha256=digest(directory / 'release.json'),
        state_sha256_before=digest(directory / 'state.json'), base=base, allowance=allowance,
        counters_reset=False, automatic_acceptance=False, created_at=time.time())
    save(destination / 'state_before.json', state.data)
    save(destination / 'authorization.json', record)
    return record


def verify_binding(directory):
    archived_driver(required=True)
    directory = Path(directory)
    record = read(record_directory(directory) / 'authorization.json')
    if (record.get('run') != str(directory.resolve()) or not record.get('user_authorization')
            or record.get('binding') != binding() or record['base'] != base_info(directory)
            or record['spec_sha256'] != digest(directory / 'spec.json')
            or record['release_sha256'] != digest(directory / 'release.json')):
        raise ValueError('Explicit bounded continuation binding changed')
    validate_allowance(record['allowance'])
    for filename, checksum in read(directory / 'release.json')['files'].items():
        if digest(filename) != checksum:
            raise ValueError('Original frozen source changed: ' + filename)
    return record


def limits_for(record, baseline, activated, started):
    limits = copy.deepcopy(record['base']['limits'])
    for key in ('model_requests', 'reported_tokens'):
        limits[key] = baseline[key] + record['allowance'][key]
    limits['elapsed_seconds'] = math.ceil(activated - started + record['allowance']['elapsed_seconds'])
    return validate(limits)


def activation(directory):
    record = verify_binding(directory)
    active = read(record_directory(directory) / 'activation.json')
    if (active['authorization_sha256'] != digest(record_directory(directory) / 'authorization.json')
            or active['effective_limits'] != limits_for(record, active['baseline_usage'],
                active['activated_at'], active['original_started_at'])):
        raise ValueError('Recorded continuation limits changed')
    return active


class BackendMixin:
    def run_worker(self, root, settings, name='worker'):
        active = activation(self.state.directory)
        original_run = subprocess.run

        def dispatch(command, *args, **kwargs):
            if (isinstance(command, (list, tuple)) and len(command) > 3
                    and Path(command[2]).name in WORKERS):
                command = list(command)
                job = Path(command[-1])
                payload = read(job)
                payload.update({POLICY: binding(), 'bounded_resume_delegate': Path(command[2]).name,
                    'bounded_resume_activation_sha256': digest(record_directory(self.state.directory) / 'activation.json')})
                if active['effective_limits'] != self.state.spec['resource_limits']:
                    raise ValueError('Controller and worker continuation limits differ')
                save(job, payload)
                command[2] = str(HERE / 'resume_after_mm_fix_worker_v1.py')
            return original_run(command, *args, **kwargs)

        with LOCK, patch.object(subprocess, 'run', dispatch):
            return super().run_worker(root, settings, name)


class ContinuationMixin:
    def live(self):
        try:
            with decision_scope():
                return super().live()
        except transport.RequestUnavailable:
            if self.state.data['status'] != 'paused_external_service' or not safely_failed_request(self.state):
                raise
            return self.state.data['status']

    def snapshot(self, role):
        verify_binding(self.state.directory)
        messages = copy.deepcopy(super().snapshot(role))
        messages[0]['content'] += '\n' + INSTRUCTIONS
        return messages

    def execute(self, role, action, args):
        verify_binding(self.state.directory)
        if 'deferred_validation' in args:
            transactions = {row['id']: row for row in self.state.data.get('transactions', [])}
            try:
                with self._reference_scope():
                    return super().execute(role, action, args)
            except Exception:
                for index, row in enumerate(self.state.data.get('transactions', [])):
                    original = transactions.get(row['id'])
                    if original is not None and original is not row:
                        original.clear()
                        original.update(row)
                        self.state.data['transactions'][index] = original
                self.state.commit()
                raise
        return super().execute(role, action, args)


def controller(directory):
    record = verify_binding(directory)
    family = record['base']['family']
    if family == 'review_runtime':
        result = review.ResidentController(directory)
    elif family == 'review_legacy':
        result = review.legacy_controller(directory)
    elif family == 'legacy':
        result = legacy.Controller(directory)
    else:
        raise ValueError('Unknown frozen continuation family')
    result.__class__ = type('BoundedContinuationController', (ContinuationMixin, result.__class__), {})
    result.backend.__class__ = type('BoundedContinuationBackend', (BackendMixin, result.backend.__class__), {})
    return result


def activate(directory):
    record = verify_binding(directory)
    destination = record_directory(directory)
    if (destination / 'activation.json').exists() or digest(directory / 'state.json') != record['state_sha256_before']:
        raise ValueError('Continuation already activated or source state changed')
    result = controller(directory)
    state = result.state
    eligible(state)
    activated = time.time()
    baseline = legacy.usage(state)
    started = state.data['transactions'][0]['started_at'] if state.data['transactions'] else activated
    limits = limits_for(record, baseline, activated, started)
    save(destination / 'activation.json', dict(activated_at=activated, baseline_usage=baseline,
        effective_limits=limits, original_started_at=started, counters_reset=False,
        authorization_sha256=digest(destination / 'authorization.json')))
    state.spec['resource_limits'] = limits
    reconciliations = failed_metadata_transactions(state)
    for reconciliation in reconciliations:
        transaction = next(row for row in state.data['transactions'] if row['id'] == reconciliation['transaction_id'])
        transaction.update(status='completed', result=reconciliation['result'],
            metadata_failure_reconciliation=dict(at=activated, original_status='started',
                history_index=reconciliation['history_index'], history_sha256=reconciliation['history_sha256'],
                automatic_replay=False, geometry_modified=False))
    previous_stop = dict(status=state.data['status'], reason=state.data.get('stop_reason'),
        resource_budget_stop=state.data.get('resource_budget_stop'))
    state.data.update(status='active', stop_reason=None, stalled_actions=0, no_progress_escalated=False)
    for key in ('resource_budget_stop', 'reliability_progress', 'no_progress_consultation_limit'):
        state.data.pop(key, None)
    state.data.setdefault('events', []).append(dict(kind=POLICY, at=activated, previous_stop=previous_stop,
        allowance=record['allowance'], record=str(destination), geometry_changed=False, counters_reset=False,
        reconciled_metadata_transactions=[row['transaction_id'] for row in reconciliations]))
    state.data['directive'] = (state.data.get('directive') or '') + '\n' + INSTRUCTIONS
    state.commit()
    return result
