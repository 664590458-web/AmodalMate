from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import copy
import math
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

from common import HERE, ROLES, digest, manifest, object_hash, read, save, verify
from execution_reliability_v1 import LOCK
from ops.serial_repair_tools_v1 import Controller as OriginalResidentController
from resource_budget import validate
from state import State
from stability_runtime_bootstrap_v1 import cold_probe
import stability_reliability_v1 as stability
import stability_runtime_v1 as runtime


POLICY = 'legacy_runtime_recovery_v1'
FILES = ('legacy_runtime_recovery_v1.py', 'legacy_runtime_worker_v1.py', )


ARCHIVED_DRIVER = 'ops/continue_legacy_runtime_v1.py'
ARCHIVED_SHA256 = '6dd5fcbf3473b8543e3e2c0ba171ac94a89c72c701ef96c474263f29083cfb90'


def archived_driver(required=False):
    path = HERE / ARCHIVED_DRIVER
    if required or path.exists() or path.is_symlink():
        if path.is_symlink() or not path.is_file() or digest(path) != ARCHIVED_SHA256:
            raise ValueError('Missing or changed historical continuation driver: ' + ARCHIVED_DRIVER)
    return {ARCHIVED_DRIVER: ARCHIVED_SHA256}


def binding():
    return dict(version=POLICY, workflow_version='v1', runtime=runtime.policy_binding(),
        stability=stability.policy_binding(), archived_driver=archived_driver(), sources={name: digest(HERE / name) for name in FILES},
        geometry_thresholds_changed=False, automatic_acceptance=False)


def record_directory(directory):
    return HERE / 'reports' / directory.name / POLICY


def verify_binding(directory):
    archived_driver(required=True)
    directory = Path(directory)
    record = read(record_directory(directory) / 'authorization.json')
    if (record['run'] != str(directory.resolve()) or not record['user_authorization']
            or record['binding'] != binding() or record['spec_sha256'] != digest(directory / 'spec.json')
            or record['release_sha256'] != digest(directory / 'release.json')):
        raise ValueError('Explicit legacy recovery binding is missing or stale')
    for filename, checksum in read(directory / 'release.json')['files'].items():
        if digest(filename) != checksum:
            raise ValueError('Original frozen source changed: ' + filename)
    return record['binding']


def authorize(directory, authorization, original_result):
    archived_driver(required=True)
    directory = Path(directory)
    state = State(directory)
    if not authorization.strip() or stability.POLICY in state.spec:
        raise ValueError('Explicit authorization for an earlier frozen v1 run is required')
    if state.data['status'] not in ('paused_needs_evidence', 'paused_resource_budget', 'active'):
        raise ValueError('Only unfinished legacy runs may receive continuation')
    unfinished = [row for row in state.data['transactions'] if row['status'] in ('reserved', 'started', 'uncertain')]
    running = [row for row in state.data['attempts'] if row['status'] == 'running']
    interrupted = original_result.get('status') == 'execution_interrupted'
    if state.data['status'] == 'active' and not interrupted:
        raise ValueError('A live or unaccounted controller cannot be continued')
    if unfinished or running:
        if (not interrupted or len(unfinished) != 1 or len(running) != 1
                or unfinished[0].get('action') != 'execute_stage' or unfinished[0].get('role') != 'assembly'
                or unfinished[0].get('arguments', {}).get('stage') != 'assembly' or running[0]['stage'] != 'assembly'):
            raise ValueError('Only a confirmed terminated CPU assembly can be reconciled; never replay uncertain generation')
    for filename, checksum in read(directory / 'release.json')['files'].items():
        if digest(filename) != checksum:
            raise ValueError('Original frozen source changed: ' + filename)
    for side, hashes in read(directory / 'inputs.json').items():
        verify(directory / ('input_' + side), hashes)
    destination = record_directory(directory)
    if (destination / 'authorization.json').exists():
        verify_binding(directory)
        return read(destination / 'authorization.json')
    record = dict(run=str(directory.resolve()), user_authorization=authorization, binding=binding(),
        spec_sha256=digest(directory / 'spec.json'), release_sha256=digest(directory / 'release.json'),
        state_sha256_before=digest(directory / 'state.json'), allowance=validate(state.spec['resource_limits']),
        original_result=original_result, interrupted_cpu_assembly=interrupted and bool(running),
        dependency_probe=cold_probe(), original_budget_retained=True, new_bounded_slice=True,
        automatic_resume=False, created_at=time.time())
    save(destination / 'state_before.json', state.data)
    save(destination / 'authorization.json', record)
    return record


def usage(state):
    ledger = []
    for role in ROLES:
        path = state.directory / 'agents' / role / 'api_ledger.json'
        if path.exists():
            ledger.extend(read(path))
    return dict(model_requests=len(ledger), reported_tokens=sum((row.get('usage') or {}).get('total_tokens', 0) for row in ledger),
        mm_attempts=sum(row['stage'] == 'mm' and row.get('operation') != 'geometry_prior' for row in state.data['attempts']),
        trellis_attempts=sum(row['stage'] == 'trellis' and row.get('operation') != 'geometry_prior' for row in state.data['attempts']))


def effective_limits(state, allowance, activated):
    baseline = usage(state)
    limits = {key: baseline[key] + allowance[key] for key in baseline}
    started = state.data['transactions'][0]['started_at'] if state.data['transactions'] else activated
    limits['elapsed_seconds'] = math.ceil(activated - started + allowance['elapsed_seconds'])
    return baseline, validate(limits)


def activation(directory):
    record = read(record_directory(directory) / 'activation.json')
    authorization = read(record_directory(directory) / 'authorization.json')
    if (record['authorization_sha256'] != digest(record_directory(directory) / 'authorization.json')
            or record['allowance'] != authorization['allowance']):
        raise ValueError('Continuation activation changed its authorization')
    expected = {key: record['baseline_usage'][key] + record['allowance'][key] for key in record['baseline_usage']}
    expected['elapsed_seconds'] = math.ceil(record['activated_at'] - record['original_started_at'] + record['allowance']['elapsed_seconds'])
    if record['effective_limits'] != validate(expected):
        raise ValueError('Continuation budget exceeds its recorded allowance')
    return record


def activate(directory):
    verify_binding(directory)
    destination = record_directory(directory)
    record = read(destination / 'authorization.json')
    if (destination / 'activation.json').exists() or digest(directory / 'state.json') != record['state_sha256_before']:
        raise ValueError('Continuation already started or original state changed; do not replay')
    state = State(directory)
    activated = time.time()
    baseline, limits = effective_limits(state, record['allowance'], activated)
    save(destination / 'activation.json', dict(authorization_sha256=digest(destination / 'authorization.json'),
        activated_at=activated, allowance=record['allowance'], baseline_usage=baseline,
        effective_limits=limits, original_started_at=state.data['transactions'][0]['started_at'],
        original_limits=state.spec['resource_limits'], counters_reset=False))
    if record['interrupted_cpu_assembly']:
        previous = next(row for row in state.data['attempts'] if row['status'] == 'running')
        root = directory / 'attempts' / previous['id'] / 'workspace/cases' / state.spec['case_id']
        files = manifest(root)
        previous.update(status='rejected', files=files, artifact_hash=object_hash(files),
            receipt=dict(hard_pass=False, checks=dict(worker_completed=False), media=[],
                evidence=dict(execution_interrupted=True, geometry_assessed=False,
                    reason='Earlier supervisor terminated this CPU attempt; preserved evidence is not acceptance')))
        for transaction in state.data['transactions']:
            if transaction['status'] in ('reserved', 'started', 'uncertain'):
                transaction.update(status='infrastructure_failure_reconciled',
                    reconciliation=dict(at=activated, original_status=transaction['status'], automatic_replay=False))
        state.data['pending'] = dict(kind='escalation', source_role='assembly', from_stage='assembly', target_stage='assembly',
            reason='Earlier CPU assembly was terminated by its supervisor; no geometry verdict exists for the interrupted attempt.',
            suggested_action='Review the preserved execution evidence and excessive workload before choosing the next action; do not replay automatically.')
    state.data.update(status='active', stop_reason=None, stalled_actions=0, no_progress_escalated=False)
    state.data.pop('reliability_progress', None)
    state.data.pop('no_progress_consultation_limit', None)
    state.data['directive'] = (state.data.get('directive') or '') + (
        '\nUser explicitly authorized completing this unfinished example with a separately recorded bounded continuation. '
        'Original results and usage counters remain recorded; this continuation has its own added allowance. '
        'Use the repaired diagnostic image delivery, visible-color eligibility, deferred-validation reconciliation, '
        'CPU dependency loading and workspaces. Keep original visible_geometry_v1, B/GT boundaries and independent checks. '
        'Preserve accepted upstream outputs; do not regenerate them simply because budget was added. '
        'For an unsupported geometry proposal, devise a genuinely different evidence-supported method rather than repeat it. '
        'Earlier CPU interruption is not a geometry verdict; diagnose excessive mesh workload before repeating costly checks. '
        'Specialists own proposals and acceptance programs; global still owns final review. Infrastructure migration is not experimental success.')
    state.data.setdefault('events', []).append(dict(kind=POLICY, at=activated, record=str(destination),
        new_allowance=record['allowance'], prior_state=str(destination / 'state_before.json'), geometry_changed=False))
    state.commit()
    return activation(directory)


class BackendMixin:
    def reinspection_option(self, stage):
        with LOCK, patch.object(runtime, 'verify_binding', verify_binding):
            return super().reinspection_option(stage)

    def run_worker(self, root, settings, name='worker'):
        original_run = subprocess.run

        def dispatch(command, *args, **kwargs):
            if isinstance(command, (list, tuple)) and len(command) > 3 and Path(command[2]) == HERE / 'stability_runtime_worker_v1.py':
                command = list(command)
                command[2] = str(HERE / 'legacy_runtime_worker_v1.py')
            return original_run(command, *args, **kwargs)

        with LOCK, patch.object(runtime, 'verify_binding', verify_binding), patch.object(subprocess, 'run', dispatch):
            return super().run_worker(root, settings, name)


class Controller(runtime.RuntimeMixin, stability.StabilityMixin, OriginalResidentController):
    def __init__(self, directory):
        verify_binding(Path(directory))
        OriginalResidentController.__init__(self, directory)
        self.state.spec[stability.POLICY] = stability.policy_binding()
        if (record_directory(Path(directory)) / 'activation.json').exists():
            self.state.spec['resource_limits'] = copy.deepcopy(activation(Path(directory))['effective_limits'])
        self.backend.__class__ = type('LegacyRecoveryBackend',
            (BackendMixin, runtime.BackendMixin, stability.BackendMixin, self.backend.__class__), {})
