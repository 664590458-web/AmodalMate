from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

from pathlib import Path
import subprocess
from unittest.mock import patch

from common import HERE, STAGES, digest, object_hash, read, save, verify
from execution_reliability_v1 import LOCK
import stability_reliability_v1 as previous
from ops.serial_stability_reliability_v1 import Controller as PreviousResidentController
from stability_runtime_bootstrap_v1 import cold_probe


POLICY = 'stability_runtime_v1'
FILES = ('stability_runtime_bootstrap_v1.py', 'stability_runtime_v1.py', 'stability_runtime_worker_v1.py',
    'stability_preserved_solid_v1.py', 'ops/stability_runtime_entry_v1.py', 'ops/resume_stability_runtime_v1.py')


def policy_binding():
    return dict(version=POLICY, workflow_version='v1', sources={name: digest(HERE / name) for name in FILES},
        geometry_thresholds_changed=False, automatic_acceptance=False, geometry_generation_replay=False)


def overlay_path(directory):
    return HERE / 'reports' / directory.name / POLICY / 'authorization.json'


def verify_binding(directory):
    spec = read(directory / 'spec.json')
    if spec.get(previous.POLICY) != previous.policy_binding():
        raise ValueError('Original stability policy changed')
    binding = policy_binding()
    if spec.get(POLICY) == binding:
        return binding
    record = read(overlay_path(directory))
    if (record.get('run') != str(directory.resolve()) or not record.get('user_authorization')
            or record.get('runtime_binding') != binding
            or record.get('spec_sha256') != digest(directory / 'spec.json')
            or record.get('release_sha256') != digest(directory / 'release.json')):
        raise ValueError('Explicit runtime recovery binding is missing or stale')
    for filename, checksum in read(directory / 'release.json')['files'].items():
        if digest(filename) != checksum:
            raise ValueError('Frozen original source changed: ' + filename)
    return binding


def authorize_recovery(directory, authorization):
    if not authorization.strip():
        raise ValueError('Explicit user authorization required')
    spec, state = read(directory / 'spec.json'), read(directory / 'state.json')
    if (state.get('status') != 'paused_needs_evidence' or spec.get(previous.POLICY) != previous.policy_binding()
            or any(row['status'] in ('started', 'reserved', 'uncertain') for row in state.get('transactions', []))
            or (directory / 'storage_archive.json').exists()):
        raise ValueError('Only reconciled, unarchived stability execution pauses can receive recovery')
    failures = []
    for folder in ('attempts', 'diagnostics'):
        for path in (directory / folder).glob('*/workspace/cases/*/failure.json'):
            failure = read(path)
            if (failure.get('error_type') == 'ModuleNotFoundError' and 'manifold3d' in failure.get('reason', '')
                    or failure.get('reason') == 'Bound new-run stability worker required'):
                failures.append(dict(path=str(path), sha256=digest(path), failure=failure))
    if not failures:
        raise ValueError('No matching recorded runtime failure; cannot authorize unrelated recovery')
    for filename, checksum in read(directory / 'release.json')['files'].items():
        if digest(filename) != checksum:
            raise ValueError('Frozen original source changed: ' + filename)
    for side, hashes in read(directory / 'inputs.json').items():
        verify(directory / ('input_' + side), hashes)
    record = dict(run=str(directory.resolve()), user_authorization=authorization,
        runtime_binding=policy_binding(), spec_sha256=digest(directory / 'spec.json'),
        release_sha256=digest(directory / 'release.json'), state_sha256_before=digest(directory / 'state.json'),
        original_failures=failures, dependency_probe=cold_probe(), old_failures_preserved=True,
        thresholds_changed=False, geometry_changed=False, automatic_resume=False)
    target = overlay_path(directory)
    if target.exists():
        verify_binding(directory)
        return read(target)
    save(target.parent / 'state_before.json', state)
    save(target, record)
    return record


def preserved_solid(backend):
    previous_attempt = backend.state.latest('solid')
    if not previous_attempt or previous_attempt['status'] != 'rejected':
        return None
    source = backend.root(previous_attempt)
    needed = ('failure.json', 'outputs/solid_repair_final/raw.npz', 'models/A_solid_repaired_final.glb',
        'outputs/solid_repair_v2/repair.json')
    if any(name not in previous_attempt['files'] or not (source / name).is_file() for name in needed):
        return None
    failure = read(source / 'failure.json')
    if failure.get('error_type') != 'ModuleNotFoundError' or 'manifold3d' not in failure.get('reason', ''):
        return None
    if (source / 'outputs/solid_repair_final/repair.json').exists():
        return None
    expected = {key: backend.state.data['current'][key] for key in STAGES[:STAGES.index('solid')]}
    if previous_attempt['dependencies'] != expected:
        return None
    verify(source, {name: previous_attempt['files'][name] for name in needed})
    return dict(attempt_id=previous_attempt['id'], source_root=str(source),
        files={name: previous_attempt['files'][name] for name in needed})


class BackendMixin:
    def reinspection_option(self, stage):
        if stage == 'solid':
            verify_binding(self.state.directory)
            if 'workflow_convergence_v1' in self.state.spec:
                from resource_validation_recovery_v1 import solid_option
                recovery = solid_option(self.state)
                if recovery['available']:
                    return recovery
            source = preserved_solid(self)
            if source:
                return dict(available=True, previous_attempt=source['attempt_id'], source_attempt=source['attempt_id'],
                    operation='reinspect', geometry_changed=False, automatic_acceptance=False,
                    reason='Preserved final mesh and GLB need the interrupted Boolean checks and independent solid inspection; no voxelization or generation.')
        return super().reinspection_option(stage)

    def run_worker(self, root, settings, name='worker'):
        binding = verify_binding(self.state.directory)
        original_run = subprocess.run
        source = None
        if settings.get('stage') == 'solid' and settings.get('operation') == 'reinspect':
            source_id = self.state.latest('solid').get('inspection_source_attempt')
            rows = self.state.data['attempts']
            source_attempt = next((row for row in rows if row['id'] == source_id), None)
            if source_attempt:
                with patch.object(self.state, 'latest', return_value=source_attempt):
                    source = preserved_solid(self)
                if not source and 'workflow_convergence_v1' in self.state.spec:
                    from resource_validation_recovery_v1 import solid_source
                    source = solid_source(self.state, source_attempt)
            if source_id and source_attempt is None:
                raise ValueError('Recorded solid source is missing before worker dispatch')

        def dispatch(command, *args, **kwargs):
            if (isinstance(command, (list, tuple)) and len(command) > 3
                    and Path(command[2]) == HERE / 'stability_worker_v1.py'):
                command = list(command)
                job = Path(command[-1])
                payload = read(job)
                payload[POLICY] = binding
                if source:
                    payload['preserved_solid_source'] = source
                save(job, payload)
                command[2] = str(HERE / 'stability_runtime_worker_v1.py')
            return original_run(command, *args, **kwargs)

        with LOCK, patch.object(subprocess, 'run', dispatch):
            return super().run_worker(root, settings, name)


class RuntimeMixin:
    def __init__(self, directory):
        verify_binding(Path(directory))
        super().__init__(directory)
        self.backend.__class__ = type('RuntimeBoundBackend', (BackendMixin, self.backend.__class__), {})

    def snapshot(self, role):
        messages = super().snapshot(role)
        messages[0]['content'] += ('\nThe CPU dependency loading and current-run diagnostic workspace routing have been repaired. '
            'Use existing diagnosis and review actions. If solid reinspection is available, reuse preserved geometry rather '
            'than generating or voxelizing again. A runtime repair does not accept geometry or overturn any earlier review.')
        return messages

    def execute(self, role, action, args):
        if (overlay_path(self.state.directory).exists() and action == 'execute_stage'
                and args.get('stage') in ('mm', 'trellis') and args.get('operation', 'default') == 'default'):
            raise PermissionError('Runtime recovery reuses existing generation; a new generation needs separate authorization')
        return super().execute(role, action, args)


class Controller(RuntimeMixin, previous.Controller):
    pass


class ResidentController(RuntimeMixin, PreviousResidentController):
    pass


def initialize_runtime(initializer, *args, **kwargs):
    probe = cold_probe()
    directory = Path(previous.initialize_stability(initializer, *args, **kwargs))
    spec, state, release = (read(directory / name) for name in ('spec.json', 'state.json', 'release.json'))
    spec[POLICY] = policy_binding()
    state['spec_hash'] = object_hash(spec)
    release['files'].update({str(HERE / name): digest(HERE / name) for name in FILES})
    save(directory / 'spec.json', spec)
    save(directory / 'state.json', state)
    save(directory / 'release.json', release)
    save(directory / 'runtime_dependency_probe.json', probe)
    return directory
