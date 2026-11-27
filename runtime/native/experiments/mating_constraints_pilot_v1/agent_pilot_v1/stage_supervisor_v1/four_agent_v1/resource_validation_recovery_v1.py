from pathlib import Path

from common import STAGES, digest, read, verify
from unattended_execution_v1 import same_process


RECOVERY_SECONDS = 3600
SOLID_MEMORY_GIB = 96
HOST_RESERVE_GIB = 64


def resource_failure(state, attempt):
    if not attempt or attempt.get('status') not in ('awaiting_review', 'rejected'):
        return None
    fault = attempt.get('receipt', {}).get('evidence', {})
    record_path = Path(fault.get('worker_record', '/missing'))
    root = state.directory / 'attempts' / attempt['id'] / 'workspace/cases' / state.spec['case_id']
    if (fault.get('error_type') != 'ExecutionResourceFailure'
            or fault.get('category') not in ('worker_memory', 'worker_timeout')
            or not record_path.is_file() or record_path.is_symlink()
            or not record_path.resolve().is_relative_to(state.directory / 'unattended/workers')):
        return None
    record = read(record_path)
    job = Path(record.get('job', '/missing'))
    if (record.get('state') != 'failed' or record.get('root') != str(root)
            or record.get('stage') != attempt['stage'] or record.get('category') != fault['category']
            or same_process(record.get('process')) or not job.is_file() or job.is_symlink()
            or not job.resolve().is_relative_to(root.parents[2]) or digest(job) != record.get('job_sha256')):
        return None
    expected = {stage: state.data['current'][stage] for stage in STAGES[:STAGES.index(attempt['stage'])]}
    if attempt.get('dependencies') != expected:
        return None
    for stage, identity in expected.items():
        upstream = state.latest(stage)
        if identity is None and stage == 'repair':
            continue
        if not upstream or upstream['id'] != identity or upstream['status'] != 'accepted':
            return None
    verify(root, attempt['files'])
    return dict(record=record, job=read(job), root=root)


def solid_source(state, attempt=None):
    attempt = attempt or state.latest('solid')
    failure = resource_failure(state, attempt)
    if (not failure or attempt['stage'] != 'solid' or failure['record']['phase'] != 'execute'
            or failure['job'].get('operation') not in ('default', 'novel', 'known')):
        return None
    root = failure['root']
    names = ('failure.json', 'outputs/solid_repair_final/raw.npz', 'models/A_solid_repaired_final.glb',
        'outputs/scale_then_axis_v1/observation/scale_only.json')
    compaction_interrupted = (root / 'outputs/solid_repair_final/repair.json').exists()
    if compaction_interrupted:
        work = root / 'outputs/solid_repair_final/compaction_work'
        checkpoints = list(work.glob('*/checkpoint.json'))
        if (not checkpoints or (root / 'outputs/solid_repair_final/compaction.json').exists()
                or (work / 'commit.json').exists()):
            return None
        from solid_compaction_v1 import policy
        raw_hash = attempt['files'].get('outputs/solid_repair_final/raw.npz')
        scale = read(root / 'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit']
        valid = [path for path in checkpoints if read(path).get('basis') ==
            dict(source_sha256=raw_hash, scale=scale, policy=policy())]
        if len(valid) != 1:
            return None
        names += ('outputs/solid_repair_final/repair.json', str(valid[0].relative_to(root)))
    elif failure['job'].get('operation') == 'default':
        names += ('outputs/solid_repair_v2/repair.json', 'outputs/solid_repair_v2/voxelization.json',
            'outputs/official_geometry_standard/G4/raw.npz')
    else:
        return None
    if any(name not in attempt['files'] or not (root / name).is_file() or (root / name).is_symlink() for name in names):
        return None
    result = dict(attempt_id=attempt['id'], source_root=str(root),
        files={name: attempt['files'][name] for name in names}, resource_recovery=True,
        worker_record=failure['record']['id'], geometry_changed=False,
        validation_seconds=RECOVERY_SECONDS, memory_gib=SOLID_MEMORY_GIB)
    if compaction_interrupted:
        result['compaction_interrupted_original_retained'] = True
    return result


def solid_option(state):
    source = solid_source(state)
    if not source:
        return dict(available=False)
    return dict(available=True, previous_attempt=source['attempt_id'], source_attempt=source['attempt_id'],
        operation='reinspect', action='reinspect_stage', stage='solid', geometry_changed=False,
        validation_incomplete=True, automatic_acceptance=False,
        reason='Default solid mesh and export are preserved under hashes, but execute-phase validation exhausted '
            'resources. Reinspect resumes all original topology/Boolean/export and independent checks with '
            'a bounded 96 GiB/3600 second recovery allowance; no voxelization or generation is repeated. '
            'If optional compaction was interrupted, reinspection validates the unchanged original solid; '
            'it does not promote an unvalidated simplified candidate or replay the failed optimization.')


def export_option(backend):
    state = backend.state
    previous = state.latest('assembly')
    failure = resource_failure(state, previous)
    if not failure or previous.get('export_retry_of') or failure['record']['phase'] != 'execute':
        return dict(available=False)
    root = failure['root']
    relative = 'outputs/stage_assembly/search_checkpoint.json'
    checkpoint_path = root / relative
    if (not checkpoint_path.is_file() or checkpoint_path.is_symlink()
            or previous['files'].get(relative) != digest(checkpoint_path)
            or (root / 'outputs/stage_assembly/results.json').exists()):
        return dict(available=False)
    from assembly_compute_v1 import input_basis
    checkpoint = read(checkpoint_path)
    if checkpoint.get('basis') != input_basis(root) or not any(row.get('static_pass') is True for row in checkpoint.get('records', [])):
        return dict(available=False)
    for stage in previous['dependencies']:
        upstream = state.latest(stage)
        if upstream:
            verify(backend.root(upstream), upstream['files'])
    for side in ('A', 'B'):
        verify(state.directory / ('input_' + side), read(state.directory / 'inputs.json')[side])
    if digest(state.directory / 'input_B/B_full.ply') != checkpoint['basis']['files']['inputs/B_full.ply']:
        return dict(available=False)
    return dict(available=True, source_attempt=previous['id'], checkpoint_sha256=digest(checkpoint_path),
        automatic_acceptance=False, final_export_checks_required=True, resource_recovery=True,
        geometry_changed=False, validation_seconds=RECOVERY_SECONDS,
        reason='Resource-failed execute phase has an exact compatible search checkpoint. Retry only export '
            'and all validation with unchanged poses; no search, geometry change or automatic acceptance.')


def execution_limits(directory, payload, limits):
    if payload.get('operation') not in ('reinspect', 'retry_export'):
        return limits
    if 'workflow_convergence_v1' not in read(Path(directory) / 'spec.json'):
        return limits
    from state import State
    state = State(directory)
    latest = state.latest(payload.get('stage'))
    source_id = (latest or {}).get('inspection_source_attempt') or (latest or {}).get('export_retry_of')
    source = next((row for row in state.data['attempts'] if row['id'] == source_id), None)
    if not resource_failure(state, source):
        return limits
    values = dict(limits, worker_seconds=max(limits['worker_seconds'], RECOVERY_SECONDS),
        inspection_seconds=max(limits['inspection_seconds'], RECOVERY_SECONDS))
    if payload.get('stage') == 'solid':
        available = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
            if line.startswith('MemAvailable:'))
        if available < (SOLID_MEMORY_GIB + HOST_RESERVE_GIB) * 1024**3:
            raise RuntimeError('Insufficient host memory for bounded preserved-solid validation; do not regenerate')
        values['worker_memory_gib'] = max(limits['worker_memory_gib'], SOLID_MEMORY_GIB)
    return values
