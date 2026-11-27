from pathlib import Path

from . import solid_capacity
from .storage import digest, read


GRANT = 'solid_resource_retry_authorization'


def retry_allowed(state, attempt, operation):
    grant = state.data.get(GRANT)
    if (not grant or operation != 'default' or attempt.get('stage') != 'solid'
            or attempt.get('status') != 'technical_blocked' or not solid_capacity.enabled(state.spec)):
        return False
    try:
        return verify(state, attempt, grant)
    except (OSError, ValueError, TypeError, KeyError):
        return False


def verify(state, attempt, grant):
    if (grant['run'] != str(state.directory) or grant['spec_sha256'] != digest(state.directory / 'spec.json')
            or grant['failed_attempt'] != attempt['id']
            or grant['next_attempt'] != 'solid_%03d' % sum(row['stage'] == 'solid' for row in state.data['attempts'])):
        return False
    proof = Path(grant['proof'])
    if proof.is_symlink() or digest(proof) != grant['proof_sha256']:
        return False
    approved = read(proof)
    if (approved.get('authorization') != grant['authorization'] or not grant['authorization']
            or approved.get('run') != str(state.directory) or approved.get('fault_fingerprint') != grant['fault_fingerprint']):
        return False
    record_path = Path(grant['worker_record'])
    if (record_path.parent != state.directory / 'unattended/workers' or record_path.is_symlink()
            or digest(record_path) != grant['worker_sha256']
            or attempt.get('receipt', {}).get('evidence', {}).get('worker_record') != str(record_path)):
        return False
    record = read(record_path)
    admission = record.get('capacity_admission', {})
    if (record.get('state') != 'failed' or record.get('returncode') != 125 or record.get('process')
            or record.get('category') != 'worker_execution' or record.get('phase') != 'execute'
            or record.get('stage') != 'solid' or admission.get('passed') is not False):
        return False
    if not (admission['free_disk_bytes'] < admission['minimum_free_disk_bytes']
            or admission['available_memory_bytes'] < admission['minimum_available_memory_bytes']):
        return False
    job_path = state.directory / 'attempts' / attempt['id'] / 'worker_job.json'
    if str(job_path) != record['job'] or digest(job_path) != record['job_sha256']:
        return False
    job = read(job_path)
    root = state.directory / 'attempts' / attempt['id'] / 'workspace/cases' / state.spec['case_id']
    if (root.resolve() != root or str(root) != record['root'] or str(root) != job.get('root')
            or job.get('stage') != 'solid' or job.get('operation') != 'default'
            or (root / 'worker_result.json').exists()
            or (root / 'outputs/solid_repair_final/raw.npz').exists()):
        return False
    faults = state.data.get('engineering_faults', [])
    if not any(row.get('fingerprint') == grant['fault_fingerprint'] and row.get('attempt') == attempt['id']
            and row.get('category') == 'worker_execution' for row in faults):
        return False
    artifacts = {row['id']: row.get('artifact_hash') for row in state.data['attempts']}
    dependencies = {stage: dict(attempt=identity, artifact_hash=artifacts.get(identity))
        for stage, identity in attempt.get('dependencies', {}).items()}
    if dependencies != grant['dependencies'] or any(state.data['current'].get(stage) != identity
            for stage, identity in attempt.get('dependencies', {}).items()):
        return False
    for relative, checksum in grant['source_files'].items():
        path = root / relative
        if path.resolve() != path or not path.is_relative_to(root) or digest(path) != checksum:
            return False
    expected = {'outputs/official_geometry_standard/G4/raw.npz', 'outputs/scale_then_axis_v1/observation/scale_only.json'}
    return set(grant['source_files']) == expected and solid_capacity.check_resources(root)['passed']
