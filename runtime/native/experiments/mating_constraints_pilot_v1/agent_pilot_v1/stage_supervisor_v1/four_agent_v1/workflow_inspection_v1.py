from pathlib import Path

from common import digest, read, verify


def option(state, stage):
    if not stage or not hasattr(state, 'directory'):
        return dict(available=False)
    if stage == 'assembly':
        from technical_diagnostics_v1 import reinspection_option
        technical = reinspection_option(state, stage)
        if technical['available']:
            return technical
    if stage == 'solid' and 'workflow_convergence_v1' in state.spec:
        from resource_validation_recovery_v1 import solid_option
        recovery = solid_option(state)
        if recovery['available']:
            return recovery
    previous = state.latest(stage)
    if not previous or previous.get('status') not in ('awaiting_review', 'rejected'):
        return dict(available=False)
    fault = previous.get('receipt', {}).get('evidence', {})
    record_path = Path(fault.get('worker_record', '/not-a-record'))
    if (fault.get('category') not in ('worker_timeout', 'worker_memory')
            or not record_path.is_file() or record_path.is_symlink()
            or not record_path.resolve().is_relative_to(state.directory / 'unattended/workers')):
        return dict(available=False)
    record = read(record_path)
    root = state.directory / 'attempts' / previous['id'] / 'workspace/cases' / state.spec['case_id']
    completion = root / 'worker_result.json'
    job = Path(record.get('job', '/not-a-job'))
    if (record.get('phase') != 'inspect' or record.get('state') != 'failed' or record.get('root') != str(root)
            or job.is_symlink() or not job.is_file() or not job.resolve().is_relative_to(root.parents[2])
            or record.get('job_sha256') != digest(job) or not completion.is_file() or completion.is_symlink()
            or read(completion).get('completed') is not True
            or previous['dependencies'] != {key: state.data['current'][key] for key in previous['dependencies']}):
        return dict(available=False)
    verify(root, previous['files'])
    if previous['files'].get('worker_result.json') != digest(completion):
        return dict(available=False)
    return dict(available=True, previous_attempt=previous['id'], operation='reinspect',
        action='reinspect_stage', stage=stage, geometry_changed=False, automatic_acceptance=False,
        previous_review_state_preserved=previous['status'],
        reason='Generation completed and its inspector exhausted resources. The owner may run read-only '
            'independent inspection without first judging unseen geometry; preserve the old failure, then review the new receipt.')
