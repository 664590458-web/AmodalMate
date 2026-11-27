from pathlib import Path

from .continuation import enabled
from .processes import same_process
from .storage import digest, read


def option(state):
    unavailable = dict(available=False)
    if not enabled(state):
        return unavailable
    previous = state.latest('assembly')
    if not previous or previous.get('status') != 'rejected' or previous.get('export_retry_of'):
        return unavailable
    if any(row.get('export_retry_of') == previous['id'] for row in state.data['attempts']):
        return unavailable
    fault = previous.get('receipt', {}).get('evidence', {})
    if fault.get('error_type') != 'ExecutionResourceFailure' or fault.get('category') not in ('worker_timeout', 'worker_memory'):
        return unavailable
    record_path = Path(fault.get('worker_record', '/missing'))
    if (not record_path.is_file() or record_path.is_symlink()
            or not record_path.resolve().is_relative_to(state.directory / 'unattended/workers')):
        return unavailable
    record = read(record_path)
    root = state.directory / 'attempts' / previous['id'] / 'workspace/cases' / state.spec['case_id']
    job = Path(record.get('job', '/missing'))
    if (record.get('state') != 'failed' or record.get('phase') != 'execute'
            or record.get('stage') != 'assembly' or record.get('root') != str(root)
            or record.get('category') != fault['category'] or same_process(record.get('process'))
            or not job.is_file() or job.is_symlink() or not job.resolve().is_relative_to(root.parents[2])
            or digest(job) != record.get('job_sha256')):
        return unavailable
    from common import verify
    from .schema import STAGES
    expected = {stage: state.data['current'][stage] for stage in STAGES[:STAGES.index('assembly')]}
    if previous.get('geometry_source'):
        expected.pop('repair', None)
    if previous.get('dependencies') != expected:
        return unavailable
    verify(root, previous['files'])
    for stage, identity in expected.items():
        attempt = state.latest(stage)
        if not attempt or attempt['id'] != identity or attempt['status'] != 'accepted':
            return unavailable
        verify(state.directory / 'attempts' / identity / 'workspace/cases' / state.spec['case_id'], attempt['files'])
    relative = 'outputs/stage_assembly/search_checkpoint.json'
    checkpoint_path = root / relative
    if (not checkpoint_path.is_file() or checkpoint_path.is_symlink()
            or previous['files'].get(relative) != digest(checkpoint_path)
            or (root / 'outputs/stage_assembly/results.json').exists()):
        return unavailable
    checkpoint = read(checkpoint_path)
    from assembly_compute_v1 import input_basis
    if checkpoint.get('basis') != input_basis(root, state.spec.get('assembly_objective_v1')):
        return unavailable
    frozen = read(root / 'outputs/agent_frozen/candidates.json')
    proposals, records, baseline = (checkpoint.get(key, []) for key in ('proposals', 'records', 'baseline_records'))
    if (not proposals or len(proposals) != len(records) or len(records) != len(baseline)
            or checkpoint.get('relation_contract_hash') != frozen.get('relation_contract_hash')
            or not any(row.get('static_pass') is True for row in records)):
        return unavailable
    for proposal, measurement, control in zip(proposals, records, baseline):
        if set(proposal) != {'candidate_id', 'A_to_B_R', 'A_to_B_t_mm'}:
            return unavailable
        if any(measurement.get(key) != value or control.get(key) != value for key, value in proposal.items()):
            return unavailable
    inputs = read(state.directory / 'inputs.json')
    for side in ('A', 'B'):
        verify(state.directory / ('input_' + side), inputs[side])
    if digest(state.directory / 'input_B/B_full.ply') != checkpoint['basis']['files']['inputs/B_full.ply']:
        return unavailable
    from authored_acceptance_contract_v1 import method
    try:
        registration, definition, code = method(state, current=False)
    except (ValueError, KeyError):
        return unavailable
    receipt = previous.get('receipt', {}).get('authored_acceptance', {})
    if registration['method_version'] != receipt.get('method_version'):
        return unavailable
    return dict(available=True, source_attempt=previous['id'], checkpoint_sha256=digest(checkpoint_path),
        operation='retry_export', action='execute_stage', automatic_acceptance=False,
        final_export_checks_required=True, resource_recovery=True, geometry_changed=False,
        method_version=registration['method_version'],
        reason='Completed search is bound to unchanged meshes, correspondence, poses and acceptance; resume export and ALL missing independent checks, never infer success from the GLB')
