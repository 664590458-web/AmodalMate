from pathlib import Path

from common import HERE, PROJECT, digest, object_hash, read, save
import fresh_evidence_runtime_v1 as fresh
import assembly_objective_v1 as objective
import mm_regularity_review_v1 as regularity


POLICY = 'workflow_convergence_v1'
DEFAULTS = dict(first_slice_seconds=0, recovery_slice_seconds=0, local_program_revisions=6,
    delivery_retries=4, request_resumes=8, inspection_seconds=1800)
RESOURCE_DEFAULTS = dict(model_requests=600, reported_tokens=24000000, elapsed_seconds=43200,
    mm_attempts=6, trellis_attempts=8)
FILES = ('technical_diagnostics_v1.py', 'authored_acceptance_executor_v1.py', 'authored_acceptance_v1.py', 'scale_calibration_v1.py', 'parameter_contract.py', 'cleanup_proxy_v1.py', 'review_efficiency_v1.py', 'review_diagnostics_v1.py', 'geometry_candidate_v1.py', 'workflow_actions_v1.py', 'workflow_contracts_v1.py', 'workflow_metrics_v1.py', 'workflow_evidence_v1.py',
    'geometry_consistency_v1.py', 'submission_preflight_v1.py', 'assembly_objective_v1.py',
    'full_current_context_v1.py', 'workflow_efficiency_v1.py', 'runtime.py', 'evidence_delivery_repair_v1.py',
    'gpu_solid_v1.py', 'gpu_solid_worker_v1.py', 'gpu_solid_core_v1.py',
    'resource_validation_recovery_v1.py', 'workflow_resources_v1.py', 'backend.py',
    'stability_runtime_v1.py', 'stability_preserved_solid_v1.py', 'assembly_efficiency_v1.py',
    'unattended_execution_v1.py',
    'workflow_measurements_v1.py', 'workflow_acceptance_v1.py', 'workflow_context_v1.py',
    'workflow_bundles_v1.py', 'workflow_policy_v1.py', 'workflow_recovery_v1.py',
    'workflow_runtime_v1.py', 'workflow_worker_v1.py', 'workflow_queue_v1.py', 'workflow_diagnostics_v1.py', 'workflow_rollback_v1.py',
    'workflow_inspection_v1.py', 'workflow_visualization_v1.py', 'workflow_connection_v1.py', 'stage_worker.py',
    'workflow_bounded_recovery_v1.py', 'state.py', 'collaboration.py', 'unattended_policy_v1.py',
    'ops/workflow_v1.py', 'resident_pool_v1.py', 'resident_pool_host_v1.py',
    'resident_pool_worker_v1.py', 'resident_pool_queue_v1.py', 'mm_regularity_review_v1.py')


def settings(values=None):
    result = dict(DEFAULTS)
    if values:
        if not isinstance(values, dict) or set(values) - set(result):
            raise ValueError('Unknown workflow scheduling setting')
        result.update(values)
    if any(type(value) is not int or value < (0 if name.endswith('_slice_seconds') else 1)
            for name, value in result.items()):
        raise ValueError('Use positive recovery allowances; zero seconds disables time slicing')
    return result


def continuous(values):
    return values['first_slice_seconds'] == 0 and values['recovery_slice_seconds'] == 0


def binding(values=None, review_efficiency=False):
    from full_current_context_v1 import MODE
    from workflow_rollback_v1 import VERSION
    result = dict(version=POLICY, workflow_version='v1', settings=settings(values),
        context_mode=MODE, upstream_recovery=VERSION, geometry_candidate_checks='geometry_candidate_v1',
        sources={name: digest(HERE / name) for name in FILES},
        default_entry_sha256=digest(PROJECT / 'run_v1.py'), geometry_thresholds_changed=False,
        generation_allowance_added=False, structured_actions=True, resident_service='shared_resident_pool_v1')
    if review_efficiency:
        result['review_efficiency'] = 'review_efficiency_v1'
    result[regularity.POLICY] = regularity.binding()
    return result


def attach(directory, values=None, review_efficiency=False):
    directory = Path(directory)
    fresh.verify(directory)
    spec, state, release = (read(directory / name) for name in ('spec.json', 'state.json', 'release.json'))
    if state.get('attempts') or state.get('transactions') or POLICY in spec:
        raise ValueError('Workflow convergence is fresh-initialization only; historical runs are unchanged')
    spec[POLICY] = binding(values, review_efficiency=review_efficiency)
    state['spec_hash'] = object_hash(spec)
    release['files'].update({str(HERE / name): checksum for name, checksum in spec[POLICY]['sources'].items()})
    save(directory / 'spec.json', spec)
    save(directory / 'state.json', state)
    save(directory / 'release.json', release)
    return directory


def verify(directory):
    directory = Path(directory)
    fresh.verify(directory)
    spec, release = read(directory / 'spec.json'), read(directory / 'release.json')
    objective.validate(spec.get(objective.KEY))
    record = spec.get(POLICY)
    if not isinstance(record, dict) or record != binding(record.get('settings'),
            review_efficiency=record.get('review_efficiency') == 'review_efficiency_v1'):
        raise ValueError('Missing or changed frozen workflow binding; no silent upgrade')
    if any(release['files'].get(str(HERE / name)) != checksum for name, checksum in record['sources'].items()):
        raise ValueError('Workflow sources are absent from the frozen release')
    return record
