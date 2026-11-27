from pathlib import Path

from . import solid_capacity
from .storage import digest


def option(state, stage):
    from .recovery_dispatch import inspection_option
    repaired = inspection_option(state, stage)
    if repaired['available']:
        return repaired
    import resource_validation_recovery_v1 as resources
    import workflow_inspection_v1 as legacy
    if stage == 'solid':
        result = retained_option(state, resources)
        if result['available']:
            return result
    return legacy.option(state, stage)


def retry_allowed(state, attempt, operation):
    if operation != 'reinspect' or attempt.get('stage') != 'solid':
        return False
    import resource_validation_recovery_v1 as resources
    result = retained_option(state, resources)
    return result['available'] and result['previous_attempt'] == attempt['id']


def retained_option(state, resources):
    unavailable = dict(available=False)
    if not solid_capacity.enabled(state.spec):
        return unavailable
    previous = state.latest('solid')
    if not previous or previous.get('operation') != 'reinspect':
        return unavailable
    failure = resources.resource_failure(state, previous)
    if (not failure or failure['record']['phase'] != 'inspect'
            or failure['job'].get('phase') != 'inspect' or failure['job'].get('operation') != 'reinspect'):
        return unavailable
    policy = solid_capacity.binding()
    record = failure['record']
    limit_name = 'memory_limit_gib' if record['category'] == 'worker_memory' else 'seconds_limit'
    new_limit = policy['inspection_memory_gib'] if record['category'] == 'worker_memory' else policy['inspection_seconds']
    if not isinstance(record.get(limit_name), (int, float)) or record[limit_name] >= new_limit:
        return unavailable
    source_id = previous.get('inspection_source_attempt')
    attempts = state.data['attempts']
    source = next((row for row in attempts if row['id'] == source_id), None)
    if (not source or source.get('operation') != 'default'
            or attempts.index(source) >= attempts.index(previous)):
        return unavailable
    confirmed = resources.solid_source(state, source)
    if not confirmed or failure['job'].get('preserved_solid_source') != confirmed:
        return unavailable
    for name in ('outputs/solid_repair_final/raw.npz', 'models/A_solid_repaired_final.glb',
            'outputs/scale_then_axis_v1/observation/scale_only.json'):
        path = Path(failure['root']) / name
        if (path.is_symlink() or not path.is_file() or path.resolve() != path
                or previous['files'].get(name) != confirmed['files'].get(name)
                or digest(path) != confirmed['files'][name]):
            return unavailable
    return dict(available=True, previous_attempt=previous['id'], source_attempt=source_id,
        operation='reinspect', action='reinspect_stage', stage='solid', geometry_changed=False,
        validation_incomplete=True, automatic_acceptance=False,
        reason='A hash-bound retained default solid exhausted inspection resources. The new bound '
            'resource profile increases the exhausted limit; resume original validation and inspection, '
            'not generation. No completion or geometry acceptance is inferred from retained files.')
