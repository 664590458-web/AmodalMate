import time

from .state import State
from .state_dependencies import current_state_services
from .storage import read, save


def resume_case(root, directory):
    import active_time_v1 as clock
    import body_repair_guidance_v1 as body
    import resource_budget
    import workflow_resources_v1 as resources
    from .budget import Budget
    from .processes import same_process

    state = State(directory, current_state_services(root))
    if (state.data['status'] != 'paused_workflow_infrastructure'
            or state.data.get('execution_failure', {}).get('category') != 'shared_solid_gpu'
            or any(row['status'] in ('reserved', 'started', 'uncertain') for row in state.data['transactions'])):
        return False
    if any(same_process(read(path).get('process')) for path in (state.directory / 'unattended/workers').glob('*.json')):
        return False
    if Budget(clock, resource_budget, body, time.time).check(state):
        return False
    workflow = state.data.setdefault('workflow', {})
    if workflow.get('gpu_resource_resumes', 0) >= resources.MAX_RESUMES:
        return False
    observed = resources.admission(directory, require_lease=True)
    if not observed['available']:
        return False
    workflow['gpu_resource_resumes'] = workflow.get('gpu_resource_resumes', 0) + 1
    state.data['events'].append(dict(kind='verified_gpu_resource_resume', at=time.time(), observed=observed,
        previous_failure=state.data['execution_failure'], automatic_acceptance=False, tool_replayed=False))
    state.data.update(status='active', stop_reason=None, directive=(state.data.get('directive') or '') +
        '\nGPU1/MM-idle capacity has been verified after the shared-resource pause. Review the preserved '
        'failure and use a new default solid attempt if appropriate; geometry and acceptance remain unassessed.')
    state.commit()
    return True


def run_with_resource_recovery(root, batch, run_once, sleep=time.sleep, monotonic=time.monotonic):
    import workflow_resources_v1 as resources
    from .batch import verify_batch

    while True:
        result = run_once(batch)
        queue = read(batch / 'queue.json')
        if queue.get('status') != 'paused_shared_resource' or queue.get('reason') != 'shared_solid_gpu':
            return result
        pending = next((row for row in queue['cases'] if row['status'] == 'pending'
            and row.get('result', {}).get('category') == 'shared_solid_gpu'), None)
        if not pending:
            return result
        started = monotonic()
        while monotonic() - started < resources.WAIT_SECONDS:
            if (batch / 'queue_pause.json').exists() and read(batch / 'queue_pause.json').get('paused'):
                return result
            directory = root / 'runs' / pending['run_name']
            verify_batch(batch)
            if resume_case(root, directory):
                save(batch / 'gpu_resource_wait.json', dict(status='resumed', run_name=pending['run_name'], at=time.time()))
                break
            save(batch / 'gpu_resource_wait.json', dict(status='waiting', run_name=pending['run_name'], at=time.time(),
                waited_seconds=monotonic() - started, maximum_seconds=resources.WAIT_SECONDS,
                observed=resources.admission(directory), no_model_request=True, geometry_accepted=False))
            sleep(resources.POLL_SECONDS)
        else:
            save(batch / 'gpu_resource_wait.json', dict(status='timed_out', run_name=pending['run_name'],
                at=time.time(), maximum_seconds=resources.WAIT_SECONDS, queue_preserved=True, geometry_accepted=False))
            return result
