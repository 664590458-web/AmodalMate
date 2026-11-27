import json
from pathlib import Path
import time

from common import HERE, read, save
import gpu_solid_v1 as solid


WAIT_SECONDS = 900
POLL_SECONDS = 10
MAX_RESUMES = 3
INSTRUCTIONS = '''Shared resource recovery: default solidification shares the frozen run-bound MM device while MM weights
remain resident. The serial batch lease, MM-idle check and unchanged free-memory/worker limits prevent overlapping
pool compute; no model reload or quality reduction is authorized. The controller supplies live admission evidence.
A SolidGPUResourceUnavailable receipt is a shared execution blockage, never an unresolved geometric verdict;
the queue waits for verified resource recovery at the same case instead of failing every later case on that GPU.
For preserved resource-failed outputs, use available reinspect_stage or retry_export. These resume all original
validation with unchanged mesh/poses and bounded CPU resources, not acceptance. An absent worker_result after
execute-phase timeout does not discard a hash-verified complete candidate; only the advertised recovery can
establish its validity. Fresh owner review and global final approval remain mandatory. Current recovery options
supersede obsolete descriptions saying post-execution resource failures cannot be recovered.'''


def admission(directory, require_lease=False):
    policy = None
    try:
        policy = solid.binding(directory)
        gpu = solid.gpu_status(directory)
        resident = solid.shared_mm_status(directory, require_lease=require_lease)
        return dict(available=solid.available(gpu, policy) and resident['ready'], gpu=gpu, resident=resident,
            gpu_uuid=policy['gpu_uuid'], launch_free_mib=policy['launch_free_mib'],
            maximum_utilization=policy['maximum_utilization_at_launch'], geometry_accepted=False)
    except Exception as error:
        return dict(available=False, reason=type(error).__name__ + ': ' + str(error)[:700],
            gpu_uuid=policy['gpu_uuid'] if policy else None, error_type=type(error).__name__, geometry_accepted=False)


def snapshot(messages, state, role):
    if role not in ('trellis', 'assembly', 'global'):
        return messages
    messages[0]['content'] += '\n' + INSTRUCTIONS
    if state.next_stage() == 'solid' and role in ('trellis', 'global'):
        messages[1]['content'].append(dict(type='input_text', text=json.dumps(
            dict(solid_resource_admission=admission(state.directory)), ensure_ascii=False)))
    return messages


def record_failure(state, result):
    if result.get('status', '').startswith('work_bundle_'):
        return any(record_failure(state, step.get('result', step)) for step in result.get('steps', []))
    attempt = next((row for row in state.data.get('attempts', []) if row['id'] == result.get('attempt')), None)
    if not attempt or attempt.get('stage') != 'solid':
        return False
    evidence = attempt.get('receipt', {}).get('evidence', {})
    if evidence.get('error_type') != 'SolidGPUResourceUnavailable':
        return False
    failure = dict(status='blocked', category='shared_solid_gpu', scope='batch', retryable=True,
        reason=evidence.get('reason'), geometry_verdict='not_established', attempt=attempt['id'],
        no_geometry_acceptance=True)
    state.data.update(status='paused_workflow_infrastructure', stop_reason=failure['reason'], execution_failure=failure)
    state.commit()
    return True


def resume_case(directory):
    from state import State
    import resource_budget
    state = State(directory)
    if (state.data['status'] != 'paused_workflow_infrastructure'
            or state.data.get('execution_failure', {}).get('category') != 'shared_solid_gpu'
            or any(row['status'] in ('reserved', 'started', 'uncertain') for row in state.data['transactions'])):
        return False
    from unattended_execution_v1 import same_process
    if any(same_process(read(path).get('process')) for path in (state.directory / 'unattended/workers').glob('*.json')):
        return False
    import active_time_v1 as clock
    with clock.scope():
        if resource_budget.check(state):
            return False
    workflow = state.data.setdefault('workflow', {})
    if workflow.get('gpu_resource_resumes', 0) >= MAX_RESUMES:
        return False
    observed = admission(directory, require_lease=True)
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


def run_batch(batch, run_once, sleep=time.sleep, monotonic=time.monotonic):
    batch = Path(batch)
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
        while monotonic() - started < WAIT_SECONDS:
            if (batch / 'queue_pause.json').exists() and read(batch / 'queue_pause.json').get('paused'):
                return result
            directory = HERE / 'runs' / pending['run_name']
            from workflow_runtime_v1 import verify_batch
            verify_batch(batch)
            if resume_case(directory):
                save(batch / 'gpu_resource_wait.json', dict(status='resumed', run_name=pending['run_name'], at=time.time()))
                break
            save(batch / 'gpu_resource_wait.json', dict(status='waiting', run_name=pending['run_name'], at=time.time(),
                waited_seconds=monotonic() - started, maximum_seconds=WAIT_SECONDS,
                observed=admission(directory), no_model_request=True, geometry_accepted=False))
            sleep(POLL_SECONDS)
        else:
            save(batch / 'gpu_resource_wait.json', dict(status='timed_out', run_name=pending['run_name'],
                at=time.time(), maximum_seconds=WAIT_SECONDS, queue_preserved=True, geometry_accepted=False))
            return result
