from dataclasses import dataclass
import fcntl
from pathlib import Path
import shutil
import time

from . import queue
from .storage import digest, read, save, verify_files


def verify_batch(batch):
    import unattended_policy_v1 as execution
    import workflow_policy_v1 as workflow

    batch = Path(batch)
    plan, state = read(batch / 'plan.json'), read(batch / 'queue.json')
    expected = dict(execution.binding(plan['execution']), required_runtime=workflow.POLICY)
    if plan.get('version') != execution.POLICY or state['plan_sha256'] != digest(batch / 'plan.json') or plan.get('policy') != expected:
        raise ValueError('Frozen batch policy/plan changed')
    verify_files(plan['scripts'])
    record = plan.get(workflow.POLICY)
    if not isinstance(record, dict) or record != workflow.binding(record.get('settings'),
            review_efficiency=record.get('review_efficiency') == 'review_efficiency_v1'):
        raise ValueError('Workflow entry requires its own frozen new batch')
    return plan


@dataclass(frozen=True)
class BatchServices:
    root: object
    execute: object
    health: object
    remaining: object
    observed_stop: object
    alive: object
    terminate: object
    adopt: object
    classify: object
    allow_next: object
    continuous: object
    authorize_dispatch: object
    verify: object = verify_batch
    now: object = time.time
    sleep: object = time.sleep
    outcome: object = queue.outcome
    publish: object = queue.publish
    deliver: object = queue.deliver_report
    compact: object = queue.compact_terminal


class BatchRunner:
    def __init__(self, services):
        self.services = services

    def run(self, batch):
        services = self.services
        batch = Path(batch)
        plan = services.verify(batch)
        with (batch / 'batch.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            state = read(batch / 'queue.json')
            active_path = batch / 'active_child.json'
            active = read(active_path) if active_path.exists() else None
            if active and services.alive(active.get('process')):
                state.update(status='waiting_existing_child', current=active['run_name'])
                save(batch / 'queue.json', state)
                services.publish(batch)
                directory = services.root / 'runs' / active['run_name']
                budget = services.remaining(directory) if (directory / 'state.json').exists() else plan['resource_limits']['elapsed_seconds']
                deadline = services.now() + budget + plan['execution']['case_exit_grace_seconds']
                while services.alive(active['process']) and services.now() < deadline:
                    services.sleep(.5)
                if services.alive(active['process']):
                    services.terminate(services.adopt(active['process']))
            if active:
                services.observed_stop(services.root / 'runs' / active['run_name'], active.get('process'))
            for row in state['cases']:
                if row['status'] == 'running':
                    directory = services.root / 'runs' / row['run_name']
                    result = services.outcome(directory)
                    queue.settle(row, result, plan, services.remaining(directory), services.now())
            state.update(status='running', current=None)
            try:
                while True:
                    if (batch / 'queue_pause.json').exists() and read(batch / 'queue_pause.json').get('paused'):
                        state.update(status='paused_by_user', current=None)
                        break
                    row = queue.choose(state['cases'], services.now(),
                        continuous=services.continuous(plan['workflow_convergence_v1']['settings']))
                    if row and not services.allow_next(batch, plan, row):
                        state.update(status='paused_pilot_validation', current=None,
                            reason='15026 must complete the new geometry and connection checks before remaining cases')
                        break
                    if row is None:
                        deferred = [item for item in state['cases'] if item['status'] == 'deferred']
                        if not deferred:
                            break
                        ready = deferred[0]['ready_at'] if services.continuous(plan['workflow_convergence_v1']['settings']) else min(
                            item['ready_at'] for item in deferred)
                        services.sleep(max(.1, ready - services.now()))
                        continue
                    services.verify(batch)
                    if not services.authorize_dispatch(batch, row, state):
                        state.update(status='paused_pilot_validation', current=None,
                            reason='One-time consolidated runtime validation boundary reached')
                        break
                    if shutil.disk_usage(services.root).free < plan['execution']['minimum_free_disk_gib'] * 1024**3:
                        state.update(status='paused_shared_resource', current=None, reason='shared_storage')
                        break
                    directory = services.root / 'runs' / row['run_name']
                    prior = services.outcome(directory) if (directory / 'state.json').exists() else None
                    if prior and (prior['completion'] or prior['status'] == 'cancelled'):
                        row.update(status=prior['status'], result=prior)
                        continue
                    if not prior or prior.get('controller_status') != 'complete':
                        try:
                            state['resident_health'] = services.health()
                        except Exception as error:
                            state.update(status='paused_shared_resource', current=None, reason='resident_unavailable: ' + str(error)[:500])
                            break
                    row.update(status='running', launches=row.get('launches', 0) + 1)
                    state['current'] = row['run_name']
                    save(batch / 'queue.json', state)
                    services.publish(batch)
                    try:
                        timing = services.execute(batch, row, plan)
                        result = dict(services.outcome(directory), **timing)
                    except Exception as error:
                        result = dict(services.classify(error), status='execution_failed', completion=False,
                            reason=str(error)[:1200], error_type=type(error).__name__)
                    left = services.remaining(directory) if (directory / 'state.json').exists() else 0
                    settlement = queue.settle(row, result, plan, left, services.now())
                    if settlement == 'operator_pause':
                        state.update(status='paused_by_user', current=None, reason='operator_pause')
                        break
                    if settlement == 'pause':
                        state.update(status='paused_shared_resource', current=None, reason=result['category'])
                        break
                    state['current'] = None
                    save(batch / 'queue.json', state)
                    services.compact(directory, row)
                    save(batch / 'queue.json', state)
                    services.publish(batch)
                if state['status'] == 'running':
                    state.update(status='finished', current=None)
            except Exception as error:
                state.update(status='paused_scheduler', reason=type(error).__name__ + ': ' + str(error)[:1200])
                raise
            finally:
                state['updated_at'] = services.now()
                save(batch / 'queue.json', state)
                services.publish(batch)
                services.deliver(batch)
                services.publish(batch)
        return state
