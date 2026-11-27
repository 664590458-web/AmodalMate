from dataclasses import dataclass
from pathlib import Path
import subprocess
import time

from .processes import process_identity, same_process
from .storage import digest, lock, object_hash, read, save, verify_files


CASE_FAILURES = frozenset(('unresolved_geometry', 'run_budget', 'no_progress',
    'action_contract', 'technical_recovery_unresolved'))
IN_FLIGHT = frozenset(('running', 'reserved', 'started', 'uncertain'))


def dispatch_barriers(queue, returncode, held, historical=None):
    current = []
    for row in queue['cases']:
        previous = (historical or {}).get(row['run_name'])
        if previous is not None:
            if object_hash(row) != previous:
                return ['Historical case changed after continuation authorization: ' + row['run_name']]
        else:
            current.append(row)
    barriers = []
    if returncode != 0 or queue['status'] != 'finished' or queue.get('current'):
        barriers.append('Batch did not finish at an idle boundary')
    for row in current:
        result = row.get('result') or {}
        if row['status'] in ('paused_by_user', 'cancelled_by_user'):
            if held.get(row['run_name']) != object_hash(dict(status=row['status'], result=result)):
                barriers.append(row['run_name'] + ': new user pause or cancellation')
        elif row['status'] == 'complete':
            if result.get('completion') is not True:
                barriers.append(row['run_name'] + ': inconsistent completion')
        elif (result.get('scope') != 'case' or result.get('retryable')
                or result.get('category') not in CASE_FAILURES):
            barriers.append(row['run_name'] + ': shared, uncertain or unclassified failure')
    return barriers


def verified_batch_barriers(root, batch, returncode, held, historical=None, alive=same_process):
    queue = read(batch / 'queue.json')
    barriers = dispatch_barriers(queue, returncode, held, historical)
    if read(batch / 'queue_pause.json')['paused']:
        barriers.append('Batch pause requested during execution')
    child = batch / 'active_child.json'
    if child.exists() and alive(read(child).get('process')):
        barriers.append('Batch child is still alive')
    for row in queue['cases']:
        run = root / 'runs' / row['run_name']
        state = read(run / 'state.json')
        if any(item['status'] in IN_FLIGHT for key in ('attempts', 'diagnostics', 'transactions')
                for item in state[key]):
            barriers.append(run.name + ': unfinished or uncertain execution')
        if row['status'] == 'complete':
            delivery = run / 'workflow/delivery.json'
            if state['status'] != 'complete' or not delivery.exists() or read(delivery)['status'] != 'complete':
                barriers.append(run.name + ': incomplete independent delivery')
    return barriers


@dataclass(frozen=True)
class SequenceServices:
    verify_batch: object
    command: object
    metrics: object
    popen: object = subprocess.Popen
    alive: object = same_process
    identity: object = process_identity
    now: object = time.time
    sleep: object = time.sleep


class SequenceRunner:
    def __init__(self, root, audit, services):
        self.root = Path(root).resolve()
        self.audit = Path(audit).resolve()
        self.services = services

    def sample_metrics(self, status):
        try:
            self.services.metrics()
            status.pop('metrics_error', None)
        except Exception as error:
            status['metrics_error'] = type(error).__name__ + ': ' + str(error)

    def authorize(self, authorization):
        verify_files(authorization['sources'])
        verify_files(authorization['protected_files'])
        for record in authorization['batches']:
            batch = Path(record['batch']).resolve()
            if not batch.is_relative_to(self.root / 'batches'):
                raise ValueError('Batch is outside the bound workspace')
            if object_hash(read(batch / 'queue.json')) != record['queue_hash']:
                raise RuntimeError('Queue changed before continuation: ' + str(batch))

    def run(self):
        authorization = read(self.audit / 'sequence_authorization.json')
        status_path = self.audit / 'sequence_status.json'
        with lock(self.audit / 'sequence.lock'):
            if status_path.exists():
                raise RuntimeError('Execution record exists; inspect it rather than silently replaying')
            self.authorize(authorization)
            status = dict(status='starting', started_at=self.services.now(), steps=[], current_batch=None)
            save(status_path, status)
            try:
                for row in authorization['batches']:
                    if read(self.audit / 'control.json')['paused']:
                        status.update(status='paused_by_user', current_batch=None)
                        break
                    batch = Path(row['batch'])
                    self.services.verify_batch(batch)
                    if digest(batch / 'plan.json') != row['plan_sha256']:
                        raise RuntimeError('Frozen experiment batch changed')
                    if (digest(batch / 'queue_pause.json') != row['pause_sha256']
                            or not read(batch / 'queue_pause.json').get('paused')):
                        raise RuntimeError('Queue pause changed; do not override a new operator decision')
                    child_path = batch / 'active_child.json'
                    if child_path.exists() and self.services.alive(read(child_path).get('process')):
                        raise RuntimeError('Existing batch child is alive; never duplicate execution')
                    if read(self.audit / 'control.json')['paused']:
                        status.update(status='paused_by_user', current_batch=None)
                        break
                    save(batch / 'queue_pause.json', dict(paused=False, at=self.services.now(),
                        reason='User-authorized serial review follow-up',
                        authorization=str(self.audit / 'sequence_authorization.json')))
                    command = self.services.command(batch)
                    record = dict(batch=str(batch), started_at=self.services.now(), command=command, status='starting')
                    status['steps'].append(record)
                    status.update(status='running', current_batch=str(batch))
                    save(status_path, status)
                    with (self.audit / (batch.name + '.log')).open('a') as output:
                        process = self.services.popen(command, stdout=output, stderr=subprocess.STDOUT)
                        record.update(status='running', process=self.services.identity(process.pid))
                        save(status_path, status)
                        while process.poll() is None:
                            self.sample_metrics(status)
                            queue = read(batch / 'queue.json')
                            status.update(updated_at=self.services.now(), current_case=queue.get('current'),
                                batch_status=queue['status'])
                            save(status_path, status)
                            self.services.sleep(30)
                        record.update(returncode=process.returncode, finished_at=self.services.now())
                    queue = read(batch / 'queue.json')
                    record['status'] = queue['status']
                    barriers = verified_batch_barriers(self.root, batch, process.returncode,
                        row.get('held_cases', {}), authorization.get('historical_case_rows'), self.services.alive)
                    record['case_local_failures'] = [item['run_name'] for item in queue['cases']
                        if item['status'] != 'complete']
                    if barriers:
                        status.update(status='needs_attention', current_batch=None, current_case=queue.get('current'),
                            blockers=barriers, reason='Dispatch paused for shared/uncertain fault or new operator decision')
                        break
                else:
                    incomplete = [name for step in status['steps'] for name in step['case_local_failures']]
                    status.update(status='finished_with_unresolved' if incomplete else 'finished',
                        unresolved_cases=incomplete, current_batch=None, current_case=None)
            except Exception as error:
                status.update(status='needs_attention', reason=type(error).__name__ + ': ' + str(error), current_batch=None)
                raise
            finally:
                status['updated_at'] = self.services.now()
                self.sample_metrics(status)
                save(status_path, status)
            if status['status'] == 'needs_attention':
                raise RuntimeError(status['reason'])
            return status
