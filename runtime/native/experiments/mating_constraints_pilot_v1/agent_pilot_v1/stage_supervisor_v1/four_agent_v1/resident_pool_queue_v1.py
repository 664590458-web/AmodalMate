from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import time

from common import digest, read, save
from unattended_execution_v1 import process_identity, same_process
import resident_pool_v1 as pool_api


def inflight(batch, pool):
    child = Path(batch) / 'active_child.json'
    if child.exists() and same_process(read(child).get('process')):
        return True
    for path in (Path(pool) / 'services').glob('*/status.json'):
        item = read(path)
        if item.get('status') != 'busy' or not same_process(item.get('process')):
            continue
        job = Path(item['job'])
        if len(job.parents) >= 3:
            spec = read(job.parents[2] / 'spec.json')
            if spec.get(pool_api.RUN_POLICY, {}).get('batch') == str(batch):
                return True
    return False


def require_active(batch, pool=None, child=False):
    pool = pool_api.POOL if pool is None else Path(pool)
    record = read(pool / 'active_batch.json')
    if (record.get('batch') != str(batch) or record.get('plan_sha256') != digest(Path(batch) / 'plan.json')
            or not (same_process(record.get('owner')) or inflight(batch, pool))
            or child and record['owner']['pid'] != os.getppid()):
        raise PermissionError('Batch has no live serial execution lease; use the run entry to enqueue it')
    return record


@contextmanager
def turn(batch, pool=None, sleep=time.sleep):
    pool = pool_api.POOL if pool is None else Path(pool)
    batch = Path(batch)
    pool_api.verified_plan(batch)
    ticket = pool_api.grant_id(batch)
    path = pool / 'queue' / (ticket + '.json')
    owner = process_identity(os.getpid())
    with pool_api.locked(pool, 'queue'):
        prior = read(path) if path.exists() else {}
        if prior.get('status') in ('waiting', 'running', 'draining') and same_process(prior.get('owner')):
            raise RuntimeError('This batch is already queued or running; no duplicate dispatch')
        record = dict(batch=str(batch), plan_sha256=digest(batch / 'plan.json'), owner=owner,
            ticket=ticket, submitted_at=prior.get('submitted_at', time.time()), status='waiting')
        save(path, record)
    acquired = False
    outcome = 'interrupted'
    reason = None
    with (pool / 'execution.lock').open('a') as execution:
        try:
            while not acquired:
                with pool_api.locked(pool, 'queue'):
                    pending = []
                    for queued_path in (pool / 'queue').glob('*.json'):
                        item = read(queued_path)
                        if item['status'] not in ('waiting', 'running', 'draining'):
                            continue
                        if not same_process(item['owner']) and not inflight(Path(item['batch']), pool):
                            item.update(status='interrupted', reason='Queue owner exited; resume the same batch explicitly')
                            save(queued_path, item)
                        else:
                            pending.append(item)
                    pending.sort(key=lambda item: (item['submitted_at'], item['ticket']))
                    if pending and pending[0]['ticket'] == ticket:
                        try:
                            fcntl.flock(execution, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            acquired = True
                        except BlockingIOError:
                            pass
                        if acquired:
                            record.update(status='running', started_at=time.time())
                            save(path, record)
                            save(pool / 'active_batch.json', record)
                if not acquired:
                    sleep(2)
            yield record
            outcome = 'finished' if read(batch / 'queue.json')['status'] == 'finished' else 'paused'
        except BaseException as error:
            reason = type(error).__name__ + ': ' + str(error)[:1000]
            raise
        finally:
            with pool_api.locked(pool, 'queue'):
                draining = acquired and inflight(batch, pool)
                record.update(status='draining' if draining else outcome, finished_at=time.time(), reason=reason)
                save(path, record)
                active = pool / 'active_batch.json'
                if acquired and not draining and active.exists() and read(active).get('ticket') == ticket:
                    active.unlink()
