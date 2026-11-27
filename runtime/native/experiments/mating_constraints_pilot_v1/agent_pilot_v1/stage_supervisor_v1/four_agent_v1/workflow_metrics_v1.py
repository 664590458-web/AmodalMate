from contextlib import contextmanager
from contextvars import ContextVar
import fcntl
import time

from common import read, save


ACTIVE = ContextVar('workflow_metrics_run', default=None)
STACK = ContextVar('workflow_metrics_stack', default=())


@contextmanager
def session(directory):
    token = ACTIVE.set(directory)
    try:
        yield
    finally:
        ACTIVE.reset(token)


def update(directory, name, seconds=0., exclusive_seconds=None, failed=False, **fields):
    if directory is None:
        return
    root = directory / 'workflow'
    root.mkdir(exist_ok=True)
    with (root / 'metrics.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = root / 'metrics.json'
        result = read(path) if path.exists() else dict(schema='workflow_metrics_v1', phases={}, counters={},
            timing_note='Inclusive nested/cross-process durations must not be added to estimate total runtime.')
        if fields:
            result['counters'].update(fields)
        record = result['phases'].setdefault(name, dict(calls=0, seconds=0., exclusive_seconds=0., failures=0))
        record['calls'] += 1
        record['seconds'] += max(0., seconds)
        record['exclusive_seconds'] += max(0., seconds if exclusive_seconds is None else exclusive_seconds)
        record['failures'] += int(failed)
        save(path, result)


@contextmanager
def span(name, directory=None):
    directory = directory or ACTIVE.get()
    parents = STACK.get()
    record = dict(start=time.monotonic(), children=0.)
    token = STACK.set((*parents, record))
    failed = False
    try:
        yield
    except BaseException:
        failed = True
        raise
    finally:
        seconds = time.monotonic() - record['start']
        if parents:
            parents[-1]['children'] += seconds
        STACK.reset(token)
        update(directory, name, seconds, seconds - record['children'], failed)
