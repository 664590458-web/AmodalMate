from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import fcntl
import os
from pathlib import Path
import time
from unittest.mock import patch

from common import digest, read, save
from unattended_execution_v1 import process_identity, same_process


POLICY = 'active_time_v1'
SCOPED = ContextVar('active_time_v1_scoped', default=False)
SESSION = ContextVar('active_time_v1_session', default=None)


def path(directory):
    return Path(directory) / 'unattended/active_clock.json'


def enabled(directory):
    spec = read(Path(directory) / 'spec.json')
    return spec.get('fresh_evidence_runtime_v1', {}).get('clock_policy') == POLICY


def identity(directory):
    directory = Path(directory)
    return dict(spec_sha256=digest(directory / 'spec.json'), release_sha256=digest(directory / 'release.json'))


def load(directory):
    directory = Path(directory)
    if not enabled(directory):
        raise ValueError('Active clock requires the frozen new-run policy')
    if not path(directory).exists():
        state = read(directory / 'state.json')
        if state.get('transactions') or state.get('attempts'):
            raise ValueError('Missing clock for an already started run; never reset usage')
        return dict(version=POLICY, binding=identity(directory), elapsed_seconds=0., active=None, sessions=[])
    record = read(path(directory))
    if record.get('version') != POLICY or record.get('binding') != identity(directory):
        raise ValueError('Run clock differs from the frozen specification/release')
    if record['elapsed_seconds'] < 0 or record['elapsed_seconds'] != sum(row['seconds'] for row in record['sessions']):
        raise ValueError('Invalid accumulated run clock')
    return record


def duration(active, now=None):
    if active['boot_id'] != Path('/proc/sys/kernel/random/boot_id').read_text().strip():
        raise ValueError('Unclosed clock crosses a host reboot; an observed stop receipt is required')
    seconds = ((time.monotonic() - active['started_monotonic']) if now is None
        else float(now) - active['started_at'])
    if seconds < 0:
        raise ValueError('Run clock moved backwards')
    return seconds


def elapsed(directory, now=None):
    record = load(directory)
    active = record['active']
    if active and not same_process(active['process']):
        raise ValueError('Unclosed dead-run clock requires the scheduler stop receipt; no budget reset')
    return record['elapsed_seconds'] + (duration(active, now) if active else 0.)


def remaining(directory, now=None):
    return max(0., read(Path(directory) / 'spec.json')['resource_limits']['elapsed_seconds'] - elapsed(directory, now))


def finish(directory, record, reason, now=None):
    active = record['active']
    seconds = duration(active, now)
    record['sessions'].append(dict(**active, seconds=seconds, finished_at=time.time() if now is None else now,
        reason=reason))
    record.update(active=None, elapsed_seconds=sum(row['seconds'] for row in record['sessions']))
    save(path(directory), record)


@contextmanager
def session(directory):
    directory = Path(directory).resolve()
    if SESSION.get() == directory:
        yield
        return
    lock_path = directory / 'unattended/active_clock.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = load(directory)
        if record['active']:
            raise ValueError('Previous run clock has no observed stop; never silently forgive elapsed time')
        record['active'] = dict(sequence=len(record['sessions']), process=process_identity(os.getpid()),
            started_at=time.time(), started_monotonic=time.monotonic(),
            boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
        save(path(directory), record)
        token = SESSION.set(directory)
        try:
            yield
        finally:
            try:
                finish(directory, record, 'controller_exit')
            finally:
                SESSION.reset(token)


def observed_stop(directory, process):
    directory = Path(directory)
    if not path(directory).exists():
        return
    with (directory / 'unattended/active_clock.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = load(directory)
        active = record['active']
        if not active:
            return
        expected = active['process']
        if (not process or (process['pid'], process['ticks']) != (expected['pid'], expected['ticks'])
                or same_process(expected)):
            raise ValueError('Scheduler may only close its own confirmed stopped process clock')
        finish(directory, record, 'scheduler_observed_process_exit')


@contextmanager
def scope():
    if SCOPED.get():
        yield
        return
    import resource_budget
    import body_repair_guidance_v1 as body
    import acceptance_timeout_recovery_v1 as acceptance
    import unattended_execution_v1 as execution
    import unattended_policy_v1 as policy
    import unattended_scheduler_v1 as scheduler
    original_check = resource_budget.check
    original_remaining = policy.remaining_seconds
    original_acceptance = acceptance.remaining_seconds

    def check(state, stage=None, now=None, operation=None):
        if not enabled(state.directory):
            return original_check(state, stage, now, operation)
        seconds = elapsed(state.directory, now)
        transactions = state.data['transactions']
        started = transactions[0]['started_at'] if transactions else time.time()
        result = original_check(state, stage, started + seconds, operation)
        if result is None and seconds >= state.spec['resource_limits']['elapsed_seconds']:
            result = dict(limit='elapsed_seconds', allowed=state.spec['resource_limits']['elapsed_seconds'], observed=seconds)
        return result

    def remaining_seconds(directory, now=None):
        return remaining(directory, now) if enabled(directory) else original_remaining(directory, now)

    def acceptance_remaining(directory, spec, now=None):
        if not enabled(directory):
            return original_acceptance(directory, spec, now)
        if spec.get('resource_limits') != read(Path(directory) / 'spec.json')['resource_limits']:
            raise ValueError('Acceptance limits differ from the frozen run budget')
        return remaining(directory, now)

    token = SCOPED.set(True)
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(resource_budget, 'check', check))
            stack.enter_context(patch.object(body, 'BASE_BUDGET_CHECK', check))
            for module in (execution, policy, scheduler):
                stack.enter_context(patch.object(module, 'remaining_seconds', remaining_seconds))
            stack.enter_context(patch.object(acceptance, 'remaining_seconds', acceptance_remaining))
            yield
    finally:
        SCOPED.reset(token)
