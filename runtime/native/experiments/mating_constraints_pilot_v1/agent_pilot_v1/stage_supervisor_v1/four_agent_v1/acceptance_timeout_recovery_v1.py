from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from unittest.mock import patch

from common import SUP, digest, load, manifest, object_hash, read, save


INITIAL_SECONDS = 90
RECOVERY_SECONDS = 180


class AcceptanceExecutionTimeout(RuntimeError):
    pass


class AcceptanceBudgetExceeded(RuntimeError):
    pass


def remaining_seconds(run_directory, spec, now=None):
    limits = spec.get('resource_limits')
    if limits is None:
        return float('inf')
    state = read(Path(run_directory) / 'state.json')
    transactions = state.get('transactions', [])
    if not transactions:
        raise ValueError('An active budgeted acceptance needs a started transaction')
    started = transactions[0]['started_at']
    return limits['elapsed_seconds'] - ((time.time() if now is None else now) - started)


def execute_once(code, inputs, directory, seconds, budget_limited=False):
    adaptive = SUP.parent / 'adaptive_repair_v1'
    saved_common = sys.modules['common']
    try:
        legacy = load('common', adaptive / 'common.py')
        legacy.ROOT = SUP
        isolated = load('reliability_acceptance_sandbox', adaptive / 'sandbox.py')
        isolated.ROOT = adaptive
    finally:
        sys.modules['common'] = saved_common
    if not isinstance(code, str) or not 1 <= len(code.encode()) <= 16000:
        raise ValueError('Registered acceptance code must be 1..16000 bytes')
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'work').mkdir()
    (directory / 'program.py').write_text(code)
    started = time.monotonic()
    status, limit_kind = 'executed', None
    with (directory / 'stdout.txt').open('wb') as stdout, (directory / 'stderr.txt').open('wb') as stderr:
        process = subprocess.Popen(isolated.command(inputs, directory), env=isolated.env(), stdout=stdout,
            stderr=stderr, preexec_fn=isolated.limits, start_new_session=True)
        try:
            while process.poll() is None:
                files = list(directory.rglob('*'))
                total = sum(path.lstat().st_size for path in files if not path.is_symlink())
                if total > isolated.MAX_BYTES or len(files) > 100:
                    status, limit_kind = 'resource_limit', 'output_limit'
                elif time.monotonic() - started > seconds:
                    status, limit_kind = 'resource_limit', 'run_budget' if budget_limited else 'wall_timeout'
                if limit_kind:
                    break
                time.sleep(.2)
        finally:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait()
    if status == 'executed' and process.returncode:
        status = 'script_failed'
    artifacts = list((directory / 'work').iterdir())
    if any(path.is_symlink() or not path.is_file() for path in artifacts):
        status, limit_kind = 'invalid_artifact', None
    result = dict(status=status, limit_kind=limit_kind, returncode=process.returncode,
        seconds=time.monotonic() - started, requested_seconds=seconds,
        stderr=(directory / 'stderr.txt').read_text(errors='replace')[-3000:],
        code_sha256=digest(directory / 'program.py'), network='isolated', credentials_mounted=False,
        GT_mounted=False, B_mounted=True, validators_mounted=False, geometry_acceptance=False,
        expected_outcomes_mounted=False)
    save(directory / 'execution.json', result)
    return result


class Runner:
    def __init__(self, run_directory, spec, root_getter, execute=execute_once):
        self.run_directory, self.spec = Path(run_directory), spec
        self.root_getter, self.execute = root_getter, execute

    def basis(self, code):
        root = self.root_getter()
        names = ('outputs/stage_repair/repaired.npz', 'outputs/scale_then_axis_v1/observation/scale_only.json',
            'outputs/agent_frozen/candidates.json', 'inputs/B_full.ply')
        return object_hash(dict(program=object_hash(code), files={name: digest(root / name) for name in names}))

    def __call__(self, code, inputs, directory):
        inputs, directory = Path(inputs), Path(directory)
        frozen = manifest(inputs)
        identity = self.basis(code)
        ledger_path = self.run_directory / 'acceptance_runtime_recovery.json'
        directory.mkdir(parents=True, exist_ok=False)
        with (self.run_directory / 'acceptance_runtime_recovery.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            ledger = read(ledger_path) if ledger_path.exists() else dict(bindings={})
            entry = ledger['bindings'].setdefault(identity, dict(retry_used=False, extended_completed=False))
            seconds = RECOVERY_SECONDS if entry['extended_completed'] else INITIAL_SECONDS
            attempts = []
            while True:
                remaining = remaining_seconds(self.run_directory, self.spec)
                if remaining <= 0:
                    raise AcceptanceBudgetExceeded('Frozen run budget exhausted; geometry remains unassessed')
                work = directory / ('attempt_%d' % len(attempts))
                if attempts and (manifest(inputs) != frozen or self.basis(code) != identity):
                    raise ValueError('Acceptance code/input binding changed before execution')
                record = self.execute(code, inputs, work, min(seconds, remaining), remaining < seconds)
                attempts.append(dict(directory=str(work), **record))
                if record.get('code_sha256') != hashlib.sha256(code.encode()).hexdigest():
                    raise ValueError('Executed acceptance program differs from registered code')
                if manifest(inputs) != frozen or self.basis(code) != identity:
                    raise ValueError('Acceptance code/input binding changed during execution')
                if len(attempts) > 1 or record.get('limit_kind') == 'wall_timeout':
                    entry['recovery_summary'] = [{key: row.get(key) for key in
                        ('status', 'limit_kind', 'seconds', 'requested_seconds', 'code_sha256')} for row in attempts]
                if record['status'] == 'executed':
                    if remaining_seconds(self.run_directory, self.spec) <= 0:
                        raise AcceptanceBudgetExceeded('Frozen run budget exhausted; geometry remains unassessed')
                    output = work / 'work/measurements.json'
                    if output.is_symlink() or not output.is_file() or output.stat().st_size > 262144:
                        raise ValueError('A regular measurements.json up to 256 KiB is required')
                    result = read(output)
                    if seconds == RECOVERY_SECONDS:
                        entry['extended_completed'] = True
                    entry['last_outcome'] = 'execution_completed_not_geometry_approval'
                    save(ledger_path, ledger)
                    save(directory / 'execution.json', dict(status='executed', attempts=attempts,
                        geometry_acceptance=False, timeout_recovered=len(attempts) > 1))
                    return result
                entry['last_outcome'] = record.get('limit_kind') or record['status']
                save(directory / 'execution.json', dict(status=record['status'], attempts=attempts,
                    geometry_acceptance=False, failure_category=entry['last_outcome']))
                timeout = record['status'] == 'resource_limit' and record.get('limit_kind') == 'wall_timeout'
                if timeout and not entry['retry_used'] and seconds == INITIAL_SECONDS:
                    entry['retry_used'] = True
                    save(ledger_path, ledger)
                    print(json.dumps(dict(event='acceptance_timeout_recovery', binding=identity[:16],
                        previous_seconds=INITIAL_SECONDS, retry_seconds=RECOVERY_SECONDS,
                        geometry_modified=False)), flush=True)
                    seconds = RECOVERY_SECONDS
                    continue
                save(ledger_path, ledger)
                if record.get('limit_kind') == 'run_budget':
                    raise AcceptanceBudgetExceeded('Frozen run budget exhausted; geometry remains unassessed')
                if timeout:
                    raise AcceptanceExecutionTimeout('Read-only acceptance timed out after bounded recovery; geometry remains unassessed')
                raise ValueError('Acceptance execution failed without retry: ' + record['status'] + ' ' + record.get('stderr', '')[-1200:])


@contextmanager
def acceptance_scope(run_directory, spec, root_getter):
    import authored_acceptance_executor_v1 as executor
    import acceptance_reuse_compute_v1 as reuse
    runner = Runner(run_directory, spec, root_getter)
    original_evaluate, original_preflight = executor.evaluate, reuse.preflight

    def evaluate(code, contract, moving, fixed, exported, directory, **kwargs):
        return original_evaluate(code, contract, moving, fixed, exported, directory, runner=runner)

    def preflight(root, proposals, definition, code, directory, **kwargs):
        return original_preflight(root, proposals, definition, code, directory, runner=runner)

    with patch.object(executor, 'evaluate', evaluate), patch.object(reuse, 'preflight', preflight):
        yield
