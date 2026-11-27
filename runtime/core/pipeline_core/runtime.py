import os
from pathlib import Path
import subprocess
import sys
import time

from .batch import BatchRunner, BatchServices, verify_batch
from .controller import Controller
from .dependencies import current_services, verify_startup
from .processes import process_identity, same_process
from .storage import digest, lock, read, save


def recover_delivery(directory):
    from .retention import verify_delivery

    path = directory / 'workflow/delivery.json'
    if path.exists() and (directory / 'storage_archive.json').exists():
        record = read(path)
        if record['status'] != 'complete' and all(record['steps'].get(key, {}).get('status') == 'complete'
                for key in ('certify', 'publish_memory', 'usage')):
            verify_delivery(directory, read(directory / 'delivery/manifest.json'))
            record['steps']['archive'] = dict(status='complete')
            record.update(status='complete', recovered_after_archive=True)
            save(path, record)


def run_case(root, batch, name):
    import compact_memory_runtime_v1 as memory
    import resident_pool_queue_v1 as resident_queue
    from unattended_policy_v1 import classify, event, latest_request, verify_binding
    from .binding import verify_runtime_binding
    from .retention import compact

    root, batch = Path(root), Path(batch)
    plan = verify_batch(batch)
    if name not in [row['run_name'] for row in plan['cases']]:
        raise ValueError('Run is not in the frozen batch')
    directory = root / 'runs' / name
    if not directory.is_dir() or not directory.resolve().is_relative_to((root / 'runs').resolve()):
        raise ValueError('This one-time runtime only executes existing authorized runs')
    resident_queue.require_active(batch, child=True)
    with lock(batch / 'case_locks' / (name + '.lock')), lock(directory / 'runner.lock'):
        verify_runtime_binding(directory, root)
        verify_binding(directory)
        resident = read(directory / 'spec.json')['serial_resident_v1']
        if resident['batch'] != str(batch) or resident['plan_sha256'] != digest(batch / 'plan.json'):
            raise ValueError('Run belongs to another queue')
        status = read(directory / 'state.json')['status']
        if status in ('cancelled_by_user', 'paused_by_user') or read(directory / 'state.json').get('workflow', {}).get('bounded_recovery_v1', {}).get('outcome', {}).get('terminal'):
            raise ValueError('A terminal case cannot be restarted')
        exit_path = directory / 'unattended/case_exit.json'
        if exit_path.exists():
            event(directory, 'prior_exit', record=read(exit_path))
            exit_path.unlink()
        if (directory / 'storage_archive.json').exists():
            compact(directory, already_locked=True)
            recover_delivery(directory)
            return
        try:
            from .evaluation_memory import prepare
            prepare(directory, memory)
            verify_runtime_binding(directory, root)
            Controller(directory, current_services(directory, root)).live()
            save(exit_path, dict(finished_at=time.time(), error=None))
            recover_delivery(directory)
        except Exception as error:
            state = read(directory / 'state.json')
            fault = classify(error, state, latest_request(directory, state))
            save(exit_path, dict(finished_at=time.time(), error_type=type(error).__name__,
                error=str(error)[:1600], classification=fault))
            raise


def execute_child(root, batch, row, plan):
    import active_time_v1 as activity
    from unattended_execution_v1 import terminate_owned

    directory = root / 'runs' / row['run_name']
    elapsed_limit = activity.remaining(directory)
    log_path = batch / 'logs' / (row['run_name'] + '.log')
    log_path.parent.mkdir(exist_ok=True)
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
    command = [sys.executable, '-u', '-B', '-m', 'pipeline_core', 'case', '--source-root', str(root),
        '--batch', str(batch), '--run-name', row['run_name'], '--send']
    try:
        with log_path.open('a') as stream:
            child = subprocess.Popen(command, cwd=Path(__file__).resolve().parent.parent, env=environment,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            row['process'] = process_identity(child.pid)
            save(batch / 'active_child.json', dict(run_name=row['run_name'], process=row['process']))
            started = time.monotonic()
            timed_out = False
            try:
                while child.poll() is None:
                    if time.monotonic() - started > elapsed_limit + plan['execution']['case_exit_grace_seconds']:
                        timed_out = True
                        break
                    time.sleep(.5)
            finally:
                terminate_owned(child)
            return dict(exit_code=child.returncode, seconds=time.monotonic() - started, timed_out=timed_out)
    finally:
        activity.observed_stop(directory, row.get('process'))


def batch_services(root, batch, authorize):
    import active_time_v1 as activity
    import geometry_candidate_v1 as geometry
    import resident_pool_v1 as pool
    import unattended_policy_v1 as policy
    import workflow_policy_v1 as workflow
    from unattended_execution_v1 import AdoptedProcess, terminate_owned

    return BatchServices(root=root, execute=lambda batch, row, plan: execute_child(root, batch, row, plan),
        health=lambda: pool.health(batch), remaining=activity.remaining, observed_stop=activity.observed_stop,
        alive=same_process, terminate=terminate_owned, adopt=AdoptedProcess, classify=policy.classify,
        allow_next=geometry.allow_next, continuous=workflow.continuous, authorize_dispatch=authorize)


def run_batch(root, batch, authorize):
    import resident_pool_v1 as pool
    import resident_pool_queue_v1 as resident_queue
    from unattended_preflight_v1 import probe
    from . import queue
    from .resources import run_with_resource_recovery

    verify_batch(batch)
    if all(row['status'] in queue.TERMINAL for row in read(batch / 'queue.json')['cases']):
        queue.deliver_report(batch)
        return queue.publish(batch)
    with resident_queue.turn(batch):
        result = probe()
        save(batch / 'preflight.json', result)
        if not result['passed']:
            raise RuntimeError('Preflight failed before any model startup')
        pool.ensure(batch)
        runner = BatchRunner(batch_services(root, batch, authorize))
        return run_with_resource_recovery(root, batch, runner.run)
