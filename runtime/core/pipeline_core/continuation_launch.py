import argparse
from pathlib import Path
import shutil
import sys
import time

from .binding import release_record
from .continuation_release import AUTHORIZED, migrate
from .processes import same_process
from .storage import digest, lock, read, save, verify_files


def controller_fault(result, state):
    return (result.get('exit_code', 0) != 0 or result.get('timed_out')
        or state.get('status') in ('paused_action_contract', 'paused_no_progress', 'paused_technical_recovery',
            'paused_workflow_infrastructure')
        or result.get('scope') == 'batch' or result.get('status') == 'execution_failed')


def authorized_runs(root, authorization):
    runs = authorization.get('runs', [])
    if not runs or not any(runs == list(AUTHORIZED[index:]) for index in range(len(AUTHORIZED))):
        raise PermissionError('Only the original ordered cases or their remaining suffix may be resumed')
    for name in AUTHORIZED[:AUTHORIZED.index(runs[0])]:
        directory = root / 'runs' / name
        if read(directory / 'state.json').get('status') != 'complete':
            raise PermissionError('A preceding case is not complete; do not skip it')
        delivery = read(directory / 'workflow/delivery.json')
        if delivery.get('status') != 'complete' or delivery.get('geometry_accepted') is not True:
            raise PermissionError('A preceding case has no completed accepted delivery')
    for name in runs:
        from .continuation_release import idle
        directory = root / 'runs' / name
        idle(directory, read(directory / 'state.json'))
    return runs


def run(root, batch, audit, release):
    from .batch import verify_batch
    from .runtime import execute_child
    from . import queue
    import resident_pool_v1 as pool
    import resident_pool_queue_v1 as serial
    import active_time_v1 as clock
    from unattended_preflight_v1 import probe

    authorization = read(audit / 'resumption_authorization.json')
    if authorization['release_root'] != str(release):
        raise PermissionError('This finite runner only accepts the explicit ordered three-case authorization')
    verify_files(authorization['qualification_files'])
    manifest = release_record(release)
    verify_files(manifest['baseline_sources'])
    plan = verify_batch(batch)
    if authorization['plan_sha256'] != digest(batch / 'plan.json'):
        raise ValueError('Frozen batch plan changed')
    sequence_path = audit / 'resumption_progress.json'
    if sequence_path.exists():
        prior = read(sequence_path)
        if prior.get('started'):
            raise PermissionError('Finite launch already started; inspect committed results instead of replaying it')
    runs = authorized_runs(root, authorization)
    progress = dict(started=True, runs=runs, results=[], status='preflight', at=time.time())
    with lock(audit / 'resumption.lock'), lock(batch / 'batch.lock'), lock(batch / 'core_dispatch.lock'):
        authorized_runs(root, authorization)
        current_queue = read(batch / 'queue.json')
        if current_queue.get('current') or current_queue.get('status') in ('running', 'starting'):
            raise ValueError('Another queue is active')
        child = batch / 'active_child.json'
        if child.exists() and same_process(read(child).get('process')):
            raise ValueError('Another case worker is active')
        save(sequence_path, progress)
        with serial.turn(batch):
            preflight = probe()
            save(audit / 'live_preflight.json', preflight)
            if not preflight['passed']:
                raise RuntimeError('Environment preflight failed; no case was migrated')
            pool.ensure(batch)
            for name in runs:
                if read(batch / 'queue_pause.json').get('paused'):
                    progress.update(status='paused_by_user', next=name)
                    break
                if shutil.disk_usage(root).free < plan['execution']['minimum_free_disk_gib'] * 1024**3:
                    progress.update(status='paused_shared_storage', next=name)
                    break
                pool.health(batch)
                directory = root / 'runs' / name
                migrate(directory, root, release, authorization['expected'][name])
                row = next(row for row in current_queue['cases'] if row['run_name'] == name)
                row.setdefault('operator_resumption_history', []).append(dict(at=time.time(),
                    prior_status=row['status'], prior_result=row.get('result'), authorization=str(audit / 'resumption_authorization.json')))
                row.update(status='running', launches=row.get('launches', 0) + 1)
                current_queue.update(status='running', current=name)
                save(batch / 'queue.json', current_queue)
                queue.publish(batch)
                progress.update(status='running', current=name)
                save(sequence_path, progress)
                timing = execute_child(root, batch, row, plan)
                result = dict(queue.outcome(directory), **timing)
                current_state = read(directory / 'state.json')
                queue.settle(row, result, plan, clock.remaining(directory), time.time())
                current_queue['current'] = None
                progress['results'].append(dict(run=name, **result))
                if controller_fault(result, current_state) or row['status'] == 'deferred':
                    current_queue['status'] = 'paused_scheduler'
                    progress.update(status='paused_for_diagnosis', current=None,
                        reason='Controller/technical failure or retry needs verification before dispatching the next authorized case')
                    save(batch / 'queue.json', current_queue)
                    save(sequence_path, progress)
                    queue.publish(batch)
                    break
                save(batch / 'queue.json', current_queue)
                queue.publish(batch)
            else:
                current_queue.update(status='finished', current=None)
                progress.update(status='finished', current=None)
            save(batch / 'queue.json', current_queue)
            save(sequence_path, progress)
            queue.publish(batch)
            queue.deliver_report(batch)
    return progress


def main():
    parser = argparse.ArgumentParser(description='One-time authorized assembly continuation; no new cases or permanent service')
    parser.add_argument('--source-root', required=True, type=Path)
    parser.add_argument('--batch', required=True, type=Path)
    parser.add_argument('--audit', required=True, type=Path)
    parser.add_argument('--send', action='store_true')
    arguments = parser.parse_args()
    release = Path(__file__).resolve().parent.parent
    release_record(release)
    root, batch, audit = arguments.source_root.resolve(), arguments.batch.resolve(), arguments.audit.resolve()
    if not arguments.send or not batch.is_relative_to(root / 'batches'):
        parser.error('Explicit --send and an existing frozen batch are required')
    sys.path[:0] = list(map(str, (root, root / 'ops', root / 'selection', root / 'vendor/controller_http', root.parents[1])))
    from stability_runtime_bootstrap_v1 import bootstrap
    bootstrap()
    try:
        run(root, batch, audit, release)
    except Exception as error:
        save(audit / 'launch_failure.json', dict(error_type=type(error).__name__, reason=str(error)[:1800],
            at=time.time(), subsequent_dispatch_stopped=True, usage_reset=False))
        raise


if __name__ == '__main__':
    main()
