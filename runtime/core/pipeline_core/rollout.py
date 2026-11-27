import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .baseline import AUDIT, LEGACY_ROOT
from .binding import BINDING, bind_unused, release_record, rollback_unused
from .boundary import assert_unused
from .processes import same_process
from .storage import digest, lock, object_hash, read, save, verify_files


def hold_after_current(batch, audit):
    path = batch / 'queue_pause.json'
    previous = read(path) if path.exists() else None
    if previous and previous.get('paused'):
        raise ValueError('Existing user hold must not be replaced')
    record = dict(paused=True, reason='One-time consolidation: finish the current case, then switch at its committed boundary',
        owner='pipeline_consolidation_20261103_v1', at=time.time())
    saved = dict(batch=str(batch), before=previous, hold=record)
    save(audit / 'holds' / (str(time.time_ns()) + '.json'), saved)
    save(audit / 'dispatch_hold.json', saved)
    save(path, record)
    return record


@contextmanager
def case_boundary(root, batch, hold, targets):
    with lock(batch / 'batch.lock'), lock(batch / 'core_dispatch.lock'):
        queue = read(batch / 'queue.json')
        if read(batch / 'queue_pause.json') != hold or not hold.get('paused'):
            raise ValueError('Dispatch hold changed; preserve the new operator decision')
        if queue.get('current') or queue.get('status') in ('running', 'starting') or any(
                row['status'] == 'running' for row in queue['cases']):
            raise ValueError('Current case has not finished at a committed boundary')
        active = batch / 'active_child.json'
        if active.exists() and same_process(read(active).get('process')):
            raise ValueError('An existing case process is still alive')
        for row in queue['cases']:
            directory = root / 'runs' / row['run_name']
            for path in (directory / 'unattended/workers').glob('*.json'):
                if same_process(read(path).get('process')):
                    raise ValueError('An existing geometry worker is still alive')
        for name in targets:
            if next(row for row in queue['cases'] if row['run_name'] == name)['status'] != 'pending':
                raise ValueError('Only pending never-started cases may change runtime')
            assert_unused(root / 'runs' / name)
        yield queue


def bind_next(root, batch, release, audit, hold, *, mode='canary', canary=None):
    maximum = 1 if mode == 'canary' else 5
    queue = read(batch / 'queue.json')
    pending = [row['run_name'] for row in queue['cases'] if row['status'] == 'pending'][:maximum]
    if not pending:
        raise ValueError('No authorized existing pending cases remain; do not add experiments')
    release_record(release)
    with case_boundary(root, batch, hold, pending) as queue:
        checkpoint = audit / ('checkpoint_' + mode)
        if checkpoint.exists():
            raise ValueError('Checkpoint already exists; reconcile instead of overwriting it')
        checkpoint.mkdir(parents=True)
        snapshot_files = {}
        for name in ('queue.json', 'plan.json', 'queue_pause.json', 'active_child.json'):
            path = batch / name
            if path.exists():
                shutil.copyfile(path, checkpoint / name)
                snapshot_files[str(path)] = digest(path)
        for row in queue['cases']:
            directory = root / 'runs' / row['run_name']
            files = [directory / name for name in ('state.json', 'spec.json', 'release.json',
                'inputs.json', 'resource_usage.json', 'workflow/delivery.json')]
            files.extend(directory.glob('agents/*/api_ledger.json'))
            for path in files:
                if path.is_file():
                    target = checkpoint / row['run_name'] / path.relative_to(directory)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
                    snapshot_files[str(path)] = digest(path)
        verify_files(snapshot_files)
        save(checkpoint / 'manifest.json', dict(files=snapshot_files, committed_boundary=True,
            production_state_restore_allowed=False, preserves_future_usage=True))
        for name in pending:
            directory = root / 'runs' / name
            expected = {str(directory / filename): digest(directory / filename)
                for filename in ('state.json', 'spec.json', 'release.json', 'inputs.json')}
            bind_unused(directory, root, release, expected)
        authorization = dict(mode=mode, cases=pending, canary=canary,
            batch=str(batch), plan_sha256=digest(batch / 'plan.json'), release=release.name,
            historical_rows={row['run_name']: object_hash(row) for row in queue['cases']
                if row['status'] != 'pending'}, at=time.time(), new_experiments=False)
        path = audit / (mode + '_authorization.json')
        if path.exists():
            raise ValueError('Authorization already exists; do not overwrite')
        save(path, authorization)
        path.chmod(0o444)
        verify_files(snapshot_files)
        save(batch / 'queue_pause.json', dict(paused=False, authorization=str(path),
            previous_hold_hash=object_hash(hold), at=time.time()))
        return path


def rollback_pending(root, batch, audit, hold):
    queue = read(batch / 'queue.json')
    targets = [row['run_name'] for row in queue['cases'] if row['status'] == 'pending'
        and (root / 'runs' / row['run_name'] / BINDING).exists()]
    with case_boundary(root, batch, hold, targets):
        baseline = read(audit / 'baseline.json')['source_files']
        verify_files(baseline)
        withdrawn = []
        for name in targets:
            directory = root / 'runs' / name
            withdrawn.append(str(rollback_unused(directory, read(directory / BINDING))))
        save(audit / 'rollback_receipt.json', dict(at=time.time(), cases=targets, withdrawn=withdrawn,
            legacy_entry=str(root / 'ops/workflow_v1.py'), existing_started_runs_untouched=True,
            state_restored=False, costs_reset=False, queue_left_paused=True))
    return targets


def run_authorized(root, batch, release, authorization, audit):
    from .metrics import SequenceMetrics
    report = audit.parent / 'gpu1_resource_recovery_20261101_v1'
    metrics = SequenceMetrics(root, report,
        [report / 'review_followup_20261103_v1', report / 'extra_ten_review_20261103_v1'],
        audit, [root / 'batches' / name for name in read(audit / 'baseline.json')['batches']])
    command = [sys.executable, '-u', '-B', '-m', 'pipeline_core', 'run', '--source-root', str(root),
        '--batch', str(batch), '--authorization', str(authorization), '--send']
    record = dict(status='running', command=command, release=str(release), started_at=time.time())
    path = audit / (authorization.stem + '_execution.json')
    if path.exists():
        raise ValueError('Execution receipt exists; an explicit resume decision is required')
    save(path, record)
    with (audit / (authorization.stem + '.log')).open('a') as stream:
        process = subprocess.Popen(command, cwd=release, stdout=stream, stderr=subprocess.STDOUT)
        while True:
            try:
                metrics()
                record.pop('metrics_error', None)
            except Exception as error:
                record['metrics_error'] = type(error).__name__ + ': ' + str(error)[:1000]
            queue = read(batch / 'queue.json')
            record.update(updated_at=time.time(), current_case=queue.get('current'), batch_status=queue['status'])
            save(path, record)
            try:
                process.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                continue
    queue = read(batch / 'queue.json')
    selected = set(read(authorization)['cases'])
    record.update(status='finished' if process.returncode == 0 else 'needs_attention', returncode=process.returncode,
        finished_at=time.time(), batch_status=queue['status'],
        cases=[row for row in queue['cases'] if row['run_name'] in selected],
        all_complete=all(row['status'] == 'complete' and row.get('result', {}).get('completion') is True
            for row in queue['cases'] if row['run_name'] in selected))
    save(path, record)
    return record


def wait_for_boundary(root, batch, audit, hold, sleep=time.sleep):
    while True:
        if read(batch / 'queue_pause.json') != hold:
            raise ValueError('New operator decision while waiting; do not release the hold')
        queue = read(batch / 'queue.json')
        active = batch / 'active_child.json'
        alive = active.exists() and same_process(read(active).get('process'))
        if not queue.get('current') and queue.get('status') not in ('running', 'starting') and not alive:
            try:
                with lock(batch / 'batch.lock'):
                    return
            except BlockingIOError:
                pass
        save(audit / 'trial_status.json', dict(status='waiting_case_boundary', current_case=queue.get('current'),
            old_case_not_interrupted=True, at=time.time()))
        sleep(5)


def trial(root, batch, release, audit):
    if Path(__file__).resolve().parent.parent != release.resolve():
        raise ValueError('Trial coordination must also run from the immutable release')
    with lock(audit / 'trial.lock'):
        if (audit / 'canary_authorization.json').exists():
            raise ValueError('A trial already exists; inspect its real result before resuming')
        manifest = release_record(release)
        verify_files(manifest['baseline_sources'])
        hold_path = audit / 'dispatch_hold.json'
        if hold_path.exists():
            hold = read(hold_path)['hold']
            if read(batch / 'queue_pause.json') != hold:
                raise ValueError('Existing trial hold changed')
        else:
            hold = hold_after_current(batch, audit)
        try:
            wait_for_boundary(root, batch, audit, hold)
            authorization = bind_next(root, batch, release, audit, hold)
            canary = read(authorization)['cases'][0]
            save(audit / 'trial_status.json', dict(status='canary_running', run_name=canary,
                release=release.name, at=time.time(), existing_cases_only=True))
            result = run_authorized(root, batch, release, authorization, audit)
            if not result['all_complete'] or result['returncode']:
                save(audit / 'trial_status.json', dict(status='canary_needs_review', run_name=canary,
                    result=result, at=time.time(), promoted=False, geometry_failure_not_automatically_refactor_failure=True))
                return result
            remaining = [row for row in read(batch / 'queue.json')['cases'] if row['status'] == 'pending']
            if remaining:
                hold = hold_after_current(batch, audit)
                authorization = bind_next(root, batch, release, audit, hold, mode='observe_five', canary=canary)
                save(audit / 'trial_status.json', dict(status='bounded_observation_running', canary=canary,
                    cases=read(authorization)['cases'], release=release.name, at=time.time()))
                result = run_authorized(root, batch, release, authorization, audit)
            save(audit / 'trial_status.json', dict(status='finite_trial_finished', canary=canary,
                result=result, at=time.time(), more_cases_not_added=True, periodic_maintenance_created=False))
            return result
        except Exception as error:
            save(audit / 'trial_status.json', dict(status='needs_attention', at=time.time(),
                error_type=type(error).__name__, reason=str(error)[:1600], production_state_restored=False))
            raise


def main():
    parser = argparse.ArgumentParser(description='Finite one-time consolidation rollout; no recurring maintenance')
    parser.add_argument('mode', choices=('stage', 'hold', 'bind', 'run', 'trial', 'rollback'))
    parser.add_argument('--root', type=Path, default=LEGACY_ROOT)
    parser.add_argument('--audit', type=Path, default=AUDIT)
    parser.add_argument('--batch', type=Path)
    parser.add_argument('--authorization', type=Path)
    parser.add_argument('--observe-after')
    args = parser.parse_args()
    if args.mode == 'stage':
        from .qualification import stage_qualified
        print(stage_qualified(args.audit))
        return
    if not args.batch or not args.batch.resolve().is_relative_to(args.root.resolve() / 'batches'):
        parser.error('Existing project batch required')
    batch = args.batch.resolve()
    if args.mode == 'hold':
        print(hold_after_current(batch, args.audit))
        return
    release = Path(read(args.audit / 'qualified_release.json')['release_root'])
    if args.mode == 'trial':
        print(trial(args.root, batch, release, args.audit))
        return
    hold = read(args.audit / 'dispatch_hold.json')['hold']
    if args.mode == 'rollback':
        print(rollback_pending(args.root, batch, args.audit, hold))
        return
    if args.mode == 'bind':
        print(bind_next(args.root, batch, release, args.audit, hold,
            mode='observe_five' if args.observe_after else 'canary', canary=args.observe_after))
        return
    if not args.authorization:
        parser.error('--authorization required')
    print(run_authorized(args.root, batch, release, args.authorization, args.audit))


if __name__ == '__main__':
    main()
