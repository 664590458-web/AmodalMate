from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'ops'), str(ROOT / 'vendor/controller_http')]
from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import argparse
import fcntl
import os
import shutil
import subprocess
import time

from common import CPU, digest, read, save
from state import State
from continue_legacy_runtime_v1 import no_other_process
from continue_stability_pending_v1 import publish, require_holder
from continue_stability_runtime_v1 import health
from serial_batch_v1 import stamp, terminate
from resumable_storage_v1 import compact_copies
import workflow_resilience_v1 as policy


SLICES = {
    '01729': dict(model_requests=40, reported_tokens=2000000, elapsed_seconds=2700),
    '01879': dict(model_requests=40, reported_tokens=2000000, elapsed_seconds=2700),
    '01577': dict(model_requests=60, reported_tokens=2500000, elapsed_seconds=3600),
    '00105': dict(model_requests=30, reported_tokens=2000000, elapsed_seconds=1800),
    '03595': dict(model_requests=30, reported_tokens=2000000, elapsed_seconds=1800),
}


def name_for(identity):
    return 'stability_' + identity + '_20261029_v1'


def prior_info(directory):
    mm_path = policy.review.record_directory(directory) / 'authorization.json'
    if mm_path.exists():
        policy.review.verify_binding(directory)
        mm_record = read(mm_path)
    else:
        policy.legacy.verify_binding(directory)
        mm_record = {'family':'legacy'}
    record_paths = [policy.previous_recovery.record_directory(directory) / 'activation.json',
        policy.review.record_directory(directory) / 'activation.json', policy.legacy.record_directory(directory) / 'activation.json']
    source = next((path for path in record_paths if path.exists()), None)
    limits = read(source)['effective_limits'] if source else read(directory / 'spec.json')['resource_limits']
    pending_legacy = mm_record['family'] == 'legacy' and not (policy.legacy.record_directory(directory) / 'activation.json').exists()
    controls = [mm_path, policy.legacy.record_directory(directory) / 'authorization.json']
    if source:
        controls.append(source)
    return dict(family=mm_record['family'], use_mm_review=mm_path.exists(), limits=limits, pending_legacy=pending_legacy,
        previous_activation=str(source) if source else None,
        controls={str(path):digest(path) for path in controls if path.exists()})


def eligible(directory, prior):
    state = State(directory)
    if prior['pending_legacy']:
        record = read(policy.legacy.record_directory(directory) / 'authorization.json')
        mm_record = read(policy.review.record_directory(directory) / 'authorization.json')
        if (not record.get('interrupted_cpu_assembly') or record['state_sha256_before'] != digest(directory / 'state.json')
                or mm_record['state_sha256_before'] != digest(directory / 'state.json')):
            raise ValueError('Only the originally authorized terminated CPU assembly may be reconciled')
    else:
        policy.previous_recovery.eligible(state)
    return state


def cleanup(batch, apply=False):
    report = dict(at=stamp(), apply=apply, before_free_bytes=shutil.disk_usage(ROOT).free, runs=[])
    allowed = {row['run_name'] for row in read(batch / 'plan.json')['cases']}
    for identity in SLICES:
        name = name_for(identity)
        if name not in allowed:
            raise ValueError('Cleanup is restricted to this explicit original batch')
        directory = ROOT / 'runs' / name
        with (directory / 'runner.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            no_other_process(directory)
            state = eligible(directory, prior_info(directory))
            result = compact_copies(state, dry_run=not apply)
            report['runs'].append(dict(run=name, **result))
            print('Storage', name, 'released_bytes', result['released_bytes'], 'candidates', result.get('candidate_bytes', 0), flush=True)
    report.update(after_free_bytes=shutil.disk_usage(ROOT).free,
        released_bytes=sum(row['released_bytes'] for row in report['runs']))
    destination = ROOT / 'reports' / policy.POLICY
    save(destination / ('storage_applied.json' if apply else 'storage_plan.json'), report)
    return report


def authorize(directory, statement, allowance):
    prior = prior_info(directory)
    state = eligible(directory, prior)
    destination = policy.record_directory(directory)
    if not statement.strip() or (destination / 'authorization.json').exists():
        raise ValueError('Explicit one-shot resilience authorization required')
    allowance = policy.previous_recovery.validate_allowance(allowance)
    record = dict(run=str(directory.resolve()), binding=policy.policy_binding(), user_authorization=statement,
        spec_sha256=digest(directory / 'spec.json'), release_sha256=digest(directory / 'release.json'),
        state_sha256_before=digest(directory / 'state.json'), base=prior, allowance=allowance,
        counters_reset=False, automatic_acceptance=False, created_at=stamp())
    save(destination / 'state_before.json', state.data)
    save(destination / 'authorization.json', record)
    return record


def prepare(batch, statement):
    destination = batch / policy.POLICY
    if (destination / 'plan.json').exists():
        raise FileExistsError('Existing queue must not be overwritten')
    allowed = {row['run_name'] for row in read(batch / 'plan.json')['cases']}
    cases = []
    for identity, allowance in SLICES.items():
        name = name_for(identity)
        directory = ROOT / 'runs' / name
        if name not in allowed or Path(read(directory / 'spec.json')['serial_resident_v1']['batch']) != batch:
            raise ValueError('Only original batch samples may continue')
        with (directory / 'runner.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            no_other_process(directory)
            record = authorize(directory, statement, allowance)
            cases.append(dict(run_name=name, allowance=allowance,
                authorization_sha256=digest(policy.record_directory(directory) / 'authorization.json')))
    plan = dict(cases=cases, binding=policy.policy_binding(), user_authorization=statement,
        original_plan_sha256=digest(batch / 'plan.json'), queue_pause_sha256=digest(batch / 'queue_pause.json'),
        created_at=stamp(), counters_reset=False, resident_services_stopped=False)
    save(destination / 'plan.json', plan)
    save(destination / 'queue.json', dict(status='prepared', current=None, results=[], cases=[row['run_name'] for row in cases]))
    return plan


def activate(directory):
    policy.verify_binding(directory)
    destination = policy.record_directory(directory)
    record = read(destination / 'authorization.json')
    if (destination / 'activation.json').exists() or digest(directory / 'state.json') != record['state_sha256_before']:
        raise ValueError('Already activated or source state changed')
    eligible(directory, record['base'])
    if record['base']['pending_legacy']:
        policy.legacy.activate(directory)
    if record['base']['family'] == 'legacy':
        ctl = (policy.review.legacy_controller(directory) if record['base']['use_mm_review']
            else policy.legacy.Controller(directory))
    else:
        ctl = policy.review.ResidentController(directory)
    policy.install(ctl)
    activated = time.time()
    baseline = policy.legacy.usage(ctl.state)
    started = ctl.state.data['transactions'][0]['started_at']
    limits = policy.previous_recovery.limits_for(record, baseline, activated, started)
    save(destination / 'activation.json', dict(activated_at=activated, baseline_usage=baseline,
        original_started_at=started, effective_limits=limits, counters_reset=False,
        authorization_sha256=digest(destination / 'authorization.json')))
    ctl.state.spec['resource_limits'] = limits
    data = ctl.state.data
    prior_status = dict(status=data['status'], stop_reason=data.get('stop_reason'), resource_budget_stop=data.get('resource_budget_stop'))
    data.update(status='active', stop_reason=None, stalled_actions=0, no_progress_escalated=False)
    for key in ('resource_budget_stop', 'reliability_progress', 'no_progress_consultation_limit'):
        data.pop(key, None)
    data.setdefault('events', []).append(dict(kind=policy.POLICY, at=activated, prior_status=prior_status,
        allowance=record['allowance'], geometry_changed=False, automatic_acceptance=False, counters_reset=False))
    data['directive'] = (data.get('directive') or '') + '\n' + policy.INSTRUCTIONS
    ctl.state.commit()
    return ctl


def case(batch, name):
    plan = read(batch / policy.POLICY / 'plan.json')
    row = next(item for item in plan['cases'] if item['run_name'] == name)
    directory = ROOT / 'runs' / name
    destination = policy.record_directory(directory)
    if plan['binding'] != policy.policy_binding() or row['authorization_sha256'] != digest(destination / 'authorization.json'):
        raise ValueError('Queue binding changed')
    with (directory / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        no_other_process(directory)
        old_result = read(batch / (name + '_result.json'))
        ctl = activate(directory)
        started = policy.activation(directory)['activated_at']
        save(destination / 'result_before.json', old_result)
        progress = read(batch / 'progress.json')
        progress.update(status='running', current=name, reason='证据投递和可恢复清理优化；agent自主修正和审核。')
        publish(batch, read(batch / 'plan.json'), progress)
        try:
            ctl.live()
        finally:
            state = read(directory / 'state.json')
            result = dict(run_name=name, status=state['status'], current=state['current'], pending=state.get('pending'),
                stop_reason=state.get('stop_reason'), finished_at=stamp(), recovery=policy.POLICY,
                seconds=(old_result.get('seconds') or 0.) + time.time() - started,
                continuation_seconds=time.time() - started, original_result=str(destination / 'result_before.json'))
            save(destination / 'result.json', result)
            save(batch / (name + '_result.json'), result)
            progress = read(batch / 'progress.json')
            progress['cases'] = [result if item['run_name'] == name else item for item in progress['cases']]
            publish(batch, read(batch / 'plan.json'), progress)


def run(batch, holder_pid):
    destination = batch / policy.POLICY
    plan, queue = read(destination / 'plan.json'), read(destination / 'queue.json')
    if queue['status'] != 'prepared':
        raise ValueError('A started queue cannot be replayed')
    queue.update(status='waiting_for_current_queue', waiting_since=stamp())
    save(destination / 'queue.json', queue)
    with (batch / 'pending_continuation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        holder = require_holder(batch, holder_pid)
        original = read(batch / 'plan.json')
        pause = read(batch / 'queue_pause.json')
        if pause.get('paused') and digest(batch / 'queue_pause.json') == plan['queue_pause_sha256'] and pause.get('infrastructure_reason'):
            pause.update(paused=False, resumed_at=stamp(), resume_authorization=plan['user_authorization'],
                resume_record=str(destination / 'plan.json'))
            save(batch / 'queue_pause.json', pause)
        environment = dict(os.environ, PYTHONPATH=str(ROOT / 'vendor/controller_http'), PYTHONDONTWRITEBYTECODE='1',
            OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
        try:
            for row in plan['cases']:
                if read(batch / 'queue_pause.json').get('paused'):
                    queue.update(status='paused_by_user', reason='No further case started')
                    break
                if policy.policy_binding() != plan['binding'] or digest(batch / 'plan.json') != plan['original_plan_sha256']:
                    raise ValueError('Frozen queue binding changed')
                require_holder(batch, holder_pid, holder['ticks'])
                queue.update(status='checking_resources', current=None, next_case=row['run_name'])
                save(destination / 'queue.json', queue)
                queue.update(resident_health=health(batch, original), status='running', current=row['run_name'])
                save(destination / 'queue.json', queue)
                print('Resilience continuation:', row['run_name'], flush=True)
                with (destination / (row['run_name'] + '.log')).open('x') as stream:
                    child = subprocess.Popen([CPU, '-u', '-B', __file__, 'case', '--batch', str(batch),
                        '--run-name', row['run_name'], '--send'], cwd=ROOT, env=environment,
                        stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                    started = time.monotonic()
                    try:
                        while child.poll() is None:
                            require_holder(batch, holder_pid, holder['ticks'])
                            if time.monotonic() - started > row['allowance']['elapsed_seconds'] + 600:
                                raise TimeoutError('Bounded case allowance and exit grace exceeded')
                            time.sleep(10)
                    finally:
                        terminate(child)
                result = read(policy.record_directory(ROOT / 'runs' / row['run_name']) / 'result.json')
                queue['results'].append(result)
                save(destination / 'queue.json', queue)
                if child.returncode or result['status'] == 'active':
                    raise RuntimeError('Controller exit needs reconciliation: ' + row['run_name'])
            else:
                queue.update(status='finished', current=None, reason='All authorized attempts ended; not all necessarily passed')
        except BaseException as error:
            queue.update(status='paused_infrastructure', reason=str(error))
            save(batch / 'queue_pause.json', dict(read(batch / 'queue_pause.json'), paused=True, infrastructure_reason=str(error)))
            raise
        finally:
            queue.update(updated_at=stamp(), resident_services_stopped=False)
            save(destination / 'queue.json', queue)
            progress = read(batch / 'progress.json')
            progress.update(status=queue['status'], current=queue.get('current'), reason=queue.get('reason'))
            publish(batch, original, progress)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('clean', 'prepare', 'case', 'run'))
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--run-name')
    parser.add_argument('--authorization', default='')
    parser.add_argument('--holder-pid', type=int)
    parser.add_argument('--send', action='store_true')
    args = parser.parse_args(argv)
    batch = args.batch.resolve()
    if not batch.is_relative_to(ROOT / 'batches') or args.mode != 'clean' and not args.send:
        parser.error('Project-local batch and explicit --send required for execution')
    if args.mode == 'clean':
        cleanup(batch, apply=args.send)
    elif args.mode == 'prepare':
        print(prepare(batch, args.authorization), flush=True)
    elif args.mode == 'case':
        if not args.run_name:
            parser.error('--run-name required')
        case(batch, args.run_name)
    else:
        if not args.holder_pid:
            parser.error('--holder-pid required')
        run(batch, args.holder_pid)


if __name__ == '__main__':
    main()
