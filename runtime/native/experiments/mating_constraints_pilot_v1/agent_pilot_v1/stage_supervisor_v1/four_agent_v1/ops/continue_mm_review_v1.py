from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'ops'), str(ROOT / 'vendor/controller_http')]
from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import argparse
import copy
from datetime import datetime
import fcntl
import math
import os
import subprocess
import time

from common import CPU, digest, read, save, verify
from continue_legacy_runtime_v1 import no_other_process
from continue_stability_pending_v1 import publish, require_holder
from continue_stability_runtime_v1 import health
from serial_batch_v1 import stamp, terminate
import legacy_runtime_recovery_v1 as legacy
import mm_review_efficiency_v1 as policy
import stability_reliability_v1 as stability
import stability_runtime_v1 as runtime


def authorize(directory, statement):
    if not statement.strip():
        raise ValueError('Explicit user authorization required')
    spec, state = read(directory / 'spec.json'), read(directory / 'state.json')
    family = 'runtime' if stability.POLICY in spec else 'legacy'
    if family == 'runtime':
        runtime.verify_binding(directory)
        if state['status'] not in ('paused_needs_evidence', 'paused_resource_budget'):
            raise ValueError('Only reconciled unfinished runs may receive the new policy')
    else:
        legacy.verify_binding(directory)
        if (legacy.record_directory(directory) / 'activation.json').exists():
            raise ValueError('Do not silently retry an already activated legacy continuation')
    if (directory / 'storage_archive.json').exists():
        raise ValueError('Archived runs cannot be resumed')
    unfinished = [row for row in state['transactions'] if row['status'] in ('reserved', 'started', 'uncertain')]
    legacy_interruption = family == 'legacy' and read(legacy.record_directory(directory) / 'authorization.json').get('interrupted_cpu_assembly')
    if unfinished and not legacy_interruption:
        raise ValueError('Uncertain previous transaction; no automatic replay')
    for side, hashes in read(directory / 'inputs.json').items():
        verify(directory / ('input_' + side), hashes)
    destination = policy.record_directory(directory)
    if (destination / 'authorization.json').exists():
        raise FileExistsError('A policy continuation is one-shot, not automatic repeated recovery')
    record = dict(run=str(directory.resolve()), user_authorization=statement, binding=policy.policy_binding(),
        family=family, spec_sha256=digest(directory / 'spec.json'), release_sha256=digest(directory / 'release.json'),
        state_sha256_before=digest(directory / 'state.json'), counters_reset=False, added_budget=False,
        original_results_preserved=True, automatic_acceptance=False, created_at=stamp())
    save(destination / 'state_before.json', state)
    save(destination / 'authorization.json', record)
    return record


def prepare(batch, names, statement):
    destination = batch / 'mm_review_continuation_v1'
    if (destination / 'plan.json').exists():
        raise FileExistsError('Existing policy queue must not be overwritten')
    allowed = {row['run_name'] for row in read(batch / 'plan.json')['cases']}
    if not names or len(set(names)) != len(names) or not set(names).issubset(allowed):
        raise ValueError('Distinct original-batch runs are required')
    records = []
    for name in names:
        directory = ROOT / 'runs' / name
        with (directory / 'runner.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            no_other_process(directory)
            if Path(read(directory / 'spec.json')['serial_resident_v1']['batch']) != batch:
                raise ValueError('Run belongs to another batch')
            record = authorize(directory, statement)
            records.append(dict(run_name=name, family=record['family'],
                authorization_sha256=digest(policy.record_directory(directory) / 'authorization.json')))
    plan = dict(binding=policy.policy_binding(), original_plan_sha256=digest(batch / 'plan.json'),
        queue_pause_sha256=digest(batch / 'queue_pause.json'), cases=records, user_statement=statement,
        created_at=stamp(), added_budget=False, resident_services_stopped=False)
    save(destination / 'plan.json', plan)
    save(destination / 'queue.json', dict(status='prepared', current=None, results=[], cases=names))
    return plan


def runtime_limits(directory, previous_result):
    record = read(runtime.overlay_path(directory).parent / 'time_accounting.json')
    effective = copy.deepcopy(record['effective_limits'])
    state = read(directory / 'state.json')
    started = state['transactions'][0]['started_at']
    stopped = datetime.fromisoformat(previous_result['finished_at']).timestamp()
    remaining = max(0., effective['elapsed_seconds'] - (stopped - started))
    effective['elapsed_seconds'] = math.ceil(time.time() - started + remaining)
    return effective


def case(batch, name):
    plan = read(batch / 'mm_review_continuation_v1/plan.json')
    row = next(item for item in plan['cases'] if item['run_name'] == name)
    directory, destination = ROOT / 'runs' / name, policy.record_directory(ROOT / 'runs' / name)
    if digest(destination / 'authorization.json') != row['authorization_sha256'] or policy.policy_binding() != plan['binding']:
        raise ValueError('Policy queue authorization changed')
    with (directory / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        no_other_process(directory)
        policy.verify_binding(directory)
        authorization = read(destination / 'authorization.json')
        if (destination / 'activation.json').exists() or digest(directory / 'state.json') != authorization['state_sha256_before']:
            raise ValueError('Continuation already started or source state changed')
        previous = read(batch / (name + '_result.json'))
        if row['family'] == 'legacy':
            legacy.activate(directory)
            controller = policy.legacy_controller(directory)
        else:
            controller = policy.ResidentController(directory)
            controller.state.spec['resource_limits'] = runtime_limits(directory, previous)
        activated = time.time()
        save(destination / 'activation.json', dict(activated_at=activated,
            authorization_sha256=digest(destination / 'authorization.json'),
            effective_limits=controller.state.spec['resource_limits'], added_budget=False))
        save(destination / 'result_before.json', previous)
        state = controller.state
        state.data.update(status='active', stop_reason=None)
        state.data.setdefault(policy.POLICY, {})['activated_at'] = activated
        state.data['directive'] = (state.data.get('directive') or '') + '\n' + policy.INSTRUCTIONS
        state.data.setdefault('events', []).append(dict(kind=policy.POLICY, at=activated,
            authorization=str(destination / 'authorization.json'), geometry_changed=False, counters_reset=False))
        state.commit()
        progress = read(batch / 'progress.json')
        progress.update(status='running', current=name, reason='MM分级审核与有界修正；原生成模型继续常驻。')
        publish(batch, read(batch / 'plan.json'), progress)
        try:
            controller.live()
        finally:
            state = read(directory / 'state.json')
            summary = dict(run_name=name, status=state['status'], stop_reason=state.get('stop_reason'),
                current=state['current'], pending=state.get('pending'), finished_at=stamp(),
                seconds=(previous.get('seconds') or 0.) + time.time() - activated,
                continuation_seconds=time.time() - activated, recovery=policy.POLICY,
                original_result=str(destination / 'result_before.json'))
            save(destination / 'result.json', summary)
            save(batch / (name + '_result.json'), summary)
            progress = read(batch / 'progress.json')
            progress['cases'] = [summary if item['run_name'] == name else item for item in progress['cases']]
            publish(batch, read(batch / 'plan.json'), progress)


def run(batch, holder_pid):
    destination = batch / 'mm_review_continuation_v1'
    plan, queue = read(destination / 'plan.json'), read(destination / 'queue.json')
    if queue['status'] != 'prepared':
        raise ValueError('No automatic queue replay')
    queue.update(status='waiting_for_current_queue', waiting_since=stamp())
    save(destination / 'queue.json', queue)
    with (batch / 'pending_continuation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        holder = require_holder(batch, holder_pid)
        if (digest(batch / 'queue_pause.json') != plan['queue_pause_sha256']
                or not read(batch / 'queue_pause.json').get('policy_upgrade_reason')):
            queue.update(status='paused_by_user', reason='Queue pause changed after preparation; no automatic override')
            save(destination / 'queue.json', queue)
            return
        pause = read(batch / 'queue_pause.json')
        pause.update(paused=False, policy_upgrade_completed_at=stamp(), policy=policy.POLICY)
        save(batch / 'queue_pause.json', pause)
        original = read(batch / 'plan.json')
        environment = dict(os.environ, PYTHONPATH=str(ROOT / 'vendor/controller_http'), PYTHONDONTWRITEBYTECODE='1',
            OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
        try:
            for row in plan['cases']:
                if read(batch / 'queue_pause.json').get('paused'):
                    queue.update(status='paused_by_user', reason='No additional case started')
                    break
                if policy.policy_binding() != plan['binding'] or digest(batch / 'plan.json') != plan['original_plan_sha256']:
                    raise ValueError('Frozen queue binding changed')
                require_holder(batch, holder_pid, holder['ticks'])
                queue.update(resident_health=health(batch, original), status='running', current=row['run_name'])
                save(destination / 'queue.json', queue)
                print('Continuing with MM review policy:', row['run_name'], flush=True)
                with (destination / (row['run_name'] + '.log')).open('x') as stream:
                    child = subprocess.Popen([CPU, '-u', '-B', __file__, 'case', '--batch', str(batch),
                        '--run-name', row['run_name'], '--send'], cwd=ROOT, env=environment,
                        stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                    started = time.monotonic()
                    try:
                        while child.poll() is None:
                            require_holder(batch, holder_pid, holder['ticks'])
                            if time.monotonic() - started > 11400:
                                raise TimeoutError('Original case execution window plus exit grace exceeded')
                            time.sleep(10)
                    finally:
                        terminate(child)
                result = read(policy.record_directory(ROOT / 'runs' / row['run_name']) / 'result.json')
                queue['results'].append(result)
                save(destination / 'queue.json', queue)
                if child.returncode or result['status'] == 'active':
                    raise RuntimeError('Controller did not stop normally: ' + row['run_name'])
            else:
                queue.update(status='finished', current=None, reason='All authorized attempts ended; not all are necessarily successful')
        except BaseException as error:
            queue.update(status='paused_infrastructure', reason=str(error))
            save(batch / 'queue_pause.json', dict(read(batch / 'queue_pause.json'), paused=True, infrastructure_reason=str(error)))
            raise
        finally:
            queue.update(updated_at=stamp(), resident_services_stopped=False)
            save(destination / 'queue.json', queue)
            progress = read(batch / 'progress.json')
            progress.update(status=queue['status'], current=queue.get('current'), reason=queue.get('reason'),
                mm_review_continuation=str(destination / 'queue.json'))
            publish(batch, original, progress)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('prepare', 'case', 'run'))
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--run-name', action='append')
    parser.add_argument('--authorization')
    parser.add_argument('--holder-pid', type=int)
    parser.add_argument('--send', action='store_true')
    args = parser.parse_args(argv)
    batch = args.batch.resolve()
    if not batch.is_relative_to(ROOT / 'batches') or not args.send:
        parser.error('Explicit --send and a project-local batch are required')
    if args.mode == 'prepare':
        print(prepare(batch, args.run_name or [], args.authorization or ''), flush=True)
    elif args.mode == 'case':
        if len(args.run_name or []) != 1:
            parser.error('Exactly one case required')
        case(batch, args.run_name[0])
    else:
        if not args.holder_pid:
            parser.error('--holder-pid required')
        run(batch, args.holder_pid)


if __name__ == '__main__':
    main()
