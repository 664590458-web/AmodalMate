import csv
import fcntl
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from common import CPU, HERE, digest, object_hash, read, save, verify
from unattended_execution_v1 import AdoptedProcess, process_identity, same_process, terminate_owned
from unattended_policy_v1 import (POLICY, binding, classify, event, initialize, latest_request,
    remaining_seconds, settings, verify_binding)


TERMINAL = {'complete', 'unresolved', 'execution_failed', 'cancelled'}


def prepare(config_path, batch):
    from ops.serial_batch_v1 import ALLOWED, EXCLUDED, CLASSIFICATIONS, INVENTORY
    from resource_budget import validate
    config, batch = read(config_path), Path(batch).resolve()
    if not batch.is_relative_to(HERE / 'batches') or batch.exists():
        raise ValueError('Use an unused project-local batch directory')
    cases = config.get('cases', [])
    if not config.get('user_statement') or not 1 <= len(cases) <= 100:
        raise ValueError('Explicit authorization and 1..100 selected previews are required')
    if len({row['run_name'] for row in cases}) != len(cases) or len({row['source_joint'] for row in cases}) != len(cases):
        raise ValueError('Duplicate run names or source cases')
    taxonomy = {}
    with CLASSIFICATIONS.open() as stream:
        for row in csv.DictReader(stream):
            taxonomy.setdefault(row['joint_set'], []).append(row)
    with INVENTORY.open() as stream:
        splits = {row['joint_set']: row['split'] for row in csv.DictReader(stream)}
    rows = []
    for item in cases:
        row, preview = dict(item), Path(item['preview']).resolve()
        if (not re.fullmatch(r'[a-z][a-z0-9_]{0,63}_v[1-9][0-9]*', row['run_name'])
                or not preview.is_relative_to(HERE / 'selection')):
            raise ValueError('Invalid run name or selection path')
        if (HERE / 'runs' / row['run_name']).exists() or (preview / 'user_approval.json').exists():
            raise FileExistsError('Only fresh runs and unused approvals may enter this queue')
        matches = taxonomy.get(row['source_joint'], [])
        if (row['type'] not in ALLOWED or splits.get(row['source_joint']) != 'train'
                or not any(entry['primary_type'] == row['type'] for entry in matches)
                or any(EXCLUDED.intersection(part.strip() for part in entry['rule_hits'].split('|')) for entry in matches)):
            raise ValueError('Reserved, excluded or unverified dataset family')
        proposal = read(preview / 'proposal.json')
        warning = proposal.get('source_warning_decision', {})
        allowed_warning = (warning.get('disposition') == 'ignore_source_GT_mesh_overlap_as_selection_blocker'
            and warning.get('generated_acceptance_changed') is False and warning.get('prediction_inputs_changed') is False
            and proposal.get('source_audit', {}).get('closed_material') == [True, True])
        if (proposal['source_joint'] != row['source_joint'] or proposal.get('source_precision_audit_required')
                or proposal.get('analytic_source_gate_pass') is False
                or proposal.get('analytic_source_gate_pass') is not True and not allowed_warning
                or proposal.get('occluder_shape') != 'single_irregular_foreground_silhouette'):
            raise ValueError('Unverified source or non-irregular observation')
        for side, hashes in proposal['prediction_input_hashes'].items():
            verify(preview / ('input_' + side), hashes)
        for name, checksum in proposal['source_hashes'].items():
            if digest(name) != checksum:
                raise ValueError('Source input changed')
        row.update(preview=str(preview), proposal_sha256=digest(preview / 'proposal.json'), source_split='train')
        rows.append(row)
    limits = validate(config['resource_limits'])
    execution = settings(config.get('execution'))
    scripts = {str(path): digest(path) for folder in (HERE, HERE / 'ops') for path in folder.glob('*.py')
        if not path.name.startswith('test_')}
    plan = dict(version=POLICY, workflow='four_agent_v1', cases=rows, user_statement=config['user_statement'],
        resource_limits=limits, execution=execution, policy=binding(execution), scripts=scripts,
        sequential=True, keep_resident_after_batch=True, same_quality_parameters=True, created_at=time.time())
    batch.mkdir(parents=True)
    save(batch / 'plan.json', plan)
    save(batch / 'queue.json', dict(status='prepared', current=None, plan_sha256=digest(batch / 'plan.json'),
        cases=[dict(run_name=row['run_name'], status='pending', launches=0, resumes=0) for row in rows]))
    publish(batch)
    return plan


def verify_plan(batch):
    batch = Path(batch)
    plan, queue = read(batch / 'plan.json'), read(batch / 'queue.json')
    if (plan.get('version') != POLICY or queue['plan_sha256'] != digest(batch / 'plan.json')
            or plan.get('policy') != binding(plan['execution'])):
        raise ValueError('Frozen batch policy/plan changed')
    for name, checksum in plan['scripts'].items():
        if digest(name) != checksum:
            raise ValueError('Frozen batch source changed: ' + name)
    return plan


def case(batch, name):
    from run import initialize_approved
    from serial_resident_v1 import bind_run
    from unattended_controller_v1 import ResidentController
    plan = verify_plan(batch)
    row = next(item for item in plan['cases'] if item['run_name'] == name)
    directory, preview = HERE / 'runs' / name, Path(row['preview'])
    lock_path = batch / 'case_locks' / (name + '.lock')
    lock_path.parent.mkdir(exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not directory.exists():
            if digest(preview / 'proposal.json') != row['proposal_sha256']:
                raise ValueError('Frozen preview changed')
            approval = dict(approved=True, user_statement=plan['user_statement'],
                authorization_kind='user_delegated_batch_selection', user_viewed_exact_preview=False,
                selected_under_delegation=True, proposal_sha256=row['proposal_sha256'],
                batch_plan_sha256=digest(batch / 'plan.json'), resource_limits=plan['resource_limits'])
            prior = preview / 'user_approval.json'
            if prior.exists() and read(prior) != approval:
                raise ValueError('Different approval already exists')
            save(prior, approval)
            endpoints, devices = read(batch / 'endpoints.json'), read(batch / 'devices.json')
            directory = initialize(initialize_approved, preview, devices['trellis'], name,
                resource_limits=plan['resource_limits'], unattended_settings=plan['execution'])
            bind_run(directory, batch, endpoints, devices)
        verify_binding(directory)
        resident = read(directory / 'spec.json')['serial_resident_v1']
        if resident['batch'] != str(batch) or resident['plan_sha256'] != digest(batch / 'plan.json'):
            raise ValueError('Run belongs to another queue')
        with (directory / 'runner.lock').open('a') as runner_lock:
            fcntl.flock(runner_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            exit_path = directory / 'unattended/case_exit.json'
            if exit_path.exists():
                event(directory, 'prior_exit', record=read(exit_path))
                exit_path.unlink()
            if (directory / 'storage_archive.json').exists():
                import artifact_retention_v1 as retention
                from method_memory_v1 import BRIDGE_LOCK, export_library
                from unittest.mock import patch
                with BRIDGE_LOCK, patch.object(retention, 'export_library', export_library):
                    retention.compact(directory, already_locked=True)
                return
            try:
                from compact_memory_runtime_v1 import prepare_first_launch
                prepare_first_launch(directory)
                ResidentController(directory).live()
                save(directory / 'unattended/case_exit.json', dict(finished_at=time.time(), error=None))
            except Exception as error:
                state = read(directory / 'state.json')
                fault = classify(error, state, latest_request(directory, state))
                save(directory / 'unattended/case_exit.json', dict(finished_at=time.time(),
                    error_type=type(error).__name__, error=str(error)[:1600], classification=fault))
                raise


def outcome(directory):
    directory = Path(directory)
    if not (directory / 'state.json').exists():
        return dict(status='execution_failed', completion=False, category='startup_failure',
            retryable=False, scope='case', geometry_verdict='not_established')
    state = read(directory / 'state.json')
    fault = classify(state=state, ledger=latest_request(directory, state))
    exit_path = directory / 'unattended/case_exit.json'
    if exit_path.exists() and read(exit_path).get('error'):
        fault = read(exit_path)['classification']
    if state['status'] == 'complete':
        from artifact_retention_v1 import verify_delivery
        try:
            manifest = read(directory / 'delivery/manifest.json')
            verify_delivery(directory, manifest)
            if not any(row['path'].endswith('/stage_assembly/assembly.glb') for row in manifest['files']):
                raise ValueError('Final assembly model missing')
            return dict(status='complete', completion=True, controller_status=state['status'],
                category='complete', retryable=False, scope='case', geometry_verdict='accepted')
        except (OSError, ValueError, KeyError) as error:
            return dict(status='execution_failed', completion=False, controller_status='complete',
                category='delivery_incomplete', retryable=True, scope='case', reason=str(error)[:1200],
                geometry_verdict='accepted_delivery_pending')
    unresolved = any(row['status'] in ('reserved', 'started', 'uncertain') for row in state['transactions'])
    if unresolved:
        journal = directory / 'unattended/decision.json'
        phase = read(journal).get('phase') if journal.exists() else None
        fault = dict(category='checkpoint_recovery' if phase in ('requesting', 'decided', 'executed') else 'uncertain_execution',
            retryable=phase in ('requesting', 'decided', 'executed'), scope='case', geometry_verdict='not_established')
    elif state['status'] == 'active' and not exit_path.exists():
        fault = dict(category='checkpoint_recovery', retryable=True, scope='case', geometry_verdict='not_established')
    status = 'cancelled' if state['status'] == 'cancelled_by_user' else (
        'unresolved' if state['status'] in ('paused_resource_budget', 'paused_needs_evidence', 'paused_no_progress') else 'execution_failed')
    return dict(fault, status=status, completion=False, controller_status=state['status'],
        reason=state.get('stop_reason'), current=state.get('current'))


def execute_child(batch, row, plan):
    directory = HERE / 'runs' / row['run_name']
    elapsed_limit = remaining_seconds(directory) if directory.exists() and (directory / 'state.json').exists() else plan['resource_limits']['elapsed_seconds']
    log_path = batch / 'logs' / (row['run_name'] + '.log')
    log_path.parent.mkdir(exist_ok=True)
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
    with log_path.open('a') as stream:
        child = subprocess.Popen([CPU, '-u', '-B', str(HERE / 'ops/unattended_v1.py'), 'case', '--batch', str(batch),
            '--run-name', row['run_name'], '--send'], cwd=HERE, env=environment,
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


def publish(batch):
    queue = read(batch / 'queue.json')
    rows = queue['cases']
    progress = dict(status=queue['status'], current=queue.get('current'), updated_at=time.time(),
        cases=[dict(run_name=row['run_name'], **row.get('result', dict(status=row['status']))) for row in rows],
        complete=sum(row['status'] == 'complete' for row in rows),
        processed=sum(row['status'] in TERMINAL for row in rows), total=len(rows),
        automatic_resumes=sum(row['resumes'] for row in rows), manual_interventions=None)
    save(batch / 'progress.json', progress)
    lines = ['# v1 无人值守执行报告', '', '队列状态：' + queue['status'],
        '', '完成 %d / %d；处理结束不等于装配成功。' % (progress['complete'], len(rows)), '',
        '| 样本 | 状态 | 自动接续 | 原因类别 |', '| --- | --- | ---: | --- |']
    for row in rows:
        lines.append('| %s | %s | %s | %s |' % (row['run_name'], row['status'], row['resumes'],
            row.get('result', {}).get('category', '')))
    lines += ['', '不增加生成次数或验收豁免；失败、跳过和用户取消不计作装配成功。',
        '两模型由独立常驻宿主管理，调度退出不释放模型。',
        '零人工修改须结合冻结源与运行记录核验，不能仅凭本报告视为已证明稳定。']
    (batch / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    return progress


def run_batch(batch, execute=execute_child, health=None, clock=time.time, sleep=time.sleep):
    batch = Path(batch)
    plan = verify_plan(batch)
    if health is None:
        from unattended_services_v1 import health as resident_health
        health = lambda: resident_health(batch)
    with (batch / 'batch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = read(batch / 'queue.json')
        active = read(batch / 'active_child.json') if (batch / 'active_child.json').exists() else None
        if active and same_process(active.get('process')):
            queue.update(status='waiting_existing_child', current=active['run_name'])
            save(batch / 'queue.json', queue)
            publish(batch)
            directory = HERE / 'runs' / active['run_name']
            remaining = remaining_seconds(directory) if (directory / 'state.json').exists() else plan['resource_limits']['elapsed_seconds']
            deadline = clock() + remaining + plan['execution']['case_exit_grace_seconds']
            while same_process(active['process']) and clock() < deadline:
                sleep(.5)
            if same_process(active['process']):
                terminate_owned(AdoptedProcess(active['process']))
        for row in queue['cases']:
            if row['status'] == 'running':
                row.update(status='pending', recovered_scheduler=True)
        queue.update(status='running', current=None)
        try:
            while True:
                pending = [row for row in queue['cases'] if row['status'] == 'pending']
                if not pending:
                    deferred = [row for row in queue['cases'] if row['status'] == 'deferred']
                    if not deferred:
                        break
                    next_ready = min(row['ready_at'] for row in deferred)
                    sleep(max(0., next_ready - clock()))
                    for row in deferred:
                        if row['ready_at'] <= clock():
                            row['status'] = 'pending'
                    continue
                row = pending[0]
                verify_plan(batch)
                if (batch / 'queue_pause.json').exists() and read(batch / 'queue_pause.json').get('paused'):
                    queue.update(status='paused_by_user', current=None)
                    break
                if shutil.disk_usage(HERE).free < plan['execution']['minimum_free_disk_gib'] * 1024**3:
                    queue.update(status='paused_shared_resource', current=None, reason='shared_storage')
                    break
                try:
                    queue['resident_health'] = health()
                except Exception as error:
                    queue.update(status='paused_shared_resource', current=None, reason='resident_unavailable: ' + str(error)[:500])
                    break
                directory = HERE / 'runs' / row['run_name']
                if directory.exists() and (directory / 'state.json').exists():
                    prior = outcome(directory)
                    if prior['completion'] or prior['status'] == 'cancelled':
                        row.update(status=prior['status'], result=prior)
                        save(batch / 'queue.json', queue)
                        continue
                row.update(status='running', launches=row['launches'] + 1)
                queue['current'] = row['run_name']
                save(batch / 'queue.json', queue)
                publish(batch)
                try:
                    timing = execute(batch, row, plan)
                    result = dict(outcome(directory), **timing)
                except Exception as error:
                    result = dict(classify(error), status='execution_failed', completion=False,
                        reason=str(error)[:1200], error_type=type(error).__name__)
                row.setdefault('attempt_results', []).append(result)
                row['result'] = result
                if result['scope'] == 'batch':
                    row['status'] = 'pending'
                    queue.update(status='paused_shared_resource', current=None, reason=result['category'])
                    break
                can_retry = (result['retryable'] and row['resumes'] < plan['execution']['request_resumes']
                    and directory.exists() and remaining_seconds(directory) > 0)
                if can_retry:
                    row.update(status='deferred', resumes=row['resumes'] + 1,
                        ready_at=clock() + plan['execution']['cooldown_seconds'])
                else:
                    row['status'] = result['status']
                queue['current'] = None
                save(batch / 'queue.json', queue)
                publish(batch)
            else:
                raise AssertionError('Unreachable queue loop')
            if queue['status'] == 'running':
                queue.update(status='finished', current=None)
        except Exception as error:
            queue.update(status='paused_scheduler', reason=type(error).__name__ + ': ' + str(error)[:1200])
            raise
        finally:
            queue['updated_at'] = clock()
            save(batch / 'queue.json', queue)
            publish(batch)
    return queue
