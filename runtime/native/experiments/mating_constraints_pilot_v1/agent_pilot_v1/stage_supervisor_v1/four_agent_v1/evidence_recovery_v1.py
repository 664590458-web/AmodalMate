from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

from contextlib import ExitStack, contextmanager
import copy
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import time
from unittest.mock import patch

from common import CPU, HERE, ROLES, digest, object_hash, read, save
import diagnostic_delivery_v1 as original_media
import evidence_delivery_repair_v1 as media
import preflight_evidence_repair_v1 as preflight
import stream_failure_repair_v1 as transport
import unattended_controller_v1 as controller_module
import unattended_execution_v1 as execution
import unattended_policy_v1 as unattended
import unattended_scheduler_v1 as scheduler


POLICY = 'evidence_recovery_v1'
FILES = ('evidence_delivery_repair_v1.py', 'preflight_evidence_repair_v1.py', 'stream_failure_repair_v1.py',
    'evidence_recovery_v1.py', 'evidence_recovery_worker_v1.py', 'ops/evidence_recovery_v1.py',
    'ops/evidence_recovery_gallery_v1.py')
INSTRUCTIONS = '''User-authorized evidence/runtime repair continuation, still four-role v1. The original fixed
experiment is finished and remains a separate baseline. No failed attempt becomes accepted by this repair.
Multiple explicitly cited current diagnostic image groups can now be attached, including verified native B
inspection views only to assembly/global after B access opens. Check diagnostic_media_delivery before assuming
an image is absent. Scope, hashes and B/GT restrictions still apply; rereading is not experimental progress.
Failed authored-acceptance preflight now retains compact actual frame measurements, input dtypes/hashes and
execution information. A new read-only reproduction is labelled as such, not fabricated historical records.
Inspect frame_comparison: an invariance failure can concern support face selection or verdicts even when
numeric values agree. Resolve the demonstrated failing field, including deterministic support selection for
near-tied surface measurements; do not assume every frame-invariance error is a numeric precision failure.
Use those measurements to fix the demonstrated numeric/program issue; do not loosen a criterion or substitute
a different geometric goal. Read-only generic numeric helpers remain available. After code correction, register
the method and run all original positive, exported, counterexample and frame-invariance checks again.
Dataset attachment_type is a routing hint, not proof that B has that interface. Use complete authorized B views
and current local support to identify the relation. A failed spherical fit neither proves no connection nor
authorizes inventing a socket, arbitrary tangency, or editing B. If current geometry supports another relation,
state its evidence and author its meaningful acceptance through existing tools; global must assess goal coverage.
The previously exhausted unchanged-geometry diagnostic window has one explicit recovery allowance of TWO fresh
discriminating diagnostics, not an unlimited reset. Prefer newly delivered evidence and an executable supported
hypothesis over repeated path searches. Original model/token/generation budgets are preserved; only paused wall
time is excluded under this explicit authorization. Controller, nested body dispatch, worker and authored-acceptance
sandbox now share that same active-time accounting. Historical pause-related budget failures remain recorded;
use fresh execution evidence to distinguish an old clock fault from actual exhausted resources. Do not edit
geometry merely because an earlier acceptance program never started. Recovery is separate from original success.'''


def folder(directory):
    return Path(directory) / POLICY


def binding():
    return dict(version=POLICY, sources={name: digest(HERE / name) for name in FILES},
        instructions_sha256=object_hash(INSTRUCTIONS), geometry_thresholds_changed=False,
        generation_allowance_added=False, diagnostic_recovery_allowance=2)


def verify(directory):
    directory = Path(directory).resolve()
    record = read(folder(directory) / 'authorization.json')
    recovery = Path(record['recovery'])
    plan = read(recovery / 'plan.json')
    if (record['plan_sha256'] != digest(recovery / 'plan.json') or plan['binding'] != binding()
            or not plan.get('user_statement') or directory.parent != HERE / 'runs'):
        raise ValueError('Recovery authorization/source binding changed')
    row = next(item for item in plan['cases'] if item['run_name'] == directory.name)
    for name in ('spec.json', 'release.json'):
        if digest(directory / name) != row['controls'][name]:
            raise ValueError('Original frozen run changed: ' + name)
    if digest(Path(plan['batch']) / 'plan.json') != plan['base_plan_sha256']:
        raise ValueError('Original batch changed')
    unattended.verify_binding(directory)
    return plan, row


def activation(directory):
    plan, row = verify(directory)
    active = read(folder(directory) / 'activation.json')
    if (active['authorization_sha256'] != digest(folder(directory) / 'authorization.json')
            or active['baseline_seconds'] != row['baseline_seconds']):
        raise ValueError('Recovery activation changed')
    return active


def effective_elapsed(active, now=None):
    return active['baseline_seconds'] + max(0., (time.time() if now is None else now) - active['activated_at'])


@contextmanager
def budget_scope(directory):
    import resource_budget
    import body_repair_guidance_v1 as body
    import acceptance_timeout_recovery_v1 as acceptance
    directory = Path(directory)
    active = activation(directory)
    original_check = resource_budget.check

    def check(state, stage=None, now=None, operation=None):
        if state.directory != directory:
            return original_check(state, stage, now, operation)
        transactions = state.data['transactions']
        started = transactions[0]['started_at'] if transactions else time.time()
        return original_check(state, stage, started + effective_elapsed(active, now), operation)

    def remaining(target, now=None):
        if Path(target) != directory:
            raise ValueError('Recovery worker tried another run budget')
        return max(0., read(directory / 'spec.json')['resource_limits']['elapsed_seconds'] - effective_elapsed(active, now))

    def acceptance_remaining(target, spec, now=None):
        if spec.get('resource_limits') != read(directory / 'spec.json')['resource_limits']:
            raise ValueError('Acceptance budget differs from frozen run limits')
        return remaining(target, now)

    with ExitStack() as stack:
        stack.enter_context(patch.object(resource_budget, 'check', check))
        stack.enter_context(patch.object(body, 'BASE_BUDGET_CHECK', check))
        for module in (execution, unattended, scheduler):
            stack.enter_context(patch.object(module, 'remaining_seconds', remaining))
        stack.enter_context(patch.object(acceptance, 'remaining_seconds', acceptance_remaining))
        yield remaining


@contextmanager
def worker_scope(directory):
    original_popen = subprocess.Popen

    def launch(command, *args, **kwargs):
        if isinstance(command, (list, tuple)) and len(command) > 2 and command[2] == str(HERE / 'unattended_worker_v1.py'):
            command = list(command)
            command[2] = str(HERE / 'evidence_recovery_worker_v1.py')
        return original_popen(command, *args, **kwargs)

    with execution.worker_scope(directory), patch.object(subprocess, 'Popen', launch):
        yield


class RecoveryMixin:
    def __init__(self, directory):
        self.recovery_active = activation(directory)
        super().__init__(directory)

    def diagnostic_window(self):
        identity, original = super().diagnostic_window()
        if identity != self.recovery_active['diagnostic_window']:
            return identity, original
        window = self.state.data.setdefault(POLICY, {}).setdefault('diagnostic_window', dict(count=3,
            extension=dict(kind='explicit_user_recovery', extra_executions=2), stage=original['stage']))
        return identity, window

    def transports(self):
        from resource_budget import check
        from provider_route_v1 import Session
        return {role: transport.Transport(self.state.directory / 'agents' / role, None, None,
            soft_limits=dict(model_requests=20, known_tokens=160000),
            budget_guard=lambda: check(self.state), session_factory=Session) for role in ROLES}

    def snapshot(self, role):
        with patch.object(original_media, 'collect', media.collect):
            messages = super().snapshot(role)
        messages[0]['content'] += '\n' + INSTRUCTIONS
        if role in ('assembly', 'global'):
            attempt = self.state.latest('assembly')
            if attempt:
                candidates = [folder(self.state.directory) / 'preflight_audits' / attempt['id'] / 'report.json',
                    self.state.directory / 'attempts' / attempt['id'] / 'acceptance_preflight/report.json']
                for path in candidates:
                    if not path.is_file() or path.is_symlink():
                        continue
                    report = read(path)
                    job_path = self.state.directory / 'attempts' / attempt['id'] / 'worker_job.json'
                    job = read(job_path)
                    definition = job.get('acceptance_preflight', {})
                    if (report.get('evidence_schema') != 'preflight_runtime_evidence_v1'
                            or report.get('code_sha256') != object_hash(definition.get('code'))
                            or report.get('definition_sha256') != object_hash(definition.get('definition'))):
                        continue
                    messages[1]['content'].append(dict(type='input_text', text=json.dumps(dict(
                        actual_preflight_execution_evidence=report, attempt=attempt['id'],
                        is_read_only_reproduction=path.is_relative_to(folder(self.state.directory)),
                        geometry_accepted=False), ensure_ascii=False)))
                    break
        return messages


class RecoveryController(RecoveryMixin, controller_module.ResidentController):
    pass


def audit_failed_preflight(directory):
    from unattended_worker_v1 import measurement_scope
    state = read(directory / 'state.json')
    identity = state['current'].get('assembly')
    if not identity:
        return None
    attempt = directory / 'attempts' / identity
    record = attempt / 'acceptance_preflight/report.json'
    if not record.exists() or read(record).get('passed') is not False:
        return None
    job = read(attempt / 'worker_job.json')
    settings = job.get('acceptance_preflight')
    poses = attempt / 'sandbox/work/poses.json'
    if not settings or not poses.is_file() or poses.is_symlink():
        return None
    output = folder(directory) / 'preflight_audits' / identity
    if (output / 'report.json').exists():
        return read(output / 'report.json')
    root = Path(job['root'])
    if root != attempt / 'workspace/cases' / read(directory / 'spec.json')['case_id']:
        raise ValueError('Preflight audit root changed')
    before = {str(path): digest(path) for path in (attempt / 'worker_job.json', poses, record)}
    try:
        with measurement_scope():
            preflight.preflight(root, read(poses), settings['definition'], settings['code'], output)
    except ValueError:
        if not (output / 'report.json').exists():
            raise
    for name, checksum in before.items():
        if digest(name) != checksum:
            raise ValueError('Read-only audit changed original evidence')
    report = read(output / 'report.json')
    report.update(read_only_reproduction=True, original_failed_report_unchanged=True,
        original_inputs=before, historical_missing_frames_recovered=False)
    save(output / 'report.json', report)
    return report


def prepare(batch, recovery, names, statement):
    batch, recovery = Path(batch).resolve(), Path(recovery).resolve()
    base = scheduler.verify_plan(batch)
    queue = read(batch / 'queue.json')
    if queue['status'] != 'finished' or not statement or not recovery.is_relative_to(batch / 'recoveries') or recovery.exists():
        raise ValueError('Explicit unused recovery for a finished original batch required')
    if not names or len(set(names)) != len(names):
        raise ValueError('Select distinct unfinished run names')
    rows = []
    for name in names:
        result = next(row for row in queue['cases'] if row['run_name'] == name)
        if result['status'] not in ('unresolved', 'execution_failed'):
            raise ValueError('Do not resume complete or cancelled cases')
        directory = HERE / 'runs' / name
        spec, state = controller_module.verify_run(directory)
        if state['status'] not in ('paused_needs_evidence', 'paused_external_service', 'paused_no_progress'):
            raise ValueError('Uncertain or budget-exhausted run is not eligible')
        if any(row['status'] in ('reserved', 'started', 'uncertain') for row in state['transactions']):
            raise ValueError('Resolve uncertain execution before authorizing a new decision')
        seconds = result['result']['seconds']
        if seconds <= 0 or seconds >= spec['resource_limits']['elapsed_seconds'] or folder(directory).exists():
            raise ValueError('No unspent time or recovery already exists')
        rows.append(dict(run_name=name, baseline_seconds=seconds, original_result=result,
            controls={filename: digest(directory / filename) for filename in ('state.json', 'spec.json', 'release.json')}))
    recovery.mkdir(parents=True)
    plan = dict(policy=POLICY, batch=str(batch), user_statement=statement, binding=binding(), cases=rows,
        base_plan_sha256=digest(batch / 'plan.json'), base_queue_sha256=digest(batch / 'queue.json'),
        time_accounting='original active seconds plus continuation; user-authorized exclusion of paused wall time',
        created_at=time.time(), original_success=sum(row['status'] == 'complete' for row in queue['cases']))
    for name in ('plan.json', 'queue.json', 'progress.json', 'REPORT.md', 'index.html'):
        shutil.copyfile(batch / name, recovery / ('baseline_' + name))
    for row in rows:
        directory = HERE / 'runs' / row['run_name']
        destination = recovery / 'baseline_runs' / row['run_name']
        destination.mkdir(parents=True)
        for name in ('state.json', 'spec.json', 'release.json'):
            shutil.copyfile(directory / name, destination / name)
    save(recovery / 'plan.json', plan)
    save(recovery / 'queue.json', dict(status='prepared', current=None,
        plan_sha256=digest(recovery / 'plan.json'), cases=[dict(run_name=row['run_name'], status='pending') for row in rows]))
    for row in rows:
        directory = HERE / 'runs' / row['run_name']
        save(folder(directory) / 'authorization.json', dict(recovery=str(recovery), plan_sha256=digest(recovery / 'plan.json')))
    return plan


def case(recovery, name):
    recovery, directory = Path(recovery), HERE / 'runs' / name
    plan, row = verify(directory)
    if Path(plan['batch']) != recovery.parent.parent:
        raise ValueError('Recovery path mismatch')
    with (directory / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        controller_module.verify_run(directory)
        active_path = folder(directory) / 'activation.json'
        if not active_path.exists():
            if digest(directory / 'state.json') != row['controls']['state.json']:
                raise ValueError('Paused state changed before authorized activation')
            state = read(directory / 'state.json')
            from state import State
            loaded = State(directory)
            pending = state.get('pending') or {}
            stage = pending.get('from_stage') if pending.get('kind') == 'diagnostic_progress_review' else loaded.next_stage()
            save(active_path, dict(authorization_sha256=digest(folder(directory) / 'authorization.json'),
                activated_at=time.time(), baseline_seconds=row['baseline_seconds'],
                diagnostic_window=object_hash([stage, state['current']])))
            state.update(status='active', stop_reason=None, stalled_actions=0, no_progress_escalated=False)
            state.pop('resource_budget_stop', None)
            state.setdefault(POLICY, {})['activation'] = dict(user_authorized=True, original_state_sha256=row['controls']['state.json'],
                original_result_preserved=True, geometry_accepted=False)
            save(directory / 'state.json', state)
        with budget_scope(directory), patch.object(controller_module, 'worker_scope', worker_scope):
            audit_failed_preflight(directory)
            controller = RecoveryController(directory)
            controller.live()
            if controller.state.data['status'] == 'paused_external_service' and controller.prepare_resume():
                controller.live()
        save(folder(directory) / 'result.json', dict(scheduler.outcome(directory), finished_at=time.time()))


def report(recovery):
    plan, queue = read(recovery / 'plan.json'), read(recovery / 'queue.json')
    passed = sum(row['status'] == 'complete' for row in queue['cases'])
    lines = ['# 用户授权修复接续（与原固定版本分开）', '',
        f'原固定版本：{plan["original_success"]}/7；本次接续完成：{passed}/{len(queue["cases"])}。',
        '原队列、计划及各例修复前state保留；修复后成功不冒充原版本无人干预成功。', '',
        '| 样本 | 接续状态 | 原因 |', '| --- | --- | --- |']
    for row in queue['cases']:
        lines.append('| %s | %s | %s |' % (row['run_name'], row['status'], row.get('result', {}).get('reason', '') or ''))
    (recovery / 'REPORT.md').write_text('\n'.join(lines) + '\n')


def run(recovery):
    recovery = Path(recovery)
    plan = read(recovery / 'plan.json')
    if plan['binding'] != binding():
        raise ValueError('Frozen recovery source changed')
    from unattended_services_v1 import health
    with (recovery / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = read(recovery / 'queue.json')
        if queue['plan_sha256'] != digest(recovery / 'plan.json'):
            raise ValueError('Recovery queue binding changed')
        if any(row['status'] == 'running' for row in queue['cases']):
            raise RuntimeError('An interrupted recovery needs checkpoint reconciliation; do not skip or replay it')
        queue.update(status='running', started_at=queue.get('started_at', time.time()))
        try:
            for row in queue['cases']:
                if row['status'] != 'pending':
                    continue
                health(Path(plan['batch']))
                if shutil.disk_usage(HERE).free < 100 * 1024**3:
                    raise RuntimeError('Shared disk below original safety floor')
                row.update(status='running', started_at=time.time())
                queue['current'] = row['run_name']
                save(recovery / 'queue.json', queue)
                report(recovery)
                directory = HERE / 'runs' / row['run_name']
                original = next(item for item in plan['cases'] if item['run_name'] == row['run_name'])
                seconds = read(directory / 'spec.json')['resource_limits']['elapsed_seconds'] - original['baseline_seconds']
                with (recovery / (row['run_name'] + '.log')).open('a') as stream:
                    child = subprocess.Popen([CPU, '-u', '-B', str(HERE / 'ops/evidence_recovery_v1.py'), 'case',
                        '--recovery', str(recovery), '--run-name', row['run_name'], '--send'], cwd=HERE,
                        stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                    try:
                        child.wait(timeout=seconds + 60)
                    except subprocess.TimeoutExpired:
                        execution.terminate_owned(child)
                    finally:
                        execution.terminate_owned(child)
                result = scheduler.outcome(directory)
                result.update(exit_code=child.returncode, continuation_seconds=time.time() - row['started_at'])
                row.update(status=result['status'], result=result, finished_at=time.time())
                queue['current'] = None
                save(recovery / 'queue.json', queue)
                report(recovery)
            queue.update(status='finished', finished_at=time.time())
        except Exception as error:
            queue.update(status='paused_shared_resource', reason=str(error)[:1200])
            raise
        finally:
            save(recovery / 'queue.json', queue)
            report(recovery)
