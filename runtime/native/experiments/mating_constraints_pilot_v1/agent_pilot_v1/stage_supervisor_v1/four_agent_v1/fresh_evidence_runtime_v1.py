from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

from common import HERE, PROJECT, ROLES, digest, object_hash, read, save
import active_time_v1 as clock
import diagnostic_delivery_v1 as original_media
import evidence_delivery_repair_v1 as media
import stream_failure_repair_v1 as transport
import unattended_controller_v1 as controllers
import unattended_execution_v1 as execution
import unattended_policy_v1 as policy
import unattended_scheduler_v1 as scheduler
import unattended_services_v1 as services
import unattended_worker_v1 as worker
from fresh_measurements_v1 import measurement_scope
import compact_memory_runtime_v1 as compact_memory


POLICY = 'fresh_evidence_runtime_v1'
FILES = ('fresh_evidence_runtime_v1.py', 'fresh_evidence_worker_v1.py', 'ops/fresh_evidence_v1.py',
    'evidence_delivery_repair_v1.py', 'preflight_evidence_repair_v1.py', 'stream_failure_repair_v1.py',
    'active_time_v1.py', 'fresh_measurements_v1.py', str(PROJECT / 'run_v1.py'), *compact_memory.FILES)
BASE_INITIALIZE = scheduler.initialize
BASE_EXECUTE_CHILD = scheduler.execute_child
BASE_BATCH_BINDING = scheduler.binding
BASE_LAUNCH_HOST = services.launch_host
INSTRUCTIONS = '''Fresh-run evidence/runtime repairs, still four-role v1. This is a new experiment,
not a continuation or a recovery allowance. Original resource limits, geometry checks, role permissions
and diagnostic windows remain unchanged. Multiple current authorized diagnostic image groups can be
attached; check diagnostic_media_delivery before assuming cited images are absent. Verified native B
inspection views remain available only to assembly/global after B access opens, never to MM/TRELLIS.
Authored-acceptance preflight retains actual frame measurements, input dtypes/hashes and per-field
frame_comparison. A failure may concern support face selection or verdicts even when values agree.
Use this evidence to correct the demonstrated program issue; do not weaken criteria or change the
geometric goal. After code correction, register it and repeat the original full acceptance checks.
Dataset attachment_type is only a routing hint, not proof of an interface. Use authorized current
geometry to identify a supported relation; do not invent cavities, allow arbitrary tangency, or edit B.
Temporary request failures receive bounded transport retries without replaying completed decisions
or tools. Rereading evidence is not experimental progress; no extra diagnostic or generation budget
is granted. All budget readers use the same persisted active-run clock; cleanly stopped pauses are
excluded without resetting any usage. Evidence delivery and successful program execution do not mean
geometry is accepted.'''


def binding():
    return dict(version=POLICY, workflow_version='v1', sources={name: digest(HERE / name) for name in FILES},
        instructions_sha256=object_hash(INSTRUCTIONS), fresh_runs_only=True,
        geometry_thresholds_changed=False, extra_recovery_budget=False, clock_policy=clock.POLICY,
        default_entry=str(PROJECT / 'run_v1.py'))


def batch_binding(values=None):
    return dict(BASE_BATCH_BINDING(values), required_runtime=POLICY)


def launch_host(batch):
    original_run = subprocess.run

    def launch(command, *args, **kwargs):
        command = list(command)
        entry = str(HERE / 'ops/unattended_v1.py')
        if command[0] == 'systemd-run' and entry in command:
            index = command.index(entry)
            if command[index + 1] == 'host':
                command[index] = str(HERE / 'ops/fresh_evidence_v1.py')
        return original_run(command, *args, **kwargs)

    with patch.object(subprocess, 'run', launch):
        return BASE_LAUNCH_HOST(batch)


def attach(directory):
    directory = Path(directory)
    policy.verify_binding(directory)
    spec, state, release = (read(directory / name) for name in ('spec.json', 'state.json', 'release.json'))
    if state.get('attempts') or state.get('transactions') or POLICY in spec:
        raise ValueError('Evidence repairs must be bound during fresh initialization, never onto an old run')
    if state['spec_hash'] != object_hash(spec):
        raise ValueError('Run specification changed before evidence binding')
    spec[POLICY] = binding()
    state['spec_hash'] = object_hash(spec)
    release['files'].update({str(HERE / name): checksum for name, checksum in spec[POLICY]['sources'].items()})
    save(directory / 'spec.json', spec)
    save(directory / 'state.json', state)
    save(directory / 'release.json', release)
    return directory


def initialize(*args, **kwargs):
    with compact_memory.scope():
        return attach(BASE_INITIALIZE(*args, **kwargs))


def verify(directory):
    directory = Path(directory)
    policy.verify_binding(directory)
    spec, state, release = (read(directory / name) for name in ('spec.json', 'state.json', 'release.json'))
    expected = binding()
    if spec.get(POLICY) != expected or state['spec_hash'] != object_hash(spec):
        raise ValueError('Missing or changed fresh-run evidence binding; no silent upgrade')
    if any(release['files'].get(str(HERE / name)) != checksum for name, checksum in expected['sources'].items()):
        raise ValueError('Evidence runtime is not part of the frozen release')
    return expected


def execution_evidence(state, role):
    from interface_access import b_available
    if role not in ('assembly', 'global') or not b_available(state, 'assembly'):
        return None
    attempt = state.latest('assembly')
    if not attempt:
        return None
    root = state.directory / 'attempts' / attempt['id']
    report_path, job_path = root / 'acceptance_preflight/report.json', root / 'worker_job.json'
    if any(not path.is_file() or path.is_symlink() for path in (report_path, job_path)):
        return None
    report, job = read(report_path), read(job_path)
    definition = job.get('acceptance_preflight', {})
    if (report.get('evidence_schema') != 'preflight_runtime_evidence_v1'
            or report.get('code_sha256') != object_hash(definition.get('code'))
            or report.get('definition_sha256') != object_hash(definition.get('definition'))):
        return None
    return dict(actual_preflight_execution_evidence=report, attempt=attempt['id'],
        is_read_only_reproduction=False, geometry_accepted=False)


class EvidenceMixin:
    def __init__(self, directory):
        verify(directory)
        super().__init__(directory)

    def transports(self):
        from resource_budget import check
        from provider_route_v1 import Session
        return {role: transport.Transport(self.state.directory / 'agents' / role, None, None,
            soft_limits=dict(model_requests=20, known_tokens=160000),
            budget_guard=lambda: check(self.state), session_factory=Session) for role in ROLES}

    def live(self):
        with clock.session(self.state.directory), clock.scope():
            return super().live()

    def snapshot(self, role):
        with patch.object(original_media, 'collect', media.collect):
            messages = super().snapshot(role)
        messages[0]['content'] += '\n' + INSTRUCTIONS
        evidence = execution_evidence(self.state, role)
        if evidence:
            messages[1]['content'].append(dict(type='input_text', text=json.dumps(evidence, ensure_ascii=False)))
        return messages


class ResidentController(EvidenceMixin, compact_memory.MemoryMixin, controllers.ResidentController):
    pass


@contextmanager
def worker_scope(directory):
    verify(directory)
    original_popen = subprocess.Popen

    def launch(command, *args, **kwargs):
        if isinstance(command, (list, tuple)) and len(command) > 2 and command[2] == str(HERE / 'unattended_worker_v1.py'):
            command = [*command[:2], str(HERE / 'fresh_evidence_worker_v1.py'), *command[3:]]
        return original_popen(command, *args, **kwargs)

    with patch.object(worker, 'measurement_scope', measurement_scope), clock.scope(), \
            execution.worker_scope(directory), patch.object(subprocess, 'Popen', launch):
        yield


@contextmanager
def runtime_scope():
    original_popen = subprocess.Popen

    def launch(command, *args, **kwargs):
        if (isinstance(command, (list, tuple)) and len(command) > 4
                and list(command[3:5]) == [str(HERE / 'ops/unattended_v1.py'), 'case']):
            command = [*command[:3], str(HERE / 'ops/fresh_evidence_v1.py'), *command[4:]]
        return original_popen(command, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(compact_memory.scope())
        stack.enter_context(clock.scope())
        stack.enter_context(patch.object(scheduler, 'initialize', initialize))
        stack.enter_context(patch.object(scheduler, 'binding', batch_binding))
        stack.enter_context(patch.object(services, 'launch_host', launch_host))
        stack.enter_context(patch.object(controllers, 'ResidentController', ResidentController))
        stack.enter_context(patch.object(controllers, 'worker_scope', worker_scope))
        stack.enter_context(patch.object(subprocess, 'Popen', launch))
        yield


def execute_child(batch, row, plan):
    directory = HERE / 'runs' / row['run_name']
    try:
        return BASE_EXECUTE_CHILD(batch, row, plan)
    finally:
        clock.observed_stop(directory, row.get('process'))


def run_batch(batch):
    verify_batch(batch)
    active_path = Path(batch) / 'active_child.json'
    if active_path.exists():
        active = read(active_path)
        if not execution.same_process(active.get('process')):
            clock.observed_stop(HERE / 'runs' / active['run_name'], active.get('process'))
    with runtime_scope():
        return scheduler.run_batch(batch, execute=execute_child)


def verify_batch(batch):
    with patch.object(scheduler, 'binding', batch_binding):
        plan = scheduler.verify_plan(batch)
    if plan.get(POLICY) != binding():
        raise ValueError('Fresh evidence entry requires its own frozen batch; old batches are unchanged')
    return plan


def prepare(config, batch):
    source = read(config)
    predecessor = source.get('wait_for_recovery')
    if predecessor and read(Path(predecessor) / 'queue.json')['status'] != 'finished':
        raise ValueError('Predecessor queue has not finished')
    plan = scheduler.prepare(config, batch)
    plan[POLICY] = binding()
    plan['policy'] = batch_binding(plan['execution'])
    plan['predecessor_recovery'] = predecessor
    save(Path(batch) / 'plan.json', plan)
    queue = read(Path(batch) / 'queue.json')
    queue['plan_sha256'] = digest(Path(batch) / 'plan.json')
    save(Path(batch) / 'queue.json', queue)
    scheduler.publish(batch)
    return plan
