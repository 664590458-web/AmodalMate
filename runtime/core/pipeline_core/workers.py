from dataclasses import dataclass
from functools import partial
from pathlib import Path

from . import worker_jobs
from .storage import digest, read, save


@dataclass(frozen=True)
class WorkerServices:
    source_root: object
    cpu: str
    resident: object
    reliability: object
    stability: object
    runtime: object
    mm: object
    resilience: object
    preparation: object
    resources: object
    metrics: object
    uses_generic: object
    executor_factory: object


def preserved_source(backend, attempt):
    services = backend.services
    if not attempt or attempt['status'] != 'rejected':
        return None
    source = backend.root(attempt)
    needed = ('failure.json', 'outputs/solid_repair_final/raw.npz', 'models/A_solid_repaired_final.glb',
        'outputs/solid_repair_v2/repair.json')
    if any(name not in attempt['files'] or not (source / name).is_file() for name in needed):
        return None
    failure = read(source / 'failure.json')
    if failure.get('error_type') != 'ModuleNotFoundError' or 'manifold3d' not in failure.get('reason', ''):
        return None
    if (source / 'outputs/solid_repair_final/repair.json').exists():
        return None
    from .schema import STAGES
    expected = {key: backend.state.data['current'][key] for key in STAGES[:STAGES.index('solid')]}
    if attempt['dependencies'] != expected:
        return None
    services.base.verify(source, {name: attempt['files'][name] for name in needed})
    return dict(attempt_id=attempt['id'], source_root=str(source), files={name: attempt['files'][name] for name in needed})


class WorkerRouter:
    def __init__(self, services):
        self.services = services

    def route(self, state, settings, name, command, *, runtime_binding, mm_binding=None, source=None):
        services = self.services
        command = list(command)
        path = Path(command[2])
        job = Path(command[-1])
        payload = read(job)
        changed = False
        if settings.get('stage') == 'assembly' and name == 'worker' and path == services.source_root / 'acceptance_reuse_worker_v1.py':
            if state.spec.get(services.reliability.POLICY) != services.reliability.policy_binding():
                raise ValueError('Frozen execution reliability policy changed')
            payload.update({services.reliability.POLICY: services.reliability.policy_binding(),
                'run_directory': str(state.directory), 'run_spec_sha256': digest(state.directory / 'spec.json')})
            path = services.source_root / 'reliability_worker_v1.py'
            changed = True
        resident = state.spec.get(services.resident.POLICY)
        if (resident and settings.get('stage') in ('mm', 'trellis') and settings.get('operation') == 'default'
                and path == services.source_root / 'stage_worker.py'
                and payload.get('phase') == 'execute' and payload.get('stage') in ('mm', 'trellis')):
            command = [services.cpu, '-B', str(services.source_root / 'serial_resident_v1.py'), '--job', str(job),
                '--endpoint', resident['endpoints'][payload['stage']]]
            path = Path(command[2])
        if settings.get('stage') in ('mm', 'solid', 'assembly') and path in (
                services.source_root / 'stage_worker.py', services.source_root / 'reliability_worker_v1.py'):
            payload.update({services.stability.POLICY: services.stability.policy_binding(),
                'run_directory': str(state.directory), 'run_spec_sha256': digest(state.directory / 'spec.json'),
                'stability_original_worker': path.name})
            path = services.source_root / 'stability_worker_v1.py'
            changed = True
        if path == services.source_root / 'stability_worker_v1.py':
            payload[services.runtime.POLICY] = runtime_binding
            if source:
                payload['preserved_solid_source'] = source
            path = services.source_root / 'stability_runtime_worker_v1.py'
            changed = True
        if settings.get('stage') == 'mm' and path.name in ('stability_runtime_worker_v1.py', 'legacy_runtime_worker_v1.py'):
            payload.update({services.mm.POLICY: mm_binding, 'mm_review_delegate': path.name})
            path = services.source_root / 'mm_review_worker_v1.py'
            changed = True
        command[2] = str(path)
        if changed:
            save(job, payload)
        return command

    def run(self, backend, root, settings, name='worker'):
        services, state = self.services, backend.state
        root = Path(root)
        if services.resilience.POLICY not in state.spec:
            raise ValueError('Consolidated runtime does not migrate historical activation overlays')
        if settings.get('operation') == 'diagnose':
            settings = dict(settings, workflow_diagnostic_output_v1=True)
        category = 'diagnostic' if name != 'worker' else 'stage_' + str(settings.get('stage', 'unknown'))
        mm_binding = services.mm.verify_binding(state.directory) if settings.get('stage') == 'mm' else None
        runtime_binding = services.runtime.verify_binding(state.directory)
        source = None
        if settings.get('stage') == 'solid' and settings.get('operation') == 'reinspect':
            source_id = state.latest('solid').get('inspection_source_attempt')
            source_attempt = next((row for row in state.data['attempts'] if row['id'] == source_id), None)
            if source_attempt:
                source = preserved_source(backend, source_attempt)
                if not source and 'workflow_convergence_v1' in state.spec:
                    source = services.resources.solid_source(state, source_attempt)
            if source_id and source_attempt is None:
                raise ValueError('Recorded solid source is missing before worker dispatch')
        stability_enabled = settings.get('stage') in ('mm', 'solid', 'assembly')
        if stability_enabled and state.spec.get(services.stability.POLICY) != services.stability.policy_binding():
            raise ValueError('Frozen stability reliability policy changed')
        before_spec = digest(state.directory / 'spec.json')
        executor = services.executor_factory(state.directory)

        def launch(command, **kwargs):
            routed = self.route(state, settings, name, command, runtime_binding=runtime_binding,
                mm_binding=mm_binding, source=source)
            return executor(routed, **kwargs)

        stage, operation = settings.get('stage'), settings.get('operation')
        standard_diagnostic = name == 'diagnostic' and (settings.get('parameters') or {}).get('bundle') == 'assembly_health_v1'
        generic = (stage == 'assembly' and name == 'worker' and services.uses_generic(state.spec['attachment_type'], root=root))
        from .assembly_display import enabled as display_enabled
        if stage == 'assembly' and name == 'worker' and display_enabled(state):
            selected = worker_jobs.base
        elif name == 'worker' and stage == 'repair':
            selected = worker_jobs.repair
        elif generic and operation not in ('retry_export', 'reinspect'):
            selected = worker_jobs.reuse
        elif standard_diagnostic or generic:
            selected = worker_jobs.assembly
        elif name == 'worker' and stage == 'assembly' and (state.latest('assembly') or {}).get('geometry_source'):
            selected = worker_jobs.original
        else:
            binding = state.spec.get(services.preparation.POLICY)
            if binding is not None and binding != services.preparation.policy_binding():
                raise ValueError('Frozen geometry preparation policy changed')
            selected = worker_jobs.base
        with services.metrics.span(category, state.directory):
            status = selected(backend, root, settings, name, launch)
        if stability_enabled and (digest(state.directory / 'spec.json') != before_spec
                or state.spec.get(services.stability.POLICY) != services.stability.policy_binding()):
            raise ValueError('Frozen stability sources changed during execution')
        if status != 0 and not (root / 'failure.json').exists():
            log = root.parents[2] / (name + '.log')
            reason = 'Worker exited without a structured failure receipt'
            if log.is_file():
                with log.open('rb') as stream:
                    stream.seek(max(0, log.stat().st_size - 4096))
                    reason += ': ' + stream.read().decode(errors='replace')[-2400:]
            save(root / 'failure.json', dict(error_type='WorkerExecutionError', category='worker_execution',
                reason=reason, returncode=status, geometry_verdict='not_established', automatic_tool_replay=False))
        return status
