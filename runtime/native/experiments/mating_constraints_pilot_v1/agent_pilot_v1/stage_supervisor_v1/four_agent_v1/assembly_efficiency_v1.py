import copy
import json
import os
from pathlib import Path
import subprocess

from common import CPU, HERE, copy_tree, digest, manifest, object_hash, read, save, verify
from assembly_compute_v1 import POLICY as COMPUTE, input_basis, policy_binding as compute_binding
from assembly_diagnostics_v1 import CHECKS
from assembly_fit_review_v1 import Controller as FitController, initialize_fit_review
from stage_workflow_v1 import Backend as WorkflowBackend
from interface_access import b_available


POLICY = 'assembly_efficiency_v1'
FILES = ('assembly_compute_v1.py', 'assembly_compute_worker_v1.py', 'assembly_diagnostics_v1.py',
    'assembly_efficiency_v1.py', 'run_assembly_efficiency_v1.py', 'ops/launch_assembly_efficiency_v1.py',
    'protocols/assembly_efficiency_v1.md')
INSTRUCTIONS = '''Assembly efficiency v1; same four roles and B-guided qualitative review, no concurrency:
Optional diagnose:{bundle:"assembly_health_v1",checks:["mesh_health","export_precision","interfaces"]} combines standard current-A/B measurements in one call. Request only useful checks; this is not a new mandatory gate. Bounding boxes do not prove cavity size. A float32 warning is a risk observation, not permission to alter geometry or reject ordinary harmless rounding. Diagnose unexplained issues with the existing sandbox as before. Do not repeat equivalent standard diagnostics without changed evidence.
Assembly computation reuses exact geometry preparation and batches exact distance queries; it does not reduce sampling or numerical thresholds. Export retry requires a complete bound search checkpoint and either a reviewed export I/O failure or a verified stopped resource-failed execute worker. If export_retry.available=true, execute_stage:{stage:"assembly",operation:"retry_export",plan:{cause,change,expected_check,evidence_ids}} retries only that export and its validation using the same geometry and measured poses. It never repairs a numerical failure, changes a pose or grants acceptance; review the new result normally. One retry per source search, no automatic retry loop. Changed geometry, interfaces, scale, B or code requires fresh search. After numerical/export-degeneracy failures, diagnose and route only the necessary genuine correction, do not rerun MM/TRELLIS by default. Existing repair approvals, role isolation, final checks and global final review remain unchanged.'''


def policy_binding():
    return dict(version=POLICY, compute=compute_binding(), instructions_sha256=object_hash(INSTRUCTIONS),
        workflow_version='v1', concurrency=False)


class Backend(WorkflowBackend):
    def standard_diagnostic(self, parameters):
        state = self.state
        source = self.latest_root(state.next_stage())
        if source is None:
            raise ValueError('Accepted current A is required for standard assembly diagnostics')
        source_record = next(row for row in state.data['attempts'] if self.root(row) == source)
        verify(source, source_record['files'])
        source_path = 'outputs/stage_repair/repaired.npz' if parameters['use_repaired'] else 'outputs/solid_repair_final/raw.npz'
        scale_path = 'outputs/scale_then_axis_v1/observation/scale_only.json'
        candidates_path = 'outputs/agent_frozen/candidates.json'
        basis = dict(parameters=parameters, A_sha256=digest(source / source_path),
            scale_sha256=digest(source / scale_path), B_files=manifest(state.directory / 'input_B'),
            candidates_sha256=digest(source / candidates_path) if (source / candidates_path).exists() else None,
            frozen_code=object_hash(read(state.directory / 'release.json')['files']))
        verify(state.directory / 'input_B', read(state.directory / 'inputs.json')['B'])
        durable = 'workflow_convergence_v1' in state.spec
        if durable:
            basis['A_files'] = read(state.directory / 'inputs.json')['A']
            verify(state.directory / 'input_A', basis['A_files'])
            basis['reference_policy'] = 'canonical_inputs_and_retained_findings'
        for prior in reversed(state.data['diagnostics']):
            if prior.get('assembly_bundle_basis') != basis or prior.get('status') != 'completed':
                continue
            root = Path(prior['root'])
            if not root.resolve().is_relative_to((state.directory / 'diagnostics').resolve()):
                raise ValueError('Standard diagnostic provenance leaves this run')
            verify(root, prior['assembly_bundle_artifacts'])
            if read(root / 'diagnosis.json') != prior['findings'] or object_hash(prior['findings']) != prior['result_hash']:
                raise ValueError('Standard diagnostic evidence changed')
            if prior['scope'] == state.scope():
                return dict(prior, cached=True, new_evidence=False, new_information=False)
            rebound = copy.deepcopy(prior)
            rebound.update(id='diagnostic_%03d' % len(state.data['diagnostics']), scope=state.scope(),
                stage=state.next_stage(), dependency_reuse_of=prior.get('dependency_reuse_of', prior['id']),
                signature=object_hash(['assembly', state.scope(), 'assembly_bundle', None, None, parameters]))
            if durable:
                from workflow_diagnostics_v1 import bound_signature
                rebound['signature'] = bound_signature(state, rebound['signature'])
            state.data['diagnostics'].append(rebound)
            state.commit()
            return dict(rebound, cached=True, new_evidence=False, new_information=False)
        result = self.diagnostic('assembly', kind='assembly_bundle', parameters=parameters)
        if result.get('status') == 'completed':
            record = next(row for row in state.data['diagnostics'] if row['id'] == result['id'])
            root = Path(record['root'])
            artifacts = {name: checksum for name, checksum in manifest(root).items()
                if name in ('diagnosis.json', source_path, scale_path, candidates_path) or name.startswith('inputs/')}
            if durable:
                artifacts = {'diagnosis.json': digest(root / 'diagnosis.json')}
            if (digest(root / source_path) != basis['A_sha256'] or digest(root / scale_path) != basis['scale_sha256']
                    or ((root / candidates_path).exists() and digest(root / candidates_path) != basis['candidates_sha256'])):
                raise ValueError('Standard diagnostic inputs changed during execution')
            verify(root / 'inputs', basis['B_files'])
            record.update(assembly_bundle_basis=basis, assembly_bundle_artifacts=artifacts, independently_verified=True)
            state.commit()
            result.update(assembly_bundle_basis=basis, assembly_bundle_artifacts=artifacts, independently_verified=True)
        return result

    def export_retry_option(self):
        state = self.state
        if 'workflow_convergence_v1' in state.spec:
            from resource_validation_recovery_v1 import export_option
            recovery = export_option(self)
            if recovery['available']:
                return recovery
        previous = state.latest('assembly')
        unavailable = dict(available=False)
        if (not previous or previous['status'] != 'rejected' or previous.get('export_retry_of')
                or previous.get('receipt', {}).get('hard_pass') is not False
                or previous.get('receipt', {}).get('checks', {}).get('worker_completed') is not False):
            return unavailable
        root = self.root(previous)
        failure_path = root / 'outputs/stage_assembly/export_failure.json'
        checkpoint_path = root / 'outputs/stage_assembly/search_checkpoint.json'
        if not failure_path.is_file() or not checkpoint_path.is_file():
            return unavailable
        if failure_path.is_symlink() or checkpoint_path.is_symlink():
            raise ValueError('Export retry requires regular controller-owned checkpoint files')
        verify(root, previous['files'])
        if (previous['files'].get('outputs/stage_assembly/search_checkpoint.json') != digest(checkpoint_path)
                or previous['files'].get('outputs/stage_assembly/export_failure.json') != digest(failure_path)):
            raise ValueError('Retry checkpoint was not captured in the failed attempt')
        failure, checkpoint = read(failure_path), read(checkpoint_path)
        dependencies = {stage: state.data['current'][stage] for stage in previous['dependencies']}
        if previous['dependencies'] != dependencies or not failure.get('retryable_io_failure'):
            return unavailable
        for stage, identity in dependencies.items():
            upstream = state.latest(stage)
            if not upstream or upstream['status'] != 'accepted':
                return unavailable
            verify(self.root(upstream), upstream['files'])
        if (failure.get('checkpoint_sha256') != digest(checkpoint_path)
                or checkpoint['basis'] != input_basis(root, state.spec.get('assembly_objective_v1'))
                or not any(row['static_pass'] for row in checkpoint['records'])):
            return unavailable
        verify(state.directory / 'input_B', read(state.directory / 'inputs.json')['B'])
        verify(state.directory / 'input_A', read(state.directory / 'inputs.json')['A'])
        if digest(state.directory / 'input_B/B_full.ply') != checkpoint['basis']['files']['inputs/B_full.ply']:
            return unavailable
        return dict(available=True, source_attempt=previous['id'], checkpoint_sha256=digest(checkpoint_path),
            automatic_acceptance=False, final_export_checks_required=True)

    def execute(self, role, stage, operation='default', parameters=None, plan=None, code=None, method=None, reuse_diagnostics=None):
        if operation != 'retry_export':
            return super().execute(role, stage, operation, parameters, plan, code, method, reuse_diagnostics)
        self.state.authorize(role, stage)
        if role != 'assembly' or stage != 'assembly' or parameters or code or method or reuse_diagnostics:
            raise PermissionError('Export retry permits no geometry, code or pose overrides')
        option = self.export_retry_option()
        if not option['available'] or option['source_attempt'] not in (plan or {}).get('evidence_ids', []):
            raise ValueError('A current verified export/resource failure and targeted retry plan are required')
        previous = self.state.latest(stage)
        attempt = self.state.begin(role, stage, operation, plan)
        attempt['export_retry_of'] = previous['id']
        self.state.commit()
        try:
            root = self.prepare(attempt)
            checkpoint = self.root(previous) / 'outputs/stage_assembly/search_checkpoint.json'
            copy_tree(checkpoint, root / 'outputs/stage_assembly/search_checkpoint.json')
            for name in ('results.json', 'export_failure.json', 'assembly.glb', 'failed_candidate.glb'):
                (root / 'outputs/stage_assembly' / name).unlink(missing_ok=True)
            status = self.run_worker(root, dict(stage=stage, operation=operation,
                checkpoint_sha256=option['checkpoint_sha256']))
            receipt = read(root / 'inspection/receipt.json') if status == 0 else dict(hard_pass=False,
                checks=dict(worker_completed=False), media=[], evidence=read(root / 'failure.json'))
        except Exception as error:
            root = self.root(attempt)
            root.mkdir(parents=True, exist_ok=True)
            receipt = dict(hard_pass=False, checks=dict(worker_completed=False), media=[],
                evidence=dict(error_type=type(error).__name__, reason=str(error)[:1800]))
        self.state.produced(attempt, receipt, manifest(root))
        return dict(attempt=attempt['id'], status=attempt['status'], hard_pass=receipt['hard_pass'],
            next_action='review_stage', new_evidence=True, reused_search=previous['id'])

    def run_worker(self, root, settings, name='worker'):
        diagnostic = name == 'diagnostic' and (settings.get('parameters') or {}).get('bundle') == 'assembly_health_v1'
        if not diagnostic and (name != 'worker' or settings['stage'] != 'assembly'):
            return super().run_worker(root, settings, name)
        if self.state.spec.get(POLICY) != policy_binding():
            raise ValueError('Frozen assembly efficiency policy changed')
        if not diagnostic:
            from autonomous import uses_generic
            if not uses_generic(self.state.spec['attachment_type'], root=root):
                return super().run_worker(root, settings, name)
        settings = dict(settings, root=str(root), attachment_type=self.state.spec['attachment_type'],
            v1_collaboration=True, structure_protection_v1=False,
            acceptance_profile=self.state.spec.get('acceptance_profile'), **{COMPUTE: compute_binding()})
        from assembly_objective_v1 import worker_settings
        settings.update(worker_settings(self.state))
        if diagnostic:
            settings.update(operation='assembly_bundle', checks=settings['parameters']['checks'],
                use_repaired=settings['parameters']['use_repaired'])
            phases = ['diagnostic']
        else:
            attempt = self.state.latest('assembly')
            if root != self.root(attempt):
                raise ValueError('Assembly worker requires the current attempt workspace')
            if attempt.get('geometry_source'):
                settings['original_geometry_source'] = attempt['geometry_source']
            phases = ['inspect'] if settings['operation'] == 'reinspect' else ['execute', 'inspect']
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4',
            OPENBLAS_NUM_THREADS='4', NUMBA_CACHE_DIR=str(root / 'cache'))
        for key in list(environment):
            if any(token in key.upper() for token in ('TOKEN', 'API_KEY', 'SECRET', 'PASSWORD')):
                environment.pop(key)
        directory = root.parent.parent.parent
        with (directory / (name + '.log')).open('x') as stream:
            for phase in phases:
                job = directory / ('inspection_job.json' if phase == 'inspect' else name + '_job.json')
                save(job, dict(settings, phase=phase))
                process = subprocess.run([CPU, '-B', str(HERE / 'assembly_compute_worker_v1.py'), '--job', str(job)],
                    env=environment, stdout=stream, stderr=subprocess.STDOUT)
                if process.returncode:
                    return process.returncode
        return 0


class Controller(FitController):
    def __init__(self, directory):
        super().__init__(directory)
        if self.state.spec.get(POLICY) != policy_binding():
            raise ValueError('Only explicitly initialized assembly efficiency runs may use this controller')
        self.backend = Backend(self.state)

    def snapshot(self, role):
        messages = copy.deepcopy(super().snapshot(role))
        if role in ('assembly', 'global'):
            messages[0]['content'] += '\n' + INSTRUCTIONS
        if (role == 'assembly' and self.state.data['status'] == 'active'
                and b_available(self.state, role) and not self.state.data['pending']
                and not self.state.data.get('consultation')):
            messages[1]['content'].append(dict(type='text', text=json.dumps(dict(
                assembly_efficiency=dict(export_retry=self.backend.export_retry_option(),
                    diagnostic_bundle=dict(name='assembly_health_v1', checks=list(CHECKS), optional=True))))))
        return messages

    def execute(self, role, action, args):
        if action == 'diagnose' and 'bundle' in args:
            if (role != 'assembly' or self.state.data['status'] != 'active'
                    or self.state.role() != role or not b_available(self.state, role)
                    or self.state.data['pending'] or self.state.data.get('consultation')):
                raise PermissionError('Standard A/B diagnostics require active authorized assembly')
            checks = args.get('checks', list(CHECKS))
            if (set(args) - {'bundle', 'checks'} or args['bundle'] != 'assembly_health_v1'
                    or not isinstance(checks, list) or not checks or len(set(checks)) != len(checks)
                    or not set(checks).issubset(CHECKS)):
                raise ValueError('Unknown diagnostic bundle/checks or unexpected overrides')
            repair = self.state.latest('repair')
            parameters = dict(bundle='assembly_health_v1', checks=sorted(checks),
                use_repaired=bool(repair and repair['status'] == 'accepted'))
            return self.backend.standard_diagnostic(parameters)
        return super().execute(role, action, args)


def initialize_efficient_assembly(initializer, *args, **kwargs):
    directory = initialize_fit_review(initializer, *args, **kwargs)
    from stage_workflow_v1 import State
    state = State(directory)
    state.spec[POLICY] = policy_binding()
    state.data['spec_hash'] = object_hash(state.spec)
    release = read(directory / 'release.json')
    for name in FILES:
        release['files'][str(HERE / name)] = digest(HERE / name)
    save(directory / 'spec.json', state.spec)
    state.commit()
    save(directory / 'release.json', release)
    return directory
