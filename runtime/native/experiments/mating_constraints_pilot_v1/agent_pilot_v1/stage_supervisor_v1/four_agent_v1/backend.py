import os
from pathlib import Path
import shutil
import subprocess
import time

from common import CPU, HERE, OUTPUTS, OWNERS, PROJECT, STAGES, copy_tree, digest, manifest, object_hash, read, save, verify
from interface_access import ASSEMBLY_STAGES, b_available


class Backend:
    def __init__(self, state):
        self.state = state
        self.run = state.directory

    def root(self, attempt):
        return self.run / 'attempts' / attempt['id'] / 'workspace/cases' / self.state.spec['case_id']

    def import_option(self, stage):
        if stage not in self.state.spec.get('imports', {}):
            return dict(available=False, reason='No frozen source for this stage')
        previous = self.state.latest(stage)
        if previous and previous['status'] != 'invalidated':
            return dict(available=False, reason='Explicit restoration only follows an invalidated attempt')
        for upstream in STAGES[:STAGES.index(stage)]:
            current = self.state.latest(upstream)
            frozen = self.state.spec.get('imports', {}).get(upstream)
            if not current or current['status'] != 'accepted' or not frozen:
                return dict(available=False, reason='Accepted compatible upstream required: ' + upstream)
            for relative, checksum in frozen['files'].items():
                if current.get('files', {}).get(relative) != checksum:
                    return dict(available=False, reason='Upstream differs from the frozen source: ' + upstream)
        return dict(available=True, operation='import' if previous else 'default',
            requires_rework_plan=previous is not None, generation=False)

    def provenance(self, role, stages=None):
        stages = stages if stages is not None else [stage for stage in STAGES if OWNERS[stage] == role]
        if not isinstance(stages, list) or any(OWNERS.get(stage) != role for stage in stages):
            raise PermissionError('Read provenance only for owned stages; consult the owner for other stages')
        result = []
        for stage in stages:
            attempt = self.state.latest(stage)
            if not attempt:
                result.append(dict(stage=stage, attempt=None))
                continue
            root = self.root(attempt)
            verify(root, attempt.get('files', {}))
            frozen = self.state.spec.get('imports', {}).get(stage)
            if frozen:
                verify(Path(frozen['root']), frozen['files'])
            records = []
            for relative, checksum in attempt.get('files', {}).items():
                parts = Path(relative).parts
                if len(parts) < 3 or parts[0] != 'outputs' or parts[1] not in OUTPUTS[stage]:
                    continue
                source_hash = (frozen or {}).get('files', {}).get(relative)
                records.append(dict(path=relative, artifact_sha256=checksum,
                    frozen_source_sha256=source_hash, frozen_source_matches=source_hash == checksum if source_hash else None))
            result.append(dict(stage=stage, attempt=attempt['id'], status=attempt['status'],
                artifact_hash=attempt.get('artifact_hash'), records=records,
                current_files_verified=True, frozen_source_verified=bool(frozen),
                restore_option=self.import_option(stage)))
        return dict(stages=result, read_only=True, GT_used=False, geometry_changed=False)

    def diagnostic_trial(self, role, identity, require_current=False):
        record = next((row for row in self.state.data['diagnostics'] if row['id'] == identity), None)
        if not record or record['owner'] != role:
            raise PermissionError('Access only diagnostics owned by this role')
        if record.get('B_available') and not b_available(self.state, role):
            raise PermissionError('B-informed trial data requires the assembly stage after accepted solid handoff')
        from workflow_diagnostics_v1 import current_trial, reusable_trials
        if require_current and not current_trial(self.state, record, role):
            raise ValueError('reuse_diagnostics accepts only completed own-role measurements bound to current geometry. '
                'For changed meshes, use read_diagnostic(include_code=true) to adapt the old program and run it fresh; '
                'use historical_attempts only for a labelled comparison. Current reusable ids: '
                + ', '.join(reusable_trials(self.state, role)))
        if 'workflow_convergence_v1' in self.state.spec and (
                record.get('dependency_basis') or record.get('assembly_bundle_basis')):
            from trusted_diagnostic_trial_v1 import export_trial
            return export_trial(self, record, require_current)
        directory = self.run / 'diagnostics' / identity / 'sandbox'
        if not directory.resolve().is_relative_to((self.run / 'diagnostics').resolve()):
            raise PermissionError('Trial path leaves this run')
        if not (directory / 'program.py').exists() and not require_current:
            return record, None, {}
        if not (directory / 'program.py').is_file() or any(path.is_symlink() for path in directory.rglob('*')):
            raise ValueError('A regular preserved sandbox program and artifacts are required')
        execution = read(directory / 'execution.json')
        if digest(directory / 'program.py') != execution['code_sha256']:
            raise ValueError('Preserved diagnostic program changed')
        hashes = manifest(directory)
        registry = self.state.data.setdefault('diagnostic_trial_registry', {})
        expected = record.get('artifact_files') or registry.get(identity)
        if expected:
            verify(directory, expected)
            if hashes != expected:
                raise ValueError('Preserved diagnostic artifact set changed')
        else:
            audit = self.run / 'checkpoint_source_audit.json'
            inherited = read(audit)['files'] if audit.exists() else {}
            for name, checksum in hashes.items():
                key = str((directory / name).relative_to(self.run))
                if key in inherited and inherited[key] != checksum:
                    raise ValueError('Inherited trial changed: ' + key)
            registry[identity] = hashes
        return record, directory, hashes

    def read_diagnostic(self, role, identity, include_code=True):
        record, directory, hashes = self.diagnostic_trial(role, identity)
        return dict(id=identity, owner=role, scope=record['scope'], historical_scope=record['scope'] != self.state.scope(),
            status=record['status'], findings=record.get('findings'), code_sha256=hashes.get('program.py'),
            program=(directory / 'program.py').read_text() if include_code and directory and (directory / 'program.py').is_file() else None,
            artifacts=[dict(path=name, sha256=checksum) for name, checksum in hashes.items() if name.startswith('work/')],
            reuse_path='/input/trials/' + identity if directory else None, acceptance='Unverified diagnostic trial, not stage or assembly acceptance')

    def trial_sources(self, role, identities):
        identities = identities or []
        if not isinstance(identities, list) or len(identities) > 8 or len(set(identities)) != len(identities):
            raise ValueError('At most eight distinct diagnostic references per execution')
        if identities:
            for side, hashes in read(self.run / 'inputs.json').items():
                verify(self.run / ('input_' + side), hashes)
        return [(identity, *self.diagnostic_trial(role, identity, require_current=True)[1:]) for identity in identities]

    def copy_trials(self, root, sources):
        for identity, directory, hashes in sources:
            verify(directory, hashes)
            destination = root / 'trials' / identity
            for name, checksum in hashes.items():
                if name == 'program.py' or name.startswith('work/'):
                    copy_tree(directory / name, destination / name)
                    if digest(destination / name) != checksum:
                        raise ValueError('Trial copy differs from preserved artifact')

    def latest_root(self, stage):
        current = self.state.latest(stage)
        if current and current['status'] != 'invalidated':
            return self.root(current)
        for earlier in reversed(STAGES[:STAGES.index(stage)]):
            current = self.state.latest(earlier)
            if current and current['status'] == 'accepted':
                return self.root(current)
        return None

    def prepare(self, attempt):
        root = self.root(attempt)
        root.mkdir(parents=True, exist_ok=False)
        copy_tree(self.run / 'input_A', root / 'inputs')
        previous = None
        prior = [row for row in self.state.data['attempts'] if row['stage'] == attempt['stage'] and row['id'] != attempt['id']]
        fresh_derived = attempt['stage'] in ('cleanup', 'scale', 'solid') and attempt.get('operation') == 'default'
        if prior and prior[-1].get('dependencies') == attempt['dependencies'] and not fresh_derived:
            previous = prior[-1]
        elif attempt['dependencies']:
            identity = list(attempt['dependencies'].values())[-1]
            previous = next(row for row in self.state.data['attempts'] if row['id'] == identity)
        if previous:
            copy_tree(self.root(previous) / 'outputs', root / 'outputs')
        for name in ('outputs', 'cache', 'reports', 'logs', 'models'):
            (root / name).mkdir(exist_ok=True)
        if attempt['stage'] in ASSEMBLY_STAGES:
            copy_tree(self.run / 'input_B', root / 'inputs')
        (root / 'vendor').symlink_to(PROJECT / 'vendor', target_is_directory=True)
        (root.parent / 'repair_vendor').symlink_to(PROJECT / 'experiments/interface_batch_v2/repair_vendor', target_is_directory=True)
        save(root / 'reports/status.json', dict(gpu_work_authorized=self.state.spec.get('generation_authorized', False)))
        save(root.parent / 'protocol.json', dict(cases={root.name: {'walls': 1}},
            prompts={root.name: self.state.spec['intent']}))
        return root

    def run_worker(self, root, settings, name='worker'):
        directory = root.parent.parent.parent
        job = directory / (name + '_job.json')
        settings = dict(settings, root=str(root), attachment_type=self.state.spec['attachment_type'],
            v1_collaboration=self.state.spec.get('v1_collaboration', False),
            mm_geometry_prior_v1=self.state.spec.get('mm_geometry_prior_v1', False),
            mm_geometry_reasoning_v1=self.state.spec.get('mm_geometry_reasoning_v1', False),
            structure_protection_v1=self.state.spec.get('structure_protection_v1', False),
            global_generation_seed=self.state.spec.get('global_generation_seed'),
            acceptance_profile=self.state.spec.get('acceptance_profile'), cleanup_proxy_gpu=self.state.spec.get('gpu'))
        from assembly_objective_v1 import worker_settings
        settings.update(worker_settings(self.state))
        separate_inspection = name == 'worker'
        if separate_inspection:
            settings['phase'] = 'inspect' if settings['operation'] == 'reinspect' else 'execute'
        save(job, settings)
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4',
            OPENBLAS_NUM_THREADS='4', NUMBA_CACHE_DIR=str(root / 'cache'))
        for key in list(environment):
            if any(token in key.upper() for token in ('TOKEN', 'API_KEY', 'SECRET', 'PASSWORD')):
                environment.pop(key)
        command = [CPU, '-B', str(HERE / 'stage_worker.py'), '--job', str(job)]
        if settings['stage'] in ('mm', 'trellis', 'cleanup') and settings['operation'] == 'default':
            command[0] = environment['AMODAL_MATE_MM_PYTHON' if settings['stage'] == 'mm' else 'AMODAL_MATE_TRELLIS_PYTHON']
            if self.state.spec.get('gpu') is None:
                raise ValueError('Generation requires explicit unused GPU assignment')
            environment['CUDA_VISIBLE_DEVICES'] = str(self.state.spec['gpu'])
        with (directory / (name + '.log')).open('x') as stream:
            process = subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT)
            if process.returncode == 0 and separate_inspection and settings['phase'] == 'execute':
                inspection_job = directory / 'inspection_job.json'
                save(inspection_job, dict(settings, phase='inspect'))
                process = subprocess.run([CPU, '-B', str(HERE / 'stage_worker.py'), '--job', str(inspection_job)],
                    env=environment, stdout=stream, stderr=subprocess.STDOUT)
        return process.returncode

    def reinspection_option(self, stage):
        previous = self.state.latest(stage) if stage else None
        if not previous or previous['status'] != 'rejected':
            return dict(available=False)
        from preserved_inspection import collision_source
        source = collision_source(self, stage, previous)
        if source:
            return dict(available=True, previous_attempt=previous['id'], source_attempt=source['id'],
                operation='reinspect', geometry_changed=False, automatic_acceptance=False,
                reason='Output collision: hash-identical completed solid and accepted upstream are preserved. Fresh CPU inspection and specialist/global review are required; historical rejection remains.')
        root = self.root(previous)
        if not (root / 'worker_result.json').exists() or not (root / 'failure.json').exists():
            return dict(available=False)
        completed = read(root / 'worker_result.json').get('completed') is True
        failure = read(root / 'failure.json')
        infrastructure = failure.get('error_type') == 'ModuleNotFoundError' or (
            failure.get('error_type') == 'PermissionError' and 'inputs/A_occluded.png' in failure.get('reason', ''))
        compatible = previous['dependencies'] == {key: self.state.data['current'][key] for key in STAGES[:STAGES.index(stage)]}
        return dict(available=bool(completed and infrastructure and compatible), previous_attempt=previous['id'],
            operation='reinspect', reason='Existing completed output can receive fresh independent CPU inspection; no regeneration, edits or automatic acceptance.')

    def model_hash(self):
        root = self.latest_root('repair')
        return object_hash([digest(root / 'outputs/solid_repair_final/raw.npz'),
            read(root / 'outputs/scale_then_axis_v1/observation/scale_only.json')])

    def execute(self, role, stage, operation='default', parameters=None, plan=None, code=None, method=None, reuse_diagnostics=None):
        before = len(self.state.data['attempts'])
        try:
            return self._execute(role, stage, operation, parameters, plan, code, method, reuse_diagnostics)
        except Exception as error:
            attempts = self.state.data['attempts']
            if len(attempts) == before or attempts[-1]['status'] != 'running':
                raise
            attempt = attempts[-1]
            root = self.root(attempt)
            receipt = dict(hard_pass=False, checks=dict(worker_completed=False), media=[],
                evidence=dict(error_type=type(error).__name__, reason=str(error)[:2200]))
            save(root / 'inspection/receipt.json', receipt)
            self.state.produced(attempt, receipt, manifest(root))
            return dict(attempt=attempt['id'], status=attempt['status'], hard_pass=False,
                next_action='review_stage', new_evidence=True)

    def _execute(self, role, stage, operation='default', parameters=None, plan=None, code=None, method=None, reuse_diagnostics=None):
        import collaboration
        approved_region = None
        if stage == 'repair' and collaboration.enabled(self.state):
            approved_region = next((row for row in reversed(self.state.data['regions'])
                if row['status'] == 'approved' and row['model_hash'] == self.model_hash()), None)
            if approved_region is None:
                raise ValueError('Approve a combined repair plan and region before executing repair')
            approved_plan = collaboration.validate_plan(self.state, approved_region)
            if self.state.spec.get('structure_protection_v1') and approved_plan.get('structure_contract') is None:
                raise ValueError('This run requires measured structure protection before any repair')
            if operation == 'approved':
                if parameters or code or reuse_diagnostics or method:
                    raise ValueError('Approved execution takes no overrides')
                requested = approved_plan['execution']
                operation = requested['operation']
                parameters = requested.get('parameters', {})
                code = requested.get('code')
                reuse_diagnostics = requested.get('reuse_diagnostics')
            if operation == 'reinspect':
                prior = self.state.latest('repair')
                if not prior or prior.get('repair_plan_id') != approved_plan['plan_id']:
                    raise ValueError('Reinspection must retain the same approved repair plan')
            else:
                collaboration.validate_execution(self.state, approved_region, operation, parameters or {}, code, reuse_diagnostics)
        elif operation in ('approved', 'restore'):
            raise ValueError('Approved/restore operations require enabled v1 repair collaboration')
        restored = None
        if operation == 'restore':
            restored = self.version_source(approved_plan['execution']['version_id'])
        if operation not in ('default', 'novel', 'known', 'import', 'reinspect', 'restore', 'geometry_prior', 'calibration_proposal'):
            raise ValueError('Unsupported operation')
        if reuse_diagnostics and operation != 'novel':
            raise ValueError('Trial reuse is an explicit sandbox proposal, not a generator or acceptance shortcut')
        trials = self.trial_sources(role, reuse_diagnostics)
        if operation == 'known' and (not method or method.get('operation') not in ('shell', 'collinear') or stage not in ('trellis', 'cleanup', 'solid')):
            raise ValueError('Known geometry executor is stage/type restricted')
        parameters = parameters or {}
        if operation == 'reinspect':
            inspection_option = self.reinspection_option(stage)
            if parameters or code or method or reuse_diagnostics or not inspection_option['available']:
                raise ValueError('Reinspection requires compatible rejected output with a recorded post-execution infrastructure failure; no geometry parameters')
            inspection_source = next(row for row in self.state.data['attempts']
                if row['id'] == inspection_option.get('source_attempt', self.state.latest(stage)['id']))
            previous_root = self.root(inspection_source)
            verify(previous_root, inspection_source['files'])
        if operation == 'import' and (parameters or code or method):
            raise ValueError('Frozen restoration takes no geometry changes or generation parameters')
        from parameter_contract import validate_parameters
        validate_parameters(stage, operation, parameters)
        if operation == 'calibration_proposal':
            from scale_calibration_v1 import validate_for_state
            validate_for_state(self.state, role, parameters, plan, code, method, reuse_diagnostics)
        if operation == 'novel' and parameters:
            raise ValueError('Novel proposal uses code, not silently ignored parameters')
        if stage in ('mm', 'trellis') and parameters.get('seed', 42) != 42:
            raise ValueError('Seed-only rerolls are not authorized')
        if stage == 'mm' and self.state.latest(stage) is None and parameters.get('steps', 28) != 28:
            raise ValueError('Initial MM uses 28 steps')
        previous = self.state.latest(stage)
        prior_source = None
        prior_original = previous
        agent_prior = operation == 'geometry_prior' and parameters.get('prior') == 'agent_geometry_v1'
        if stage == 'mm' and operation == 'novel' and self.state.spec.get('mm_geometry_reasoning_v1'):
            raise PermissionError('MM geometry scripts must use geometry_prior prior=agent_geometry_v1; no unchecked raster replacement')
        if operation == 'geometry_prior':
            if role != 'mm' or stage != 'mm' or not self.state.spec.get('mm_geometry_prior_v1'):
                raise PermissionError('MM geometric postprocessing requires an explicitly enabled v1 run')
            if method or reuse_diagnostics or (code and not agent_prior):
                raise ValueError('Only agent_geometry_v1 accepts code; no method or diagnostic overrides')
            if agent_prior and (not self.state.spec.get('mm_geometry_reasoning_v1')
                    or not isinstance(code, str) or not 1 <= len(code.encode()) <= 24000):
                raise PermissionError('Agent geometry needs an enabled run and a 1..24000 byte MM-authored proposal script')
            if not previous or previous['status'] not in ('rejected', 'invalidated'):
                raise ValueError('Review the current MM first; accepted MM requires global rollback before correction')
            if previous['id'] not in (plan or {}).get('evidence_ids', []):
                raise ValueError('Geometry-prior plan must cite the reviewed source MM attempt')
            prior_source = self.root(previous)
            verify(prior_source, previous['files'])
            if previous['operation'] == 'geometry_prior':
                prior_record = read(prior_source / 'outputs/mm/geometry_prior/result.json')
                if not agent_prior or prior_record.get('prior') != 'agent_geometry_v1':
                    raise ValueError('Do not recursively correct a geometry-prior output or repeat the same prior trial')
                if code == (prior_source / 'outputs/mm/geometry_prior/program.py').read_text():
                    raise ValueError('Unchanged geometric code is not a new repair; diagnose or stop')
                original_id = prior_record['source']['attempt']
                prior_original = next(row for row in self.state.data['attempts'] if row['id'] == original_id)
                if prior_original['operation'] == 'geometry_prior':
                    raise ValueError('Geometry revisions must restart from the original MM, not a corrected output')
                prior_source = self.root(prior_original)
                verify(prior_source, prior_original['files'])
            required = ['A_completed.png', 'A_completed_rgba.png', 'output_native.png', 'edit_mask.png']
            if any(not (prior_source / 'outputs/mm' / name).is_file()
                    or (prior_source / 'outputs/mm' / name).is_symlink()
                    or 'outputs/mm/' + name not in prior_original['files'] for name in required):
                raise ValueError('Complete source MM provenance required, including native image and edit mask')
            if (prior_source / 'outputs/mm/geometry_prior').exists():
                raise ValueError('Source is already geometrically postprocessed')
        option = self.import_option(stage)
        if operation == 'import' and not option['available']:
            raise ValueError(option['reason'])
        importing = operation == 'import' or (stage in self.state.spec.get('imports', {}) and previous is None and operation == 'default')
        if importing and not option['available']:
            raise ValueError(option['reason'])
        if stage in ('mm', 'trellis') and not importing and operation == 'default' and not self.state.spec.get('generation_authorized'):
            raise ValueError('Regression reuses generators; new generation requires approved input preview')
        if stage == 'mm' and operation == 'default' and not importing:
            from mm_prompting import require_prompt
            require_prompt(parameters)
        if code and operation != 'novel' and not agent_prior:
            raise ValueError('Code requires explicit novel operation')
        if operation == 'novel' and not code:
            raise ValueError('Novel operation needs a sandbox program')
        memory_options = (plan or {}).get('memory', {})
        if set(memory_options) - {'tags', 'issue_codes', 'record_kind', 'method_ref', 'links'}:
            raise ValueError('Unsupported experience metadata')
        if operation == 'novel' or agent_prior:
            from memory_store import RoleMemory
            memory = RoleMemory(self.run / 'memory', role)
            symptom_tags = memory_options.get('tags', []) or (previous or {}).get('review', {}).get('symptoms', [])
            memory_entry = dict(owner=role, stages=[stage],
                description=(plan or {}).get('change', 'Current-case sandbox proposal for ' + stage),
                procedure=[(plan or {}).get(key, '') for key in ('cause', 'change', 'expected_check')],
                conditions=(plan or {}).get('cause', 'Current versioned stage inputs; applicability not generalized'),
                exclusions='No replay of old coordinates, dimensions or poses; re-derive current parameters and revalidate.',
                **dict(memory_options, tags=sorted(set([stage] + symptom_tags))))
            if agent_prior:
                memory_entry['exclusions'] += ' Visible 2D consistency only; hidden shape not proven. Refit every coordinate from current inputs; no automatic execution or certification.'
            library = memory.structured()
            if library:
                library.prepare(role, memory_entry, code)
        from knowledge.routing import retrieved_current
        if (operation == 'novel' or agent_prior) and not retrieved_current(self.state, role):
            raise ValueError('Retrieve role memory on current evidence before proposing new code')
        region = None
        if stage == 'repair':
            region = next((row for row in reversed(self.state.data['regions'])
                if row['status'] == 'approved' and row['model_hash'] == self.model_hash()), None)
            if region is None:
                raise ValueError('Propose a 3D region and obtain global review before repair')
        attempt = self.state.begin(role, stage, 'import' if importing else operation, plan)
        if approved_region:
            attempt.update(region_id=approved_region['region_id'], repair_plan_id=approved_plan['plan_id'])
        root = self.prepare(attempt)
        if prior_source:
            copy_tree(prior_source / 'outputs/mm', root / 'outputs/mm')
            old_prior = root / 'outputs/mm/geometry_prior'
            if old_prior.exists():
                shutil.rmtree(old_prior)
            copy_tree(prior_source / 'outputs/mm/A_completed.png', root / 'inputs/mm_geometry_source.png')
            attempt['geometry_prior_source'] = dict(attempt=prior_original['id'], artifact_hash=prior_original['artifact_hash'],
                image_sha256=digest(root / 'inputs/mm_geometry_source.png'))
            from generation_tracking import prepare_tracking
            attempt['tracking_preparation'] = prepare_tracking(root, 'mm')
        if restored:
            copy_tree(restored / 'outputs/stage_repair/repaired.npz', root / 'inputs/restore_repaired.npz')
            attempt['restored_version'] = approved_plan['execution']['version_id']
        if stage == 'repair' and collaboration.enabled(self.state) and self.state.data.get('preferred_version'):
            baseline_root = self.version_source(self.state.data['preferred_version'])
            copy_tree(baseline_root / 'outputs/stage_repair/repaired.npz', root / 'inputs/comparison_before.npz')
            attempt['comparison_baseline_version'] = self.state.data['preferred_version']
        if operation == 'reinspect':
            if not inspection_option.get('validation_incomplete'):
                copy_tree(previous_root / 'worker_result.json', root / 'worker_result.json')
            if (previous_root / 'models').is_dir():
                copy_tree(previous_root / 'models', root / 'models')
            attempt['inspection_source_attempt'] = inspection_source['id']
        self.copy_trials(root, trials)
        attempt['reused_diagnostics'] = list(reuse_diagnostics or [])
        if importing:
            for name in OUTPUTS[stage]:
                path = root / 'outputs' / name
                if path.exists():
                    shutil.rmtree(path)
        if stage in ('mm', 'trellis') and operation == 'default' and not importing:
            from generation_tracking import prepare_tracking
            upstream_root = None
            if stage == 'trellis':
                upstream = self.state.latest('mm')
                if not upstream or upstream['status'] != 'accepted':
                    raise ValueError('Accepted MM required for generation tracking')
                upstream_root = self.root(upstream)
                verify(upstream_root, upstream['files'])
            attempt['tracking_preparation'] = prepare_tracking(root, stage, upstream_root)
            for name in OUTPUTS[stage]:
                path = root / 'outputs' / name
                if path.exists():
                    shutil.rmtree(path)
        before_files = manifest(root)
        metadata_update = 'outputs/roi_tracking_v1/manifest.json' if stage in ('mm', 'trellis') and operation == 'default' and not importing else None
        protected = {name: value for name, value in before_files.items() if name != metadata_update
            and (name.startswith(('inputs/', 'trials/')) or (name.startswith('outputs/') and name.split('/')[1] not in OUTPUTS[stage]))}
        if operation == 'reinspect':
            protected.update({name: value for name, value in before_files.items() if name.startswith('outputs/')})
        if prior_source:
            protected.update({name: value for name, value in before_files.items() if name.startswith('outputs/mm/')
                and name not in ('outputs/mm/A_completed.png', 'outputs/mm/A_completed_rgba.png')})
        if importing:
            source = Path(self.state.spec['imports'][stage]['root'])
            for relative, checksum in self.state.spec['imports'][stage]['files'].items():
                if digest(source / relative) != checksum:
                    raise ValueError('Imported source changed')
            for name in OUTPUTS[stage]:
                if (source / 'outputs' / name).exists():
                    copy_tree(source / 'outputs' / name, root / 'outputs' / name)
        job = dict(stage=stage, operation='import' if importing else operation,
            parameters=parameters, code=code, region=region, method=method,
            repair_operation=parameters.get('repair_operation', 'identity'),
            sandbox=str(self.run / 'attempts' / attempt['id'] / 'sandbox'))
        if prior_source:
            job['geometry_prior_source'] = attempt['geometry_prior_source']
        if importing and stage == 'mm' and (root / 'outputs/mm/geometry_prior/result.json').exists():
            prior_record = read(root / 'outputs/mm/geometry_prior/result.json')
            if prior_record['prior'] == 'agent_geometry_v1':
                job['geometry_prior_source'] = prior_record['source']
                job['code'] = (root / 'outputs/mm/geometry_prior/program.py').read_text()
        if operation == 'reinspect' and stage == 'mm' and (previous_root / 'outputs/mm/geometry_prior/result.json').exists():
            prior_record = read(previous_root / 'outputs/mm/geometry_prior/result.json')
            job['geometry_prior_source'] = prior_record['source']
            if prior_record['prior'] == 'agent_geometry_v1':
                job['code'] = (previous_root / 'outputs/mm/geometry_prior/program.py').read_text()
        status = self.run_worker(root, job)
        if metadata_update and (root / metadata_update).exists():
            attempt['declared_metadata_update'] = dict(path=metadata_update, before_sha256=before_files.get(metadata_update),
                after_sha256=digest(root / metadata_update), purpose='Generator-owned ROI bookkeeping only, not permission to alter images or geometry')
        verify(root, protected)
        if status == 0:
            receipt = read(root / 'inspection/receipt.json')
        else:
            receipt = dict(hard_pass=False, checks=dict(worker_completed=False), media=[],
                evidence=read(root / 'failure.json') if (root / 'failure.json').exists() else dict(returncode=status))
            receipt['evidence']['worker_exit_code'] = status
            worker_log = root.parent.parent.parent / 'worker.log'
            if worker_log.is_file():
                with worker_log.open('rb') as stream:
                    stream.seek(max(0, worker_log.stat().st_size - 1800))
                    receipt['evidence']['executor_log_tail'] = stream.read().decode(errors='replace')
        if stage == 'candidates' and collaboration.enabled(self.state):
            candidate_file = root / 'outputs/agent_frozen/candidates.json'
            attempt['joint_AB_observed'] = bool(receipt['hard_pass'] and candidate_file.exists()
                and read(candidate_file).get('policy') == 'joint_AB_interface_selection_v1')
        self.state.produced(attempt, receipt, manifest(root))
        if operation == 'novel' or agent_prior:
            evidence = dict(attempt=attempt['id'], code_sha256=object_hash(code),
                hard_pass=receipt['hard_pass'], run=str(self.run), scope=self.state.scope())
            if agent_prior:
                evidence.update(geometry_reasoning=True, hidden_shape_proven=False)
            entry = memory.remember(memory_entry, evidence, code=code)
            experience = dict(owner=role, id=entry['id'], evidence_ids=[attempt['id']],
                case_ids=[entry['evidence_case_id']] if entry.get('evidence_case_id') else None, execution_backed=True)
            if agent_prior:
                experience['geometry_reasoning'] = True
            self.state.data['experiences'].append(experience)
            self.state.commit()
        if operation == 'known':
            from memory_store import RoleMemory
            from knowledge.schema import reference
            memory = RoleMemory(self.run / 'memory', role)
            if memory.structured():
                entry = memory.remember(dict(method_ref=reference(method)),
                    dict(attempt=attempt['id'], hard_pass=receipt['hard_pass'], run=str(self.run), scope=self.state.scope()))
                self.state.data['experiences'].append(dict(owner=role, id=entry['id'], evidence_ids=[attempt['id']],
                    case_ids=[entry['evidence_case_id']], execution_backed=True))
                self.state.commit()
        return dict(attempt=attempt['id'], status=attempt['status'], hard_pass=receipt['hard_pass'],
            next_action='review_stage', new_evidence=True)

    def version_source(self, identity):
        import collaboration
        record = collaboration.version(self.state, identity)
        for stage in ('repair', 'assembly'):
            attempt = next(row for row in self.state.data['attempts'] if row['id'] == record[stage + '_attempt'])
            if attempt['artifact_hash'] != record[stage + '_hash']:
                raise ValueError('Retained version artifact identity changed')
            verify(self.root(attempt), attempt['files'])
        repair = next(row for row in self.state.data['attempts'] if row['id'] == record['repair_attempt'])
        return self.root(repair)

    def diagnostic(self, role, code=None, kind='numeric', method=None, parameters=None, reuse_diagnostics=None, historical_attempts=None):
        stage = self.state.next_stage()
        if role == 'global' or not stage or role != self.state.role():
            raise PermissionError('Only the active specialist diagnoses its inputs')
        b_allowed = b_available(self.state, role)
        if kind == 'inspect_b' and not b_allowed:
            raise PermissionError('B inspection requires the assembly stage after accepted solid handoff')
        trials = self.trial_sources(role, reuse_diagnostics)
        from historical_audit import copy_history, sources
        history = sources(self, role, historical_attempts)
        signature = object_hash([role, self.state.scope(), kind, code, method, parameters] + ([reuse_diagnostics] if reuse_diagnostics else [])
            + ([historical_attempts] if historical_attempts else []))
        if 'workflow_convergence_v1' in self.state.spec:
            from workflow_diagnostics_v1 import bound_signature
            signature = bound_signature(self.state, signature)
        prior = next((row for row in self.state.data['diagnostics'] if row['signature'] == signature and row['status'] == 'completed'), None)
        if prior:
            return dict(prior, cached=True, new_evidence=False)
        source = self.latest_root(stage)
        identity = 'diagnostic_%03d' % len(self.state.data['diagnostics'])
        directory = self.run / 'diagnostics' / identity
        root = directory / 'workspace/cases' / self.state.spec['case_id']
        root.mkdir(parents=True)
        copy_tree(self.run / 'input_A', root / 'inputs')
        (root / 'outputs').mkdir()
        (root / 'cache').mkdir()
        if source:
            copy_tree(source / 'outputs', root / 'outputs')
        self.copy_trials(root, trials)
        historical_records = copy_history(root, history)
        if b_allowed:
            copy_tree(self.run / 'input_B', root / 'inputs')
        record = dict(id=identity, owner=role, stage=stage, signature=signature,
            scope=self.state.scope(), status='running', B_available=b_allowed, reused_diagnostics=list(reuse_diagnostics or []),
            historical_attempts=[{key: row[key] for key in ('id', 'stage', 'original_status', 'artifact_hash')} for row in historical_records])
        self.state.data['diagnostics'].append(record)
        self.state.commit()
        before = manifest(root)
        status = self.run_worker(root, dict(stage=stage, operation={'inspect_b':'inspect_b', 'known':'known_diagnostic',
            'render_views':'render_views'}.get(kind, 'diagnose'),
            code=code, method=method, parameters=parameters, sandbox=str(directory / 'sandbox')), 'diagnostic')
        verify(root, before)
        result_path = root / ('B_diagnosis.json' if kind == 'inspect_b' else 'diagnosis.json')
        result = read(result_path) if status == 0 else read(root / 'failure.json')
        useful = status == 0 and not any(row.get('result_hash') == object_hash(result)
            and row.get('scope') == record['scope'] for row in self.state.data['diagnostics'][:-1])
        record.update(status='completed' if status == 0 else 'failed', findings=result,
            result_hash=object_hash(result), root=str(root), independently_verified=kind == 'inspect_b')
        if (directory / 'sandbox/program.py').exists():
            record['artifact_files'] = manifest(directory / 'sandbox')
        self.state.data['diagnostics_since_review'] = self.state.data.get('diagnostics_since_review', 0) + 1
        if self.state.data['diagnostics_since_review'] >= 8:
            self.state.data['pending'] = dict(kind='diagnostic_progress_review', source_role=role, from_stage=stage,
                reason='Eight diagnostics without an executed stage. Assess substantive progress and a concrete next validation step. This is a soft coordination checkpoint, not a call limit or mandatory stop.',
                diagnostic_evidence=[{key: row.get(key) for key in ('id', 'scope', 'status', 'findings', 'independently_verified')}
                    for row in self.state.data['diagnostics'][-8:]])
            self.state.data['diagnostics_since_review'] = 0
        self.state.commit()
        return dict(record, new_evidence=useful)
