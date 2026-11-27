class GeometryBackend:
    def __init__(self, state, services):
        self.state = state
        self.run = state.directory
        self.services = services

    def _run_geometry(self, role, stage, operation='default', parameters=None, plan=None, code=None, method=None, reuse_diagnostics=None):
        if operation == 'retry_export':
            return self._retry_export(role, stage, operation, parameters, plan, code, method, reuse_diagnostics)
        if stage == 'assembly' and self.state.original_route():
            if operation not in ('default', 'novel', 'reinspect') or stage in self.state.spec.get('imports', {}):
                raise ValueError('Original assembly requires a fresh pose-only execution and independent inspection')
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
            self.services.base.save(root / 'inspection/receipt.json', receipt)
            self.state.produced(attempt, receipt, self.services.base.manifest(root))
            from .engineering import block_attempt
            blocked = block_attempt(self, attempt, receipt)
            if blocked:
                return blocked
            return dict(attempt=attempt['id'], status=attempt['status'], hard_pass=False,
                next_action='review_stage', new_evidence=True)

    def prepare(self, attempt):
        with self.services.metrics.span('input_preparation', self.state.directory):
            if attempt.get('geometry_source'):
                for stage in ('solid', 'candidates'):
                    current = self.state.latest(stage)
                    self.services.base.verify(self.root(current), current['files'])
            root = self._prepare(attempt)
            if attempt.get('geometry_source'):
                self.services.base.copy_tree(root / self.services.original.RAW, root / self.services.original.ALIAS)
                self.services.original.verify_source(root, attempt['geometry_source'])
            return root

    def version_source(self, identity):
        record = self.services.collaboration.version(self.state, identity)
        if not record.get('geometry_source'):
            return self._version_source(identity)
        attempt = next(row for row in self.state.data['attempts'] if row['id'] == record['assembly_attempt'])
        if attempt['artifact_hash'] != record['assembly_hash'] or attempt['geometry_source'] != record['geometry_source']:
            raise ValueError('Retained original version identity changed')
        root = self.root(attempt)
        self.services.base.verify(root, attempt['files'])
        self.services.original.verify_source(root, record['geometry_source'])
        return root

    def read_diagnostic(self, role, identity, include_code=True, pointer=None, offset=0, limit=None,
                        source_sha256=None, program_sha256=None, evidence_ref=None):
        from . import diagnostic_evidence_delivery as delivery
        current_delivery = delivery.enabled(self.state)
        if (source_sha256 is not None or program_sha256 is not None or evidence_ref is not None) and not current_delivery:
            raise ValueError('Hash-bound diagnostic reads require the explicit evidence delivery policy')
        binding = delivery.verify_read(self, role, identity, source_sha256, program_sha256, evidence_ref) if current_delivery else None
        result = self._read_diagnostic(role, identity, include_code)
        if pointer is not None or offset or limit is not None:
            from .diagnostic_delivery import enabled, exact_detail
            reader = exact_detail if current_delivery or enabled(self.state) else self.services.diagnostics.read_detail
            result.update(reader(self, role, identity, pointer or '', offset,
                24 if limit is None else limit))
            if current_delivery:
                result.pop('findings', None)
        if current_delivery:
            result.update(diagnostic_source=binding, exact_diagnostic_read=True)
        return result

    def reinspection_option(self, stage):
        from .recovery_dispatch import inspection_option
        repaired = inspection_option(self.state, stage)
        if repaired['available']:
            return repaired
        if stage == 'solid':
            self.services.runtime.verify_binding(self.state.directory)
            from .solid_inspection import retained_option
            recovery = retained_option(self.state, self.services.resources)
            if recovery['available']:
                return recovery
            if 'workflow_convergence_v1' in self.state.spec:
                recovery = self.services.resources.solid_option(self.state)
                if recovery['available']:
                    return recovery
            source = self.services.runtime.preserved_solid(self)
            if source:
                return dict(available=True, previous_attempt=source['attempt_id'], source_attempt=source['attempt_id'],
                    operation='reinspect', geometry_changed=False, automatic_acceptance=False,
                    reason='Preserved final mesh and GLB need the interrupted Boolean checks and independent solid inspection; no voxelization or generation.')
        option = self._base_reinspection_option(stage)
        if option.get('available') or not stage:
            return option
        return self.services.inspection.option(self.state, stage)

    def diagnostic(self, role, code=None, kind='numeric', method=None, parameters=None, reuse_diagnostics=None, historical_attempts=None,
            automatic_cleanup_comparison=False):
        if automatic_cleanup_comparison:
            from . import cleanup_visual
            if (not cleanup_visual.enabled(self.state) or role != 'trellis' or self.state.next_stage() != 'cleanup'
                    or kind != 'render_views' or parameters != dict(stages=['trellis', 'cleanup'], views=cleanup_visual.VIEWS)
                    or any((code, method, reuse_diagnostics, historical_attempts))):
                raise PermissionError('Automatic comparison permits only bound cleanup render preparation')
        if code is not None:
            from .numeric_sandbox import preflight
            failure = preflight(code, self.state.spec, self.services.diagnostics)
            if failure:
                return failure
        before_count = self.state.data.get('diagnostics_since_review', 0)
        pending = self.state.data.get('pending')
        if kind == 'inspect_b' and not any((code, method, parameters, reuse_diagnostics, historical_attempts)):
            result = self.services.evidence.inspect_b(self, role, lambda: self._diagnose(role, kind=kind))
        else:
            result = self._diagnose(role, code, kind, method, parameters, reuse_diagnostics, historical_attempts)
        if result.get('status') == 'completed' and not result.get('cached') and not result.get('dependency_reuse_of'):
            record = next((row for row in self.state.data.get('diagnostics', []) if row['id'] == result.get('id')), None)
            if record is not None and record.get('scope') == self.state.scope():
                record['geometry_basis'] = self.services.diagnostics.geometry_basis(self.state)
                result['geometry_basis'] = record['geometry_basis']
        if kind in ('inspect_b', 'assembly_bundle') or automatic_cleanup_comparison:
            result = dict(result, diagnostic_preparation=True)
            accounting = dict(result, new_evidence=False)
        else:
            accounting = result
        self.services.diagnostics.account(self.state, accounting, before_count, pending)
        if 'execution_classification' in accounting:
            result['execution_classification'] = accounting['execution_classification']
        return result

    def run_worker(self, root, settings, name='worker'):
        self.state.commit()
        return self.services.workers.run(self, root, settings, name)

    def root(self, attempt):
        return self.run / 'attempts' / attempt['id'] / 'workspace/cases' / self.state.spec['case_id']

    def import_option(self, stage):
        if stage not in self.state.spec.get('imports', {}):
            return dict(available=False, reason='No frozen source for this stage')
        previous = self.state.latest(stage)
        if previous and previous['status'] != 'invalidated':
            return dict(available=False, reason='Explicit restoration only follows an invalidated attempt')
        for upstream in self.services.base.STAGES[:self.services.base.STAGES.index(stage)]:
            current = self.state.latest(upstream)
            frozen = self.state.spec.get('imports', {}).get(upstream)
            if not current or current['status'] != 'accepted' or (not frozen):
                return dict(available=False, reason='Accepted compatible upstream required: ' + upstream)
            for (relative, checksum) in frozen['files'].items():
                if current.get('files', {}).get(relative) != checksum:
                    return dict(available=False, reason='Upstream differs from the frozen source: ' + upstream)
        return dict(available=True, operation='import' if previous else 'default', requires_rework_plan=previous is not None, generation=False)

    def provenance(self, role, stages=None):
        stages = stages if stages is not None else [stage for stage in self.services.base.STAGES if self.services.base.OWNERS[stage] == role]
        if not isinstance(stages, list) or any((self.services.base.OWNERS.get(stage) != role for stage in stages)):
            raise PermissionError('Read provenance only for owned stages; consult the owner for other stages')
        result = []
        for stage in stages:
            attempt = self.state.latest(stage)
            if not attempt:
                result.append(dict(stage=stage, attempt=None))
                continue
            root = self.root(attempt)
            self.services.base.verify(root, attempt.get('files', {}))
            frozen = self.state.spec.get('imports', {}).get(stage)
            if frozen:
                self.services.base.verify(self.services.base.Path(frozen['root']), frozen['files'])
            records = []
            for (relative, checksum) in attempt.get('files', {}).items():
                parts = self.services.base.Path(relative).parts
                if len(parts) < 3 or parts[0] != 'outputs' or parts[1] not in self.services.base.OUTPUTS[stage]:
                    continue
                source_hash = (frozen or {}).get('files', {}).get(relative)
                records.append(dict(path=relative, artifact_sha256=checksum, frozen_source_sha256=source_hash, frozen_source_matches=source_hash == checksum if source_hash else None))
            result.append(dict(stage=stage, attempt=attempt['id'], status=attempt['status'], artifact_hash=attempt.get('artifact_hash'), records=records, current_files_verified=True, frozen_source_verified=bool(frozen), restore_option=self.import_option(stage)))
        return dict(stages=result, read_only=True, GT_used=False, geometry_changed=False)

    def diagnostic_trial(self, role, identity, require_current=False):
        record = next((row for row in self.state.data['diagnostics'] if row['id'] == identity), None)
        if not record or record['owner'] != role:
            raise PermissionError('Access only diagnostics owned by this role')
        if record.get('B_available') and (not self.services.base.b_available(self.state, role)):
            raise PermissionError('B-informed trial data requires the assembly stage after accepted solid handoff')
        from workflow_diagnostics_v1 import current_trial, reusable_trials
        if require_current and (not current_trial(self.state, record, role)):
            raise ValueError('reuse_diagnostics accepts only completed own-role measurements bound to current geometry. For changed meshes, use read_diagnostic(include_code=true) to adapt the old program and run it fresh; use historical_attempts only for a labelled comparison. Current reusable ids: ' + ', '.join(reusable_trials(self.state, role)))
        if 'workflow_convergence_v1' in self.state.spec and (record.get('dependency_basis') or record.get('assembly_bundle_basis')):
            from trusted_diagnostic_trial_v1 import export_trial
            return export_trial(self, record, require_current)
        directory = self.run / 'diagnostics' / identity / 'sandbox'
        if not directory.resolve().is_relative_to((self.run / 'diagnostics').resolve()):
            raise PermissionError('Trial path leaves this run')
        if not (directory / 'program.py').exists() and (not require_current):
            return (record, None, {})
        if not (directory / 'program.py').is_file() or any((path.is_symlink() for path in directory.rglob('*'))):
            raise ValueError('A regular preserved sandbox program and artifacts are required')
        execution = self.services.base.read(directory / 'execution.json')
        if self.services.base.digest(directory / 'program.py') != execution['code_sha256']:
            raise ValueError('Preserved diagnostic program changed')
        hashes = self.services.base.manifest(directory)
        registry = self.state.data.setdefault('diagnostic_trial_registry', {})
        expected = record.get('artifact_files') or registry.get(identity)
        if expected:
            self.services.base.verify(directory, expected)
            if hashes != expected:
                raise ValueError('Preserved diagnostic artifact set changed')
        else:
            audit = self.run / 'checkpoint_source_audit.json'
            inherited = self.services.base.read(audit)['files'] if audit.exists() else {}
            for (name, checksum) in hashes.items():
                key = str((directory / name).relative_to(self.run))
                if key in inherited and inherited[key] != checksum:
                    raise ValueError('Inherited trial changed: ' + key)
            registry[identity] = hashes
        return (record, directory, hashes)

    def _read_diagnostic(self, role, identity, include_code=True):
        from .evidence_handoff import trial
        (record, directory, hashes) = trial(self, role, identity)
        return dict(id=identity, owner=record['owner'], scope=record['scope'], historical_scope=record['scope'] != self.state.scope(), status=record['status'], findings=record.get('findings'), code_sha256=hashes.get('program.py'), program=(directory / 'program.py').read_text() if include_code and directory and (directory / 'program.py').is_file() else None, artifacts=[dict(path=name, sha256=checksum) for (name, checksum) in hashes.items() if name.startswith('work/')], reuse_path='/input/trials/' + identity if directory and role == record['owner'] else None, acceptance='Unverified diagnostic trial, not stage or assembly acceptance')

    def trial_sources(self, role, identities):
        identities = identities or []
        if not isinstance(identities, list) or len(identities) > 8 or len(set(identities)) != len(identities):
            raise ValueError('At most eight distinct diagnostic references per execution')
        if identities:
            for (side, hashes) in self.services.base.read(self.run / 'inputs.json').items():
                self.services.base.verify(self.run / ('input_' + side), hashes)
        return [(identity, *self.diagnostic_trial(role, identity, require_current=True)[1:]) for identity in identities]

    def copy_trials(self, root, sources):
        for (identity, directory, hashes) in sources:
            self.services.base.verify(directory, hashes)
            destination = root / 'trials' / identity
            for (name, checksum) in hashes.items():
                if name == 'program.py' or name.startswith('work/'):
                    self.services.base.copy_tree(directory / name, destination / name)
                    if self.services.base.digest(destination / name) != checksum:
                        raise ValueError('Trial copy differs from preserved artifact')

    def latest_root(self, stage):
        current = self.state.latest(stage)
        if current and current['status'] != 'invalidated':
            return self.root(current)
        for earlier in reversed(self.services.base.STAGES[:self.services.base.STAGES.index(stage)]):
            current = self.state.latest(earlier)
            if current and current['status'] == 'accepted':
                return self.root(current)
        return None

    def _prepare(self, attempt):
        root = self.root(attempt)
        root.mkdir(parents=True, exist_ok=False)
        self.services.base.copy_tree(self.run / 'input_A', root / 'inputs')
        previous = None
        prior = [row for row in self.state.data['attempts'] if row['stage'] == attempt['stage'] and row['id'] != attempt['id']]
        fresh_derived = attempt['stage'] in ('cleanup', 'scale', 'solid') and attempt.get('operation') == 'default'
        from .solid_authored import enabled as authored_solid_enabled
        if attempt['stage'] == 'solid' and attempt.get('operation') == 'novel' and authored_solid_enabled(self.state.spec):
            fresh_derived = True
        if prior and prior[-1].get('dependencies') == attempt['dependencies'] and (not fresh_derived):
            previous = prior[-1]
        elif attempt['dependencies']:
            identity = list(attempt['dependencies'].values())[-1]
            previous = next((row for row in self.state.data['attempts'] if row['id'] == identity))
        if previous:
            self.services.base.copy_tree(self.root(previous) / 'outputs', root / 'outputs')
        for name in ('outputs', 'cache', 'reports', 'logs', 'models'):
            (root / name).mkdir(exist_ok=True)
        if attempt['stage'] in self.services.base.ASSEMBLY_STAGES:
            self.services.base.copy_tree(self.run / 'input_B', root / 'inputs')
        (root / 'vendor').symlink_to(self.services.base.PROJECT / 'vendor', target_is_directory=True)
        (root.parent / 'repair_vendor').symlink_to(self.services.base.PROJECT / 'experiments/interface_batch_v2/repair_vendor', target_is_directory=True)
        self.services.base.save(root / 'reports/status.json', dict(gpu_work_authorized=self.state.spec.get('generation_authorized', False)))
        self.services.base.save(root.parent / 'protocol.json', dict(cases={root.name: {'walls': 1}}, prompts={root.name: self.state.spec['intent']}))
        return root

    def _base_reinspection_option(self, stage):
        previous = self.state.latest(stage) if stage else None
        if not previous or previous['status'] != 'rejected':
            return dict(available=False)
        from preserved_inspection import collision_source
        source = collision_source(self, stage, previous)
        if source:
            return dict(available=True, previous_attempt=previous['id'], source_attempt=source['id'], operation='reinspect', geometry_changed=False, automatic_acceptance=False, reason='Output collision: hash-identical completed solid and accepted upstream are preserved. Fresh CPU inspection and specialist/global review are required; historical rejection remains.')
        root = self.root(previous)
        if not (root / 'worker_result.json').exists() or not (root / 'failure.json').exists():
            return dict(available=False)
        completed = self.services.base.read(root / 'worker_result.json').get('completed') is True
        failure = self.services.base.read(root / 'failure.json')
        infrastructure = failure.get('error_type') == 'ModuleNotFoundError' or (failure.get('error_type') == 'PermissionError' and 'inputs/A_occluded.png' in failure.get('reason', ''))
        compatible = previous['dependencies'] == {key: self.state.data['current'][key] for key in self.services.base.STAGES[:self.services.base.STAGES.index(stage)]}
        return dict(available=bool(completed and infrastructure and compatible), previous_attempt=previous['id'], operation='reinspect', reason='Existing completed output can receive fresh independent CPU inspection; no regeneration, edits or automatic acceptance.')

    def model_hash(self):
        root = self.latest_root('repair')
        return self.services.base.object_hash([self.services.base.digest(root / 'outputs/solid_repair_final/raw.npz'), self.services.base.read(root / 'outputs/scale_then_axis_v1/observation/scale_only.json')])

    def _execute(self, role, stage, operation='default', parameters=None, plan=None, code=None, method=None, reuse_diagnostics=None):
        collaboration = self.services.collaboration
        approved_region = None
        if stage == 'repair' and collaboration.enabled(self.state):
            from .technical_revision import enabled as revision_enabled, selected_region
            approved_region = (selected_region(self.state, self.model_hash()) if revision_enabled(self.state)
                else next((row for row in reversed(self.state.data['regions']) if row['status'] == 'approved' and row['model_hash'] == self.model_hash()), None))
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
        from .recovery_dispatch import technical_trial_sources
        trials = technical_trial_sources(self, role, stage, operation, code, parameters, reuse_diagnostics)
        if trials is None:
            trials = self.trial_sources(role, reuse_diagnostics)
        if operation == 'known' and (not method or method.get('operation') not in ('shell', 'collinear') or stage not in ('trellis', 'cleanup', 'solid')):
            raise ValueError('Known geometry executor is stage/type restricted')
        parameters = parameters or {}
        from .solid_authored import request as solid_request
        parameters, solid_proposal = solid_request(self.state, role, stage, operation, parameters, code, method, plan)
        if operation == 'reinspect':
            inspection_option = self.reinspection_option(stage)
            if parameters or code or method or reuse_diagnostics or (not inspection_option['available']):
                raise ValueError('Reinspection requires compatible rejected output with a recorded post-execution infrastructure failure; no geometry parameters')
            inspection_source = next((row for row in self.state.data['attempts'] if row['id'] == inspection_option.get('source_attempt', self.state.latest(stage)['id'])))
            previous_root = self.root(inspection_source)
            self.services.base.verify(previous_root, inspection_source['files'])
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
        if stage == 'mm' and self.state.latest(stage) is None and (parameters.get('steps', 28) != 28):
            raise ValueError('Initial MM uses 28 steps')
        previous = self.state.latest(stage)
        prior_source = None
        prior_original = previous
        agent_prior = operation == 'geometry_prior' and parameters.get('prior') == 'agent_geometry_v1'
        if stage == 'mm' and operation == 'novel' and self.state.spec.get('mm_geometry_reasoning_v1'):
            raise PermissionError('MM geometry scripts must use geometry_prior prior=agent_geometry_v1; no unchecked raster replacement')
        if operation == 'geometry_prior':
            if role != 'mm' or stage != 'mm' or (not self.state.spec.get('mm_geometry_prior_v1')):
                raise PermissionError('MM geometric postprocessing requires an explicitly enabled v1 run')
            if method or reuse_diagnostics or (code and (not agent_prior)):
                raise ValueError('Only agent_geometry_v1 accepts code; no method or diagnostic overrides')
            if agent_prior and (not self.state.spec.get('mm_geometry_reasoning_v1') or not isinstance(code, str) or (not 1 <= len(code.encode()) <= 24000)):
                raise PermissionError('Agent geometry needs an enabled run and a 1..24000 byte MM-authored proposal script')
            if not previous or previous['status'] not in ('rejected', 'invalidated'):
                raise ValueError('Review the current MM first; accepted MM requires global rollback before correction')
            if previous['id'] not in (plan or {}).get('evidence_ids', []):
                raise ValueError('Geometry-prior plan must cite the reviewed source MM attempt')
            prior_source = self.root(previous)
            self.services.base.verify(prior_source, previous['files'])
            if previous['operation'] == 'geometry_prior':
                prior_record = self.services.base.read(prior_source / 'outputs/mm/geometry_prior/result.json')
                if not agent_prior or prior_record.get('prior') != 'agent_geometry_v1':
                    raise ValueError('Do not recursively correct a geometry-prior output or repeat the same prior trial')
                if code == (prior_source / 'outputs/mm/geometry_prior/program.py').read_text():
                    raise ValueError('Unchanged geometric code is not a new repair; diagnose or stop')
                original_id = prior_record['source']['attempt']
                prior_original = next((row for row in self.state.data['attempts'] if row['id'] == original_id))
                if prior_original['operation'] == 'geometry_prior':
                    raise ValueError('Geometry revisions must restart from the original MM, not a corrected output')
                prior_source = self.root(prior_original)
                self.services.base.verify(prior_source, prior_original['files'])
            required = ['A_completed.png', 'A_completed_rgba.png', 'output_native.png', 'edit_mask.png']
            if any((not (prior_source / 'outputs/mm' / name).is_file() or (prior_source / 'outputs/mm' / name).is_symlink() or 'outputs/mm/' + name not in prior_original['files'] for name in required)):
                raise ValueError('Complete source MM provenance required, including native image and edit mask')
            if (prior_source / 'outputs/mm/geometry_prior').exists():
                raise ValueError('Source is already geometrically postprocessed')
        option = self.import_option(stage)
        if operation == 'import' and (not option['available']):
            raise ValueError(option['reason'])
        importing = operation == 'import' or (stage in self.state.spec.get('imports', {}) and previous is None and (operation == 'default'))
        if importing and (not option['available']):
            raise ValueError(option['reason'])
        if stage in ('mm', 'trellis') and (not importing) and (operation == 'default') and (not self.state.spec.get('generation_authorized')):
            raise ValueError('Regression reuses generators; new generation requires approved input preview')
        if stage == 'mm' and operation == 'default' and (not importing):
            from mm_prompting import require_prompt
            require_prompt(parameters)
        if code and operation != 'novel' and (not agent_prior):
            raise ValueError('Code requires explicit novel operation')
        if operation == 'novel' and (not code):
            raise ValueError('Novel operation needs a sandbox program')
        memory_options = (plan or {}).get('memory', {})
        if set(memory_options) - {'tags', 'issue_codes', 'record_kind', 'method_ref', 'links'}:
            raise ValueError('Unsupported experience metadata')
        if operation == 'novel' or agent_prior:
            RoleMemory = self.services.role_memory
            memory = RoleMemory(self.run / 'memory', role)
            symptom_tags = memory_options.get('tags', []) or (previous or {}).get('review', {}).get('symptoms', [])
            memory_entry = dict(owner=role, stages=[stage], description=(plan or {}).get('change', 'Current-case sandbox proposal for ' + stage), procedure=[(plan or {}).get(key, '') for key in ('cause', 'change', 'expected_check')], conditions=(plan or {}).get('cause', 'Current versioned stage inputs; applicability not generalized'), exclusions='No replay of old coordinates, dimensions or poses; re-derive current parameters and revalidate.', **dict(memory_options, tags=sorted(set([stage] + symptom_tags))))
            if agent_prior:
                memory_entry['exclusions'] += ' Visible 2D consistency only; hidden shape not proven. Refit every coordinate from current inputs; no automatic execution or certification.'
            library = memory.structured()
            if library:
                library.prepare(role, memory_entry, code)
        retrieved_current = self.services.routing.retrieved_current
        if (operation == 'novel' or agent_prior) and (not retrieved_current(self.state, role)):
            raise ValueError('Retrieve role memory on current evidence before proposing new code')
        region = None
        if stage == 'repair':
            region = next((row for row in reversed(self.state.data['regions']) if row['status'] == 'approved' and row['model_hash'] == self.model_hash()), None)
            if region is None:
                raise ValueError('Propose a 3D region and obtain global review before repair')
        attempt = self.state.begin(role, stage, 'import' if importing else operation, plan)
        if approved_region:
            attempt.update(region_id=approved_region['region_id'], repair_plan_id=approved_plan['plan_id'])
        root = self.prepare(attempt)
        from .solid_authored import stage_source
        stage_source(self, root, solid_proposal)
        if prior_source:
            self.services.base.copy_tree(prior_source / 'outputs/mm', root / 'outputs/mm')
            old_prior = root / 'outputs/mm/geometry_prior'
            if old_prior.exists():
                self.services.base.shutil.rmtree(old_prior)
            self.services.base.copy_tree(prior_source / 'outputs/mm/A_completed.png', root / 'inputs/mm_geometry_source.png')
            attempt['geometry_prior_source'] = dict(attempt=prior_original['id'], artifact_hash=prior_original['artifact_hash'], image_sha256=self.services.base.digest(root / 'inputs/mm_geometry_source.png'))
            from generation_tracking import prepare_tracking
            attempt['tracking_preparation'] = prepare_tracking(root, 'mm')
        if restored:
            self.services.base.copy_tree(restored / 'outputs/stage_repair/repaired.npz', root / 'inputs/restore_repaired.npz')
            attempt['restored_version'] = approved_plan['execution']['version_id']
        if stage == 'repair' and collaboration.enabled(self.state) and self.state.data.get('preferred_version'):
            baseline_root = self.version_source(self.state.data['preferred_version'])
            self.services.base.copy_tree(baseline_root / 'outputs/stage_repair/repaired.npz', root / 'inputs/comparison_before.npz')
            attempt['comparison_baseline_version'] = self.state.data['preferred_version']
        if operation == 'reinspect':
            if not inspection_option.get('validation_incomplete'):
                self.services.base.copy_tree(previous_root / 'worker_result.json', root / 'worker_result.json')
            if (previous_root / 'models').is_dir():
                self.services.base.copy_tree(previous_root / 'models', root / 'models')
            attempt['inspection_source_attempt'] = inspection_source['id']
        self.copy_trials(root, trials)
        attempt['reused_diagnostics'] = list(reuse_diagnostics or [])
        if importing:
            for name in self.services.base.OUTPUTS[stage]:
                path = root / 'outputs' / name
                if path.exists():
                    self.services.base.shutil.rmtree(path)
        if stage in ('mm', 'trellis') and operation == 'default' and (not importing):
            from generation_tracking import prepare_tracking
            upstream_root = None
            if stage == 'trellis':
                upstream = self.state.latest('mm')
                if not upstream or upstream['status'] != 'accepted':
                    raise ValueError('Accepted MM required for generation tracking')
                upstream_root = self.root(upstream)
                self.services.base.verify(upstream_root, upstream['files'])
            attempt['tracking_preparation'] = prepare_tracking(root, stage, upstream_root)
            for name in self.services.base.OUTPUTS[stage]:
                path = root / 'outputs' / name
                if path.exists():
                    self.services.base.shutil.rmtree(path)
        before_files = self.services.base.manifest(root)
        metadata_update = 'outputs/roi_tracking_v1/manifest.json' if stage in ('mm', 'trellis') and operation == 'default' and (not importing) else None
        protected = {name: value for (name, value) in before_files.items() if name != metadata_update and (name.startswith(('inputs/', 'trials/')) or (name.startswith('outputs/') and name.split('/')[1] not in self.services.base.OUTPUTS[stage]))}
        if operation == 'reinspect':
            protected.update({name: value for (name, value) in before_files.items() if name.startswith('outputs/')})
        if prior_source:
            protected.update({name: value for (name, value) in before_files.items() if name.startswith('outputs/mm/') and name not in ('outputs/mm/A_completed.png', 'outputs/mm/A_completed_rgba.png')})
        if importing:
            source = self.services.base.Path(self.state.spec['imports'][stage]['root'])
            for (relative, checksum) in self.state.spec['imports'][stage]['files'].items():
                if self.services.base.digest(source / relative) != checksum:
                    raise ValueError('Imported source changed')
            for name in self.services.base.OUTPUTS[stage]:
                if (source / 'outputs' / name).exists():
                    self.services.base.copy_tree(source / 'outputs' / name, root / 'outputs' / name)
        job = dict(stage=stage, operation='import' if importing else operation, parameters=parameters, code=code, region=region, method=method, repair_operation=parameters.get('repair_operation', 'identity'), sandbox=str(self.run / 'attempts' / attempt['id'] / 'sandbox'))
        if solid_proposal is not None:
            job['solid_preparation'] = solid_proposal
            attempt['solid_preparation_proposal'] = solid_proposal
            self.state.commit()
        if prior_source:
            job['geometry_prior_source'] = attempt['geometry_prior_source']
        if importing and stage == 'mm' and (root / 'outputs/mm/geometry_prior/result.json').exists():
            prior_record = self.services.base.read(root / 'outputs/mm/geometry_prior/result.json')
            if prior_record['prior'] == 'agent_geometry_v1':
                job['geometry_prior_source'] = prior_record['source']
                job['code'] = (root / 'outputs/mm/geometry_prior/program.py').read_text()
        if operation == 'reinspect' and stage == 'mm' and (previous_root / 'outputs/mm/geometry_prior/result.json').exists():
            prior_record = self.services.base.read(previous_root / 'outputs/mm/geometry_prior/result.json')
            job['geometry_prior_source'] = prior_record['source']
            if prior_record['prior'] == 'agent_geometry_v1':
                job['code'] = (previous_root / 'outputs/mm/geometry_prior/program.py').read_text()
        status = self.run_worker(root, job)
        if metadata_update and (root / metadata_update).exists():
            attempt['declared_metadata_update'] = dict(path=metadata_update, before_sha256=before_files.get(metadata_update), after_sha256=self.services.base.digest(root / metadata_update), purpose='Generator-owned ROI bookkeeping only, not permission to alter images or geometry')
        self.services.base.verify(root, protected)
        if status == 0:
            receipt = self.services.base.read(root / 'inspection/receipt.json')
        else:
            receipt = dict(hard_pass=False, checks=dict(worker_completed=False), media=[], evidence=self.services.base.read(root / 'failure.json') if (root / 'failure.json').exists() else dict(returncode=status))
            receipt['evidence']['worker_exit_code'] = status
            worker_log = root.parent.parent.parent / 'worker.log'
            if worker_log.is_file():
                with worker_log.open('rb') as stream:
                    stream.seek(max(0, worker_log.stat().st_size - 1800))
                    receipt['evidence']['executor_log_tail'] = stream.read().decode(errors='replace')
        if stage == 'candidates' and collaboration.enabled(self.state):
            candidate_file = root / 'outputs/agent_frozen/candidates.json'
            attempt['joint_AB_observed'] = bool(receipt['hard_pass'] and candidate_file.exists() and (self.services.base.read(candidate_file).get('policy') == 'joint_AB_interface_selection_v1'))
        if stage == 'solid':
            from .solid_workload import enrich_failure
            enrich_failure(self.state, root, receipt)
        self.state.produced(attempt, receipt, self.services.base.manifest(root))
        from .engineering import block_attempt
        blocked = block_attempt(self, attempt, receipt)
        if blocked:
            return blocked
        from .solid_preparation import unfinished as unfinished_solid
        unfinished_result = unfinished_solid(self.state, attempt)
        if unfinished_result:
            return unfinished_result
        from .cleanup_visual import prepare as prepare_cleanup_visual
        prepare_cleanup_visual(self, attempt)
        from .solid_authored import executed_code
        if operation == 'novel' and executed_code(solid_proposal, receipt) or agent_prior:
            evidence = dict(attempt=attempt['id'], code_sha256=self.services.base.object_hash(code), hard_pass=receipt['hard_pass'], run=str(self.run), scope=self.state.scope())
            if agent_prior:
                evidence.update(geometry_reasoning=True, hidden_shape_proven=False)
            entry = memory.remember(memory_entry, evidence, code=code)
            experience = dict(owner=role, id=entry['id'], evidence_ids=[attempt['id']], case_ids=[entry['evidence_case_id']] if entry.get('evidence_case_id') else None, execution_backed=True)
            if agent_prior:
                experience['geometry_reasoning'] = True
            self.state.data['experiences'].append(experience)
            self.state.commit()
        if operation == 'known':
            RoleMemory = self.services.role_memory
            from knowledge.schema import reference
            memory = RoleMemory(self.run / 'memory', role)
            if memory.structured():
                entry = memory.remember(dict(method_ref=reference(method)), dict(attempt=attempt['id'], hard_pass=receipt['hard_pass'], run=str(self.run), scope=self.state.scope()))
                self.state.data['experiences'].append(dict(owner=role, id=entry['id'], evidence_ids=[attempt['id']], case_ids=[entry['evidence_case_id']], execution_backed=True))
                self.state.commit()
        return dict(attempt=attempt['id'], status=attempt['status'], hard_pass=receipt['hard_pass'], next_action='review_stage', new_evidence=True)

    def _version_source(self, identity):
        collaboration = self.services.collaboration
        record = collaboration.version(self.state, identity)
        for stage in ('repair', 'assembly'):
            attempt = next((row for row in self.state.data['attempts'] if row['id'] == record[stage + '_attempt']))
            if attempt['artifact_hash'] != record[stage + '_hash']:
                raise ValueError('Retained version artifact identity changed')
            self.services.base.verify(self.root(attempt), attempt['files'])
        repair = next((row for row in self.state.data['attempts'] if row['id'] == record['repair_attempt']))
        return self.root(repair)

    def _diagnose(self, role, code=None, kind='numeric', method=None, parameters=None, reuse_diagnostics=None, historical_attempts=None):
        stage = self.state.next_stage()
        if role == 'global' or not stage or role != self.state.role():
            raise PermissionError('Only the active specialist diagnoses its inputs')
        b_allowed = self.services.base.b_available(self.state, role)
        if kind == 'inspect_b' and (not b_allowed):
            raise PermissionError('B inspection requires the assembly stage after accepted solid handoff')
        trials = self.trial_sources(role, reuse_diagnostics)
        from historical_audit import copy_history, sources
        history = sources(self, role, historical_attempts)
        signature = self.services.base.object_hash([role, self.state.scope(), kind, code, method, parameters] + ([reuse_diagnostics] if reuse_diagnostics else []) + ([historical_attempts] if historical_attempts else []))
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
        self.services.base.copy_tree(self.run / 'input_A', root / 'inputs')
        (root / 'outputs').mkdir()
        (root / 'cache').mkdir()
        if source:
            self.services.base.copy_tree(source / 'outputs', root / 'outputs')
        self.copy_trials(root, trials)
        historical_records = copy_history(root, history)
        if b_allowed:
            self.services.base.copy_tree(self.run / 'input_B', root / 'inputs')
        record = dict(id=identity, owner=role, stage=stage, signature=signature, scope=self.state.scope(), status='running', B_available=b_allowed, reused_diagnostics=list(reuse_diagnostics or []), historical_attempts=[{key: row[key] for key in ('id', 'stage', 'original_status', 'artifact_hash')} for row in historical_records])
        self.state.data['diagnostics'].append(record)
        self.state.commit()
        before = self.services.base.manifest(root)
        status = self.run_worker(root, dict(stage=stage, operation={'inspect_b': 'inspect_b', 'known': 'known_diagnostic', 'render_views': 'render_views'}.get(kind, 'diagnose'), code=code, method=method, parameters=parameters, sandbox=str(directory / 'sandbox')), 'diagnostic')
        self.services.base.verify(root, before)
        result_path = root / ('B_diagnosis.json' if kind == 'inspect_b' else 'diagnosis.json')
        result = self.services.base.read(result_path) if status == 0 else self.services.base.read(root / 'failure.json')
        useful = status == 0 and (not any((row.get('result_hash') == self.services.base.object_hash(result) and row.get('scope') == record['scope'] for row in self.state.data['diagnostics'][:-1])))
        record.update(status='completed' if status == 0 else 'failed', findings=result, result_hash=self.services.base.object_hash(result), root=str(root), independently_verified=kind == 'inspect_b')
        if (directory / 'sandbox/program.py').exists():
            record['artifact_files'] = self.services.base.manifest(directory / 'sandbox')
        self.state.data['diagnostics_since_review'] = self.state.data.get('diagnostics_since_review', 0) + 1
        if self.state.data['diagnostics_since_review'] >= 8:
            self.state.data['pending'] = dict(kind='diagnostic_progress_review', source_role=role, from_stage=stage, reason='Eight diagnostics without an executed stage. Assess substantive progress and a concrete next validation step. This is a soft coordination checkpoint, not a call limit or mandatory stop.', diagnostic_evidence=[{key: row.get(key) for key in ('id', 'scope', 'status', 'findings', 'independently_verified')} for row in self.state.data['diagnostics'][-8:]])
            self.state.data['diagnostics_since_review'] = 0
        self.state.commit()
        return dict(record, new_evidence=useful)

    def standard_diagnostic(self, parameters):
        state = self.state
        source = self.latest_root(state.next_stage())
        if source is None:
            raise ValueError('Accepted current A is required for standard assembly diagnostics')
        source_record = next((row for row in state.data['attempts'] if self.root(row) == source))
        self.services.assembly.verify(source, source_record['files'])
        source_path = 'outputs/stage_repair/repaired.npz' if parameters['use_repaired'] else 'outputs/solid_repair_final/raw.npz'
        scale_path = 'outputs/scale_then_axis_v1/observation/scale_only.json'
        candidates_path = 'outputs/agent_frozen/candidates.json'
        basis = dict(parameters=parameters, A_sha256=self.services.assembly.digest(source / source_path), scale_sha256=self.services.assembly.digest(source / scale_path), B_files=self.services.assembly.manifest(state.directory / 'input_B'), candidates_sha256=self.services.assembly.digest(source / candidates_path) if (source / candidates_path).exists() else None, frozen_code=self.services.assembly.object_hash(self.services.assembly.read(state.directory / 'release.json')['files']))
        self.services.assembly.verify(state.directory / 'input_B', self.services.assembly.read(state.directory / 'inputs.json')['B'])
        durable = 'workflow_convergence_v1' in state.spec
        if durable:
            basis['A_files'] = self.services.assembly.read(state.directory / 'inputs.json')['A']
            self.services.assembly.verify(state.directory / 'input_A', basis['A_files'])
            basis['reference_policy'] = 'canonical_inputs_and_retained_findings'
        for prior in reversed(state.data['diagnostics']):
            if prior.get('assembly_bundle_basis') != basis or prior.get('status') != 'completed':
                continue
            root = self.services.assembly.Path(prior['root'])
            if not root.resolve().is_relative_to((state.directory / 'diagnostics').resolve()):
                raise ValueError('Standard diagnostic provenance leaves this run')
            self.services.assembly.verify(root, prior['assembly_bundle_artifacts'])
            if self.services.assembly.read(root / 'diagnosis.json') != prior['findings'] or self.services.assembly.object_hash(prior['findings']) != prior['result_hash']:
                raise ValueError('Standard diagnostic evidence changed')
            if prior['scope'] == state.scope():
                return dict(prior, cached=True, new_evidence=False, new_information=False)
            rebound = self.services.assembly.copy.deepcopy(prior)
            rebound.update(id='diagnostic_%03d' % len(state.data['diagnostics']), scope=state.scope(), stage=state.next_stage(), dependency_reuse_of=prior.get('dependency_reuse_of', prior['id']), signature=self.services.assembly.object_hash(['assembly', state.scope(), 'assembly_bundle', None, None, parameters]))
            if durable:
                from workflow_diagnostics_v1 import bound_signature
                rebound['signature'] = bound_signature(state, rebound['signature'])
            state.data['diagnostics'].append(rebound)
            state.commit()
            return dict(rebound, cached=True, new_evidence=False, new_information=False)
        result = self.diagnostic('assembly', kind='assembly_bundle', parameters=parameters)
        if result.get('status') == 'completed':
            record = next((row for row in state.data['diagnostics'] if row['id'] == result['id']))
            root = self.services.assembly.Path(record['root'])
            artifacts = {name: checksum for (name, checksum) in self.services.assembly.manifest(root).items() if name in ('diagnosis.json', source_path, scale_path, candidates_path) or name.startswith('inputs/')}
            if durable:
                artifacts = {'diagnosis.json': self.services.assembly.digest(root / 'diagnosis.json')}
            if self.services.assembly.digest(root / source_path) != basis['A_sha256'] or self.services.assembly.digest(root / scale_path) != basis['scale_sha256'] or ((root / candidates_path).exists() and self.services.assembly.digest(root / candidates_path) != basis['candidates_sha256']):
                raise ValueError('Standard diagnostic inputs changed during execution')
            self.services.assembly.verify(root / 'inputs', basis['B_files'])
            record.update(assembly_bundle_basis=basis, assembly_bundle_artifacts=artifacts, independently_verified=True)
            state.commit()
            result.update(assembly_bundle_basis=basis, assembly_bundle_artifacts=artifacts, independently_verified=True)
        return result

    def export_retry_option(self):
        state = self.state
        from .continuation import enabled
        if enabled(state):
            from .checkpoint_recovery import option
            recovery = option(state)
            if recovery['available']:
                return recovery
        if 'workflow_convergence_v1' in state.spec:
            from resource_validation_recovery_v1 import export_option
            recovery = export_option(self)
            if recovery['available']:
                return recovery
        previous = state.latest('assembly')
        unavailable = dict(available=False)
        if not previous or previous['status'] != 'rejected' or previous.get('export_retry_of') or (previous.get('receipt', {}).get('hard_pass') is not False) or (previous.get('receipt', {}).get('checks', {}).get('worker_completed') is not False):
            return unavailable
        root = self.root(previous)
        failure_path = root / 'outputs/stage_assembly/export_failure.json'
        checkpoint_path = root / 'outputs/stage_assembly/search_checkpoint.json'
        if not failure_path.is_file() or not checkpoint_path.is_file():
            return unavailable
        if failure_path.is_symlink() or checkpoint_path.is_symlink():
            raise ValueError('Export retry requires regular controller-owned checkpoint files')
        self.services.assembly.verify(root, previous['files'])
        if previous['files'].get('outputs/stage_assembly/search_checkpoint.json') != self.services.assembly.digest(checkpoint_path) or previous['files'].get('outputs/stage_assembly/export_failure.json') != self.services.assembly.digest(failure_path):
            raise ValueError('Retry checkpoint was not captured in the failed attempt')
        (failure, checkpoint) = (self.services.assembly.read(failure_path), self.services.assembly.read(checkpoint_path))
        dependencies = {stage: state.data['current'][stage] for stage in previous['dependencies']}
        if previous['dependencies'] != dependencies or not failure.get('retryable_io_failure'):
            return unavailable
        for (stage, identity) in dependencies.items():
            upstream = state.latest(stage)
            if not upstream or upstream['status'] != 'accepted':
                return unavailable
            self.services.assembly.verify(self.root(upstream), upstream['files'])
        if failure.get('checkpoint_sha256') != self.services.assembly.digest(checkpoint_path) or checkpoint['basis'] != self.services.assembly.input_basis(root, state.spec.get('assembly_objective_v1')) or (not any((row['static_pass'] for row in checkpoint['records']))):
            return unavailable
        self.services.assembly.verify(state.directory / 'input_B', self.services.assembly.read(state.directory / 'inputs.json')['B'])
        self.services.assembly.verify(state.directory / 'input_A', self.services.assembly.read(state.directory / 'inputs.json')['A'])
        if self.services.assembly.digest(state.directory / 'input_B/B_full.ply') != checkpoint['basis']['files']['inputs/B_full.ply']:
            return unavailable
        return dict(available=True, source_attempt=previous['id'], checkpoint_sha256=self.services.assembly.digest(checkpoint_path), automatic_acceptance=False, final_export_checks_required=True)

    def _retry_export(self, role, stage, operation='default', parameters=None, plan=None, code=None, method=None, reuse_diagnostics=None):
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
            self.services.assembly.copy_tree(checkpoint, root / 'outputs/stage_assembly/search_checkpoint.json')
            for name in ('results.json', 'export_failure.json', 'assembly.glb', 'failed_candidate.glb'):
                (root / 'outputs/stage_assembly' / name).unlink(missing_ok=True)
            status = self.run_worker(root, dict(stage=stage, operation=operation, checkpoint_sha256=option['checkpoint_sha256']))
            receipt = self.services.assembly.read(root / 'inspection/receipt.json') if status == 0 else dict(hard_pass=False, checks=dict(worker_completed=False), media=[], evidence=self.services.assembly.read(root / 'failure.json'))
        except Exception as error:
            root = self.root(attempt)
            root.mkdir(parents=True, exist_ok=True)
            receipt = dict(hard_pass=False, checks=dict(worker_completed=False), media=[], evidence=dict(error_type=type(error).__name__, reason=str(error)[:1800]))
        self.state.produced(attempt, receipt, self.services.assembly.manifest(root))
        from .engineering import block_attempt
        blocked = block_attempt(self, attempt, receipt)
        if blocked:
            return blocked
        return dict(attempt=attempt['id'], status=attempt['status'], hard_pass=receipt['hard_pass'], next_action='review_stage', new_evidence=True, reused_search=previous['id'])

    def execute(self, role, stage, operation='default', parameters=None, plan=None, code=None, method=None, reuse_diagnostics=None):
        from . import assembly_display
        if stage == 'assembly' and assembly_display.enabled(self.state):
            if operation not in ('novel', 'reinspect'):
                raise ValueError('Display assembly requires a pose program; precision acceptance registration is out of scope')
            return self._run_geometry(role, stage, operation, parameters, plan, code, method, reuse_diagnostics)
        if operation == 'register_acceptance':
            self.state.authorize(role, stage)
            if role != 'assembly' or stage != 'assembly' or (not self.services.acceptance.b_available(self.state, role)) or (not self.services.acceptance.contract.required(self.state)) or self.state.data.get('consultation'):
                raise PermissionError('Acceptance registration belongs to active generic assembly with authorized A/B')
            if self.state.latest('assembly') and self.state.latest('assembly')['status'] == 'awaiting_review':
                raise ValueError('Review the previous assembly before revising its acceptance method')
            if method or reuse_diagnostics or plan or (not isinstance(parameters, dict)) or set(parameters) - {'definition', 'change_reason', 'evidence_token'}:
                raise ValueError('Register with definition/code and optional change_reason only')
            if parameters.get('evidence_token') != self.services.acceptance.object_hash(self.services.acceptance.contract.basis(self.state)):
                raise ValueError('Registration requires the current snapshot evidence_token')
            return self.services.acceptance.contract.register(self.state, parameters.get('definition'), code, parameters.get('change_reason'))
        needs_acceptance = stage == 'assembly' and self.services.acceptance.contract.required(self.state)
        if needs_acceptance:
            self.state.authorize(role, stage)
            (record, definition, program) = self.services.acceptance.contract.method(self.state)
        result = self._run_geometry(role, stage, operation, parameters, plan, code, method, reuse_diagnostics)
        if not needs_acceptance or not result.get('attempt') or result.get('geometry_verdict') == 'not_established':
            return result
        attempt = self.state.latest('assembly')
        root = self.root(attempt)
        attempt['acceptance_method_id'] = record['id']
        receipt = self.services.acceptance.copy.deepcopy(attempt['receipt'])
        receipt.pop('artifact_hash', None)
        if operation == 'reinspect':
            from technical_diagnostics_v1 import reuse_base_validation
            reused = reuse_base_validation(self.state, attempt, root)
            if reused:
                receipt['checks'].pop('authored_acceptance_passed', None)
                receipt['checks']['validated_assembly'] = True
                receipt['hard_pass'] = all(receipt['checks'].values())
                receipt.setdefault('evidence', {})['frozen_base_validation_reused_from'] = reused
        baseline = receipt['hard_pass'] is True
        report = dict(method_id=record['id'], method_version=record['method_version'], basis=record['basis'], base_hard_pass=baseline, passed=False, executed=False)
        try:
            self.services.acceptance.contract.method(self.state, record['id'])
            if baseline:
                report.update(self.services.acceptance_executor.run(root, record, definition, program, root / 'authored_acceptance'))
                report['executed'] = True
            else:
                report['reason'] = 'Existing independent assembly checks failed; authored checks cannot override them'
        except Exception as error:
            report.update(passed=False, reason=str(error)[:1800], error_type=type(error).__name__)
        passed = baseline and report['passed'] is True
        import assembly_objective_v1 as objective
        objective_record = self.state.spec.get(objective.KEY)
        objective.annotate(report, objective_record)
        results_path = root / 'outputs/stage_assembly/results.json'
        if results_path.is_file():
            results = self.services.acceptance.read(results_path)
            results.update(base_static_pass=results.get('passed'), passed=passed, authored_acceptance=dict(method_id=record['id'], passed=passed), acceptance_level='agent_measured_relations_pending_goal_review' if passed else 'failed')
            objective.annotate(results, objective_record)
            self.services.acceptance.save(results_path, results)
            if report.get('executed'):
                report['output_binding'] = self.services.acceptance.executor.output_binding(root)
        self.services.acceptance.save(root / self.services.acceptance.REPORT, report)
        receipt['hard_pass'] = passed
        receipt.setdefault('checks', {})['authored_acceptance_passed'] = passed
        receipt['authored_acceptance'] = dict(method_id=record['id'], method_version=record['method_version'], report_sha256=self.services.acceptance.digest(root / self.services.acceptance.REPORT), passed=passed, base_hard_pass=baseline, current_and_exported_pass=report.get('current_and_exported_pass'), targeted_controls=report.get('targeted_controls'), reason=report.get('reason'), deterministic_and_frame_invariant=report.get('deterministic_and_frame_invariant'), technical_failure_kind='acceptance_program_error' if baseline and report.get('error_type') else 'measurement_repeatability' if baseline and report.get('current_and_exported_pass') and (report.get('deterministic_and_frame_invariant') is False) and report.get('targeted_controls') and all(report['targeted_controls'].values()) else None)
        receipt.setdefault('evidence', {}).update(passed=passed, authored_acceptance=dict(method_id=record['id'], passed=passed), acceptance_level='agent_measured_relations_pending_goal_review' if passed else 'failed')
        if objective_record and objective.is_demo(objective_record):
            receipt.update(assembly_objective=objective.DEMO, precise_fit_certified=False)
            objective.annotate(receipt['evidence'], objective_record)
        self.services.acceptance.save(root / 'inspection/receipt.json', receipt)
        self.state.produced(attempt, receipt, self.services.acceptance.manifest(root))
        return dict(result, hard_pass=passed, authored_acceptance=receipt['authored_acceptance'])
