import copy
import os
import subprocess

import collaboration
from common import CPU, HERE, RUBRICS, STAGES, copy_tree, digest, manifest, object_hash, read, save, verify
from preparation_backend_v1 import Backend as PreparationBackend
from state import State as FrozenState


RAW = 'outputs/solid_repair_final/raw.npz'
ALIAS = 'outputs/stage_repair/repaired.npz'
SCALE = 'outputs/scale_then_axis_v1/observation/scale_only.json'
CANDIDATES = 'outputs/agent_frozen/candidates.json'


def repair_entry_available(state):
    if not hasattr(state, 'original_route') or not state.original_route():
        return False
    pending = state.data.get('pending') or {}
    if (state.data.get('status') != 'active' or state.data.get('consultation')
            or pending.get('kind') not in ('escalation', 'no_progress', 'repeated_action', 'diagnostic_progress_review')
            or pending.get('source_role') != 'assembly' or state.next_stage() != 'assembly'):
        return False
    if any(row.get('status') in ('running', 'reserved', 'started', 'uncertain')
            for key in ('attempts', 'diagnostics') for row in state.data.get(key, [])):
        return False
    current = state.latest('assembly')
    if current and current.get('status') not in ('rejected', 'invalidated'):
        return False
    try:
        state.dependencies('assembly')
    except (ValueError, PermissionError):
        return False
    return True


def source_reference(state):
    solid = state.latest('solid')
    candidates = state.latest('candidates')
    if not solid or not candidates or any(row['status'] != 'accepted' for row in (solid, candidates)):
        raise ValueError('Original assembly requires accepted solid and joint candidates')
    fixed_files = read(state.directory / 'inputs.json')['B']
    if manifest(state.directory / 'input_B') != fixed_files:
        raise ValueError('Frozen original B input changed')
    return dict(kind='accepted_original', solid_attempt=solid['id'], solid_hash=solid['artifact_hash'],
        candidates_attempt=candidates['id'], candidates_hash=candidates['artifact_hash'],
        mesh_sha256=solid['files'][RAW], scale_sha256=solid['files'][SCALE],
        candidates_sha256=candidates['files'][CANDIDATES], B_files=fixed_files)


def verify_source(root, source):
    if source.get('kind') != 'accepted_original' or not source.get('B_files'):
        raise ValueError('A bound original geometry source and complete B are required')
    for relative, checksum in ((RAW, source['mesh_sha256']), (ALIAS, source['mesh_sha256']),
            (SCALE, source['scale_sha256']), (CANDIDATES, source['candidates_sha256'])):
        path = root / relative
        if path.is_symlink() or digest(path) != checksum:
            raise ValueError('Original assembly source changed: ' + relative)
    verify(root / 'inputs', source['B_files'])


class State(FrozenState):
    def scope(self):
        baseline = super().scope()
        return object_hash([baseline, 'repair_requested']) if self.data.get('repair_requested') else baseline

    def original_route(self):
        repair = self.latest('repair')
        return not self.data.get('repair_requested', False) and (repair is None or repair['status'] == 'invalidated')

    def next_stage(self):
        stage = super().next_stage()
        if stage == 'repair' and self.original_route():
            assembly = self.latest('assembly')
            if assembly and assembly['status'] == 'accepted':
                from technical_diagnostics_v1 import followup_stage
                return followup_stage(self)
            return 'assembly'
        return stage

    def dependencies(self, stage):
        if stage != 'assembly' or not self.original_route():
            return super().dependencies(stage)
        for upstream in STAGES[:STAGES.index('repair')]:
            current = self.latest(upstream)
            if not current or current['status'] != 'accepted':
                raise ValueError('Upstream not accepted: ' + upstream)
        if not self.data['handoffs'].get('mm') or not self.data['handoffs'].get('trellis'):
            raise ValueError('Original assembly requires both global upstream handoffs')

    def begin(self, role, stage, operation, plan=None):
        self.authorize(role, stage)
        original = stage == 'assembly' and self.original_route()
        source = source_reference(self) if original else None
        attempt = super().begin(role, stage, operation, plan)
        if original:
            attempt['dependencies'].pop('repair')
            attempt['geometry_source'] = source
            self.commit()
        return attempt

    def review(self, role, stage, token, verdicts, reason, symptoms, downstream_feedback=None,
            repair_assessment=None, comparison=None, review_evidence_ids=None, solid_audit=None):
        attempt = self.latest(stage)
        if stage != 'assembly' or not (attempt or {}).get('geometry_source'):
            return super().review(role, stage, token, verdicts, reason, symptoms,
                downstream_feedback, repair_assessment, comparison,
                review_evidence_ids=review_evidence_ids, solid_audit=solid_audit)
        if review_evidence_ids is not None or solid_audit is not None:
            raise ValueError('Solid re-review fields do not belong to assembly acceptance')
        self.authorize(role, stage)
        if attempt['status'] != 'awaiting_review' or token != attempt['artifact_hash']:
            raise ValueError('Current inspection token required')
        if set(verdicts) != set(RUBRICS[stage]) or any(type(value) is not bool for value in verdicts.values()):
            raise ValueError('Review every exact rubric with booleans')
        if downstream_feedback is not None or repair_assessment is not None:
            raise ValueError('Original assembly is not a candidate review or a performed repair')
        if comparison is None and attempt['receipt']['hard_pass'] is not True:
            attempt.update(status='rejected', review=dict(verdicts=verdicts, reason=reason,
                symptoms=symptoms, numerical_override=False))
            attempt['receipt']['review_status'] = 'rejected'
            self.commit()
            return dict(status='rejected', hard_pass=attempt['receipt']['hard_pass'])
        measured = attempt['receipt'].get('original_geometry_source')
        preserved = measured == dict(source=attempt['geometry_source'], input_alias_unchanged=True,
            verification='Original native mesh alias, scale, candidates and B verified before and after independent inspection')
        if attempt['geometry_source'] != source_reference(self):
            raise ValueError('Original assembly depends on stale upstream evidence')
        compared = original_comparison(self, attempt, comparison, preserved, measured)
        passed = attempt['receipt']['hard_pass'] is True and all(verdicts.values())
        passed = passed and preserved and attempt['receipt']['checks'].get('original_geometry_source_bound') is True
        attempt.update(status='accepted' if passed else 'rejected',
            review=dict(verdicts=verdicts, reason=reason, symptoms=symptoms, numerical_override=False))
        attempt['receipt']['review_status'] = attempt['status']
        rows = self.data.setdefault('versions', [])
        row = dict(id='version_%03d' % len(rows), basis=collaboration.basis(self),
            repair_attempt=None, repair_hash=None, repair_assessment=None, region_id=None,
            geometry_source=copy.deepcopy(attempt['geometry_source']),
            assembly_attempt=attempt['id'], assembly_hash=attempt['artifact_hash'],
            metrics=collaboration.version_metrics(attempt), comparison=compared,
            eligible=bool(passed and compared['structure'] == 'preserved' and compared['fit'] != 'worse'),
            disposition='alternative')
        rows.append(row)
        attempt['version_id'] = row['id']
        if passed:
            self.data['pending'] = dict(kind='handoff', owner=role, attempt=attempt['id'], stage=stage)
        self.commit()
        return dict(status=attempt['status'], hard_pass=attempt['receipt']['hard_pass'])

    def rollback(self, role, target, reason, directive):
        super().rollback(role, target, reason, directive)
        if target == 'repair':
            self.data['repair_requested'] = True
        elif STAGES.index(target) < STAGES.index('repair'):
            self.data.pop('repair_requested', None)
        self.commit()


def restore_original(controller, role, args):
    state = controller.state
    if role != 'global' or state.role() != role or not state.data['pending']:
        raise PermissionError('Original version restoration requires pending global coordination')
    if set(args) != {'version_id', 'reason', 'directive'}:
        raise ValueError('Original restoration requires version_id, reason and directive')
    record = collaboration.version(state, args['version_id'])
    if not record.get('geometry_source'):
        raise ValueError('Expected a retained original-source version')
    controller.backend.version_source(record['id'])
    state.rollback(role, 'repair', args['reason'], args['directive'])
    state.data.pop('repair_requested', None)
    state.data['restore_offer'] = dict(version_id=record['id'], original_source=True,
        requires_new_region_approval=False, requires_independent_assembly_checks=True,
        no_performed_repair=True, automatic_acceptance=False)
    state.commit()
    return dict(status='original_restore_requires_fresh_assembly', **state.data['restore_offer'], new_evidence=False)


def original_comparison(state, attempt, proposal, preserved, measured):
    collaboration.exact(proposal, 'baseline_version structure fit recommendation reason evidence_ids', 'comparison')
    baseline = state.data.get('preferred_version')
    if proposal['baseline_version'] != baseline:
        raise ValueError('Compare with the retained preferred version')
    previous = collaboration.version(state, baseline) if baseline else None
    if proposal['structure'] not in ('preserved', 'degraded', 'uncertain'):
        raise ValueError('Unknown structure comparison')
    if proposal['structure'] == 'preserved' and not preserved:
        raise ValueError('Preservation requires independent original-source evidence')
    if proposal['fit'] not in ('improved', 'equivalent', 'worse', 'unknown'):
        raise ValueError('Unknown fit comparison')
    if not baseline and proposal['fit'] != 'unknown':
        raise ValueError('First measured assembly has no measured before-fit; report unknown delta')
    if proposal['recommendation'] not in ('prefer_current', 'keep_previous', 'retain_alternative', 'reject'):
        raise ValueError('Unknown version recommendation')
    if proposal['recommendation'] == 'keep_previous' and not baseline:
        raise ValueError('No preferred version exists')
    ids = collaboration.references(proposal['evidence_ids'], collaboration.evidence(state), required=True)
    if attempt['id'] not in ids:
        raise ValueError('Comparison must cite the current measured assembly')
    collaboration.text(proposal['reason'], 'comparison reason')
    return dict(copy.deepcopy(proposal), measured_current=collaboration.version_metrics(attempt),
        measured_baseline=previous['metrics'] if previous else None, structure_evidence=copy.deepcopy(measured),
        agent_assessment_not_numeric_certification=True)


class Backend(PreparationBackend):
    def execute(self, role, stage, operation='default', parameters=None, plan=None, code=None, method=None, reuse_diagnostics=None):
        if stage == 'assembly' and self.state.original_route():
            if operation not in ('default', 'novel', 'reinspect') or stage in self.state.spec.get('imports', {}):
                raise ValueError('Original assembly requires a fresh pose-only execution and independent inspection')
        return super().execute(role, stage, operation, parameters, plan, code, method, reuse_diagnostics)

    def prepare(self, attempt):
        if attempt.get('geometry_source'):
            for stage in ('solid', 'candidates'):
                current = self.state.latest(stage)
                verify(self.root(current), current['files'])
        root = super().prepare(attempt)
        if attempt.get('geometry_source'):
            copy_tree(root / RAW, root / ALIAS)
            verify_source(root, attempt['geometry_source'])
        return root

    def version_source(self, identity):
        record = collaboration.version(self.state, identity)
        if not record.get('geometry_source'):
            return super().version_source(identity)
        attempt = next(row for row in self.state.data['attempts'] if row['id'] == record['assembly_attempt'])
        if attempt['artifact_hash'] != record['assembly_hash'] or attempt['geometry_source'] != record['geometry_source']:
            raise ValueError('Retained original version identity changed')
        root = self.root(attempt)
        verify(root, attempt['files'])
        verify_source(root, record['geometry_source'])
        return root

    def run_worker(self, root, settings, name='worker'):
        attempt = self.state.latest('assembly')
        if name != 'worker' or settings['stage'] != 'assembly' or not (attempt or {}).get('geometry_source'):
            return super().run_worker(root, settings, name)
        if root != self.root(attempt):
            raise ValueError('Original inspection must belong to the current assembly attempt')
        from stage_workflow_v1 import POLICY, policy_binding
        if self.state.spec.get(POLICY) != policy_binding():
            raise ValueError('Frozen stage workflow policy changed')
        directory = root.parent.parent.parent
        settings = dict(settings, root=str(root), attachment_type=self.state.spec['attachment_type'],
            v1_collaboration=True, structure_protection_v1=self.state.spec.get('structure_protection_v1', False),
            acceptance_profile=self.state.spec.get('acceptance_profile'),
            original_geometry_source=attempt['geometry_source'], **{POLICY: self.state.spec[POLICY]})
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4',
            OPENBLAS_NUM_THREADS='4', NUMBA_CACHE_DIR=str(root / 'cache'))
        for key in list(environment):
            if any(token in key.upper() for token in ('TOKEN', 'API_KEY', 'SECRET', 'PASSWORD')):
                environment.pop(key)
        phases = ['inspect'] if settings['operation'] == 'reinspect' else ['execute', 'inspect']
        with (directory / (name + '.log')).open('x') as stream:
            for phase in phases:
                job = directory / ('inspection_job.json' if phase == 'inspect' else name + '_job.json')
                save(job, dict(settings, phase=phase))
                process = subprocess.run([CPU, '-B', str(HERE / 'original_assembly_worker_v1.py'), '--job', str(job)],
                    env=environment, stdout=stream, stderr=subprocess.STDOUT)
                if process.returncode:
                    return process.returncode
        return 0
