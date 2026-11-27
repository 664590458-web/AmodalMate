import copy
from pathlib import Path

from .schema import OWNERS, ROLES, RUBRICS, STAGES
from .storage import object_hash, read, save
from . import recovery as bounded
from . import state_policy


def bound_directory(directory, services):
    directory = Path(directory).resolve()
    if not directory.is_relative_to(Path(services.workspace_root).resolve()):
        raise ValueError('State writes must stay inside the bound workspace')
    return directory


class State:
    def __init__(self, directory, services):
        self.services = services
        directory = bound_directory(directory, services)
        self.directory = directory
        self.path = directory / 'state.json'
        self.data = read(self.path)
        self.spec = read(directory / 'spec.json')
        if object_hash(self.spec) != self.data['spec_hash']:
            raise ValueError('Frozen run specification changed')

    @classmethod
    def create(cls, directory, spec, services):
        directory = bound_directory(directory, services)
        frozen_snapshot = services.frozen_snapshot
        save(directory / 'spec.json', spec)
        save(directory / 'state.json', dict(status='active', spec_hash=object_hash(spec), started_at=services.now(),
            current={stage: None for stage in STAGES}, attempts=[], events=[], diagnostics=[],
            regions=[], pending=None, handoffs={}, histories={role: [] for role in ROLES},
            retrievals=[], experiences=[], directive=None, transactions=[], stalled_actions=0,
            repeated={}, no_progress_escalated=False, task_cards=[], memory_snapshot=frozen_snapshot(directory / 'memory')))
        return cls(directory, services)

    def commit(self):
        bound_directory(self.path.parent, self.services)
        if self.services.method_only:
            for experience in self.data.get('experiences', []):
                experience.pop('case_ids', None)
        save(self.path, self.data)

    def latest(self, stage):
        identity = self.data['current'][stage]
        return next((row for row in self.data['attempts'] if row['id'] == identity), None)

    def next_stage(self):
        stage = next((stage for stage in STAGES if not self.latest(stage) or self.latest(stage)['status'] != 'accepted'), None)
        if stage == 'repair' and self.original_route():
            assembly = self.latest('assembly')
            return self.services.followup_stage(self) if assembly and assembly['status'] == 'accepted' else 'assembly'
        if stage is None:
            followup_stage = self.services.followup_stage
            return followup_stage(self)
        return stage

    def role(self):
        if self.data.get('consultation'):
            return self.data['consultation']['role']
        return 'global' if self.data['pending'] or self.next_stage() is None else OWNERS[self.next_stage()]

    def scope(self):
        baseline = object_hash({stage: None if not self.latest(stage) else
            {key: self.latest(stage).get(key) for key in ('id', 'status', 'artifact_hash')} for stage in STAGES})
        return object_hash([baseline, 'repair_requested']) if self.services.original_assembly and self.data.get('repair_requested') else baseline

    def original_route(self):
        repair = self.latest('repair')
        return bool(self.services.original_assembly) and not self.data.get('repair_requested', False) and (
            repair is None or repair['status'] == 'invalidated')

    def dependencies(self, stage):
        if stage == 'assembly' and self.original_route():
            for upstream in STAGES[:STAGES.index('repair')]:
                current = self.latest(upstream)
                if not current or current['status'] != 'accepted':
                    raise ValueError('Upstream not accepted: ' + upstream)
            if not self.data['handoffs'].get('mm') or not self.data['handoffs'].get('trellis'):
                raise ValueError('Original assembly requires both global upstream handoffs')
            return
        for upstream in STAGES[:STAGES.index(stage)]:
            if not self.latest(upstream) or self.latest(upstream)['status'] != 'accepted':
                raise ValueError('Upstream not accepted: ' + upstream)
        if stage != 'mm' and not self.data['handoffs'].get('mm'):
            raise ValueError('Global MM handoff required')
        if stage in ('candidates', 'repair', 'assembly') and not self.data['handoffs'].get('trellis'):
            raise ValueError('Global TRELLIS handoff required')

    def authorize(self, role, stage):
        if self.data['status'] != 'active' or self.data['pending']:
            raise ValueError('Task paused or awaiting global decision')
        from .continuation import can_replace_candidate
        candidate_switch = stage == 'candidates' and role == 'assembly' and can_replace_candidate(self)
        if OWNERS.get(stage) != role or stage != self.next_stage() and not candidate_switch:
            raise PermissionError('Role cannot mutate this stage')
        self.dependencies(stage)

    def begin(self, role, stage, operation, plan=None):
        self.authorize(role, stage)
        from .continuation import can_replace_candidate, replace_candidate
        candidate_switch = stage == 'candidates' and can_replace_candidate(self)
        original = stage == 'assembly' and self.original_route()
        source = self.services.original_assembly.source_reference(self) if original else None
        if 'workflow_convergence_v1' in self.spec:
            validate_solid_rework = self.services.validate_solid_rework
            validate_solid_rework(self, stage, operation, plan)
        previous = self.latest(stage)
        if previous and previous['status'] == 'awaiting_review':
            inspection_option = self.services.inspection_option
            inspection_only = (operation == 'reinspect' and 'workflow_convergence_v1' in self.spec
                and inspection_option(self, stage)['available'])
            if not inspection_only:
                raise ValueError('Review the current artifact before further edits')
        if previous and not plan:
            raise ValueError('Rework needs evidence, cause, changed action and expected check')
        if plan:
            for key in ('cause', 'change', 'expected_check', 'evidence_ids'):
                if not plan.get(key):
                    raise ValueError('Incomplete targeted rework plan: ' + key)
            known = {row['id'] for row in self.data['diagnostics']} | {row['id'] for row in self.data['attempts']}
            if not set(plan['evidence_ids']).issubset(known):
                raise ValueError('Unknown rework evidence')
        identity = stage + '_%03d' % sum(row['stage'] == stage for row in self.data['attempts'])
        if bounded.enabled(self):
            bounded.before_begin(self, stage, operation, plan)
        from .continuation import begin_trial
        begin_trial(self, stage, operation, identity)
        from .recovery_dispatch import consume
        consume(self, role, stage, operation, identity)
        if candidate_switch:
            replace_candidate(self, plan)
        attempt = dict(id=identity, stage=stage, owner=role, operation=operation, status='running',
            dependencies={key: self.data['current'][key] for key in STAGES[:STAGES.index(stage)]},
            plan=plan, started_at=self.services.now())
        self.data['attempts'].append(attempt)
        self.data['current'][stage] = identity
        self.commit()
        if original:
            attempt['dependencies'].pop('repair')
            attempt['geometry_source'] = source
            self.commit()
        return attempt

    def produced(self, attempt, receipt, hashes):
        self.data['diagnostics_since_review'] = 0
        attempt.update(status='awaiting_review', receipt=receipt, files=hashes,
            artifact_hash=object_hash(hashes), finished_at=self.services.now())
        attempt['receipt']['artifact_hash'] = attempt['artifact_hash']
        self.commit()

    def review(self, role, stage, token, verdicts, reason, symptoms, downstream_feedback=None,
            repair_assessment=None, comparison=None, review_evidence_ids=None, solid_audit=None, visual_review=None):
        from . import assembly_display
        if stage == 'assembly' and assembly_display.enabled(self):
            if any(value is not None for value in (downstream_feedback, repair_assessment, comparison, review_evidence_ids, solid_audit)):
                raise ValueError('Display assembly review uses visual_review, not legacy precision review fields')
            return assembly_display.review(self, role, token, verdicts, reason, symptoms, visual_review)
        if visual_review is not None:
            raise ValueError('Visual assembly review requires an explicit assembly policy binding')
        attempt = self.latest(stage)
        if (self.services.acceptance and stage == 'assembly' and self.services.acceptance.contract.required(self)
                and attempt['receipt']['hard_pass'] and all(verdicts.values())):
            self.services.acceptance.validate_current(self, attempt)
        if self.services.original_assembly and stage == 'assembly' and (attempt or {}).get('geometry_source'):
            return state_policy.review_original(self, role, stage, token, verdicts, reason, symptoms,
                downstream_feedback, repair_assessment, comparison, review_evidence_ids, solid_audit)
        self.authorize(role, stage)
        solid_workflow = stage == 'solid' and 'workflow_convergence_v1' in self.spec
        rereview = solid_workflow and attempt['status'] == 'rejected'
        if stage == 'scale':
            from .scale_scope import rereview_allowed
            rereview = rereview or rereview_allowed(self)
        from . import staged_repair
        staged_rereview = stage == 'repair' and staged_repair.rereview_allowed(self)
        rereview = rereview or staged_rereview
        if (attempt['status'] != 'awaiting_review' and not rereview) or token != attempt['artifact_hash']:
            raise ValueError('Current inspection token required')
        if set(verdicts) != set(RUBRICS[stage]) or any(type(value) is not bool for value in verdicts.values()):
            raise ValueError('Review every exact rubric with booleans')
        if solid_workflow:
            validate_solid_review = self.services.validate_solid_review
            validate_solid_review(self, role, review_evidence_ids, solid_audit, all(verdicts.values()))
        elif review_evidence_ids is not None or solid_audit is not None:
            raise ValueError('Evidence-led re-review is available only for workflow solid review')
        feedback_row = repair_row = comparison_row = None
        if self.services.collaboration.enabled(self):
            if downstream_feedback is not None and stage != 'candidates':
                raise ValueError('Downstream feedback belongs to the first joint candidate review')
            if repair_assessment is not None and stage != 'repair':
                raise ValueError('Repair assessment belongs to repair review')
            if comparison is not None and stage != 'assembly':
                raise ValueError('Version comparison belongs to assembly review')
            if stage == 'candidates' and (attempt['receipt']['hard_pass'] or downstream_feedback is not None):
                feedback_row = self.services.collaboration.feedback(self, downstream_feedback)
            if stage == 'repair' and (attempt['receipt']['hard_pass'] or repair_assessment is not None):
                repair_row = self.services.collaboration.repair_review(self, attempt, repair_assessment)
            if stage == 'assembly' and (attempt['receipt']['hard_pass'] or comparison is not None):
                comparison_row = self.services.collaboration.comparison(self, attempt, comparison)
        elif any(value is not None for value in (downstream_feedback, repair_assessment, comparison)):
            raise ValueError('Frozen legacy protocol does not enable v1 collaboration improvements')
        from . import agent_quality
        admissible = attempt['receipt']['hard_pass'] is True
        if agent_quality.enabled(self) and stage == 'repair':
            admissible = agent_quality.review_admissible(attempt['receipt'])
        passed = admissible and all(verdicts.values())
        if repair_row and (repair_row['preservation'] == 'degraded' or 'fail' in repair_row['checks'].values()):
            passed = False
        if repair_row and staged_repair.enabled(self):
            passed = passed and staged_repair.repair_passes(self, attempt, repair_row)
        elif agent_quality.enabled(self) and repair_row and (repair_row['preservation'] != 'preserved'
                or any(value != 'pass' for value in repair_row['checks'].values())):
            passed = False
        if rereview:
            attempt.setdefault('review_history', []).append(dict(review=copy.deepcopy(attempt['review']),
                body_assessment=copy.deepcopy(attempt.get('body_assessment')), status=attempt['status'],
                artifact_hash=attempt['artifact_hash']))
        attempt.update(status='accepted' if passed else 'rejected', review=dict(verdicts=verdicts,
            reason=reason, symptoms=symptoms, numerical_override=False))
        if staged_rereview:
            attempt['stage_scoped_rereview'] = dict(artifact_hash=attempt['artifact_hash'],
                prior_status='rejected', result=attempt['status'])
        if solid_workflow:
            attempt['review'].update(reviewed_at=self.services.now(),
                diagnostics_seen=[row['id'] for row in self.data.get('diagnostics', []) if row.get('owner') == role],
                review_evidence_ids=list(review_evidence_ids or []), solid_audit=copy.deepcopy(solid_audit))
        attempt['receipt']['review_status'] = attempt['status']
        if passed and stage in ('mm', 'solid', 'assembly'):
            self.data['pending'] = dict(kind='handoff', owner=role, attempt=attempt['id'], stage=stage)
        if feedback_row:
            record = self.services.collaboration.record_feedback(self, feedback_row)
            attempt['downstream_feedback_id'] = record['id']
        if repair_row:
            attempt['repair_assessment'] = repair_row
        if comparison_row:
            self.services.collaboration.record_version(self, attempt, comparison_row)
        self.commit()
        return dict(status=attempt['status'], hard_pass=attempt['receipt']['hard_pass'])

    def approve_handoff(self, role, accepted, reason, version_choice=None, acceptance_review=None):
        if self.services.acceptance:
            state_policy.validate_goal_review(self, role, accepted, reason, version_choice, acceptance_review)
        elif acceptance_review is not None:
            raise ValueError('Acceptance coverage requires the explicitly bound acceptance policy')
        if role != 'global' or (self.data['pending'] or {}).get('kind') != 'handoff':
            raise PermissionError('Global handoffs exist only after mm, solid and assembly. Accepted repair advances directly to execute_stage assembly; use resume_specialist if currently escalated.')
        pending = self.data['pending']
        attempt = self.latest(pending['stage'])
        if accepted and (attempt['status'] != 'accepted' or not attempt['receipt']['hard_pass']):
            raise ValueError('Cannot approve failed numeric checks')
        if self.services.collaboration.enabled(self) and pending['stage'] == 'assembly':
            self.services.collaboration.finalize(self, attempt, accepted, version_choice)
        self.data['events'].append(dict(kind='handoff', **{key: pending[key] for key in ('owner', 'attempt', 'stage')},
            accepted=accepted, reason=reason))
        if accepted:
            self.data['handoffs'][pending['owner']] = attempt['artifact_hash']
            self.data['pending'] = None
            if pending['stage'] == 'assembly':
                from .candidate_selection import completion_record
                from . import assembly_display
                assessment = assembly_display.completion_record(self) if assembly_display.enabled(self) else completion_record(self)
                if assessment is not None:
                    self.data['completion_assessment'] = assessment
                self.data['status'] = 'complete'
        else:
            self.data['pending'] = dict(kind='escalation', source_role=pending['owner'],
                reason=reason, from_stage=pending['stage'])
        self.commit()
        if acceptance_review is not None:
            self.data['events'][-1]['acceptance_review'] = copy.deepcopy(acceptance_review)
            self.commit()

    def rollback(self, role, target, reason, directive):
        if role != 'global' or target not in STAGES or not self.data['pending']:
            raise PermissionError('Global can rollback only after an escalation or handoff')
        if not reason or not directive:
            raise ValueError('Root cause and specific next action required')
        if bounded.enabled(self):
            result = bounded.rollback(self, role, target, reason, directive)
            self._repair_branch(target)
            return result
        for stage in STAGES[STAGES.index(target):]:
            current = self.latest(stage)
            if current:
                current['status'] = 'invalidated'
        if STAGES.index(target) <= STAGES.index('solid'):
            self.data['handoffs'].pop('trellis', None)
        if target == 'mm':
            self.data['handoffs'].pop('mm', None)
        self.data['handoffs'].pop('assembly', None)
        for region in self.data['regions']:
            region['status'] = 'invalidated'
        self.data['events'].append(dict(kind='rollback', target=target, reason=reason, directive=directive))
        if self.services.collaboration.enabled(self):
            self.services.collaboration.invalidate_preference(self)
        self.data['pending'] = None
        self.data['directive'] = directive
        self.commit()
        self._repair_branch(target)

    def _repair_branch(self, target):
        if self.services.original_assembly:
            if target == 'repair':
                self.data['repair_requested'] = True
            elif STAGES.index(target) < STAGES.index('repair'):
                self.data.pop('repair_requested', None)
            self.commit()

    def progress(self, before, action, result):
        if self.services.progress:
            return state_policy.record_progress(self, before, action, result)
        if before != self.scope() or result.get('new_evidence') or result.get('new_information'):
            self.data['stalled_actions'] = 0
            self.data['no_progress_escalated'] = False
            self.data.pop('no_progress_consultation_limit', None)
        elif action not in ('approve_handoff', 'review_region', 'pause_task'):
            self.data['stalled_actions'] += 1
        if self.data['status'] == 'active' and self.data['stalled_actions'] >= 8:
            if self.data['no_progress_escalated']:
                if action == 'consult_role' and result.get('status') == 'awaiting_specialist_advice':
                    self.data.setdefault('no_progress_consultation_limit', 14)
                if self.data['stalled_actions'] >= self.data.get('no_progress_consultation_limit', 9):
                    self.data['status'] = 'paused_no_progress'
                    self.data['stop_reason'] = 'No useful evidence after bounded global diagnosis; no main-session rescue'
            else:
                self.data['no_progress_escalated'] = True
                self.data['pending'] = dict(kind='no_progress', reason='Eight unchanged actions across roles')
        self.commit()
