import copy
import time

from common import OWNERS, ROLES, RUBRICS, STAGES, object_hash, read, save
import collaboration


class State:
    def __init__(self, directory):
        self.directory = directory
        self.path = directory / 'state.json'
        self.data = read(self.path)
        self.spec = read(directory / 'spec.json')
        if object_hash(self.spec) != self.data['spec_hash']:
            raise ValueError('Frozen run specification changed')

    @classmethod
    def create(cls, directory, spec):
        from knowledge.store import frozen_snapshot
        save(directory / 'spec.json', spec)
        save(directory / 'state.json', dict(status='active', spec_hash=object_hash(spec), started_at=time.time(),
            current={stage: None for stage in STAGES}, attempts=[], events=[], diagnostics=[],
            regions=[], pending=None, handoffs={}, histories={role: [] for role in ROLES},
            retrievals=[], experiences=[], directive=None, transactions=[], stalled_actions=0,
            repeated={}, no_progress_escalated=False, task_cards=[], memory_snapshot=frozen_snapshot(directory / 'memory')))
        return cls(directory)

    def commit(self):
        save(self.path, self.data)

    def latest(self, stage):
        identity = self.data['current'][stage]
        return next((row for row in self.data['attempts'] if row['id'] == identity), None)

    def next_stage(self):
        stage = next((stage for stage in STAGES if not self.latest(stage) or self.latest(stage)['status'] != 'accepted'), None)
        if stage is None:
            from technical_diagnostics_v1 import followup_stage
            return followup_stage(self)
        return stage

    def role(self):
        if self.data.get('consultation'):
            return self.data['consultation']['role']
        return 'global' if self.data['pending'] or self.next_stage() is None else OWNERS[self.next_stage()]

    def scope(self):
        return object_hash({stage: None if not self.latest(stage) else
            {key: self.latest(stage).get(key) for key in ('id', 'status', 'artifact_hash')} for stage in STAGES})

    def dependencies(self, stage):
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
        if OWNERS.get(stage) != role or stage != self.next_stage():
            raise PermissionError('Role cannot mutate this stage')
        self.dependencies(stage)

    def begin(self, role, stage, operation, plan=None):
        self.authorize(role, stage)
        if 'workflow_convergence_v1' in self.spec:
            from workflow_diagnostics_v1 import validate_solid_rework
            validate_solid_rework(self, stage, operation, plan)
        previous = self.latest(stage)
        if previous and previous['status'] == 'awaiting_review':
            from workflow_inspection_v1 import option as inspection_option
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
        import workflow_bounded_recovery_v1 as bounded
        if bounded.enabled(self):
            bounded.before_begin(self, stage, operation, plan)
        attempt = dict(id=identity, stage=stage, owner=role, operation=operation, status='running',
            dependencies={key: self.data['current'][key] for key in STAGES[:STAGES.index(stage)]},
            plan=plan, started_at=time.time())
        self.data['attempts'].append(attempt)
        self.data['current'][stage] = identity
        self.commit()
        return attempt

    def produced(self, attempt, receipt, hashes):
        self.data['diagnostics_since_review'] = 0
        attempt.update(status='awaiting_review', receipt=receipt, files=hashes,
            artifact_hash=object_hash(hashes), finished_at=time.time())
        attempt['receipt']['artifact_hash'] = attempt['artifact_hash']
        self.commit()

    def review(self, role, stage, token, verdicts, reason, symptoms, downstream_feedback=None,
            repair_assessment=None, comparison=None, review_evidence_ids=None, solid_audit=None):
        self.authorize(role, stage)
        attempt = self.latest(stage)
        solid_workflow = stage == 'solid' and 'workflow_convergence_v1' in self.spec
        rereview = solid_workflow and attempt['status'] == 'rejected'
        if (attempt['status'] != 'awaiting_review' and not rereview) or token != attempt['artifact_hash']:
            raise ValueError('Current inspection token required')
        if set(verdicts) != set(RUBRICS[stage]) or any(type(value) is not bool for value in verdicts.values()):
            raise ValueError('Review every exact rubric with booleans')
        if solid_workflow:
            from workflow_diagnostics_v1 import validate_solid_review
            validate_solid_review(self, role, review_evidence_ids, solid_audit, all(verdicts.values()))
        elif review_evidence_ids is not None or solid_audit is not None:
            raise ValueError('Evidence-led re-review is available only for workflow solid review')
        feedback_row = repair_row = comparison_row = None
        if collaboration.enabled(self):
            if downstream_feedback is not None and stage != 'candidates':
                raise ValueError('Downstream feedback belongs to the first joint candidate review')
            if repair_assessment is not None and stage != 'repair':
                raise ValueError('Repair assessment belongs to repair review')
            if comparison is not None and stage != 'assembly':
                raise ValueError('Version comparison belongs to assembly review')
            if stage == 'candidates' and (attempt['receipt']['hard_pass'] or downstream_feedback is not None):
                feedback_row = collaboration.feedback(self, downstream_feedback)
            if stage == 'repair' and (attempt['receipt']['hard_pass'] or repair_assessment is not None):
                repair_row = collaboration.repair_review(self, attempt, repair_assessment)
            if stage == 'assembly' and (attempt['receipt']['hard_pass'] or comparison is not None):
                comparison_row = collaboration.comparison(self, attempt, comparison)
        elif any(value is not None for value in (downstream_feedback, repair_assessment, comparison)):
            raise ValueError('Frozen legacy protocol does not enable v1 collaboration improvements')
        passed = attempt['receipt']['hard_pass'] is True and all(verdicts.values())
        if repair_row and (repair_row['preservation'] == 'degraded' or 'fail' in repair_row['checks'].values()):
            passed = False
        if rereview:
            attempt.setdefault('review_history', []).append(dict(review=copy.deepcopy(attempt['review']),
                body_assessment=copy.deepcopy(attempt.get('body_assessment')), status=attempt['status'],
                artifact_hash=attempt['artifact_hash']))
        attempt.update(status='accepted' if passed else 'rejected', review=dict(verdicts=verdicts,
            reason=reason, symptoms=symptoms, numerical_override=False))
        if solid_workflow:
            attempt['review'].update(reviewed_at=time.time(),
                diagnostics_seen=[row['id'] for row in self.data.get('diagnostics', []) if row.get('owner') == role],
                review_evidence_ids=list(review_evidence_ids or []), solid_audit=copy.deepcopy(solid_audit))
        attempt['receipt']['review_status'] = attempt['status']
        if passed and stage in ('mm', 'solid', 'assembly'):
            self.data['pending'] = dict(kind='handoff', owner=role, attempt=attempt['id'], stage=stage)
        if feedback_row:
            record = collaboration.record_feedback(self, feedback_row)
            attempt['downstream_feedback_id'] = record['id']
        if repair_row:
            attempt['repair_assessment'] = repair_row
        if comparison_row:
            collaboration.record_version(self, attempt, comparison_row)
        self.commit()
        return dict(status=attempt['status'], hard_pass=attempt['receipt']['hard_pass'])

    def approve_handoff(self, role, accepted, reason, version_choice=None):
        if role != 'global' or (self.data['pending'] or {}).get('kind') != 'handoff':
            raise PermissionError('Global handoffs exist only after mm, solid and assembly. Accepted repair advances directly to execute_stage assembly; use resume_specialist if currently escalated.')
        pending = self.data['pending']
        attempt = self.latest(pending['stage'])
        if accepted and (attempt['status'] != 'accepted' or not attempt['receipt']['hard_pass']):
            raise ValueError('Cannot approve failed numeric checks')
        if collaboration.enabled(self) and pending['stage'] == 'assembly':
            collaboration.finalize(self, attempt, accepted, version_choice)
        self.data['events'].append(dict(kind='handoff', **{key: pending[key] for key in ('owner', 'attempt', 'stage')},
            accepted=accepted, reason=reason))
        if accepted:
            self.data['handoffs'][pending['owner']] = attempt['artifact_hash']
            self.data['pending'] = None
            if pending['stage'] == 'assembly':
                self.data['status'] = 'complete'
        else:
            self.data['pending'] = dict(kind='escalation', source_role=pending['owner'],
                reason=reason, from_stage=pending['stage'])
        self.commit()

    def rollback(self, role, target, reason, directive):
        if role != 'global' or target not in STAGES or not self.data['pending']:
            raise PermissionError('Global can rollback only after an escalation or handoff')
        if not reason or not directive:
            raise ValueError('Root cause and specific next action required')
        import workflow_bounded_recovery_v1 as bounded
        if bounded.enabled(self):
            return bounded.rollback(self, role, target, reason, directive)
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
        if collaboration.enabled(self):
            collaboration.invalidate_preference(self)
        self.data['pending'] = None
        self.data['directive'] = directive
        self.commit()

    def progress(self, before, action, result):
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
