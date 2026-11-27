def review_original(self, role, stage, token, verdicts, reason, symptoms, downstream_feedback=None, repair_assessment=None, comparison=None, review_evidence_ids=None, solid_audit=None):
    attempt = self.latest(stage)
    if review_evidence_ids is not None or solid_audit is not None:
        raise ValueError('Solid re-review fields do not belong to assembly acceptance')
    self.authorize(role, stage)
    if attempt['status'] != 'awaiting_review' or token != attempt['artifact_hash']:
        raise ValueError('Current inspection token required')
    if set(verdicts) != set(self.services.original_assembly.RUBRICS[stage]) or any((type(value) is not bool for value in verdicts.values())):
        raise ValueError('Review every exact rubric with booleans')
    if downstream_feedback is not None or repair_assessment is not None:
        raise ValueError('Original assembly is not a candidate review or a performed repair')
    if comparison is None and attempt['receipt']['hard_pass'] is not True:
        attempt.update(status='rejected', review=dict(verdicts=verdicts, reason=reason, symptoms=symptoms, numerical_override=False))
        attempt['receipt']['review_status'] = 'rejected'
        self.commit()
        return dict(status='rejected', hard_pass=attempt['receipt']['hard_pass'])
    measured = attempt['receipt'].get('original_geometry_source')
    preserved = measured == dict(source=attempt['geometry_source'], input_alias_unchanged=True, verification='Original native mesh alias, scale, candidates and B verified before and after independent inspection')
    if attempt['geometry_source'] != self.services.original_assembly.source_reference(self):
        raise ValueError('Original assembly depends on stale upstream evidence')
    compared = self.services.original_assembly.original_comparison(self, attempt, comparison, preserved, measured)
    passed = attempt['receipt']['hard_pass'] is True and all(verdicts.values())
    passed = passed and preserved and (attempt['receipt']['checks'].get('original_geometry_source_bound') is True)
    attempt.update(status='accepted' if passed else 'rejected', review=dict(verdicts=verdicts, reason=reason, symptoms=symptoms, numerical_override=False))
    attempt['receipt']['review_status'] = attempt['status']
    rows = self.data.setdefault('versions', [])
    row = dict(id='version_%03d' % len(rows), basis=self.services.original_assembly.collaboration.basis(self), repair_attempt=None, repair_hash=None, repair_assessment=None, region_id=None, geometry_source=self.services.original_assembly.copy.deepcopy(attempt['geometry_source']), assembly_attempt=attempt['id'], assembly_hash=attempt['artifact_hash'], metrics=self.services.original_assembly.collaboration.version_metrics(attempt), comparison=compared, eligible=bool(passed and compared['structure'] == 'preserved' and (compared['fit'] != 'worse')), disposition='alternative')
    rows.append(row)
    attempt['version_id'] = row['id']
    if passed:
        self.data['pending'] = dict(kind='handoff', owner=role, attempt=attempt['id'], stage=stage)
    self.commit()
    return dict(status=attempt['status'], hard_pass=attempt['receipt']['hard_pass'])


def validate_goal_review(self, role, accepted, reason, version_choice=None, acceptance_review=None):
    pending = self.data['pending'] or {}
    from . import assembly_display
    if pending.get('stage') == 'assembly' and assembly_display.enabled(self):
        return assembly_display.goal_review(self, role, accepted, acceptance_review)
    if pending.get('stage') == 'assembly' and self.services.acceptance.contract.required(self) and accepted:
        if role != 'global' or pending.get('kind') != 'handoff':
            raise PermissionError('Only the existing global assembly handoff can confirm goal coverage')
        attempt = self.latest('assembly')
        (record, definition, report) = self.services.acceptance.validate_current(self, attempt)
        fields = {'method_id', 'report_sha256', 'covered_requirements', 'goal_coverage', 'reason', 'unresolved_critical'}
        from .candidate_selection import enabled as geometric_completion
        geometric_only = geometric_completion(self)
        if not isinstance(acceptance_review, dict) or set(acceptance_review) != fields:
            if geometric_only:
                raise ValueError('Global must explicitly review geometric interface coverage and the current measurement report')
            raise ValueError('Global must explicitly review required connection coverage, not static contact alone')
        expected = [row['id'] for row in definition['requirements']]
        covered = acceptance_review['covered_requirements']
        if acceptance_review['method_id'] != record['id'] or acceptance_review['report_sha256'] != self.services.acceptance.digest(self.services.acceptance.contract.root_for(self, attempt) / self.services.acceptance.REPORT) or (not isinstance(covered, list)) or (sorted(covered) != sorted(expected)) or (acceptance_review['goal_coverage'] is not True) or (acceptance_review['unresolved_critical'] != []):
            if geometric_only:
                raise ValueError('Unresolved or uncovered required geometry prevents completion; mechanical classification is not required')
            raise ValueError('Unresolved or uncovered required connection prevents complete; route to assembly')
        self.services.acceptance.contract.text(acceptance_review['reason'])
        attempt['acceptance_goal_review'] = self.services.acceptance.copy.deepcopy(acceptance_review)
        self.commit()
    elif acceptance_review is not None:
        raise ValueError('Acceptance coverage belongs to an accepting generic assembly handoff')


def record_progress(self, before, action, result):
    scope = self.scope()
    guard = self.data.setdefault('reliability_progress', dict(scope=scope, preparations=[], preparation_used=0, recovery_actions=0, consultation_extended=False))
    evidence = before != scope or (result.get('new_evidence') and (not result.get('cached')))
    if evidence:
        self.data['stalled_actions'] = 0
        self.data['no_progress_escalated'] = False
        self.data.pop('no_progress_consultation_limit', None)
        self.data['reliability_progress'] = dict(scope=scope, preparations=[], preparation_used=0, recovery_actions=0, consultation_extended=False, last_action=action, last_kind='verified_progress')
        self.commit()
        return
    if self.data['status'] != 'active':
        self.commit()
        return
    if 'workflow_convergence_v1' in getattr(self, 'spec', {}) and (not result.get('cached')):
        from workflow_recovery_v1 import program_failure
        if result.get('category') == 'action_contract' or program_failure(self, result):
            guard.update(last_kind='technical_recovery_not_geometry_progress', last_action=action)
            self.commit()
            return
    coordination = self.services.progress.COORDINATION.get(action) == result.get('status') and action in self.services.progress.COORDINATION
    preparation = action in self.services.progress.PREPARATION_ACTIONS and result.get('new_information') is True and (result.get('status') not in ('rejected_by_controller', 'not_applicable')) or coordination
    preparation = preparation and (not result.get('cached'))
    identity = self.services.progress.object_hash([action, result])
    if self.data['no_progress_escalated']:
        guard['recovery_actions'] += 1
        self.data['stalled_actions'] += 1
        if action == 'consult_role' and coordination and (not guard['consultation_extended']):
            guard['consultation_extended'] = True
        window = self.services.progress.CONSULTATION_WINDOW if guard['consultation_extended'] else self.services.progress.GLOBAL_WINDOW
        self.data['no_progress_consultation_limit'] = self.services.progress.STALLED_LIMIT + window
        if guard['recovery_actions'] >= window:
            self.data.update(status='paused_no_progress', stop_reason='Bounded global recovery produced no verified evidence or stage transition')
        guard.update(last_kind='bounded_global_recovery', last_action=action)
    elif preparation and guard['preparation_used'] < self.services.progress.PREPARATION_ALLOWANCE and (identity not in guard['preparations']):
        guard['preparations'].append(identity)
        guard['preparation_used'] += 1
        guard.update(last_kind='preparation_not_experimental_progress', last_action=action)
    else:
        self.data['stalled_actions'] += 1
        guard.update(last_kind='unchanged_action', last_action=action)
        if self.data['stalled_actions'] >= self.services.progress.STALLED_LIMIT:
            self.data['no_progress_escalated'] = True
            guard['recovery_actions'] = 0
            self.data['no_progress_consultation_limit'] = self.services.progress.STALLED_LIMIT + self.services.progress.GLOBAL_WINDOW
            if not self.data.get('pending'):
                self.data['pending'] = dict(kind='no_progress', reason='Eight unchanged actions; bounded global recovery window remains')
    self.commit()
