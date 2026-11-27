import copy
import json
import os
from pathlib import Path
import tempfile
import unittest

from common import HERE, OWNERS, STAGES, object_hash, read, save
from state import State
import workflow_bounded_recovery_v1 as bounded
import workflow_rollback_v1 as routing
import workflow_recovery_v1 as recovery
import unattended_policy_v1 as unattended




class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        spec = dict(workflow_convergence_v1=dict(upstream_recovery=bounded.VERSION))
        data = dict(status='active', spec_hash=object_hash(spec), attempts=[], diagnostics=[], transactions=[],
            current={stage: None for stage in STAGES}, pending=None, events=[], handoffs={}, regions=[], workflow={})
        save(self.directory / 'spec.json', spec)
        save(self.directory / 'state.json', data)
        self.state = State(self.directory)
        for stage in STAGES[:STAGES.index('candidates')]:
            self.add_attempt(stage)
        self.add_attempt('candidates', status='rejected')
        self.state.data['handoffs'] = dict(mm=True, trellis=True)
        bounded.initialize(self.state)
        self.state.data['pending'] = dict(kind='escalation', from_stage='candidates')
        self.assessment = dict(issue_id='current', failure_kind='relation_uncertain', responsible_stage='candidates',
            local_repair_status='uncertain', evidence_ids=['candidates_000'], defect='Correspondence not established',
            repair_reason='No justified upstream defect', alternative_method='', upstream_defect_confirmed=False)

    def add_attempt(self, stage, status='accepted', operation='default'):
        identity = stage + '_%03d' % sum(row['stage'] == stage for row in self.state.data['attempts'])
        attempt = dict(id=identity, stage=stage, status=status, operation=operation, artifact_hash=object_hash(identity),
            owner=OWNERS[stage], dependencies={key: self.state.data['current'][key] for key in STAGES[:STAGES.index(stage)]},
            started_at=len(self.state.data['attempts']) + 1, finished_at=len(self.state.data['attempts']) + 1.5,
            receipt=dict(hard_pass=True, checks=dict(worker_completed=True)))
        self.state.data['attempts'].append(attempt)
        self.state.data['current'][stage] = identity
        return attempt

    def diagnostic(self, role='global', identity=None):
        identity = identity or 'diagnostic_%03d' % len(self.state.data['diagnostics'])
        findings = dict(current_defect=True)
        self.state.data['diagnostics'].append(dict(id=identity, owner=role, stage='candidates', status='completed',
            findings=findings, result_hash=object_hash(findings), scope=self.state.scope(), finished_at=1000))
        return identity

    def proven(self, target):
        return dict(self.assessment, responsible_stage=target, failure_kind='missing_structure',
            local_repair_status='not_applicable', upstream_defect_confirmed=True,
            evidence_ids=[self.diagnostic()], defect='Confirmed missing principal structure')

    def rollback(self, target, assessment=None):
        self.state.data['pending'] = dict(kind='escalation', from_stage=self.state.next_stage())
        args = dict(target=target, recovery_assessment=assessment or self.proven(target))
        bounded.before_action(self.state, 'global', 'rollback', args)
        bounded.rollback(self.state, 'global', target, 'Measured defect', 'Use the nearest supported repair')

    def test_candidate_failure_preserves_upstream_and_never_forces_rollback(self):
        before = copy.deepcopy(self.state.data['attempts'])
        bounded.before_action(self.state, 'assembly', 'escalate', dict(recovery_assessment=self.assessment))
        bounded.after_action(self.state, 'assembly', 'escalate', {}, {}, None)
        self.assertFalse(routing.option(self.state)['required'])
        self.assertEqual(self.state.data['attempts'], before)
        names = routing.filter_actions(self.state, 'global', ['rollback', 'resume_specialist', 'pause_task'])
        self.assertIn('resume_specialist', names)
        self.assertIn('pause_task', names)

    def test_uncertainty_does_not_invalidate_mm_or_trellis(self):
        for target in ('mm', 'trellis', 'solid'):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, 'No confirmed'):
                self.rollback(target, dict(self.assessment, responsible_stage=target))
        self.assertEqual(bounded.counts(self.state)['total'], 0)
        self.assertEqual(self.state.latest('mm')['status'], 'accepted')

    def test_new_trellis_defect_reopens_only_dependent_stages(self):
        self.rollback('trellis')
        self.assertEqual(self.state.latest('mm')['status'], 'accepted')
        self.assertTrue(self.state.data['handoffs']['mm'])
        self.assertEqual(self.state.latest('trellis')['status'], 'invalidated')
        self.assertEqual(self.state.latest('solid')['status'], 'invalidated')
        self.assertEqual(bounded.counts(self.state), dict(total=1, per_issue=1, mm=0))

    def test_old_or_wrong_scope_evidence_cannot_reopen_accepted_stage(self):
        assessment = self.proven('mm')
        bounded.data(self.state)['accepted']['mm_000']['diagnostic_ids'] = assessment['evidence_ids']
        with self.assertRaisesRegex(ValueError, 'new current diagnostic'):
            self.rollback('mm', assessment)
        self.state.data['diagnostics'][0]['scope'] = 'old'
        with self.assertRaisesRegex(ValueError, 'evidence must be current'):
            self.rollback('mm', assessment)

    def test_local_available_prevents_upstream_destruction(self):
        assessment = dict(self.proven('trellis'), local_repair_status='available')
        with self.assertRaisesRegex(ValueError, 'local repair takes priority'):
            self.rollback('trellis', assessment)

    def test_technical_failures_never_rollback(self):
        with self.assertRaisesRegex(ValueError, 'Technical faults'):
            self.rollback('mm', dict(self.assessment, failure_kind='technical', evidence_ids=[], responsible_stage='mm'))

    def test_illegal_cross_role_evidence_stays_illegal(self):
        assessment = dict(self.assessment, evidence_ids=[self.diagnostic(role='assembly')])
        with self.assertRaises(PermissionError):
            bounded.validate_assessment(self.state, 'mm', assessment)

    def test_issue_cannot_be_renamed(self):
        with self.assertRaisesRegex(ValueError, 'renaming'):
            bounded.validate_assessment(self.state, 'global', dict(self.assessment, issue_id='new_issue'))

    def test_same_issue_limit_and_total_limit_are_persistent(self):
        assessment = bounded.validate_assessment(self.state, 'global', self.assessment)
        bounded.record_recovery(self.state, 'one', 'trellis', 'rollback', assessment)
        bounded.record_recovery(self.state, 'two', 'trellis', 'rollback', assessment)
        with self.assertRaisesRegex(ValueError, 'limit reached'):
            bounded.record_recovery(self.state, 'three', 'trellis', 'rollback', assessment)
        bounded.data(self.state)['active_issue'] = None
        assessment = bounded.validate_assessment(self.state, 'global', self.assessment)
        bounded.record_recovery(self.state, 'three', 'solid', 'rollback', assessment)
        self.state.commit()
        restored = State(self.directory)
        bounded.initialize(restored)
        self.assertEqual(bounded.counts(restored)['total'], 3)
        with self.assertRaisesRegex(ValueError, 'limit reached'):
            bounded.record_recovery(restored, 'four', 'solid', 'rollback', assessment)

    def test_duplicate_committed_record_does_not_count_twice(self):
        assessment = bounded.validate_assessment(self.state, 'global', self.assessment)
        bounded.record_recovery(self.state, 'transaction:1', 'mm', 'rollback', assessment)
        bounded.record_recovery(self.state, 'transaction:1', 'mm', 'rollback', assessment)
        self.assertEqual(bounded.counts(self.state)['mm'], 1)
        with self.assertRaisesRegex(ValueError, 'limit reached'):
            bounded.record_recovery(self.state, 'transaction:2', 'mm', 'rollback', assessment)

    def test_direct_state_rollback_without_current_intent_is_forbidden(self):
        with self.assertRaises(PermissionError):
            self.state.rollback('global', 'mm', 'No evidence', 'Do not bypass the controller')

    def test_rollback_and_first_replacement_count_once(self):
        self.rollback('trellis')
        plan = dict(cause='Proven defect', change='Replacement', expected_check='Structure restored', evidence_ids=['trellis_000'])
        attempt = self.state.begin('trellis', 'trellis', 'default', plan)
        self.assertEqual(attempt['id'], 'trellis_001')
        self.assertEqual(bounded.counts(self.state)['total'], 1)

    def test_standalone_regeneration_cannot_bypass_cap(self):
        self.state.latest('trellis')['status'] = 'rejected'
        bounded.data(self.state)['recoveries'] = [dict(id=str(index), issue_id='recovery_000', target='mm') for index in range(3)]
        bounded.ensure_issue(self.state)
        bounded.data(self.state)['action_assessment'] = self.proven('trellis')
        self.state.data['diagnostics'][-1]['owner'] = 'trellis'
        with self.assertRaisesRegex(ValueError, 'limit reached'):
            bounded.before_begin(self.state, 'trellis', 'import', {})

    def test_dependency_rebuild_and_technical_retry_do_not_count(self):
        prior = self.state.latest('trellis')
        self.assertTrue(bounded.is_regeneration('trellis', 'default', prior, prior['dependencies']))
        self.assertFalse(bounded.is_regeneration('trellis', 'default', prior, dict(mm='new_mm')))
        prior['receipt']['checks']['worker_completed'] = False
        self.assertFalse(bounded.is_regeneration('trellis', 'default', prior, prior['dependencies']))
        self.assertFalse(bounded.is_regeneration('trellis', 'reinspect', prior, prior['dependencies']))

    def test_restore_version_uses_same_persistent_recovery_budget(self):
        self.state.latest('candidates')['status'] = 'accepted'
        self.add_attempt('repair')
        self.add_attempt('assembly', status='rejected')
        self.state.data['pending'] = dict(kind='escalation', from_stage='assembly')
        assessment = dict(self.assessment, responsible_stage='repair', failure_kind='local_geometry',
            evidence_ids=['assembly_000'], local_repair_status='exhausted')
        bounded.before_action(self.state, 'global', 'restore_version', dict(version_id='version_000', recovery_assessment=assessment))
        bounded.rollback(self.state, 'global', 'repair', 'Restore measured baseline', 'Reinspect the restored version')
        self.assertEqual(bounded.counts(self.state)['total'], 1)
        self.assertEqual(bounded.data(self.state)['recoveries'][0]['kind'], 'restore_version')
        self.assertEqual(self.state.latest('solid')['status'], 'accepted')

    def test_historical_standalone_regeneration_counts_but_dependency_rebuild_does_not(self):
        bounded.data(self.state).clear()
        self.state.data['workflow'].pop(bounded.KEY)
        self.add_attempt('trellis')
        self.add_attempt('mm', operation='geometry_prior')
        self.add_attempt('trellis')
        bounded.initialize(self.state)
        self.assertEqual(bounded.counts(self.state)['total'], 1)
        self.assertEqual(bounded.data(self.state)['recoveries'][0]['kind'], 'regeneration')

    def failed_edit(self):
        attempt = self.add_attempt('candidates', status='rejected', operation='novel')
        bounded.after_action(self.state, 'assembly', 'review_stage', dict(stage='candidates'), dict(status='rejected'), None)
        return attempt

    def test_two_no_improvement_edits_ask_global_but_allow_finish(self):
        self.failed_edit()
        self.failed_edit()
        self.assertEqual(bounded.active_issue(self.state)['consecutive_no_improvement'], 2)
        self.assertEqual(self.state.data['pending']['kind'], 'escalation')
        self.assertFalse(routing.option(self.state)['required'])
        assessment = dict(self.assessment, evidence_ids=[self.state.latest('candidates')['id']], local_repair_status='exhausted')
        bounded.before_action(self.state, 'global', 'pause_task', dict(reason='No supported relation', recovery_assessment=assessment))
        bounded.stop(self.state, 'No supported relation')
        self.state.commit()
        self.assertTrue(bounded.terminal(State(self.directory)))
        self.assertFalse(unattended.classify(state=self.state.data)['retryable'])
        self.assertEqual(unattended.classify(state=self.state.data)['category'], 'unresolved_geometry')

    def test_one_extra_trial_requires_new_evidence_and_cannot_be_repeated(self):
        self.failed_edit()
        self.failed_edit()
        assessment = dict(self.assessment, evidence_ids=[self.diagnostic()], local_repair_status='available', alternative_method='Use distinct measured relation')
        args = dict(recovery_assessment=assessment)
        bounded.before_action(self.state, 'global', 'resume_specialist', args)
        bounded.after_action(self.state, 'global', 'resume_specialist', args, dict(status='specialist_resumed'), None)
        bounded.before_action(self.state, 'assembly', 'execute_stage', dict(operation='novel', code='different_measured_method()'))
        bounded.before_begin(self.state, 'candidates', 'novel', {})
        self.failed_edit()
        assessment['evidence_ids'] = [self.diagnostic()]
        with self.assertRaisesRegex(ValueError, 'one extra'):
            bounded.before_action(self.state, 'global', 'resume_specialist', args)

    def test_intermediate_pass_does_not_clear_downstream_issue(self):
        issue = bounded.ensure_issue(self.state)
        bounded.after_action(self.state, 'mm', 'review_stage', dict(stage='mm'), dict(status='accepted'), None)
        self.assertEqual(bounded.active_issue(self.state)['id'], issue['id'])

    def test_last_authorized_branch_can_finish_after_limit(self):
        issue = bounded.ensure_issue(self.state)
        bounded.data(self.state)['recoveries'] = [dict(id=str(index), issue_id=issue['id'], target='mm') for index in range(4)]
        self.state.data['status'] = 'complete'
        bounded.after_action(self.state, 'global', 'approve_handoff', {}, dict(status='complete'), None)
        self.assertEqual(self.state.data['status'], 'complete')
        self.assertFalse(bounded.terminal(self.state))
        self.assertEqual(bounded.counts(self.state)['total'], 4)

    def test_last_authorized_chain_may_execute_its_upstream_correction(self):
        self.failed_edit()
        self.failed_edit()
        issue = bounded.active_issue(self.state)
        self.rollback('trellis')
        plan = dict(cause='Confirmed upstream defect', change='Supported local correction',
            expected_check='Reinspect original blocker', evidence_ids=['trellis_000'])
        attempt = self.state.begin('trellis', 'trellis', 'novel', plan)
        self.assertEqual(attempt['status'], 'running')
        self.assertEqual(bounded.active_issue(self.state)['id'], issue['id'])
        self.assertEqual(len(issue['local_reviews']), 2)
        self.assertEqual(issue['prior_local_chains'][-1]['consecutive_no_improvement'], 2)
        self.assertEqual(bounded.counts(self.state)['total'], 1)

    def test_terminal_case_cannot_defer_resume_or_execute(self):
        assessment = bounded.validate_assessment(self.state, 'global', self.assessment)
        self.state.data['workflow']['queued_strategy'] = dict(route='old_route')
        bounded.finish_case(self.state, assessment, 'No supported repair')
        self.assertNotIn('queued_strategy', self.state.data['workflow'])
        self.assertFalse(recovery.resume(self.state))
        with self.assertRaises(PermissionError):
            recovery.defer(self.state, 'Do not restart')
        with self.assertRaises(PermissionError):
            bounded.before_begin(self.state, 'mm', 'default', {})

    def test_technical_stop_is_not_geometry_failure(self):
        assessment = dict(self.assessment, failure_kind='technical', evidence_ids=[])
        bounded.before_action(self.state, 'global', 'pause_task', dict(recovery_assessment=assessment))
        bounded.stop(self.state, 'Unresolved worker failure')
        self.assertFalse(bounded.terminal(self.state))
        self.assertEqual(unattended.classify(state=self.state.data)['category'], 'technical_recovery_unresolved')

    def test_terminal_outcome_advances_queue_despite_old_technical_failure(self):
        import workflow_queue_v1 as queue
        assessment = bounded.validate_assessment(self.state, 'global', self.assessment)
        self.state.data['workflow']['last_technical_failure'] = dict(category='old_worker_error')
        bounded.finish_case(self.state, assessment, 'No supported relation after bounded recovery')
        self.state.commit()
        outcome = queue.outcome(self.directory)
        self.assertEqual(outcome['status'], 'unresolved')
        self.assertEqual(outcome['category'], 'unresolved_geometry')
        self.assertFalse(outcome['retryable'])
        self.assertFalse(outcome['completion'])

    def test_schema_exposes_inline_assessment_and_legal_role_evidence(self):
        schema = dict(properties={}, required=[])
        self.diagnostic(role='assembly')
        bounded.schema(self.state, 'mm', 'escalate', schema)
        self.assertIn('recovery_assessment', schema['required'])
        choices = schema['properties']['recovery_assessment']['properties']['evidence_ids']['items']['enum']
        self.assertIn('mm_000', choices)
        self.assertNotIn('diagnostic_000', choices)

    def test_partner_evidence_never_becomes_mm_recovery_evidence(self):
        identity = self.diagnostic(role='mm')
        self.state.data['diagnostics'][-1]['B_available'] = True
        with self.assertRaises(PermissionError):
            bounded.validate_assessment(self.state, 'mm', dict(self.assessment, evidence_ids=[identity]))

    def test_completed_business_rollback_cannot_be_replayed_directly(self):
        self.state.data['transactions'].append(dict(id=1, status='started'))
        self.rollback('trellis')
        self.state.data['transactions'][-1]['status'] = 'completed'
        self.state.commit()
        restored = State(self.directory)
        with self.assertRaises(PermissionError):
            bounded.rollback(restored, 'global', 'trellis', 'Replay', 'Do not duplicate a completed rollback')
        self.assertEqual(bounded.counts(restored)['total'], 1)

    def test_interrupted_review_is_reconciled_once(self):
        attempt = self.add_attempt('candidates', status='awaiting_review', operation='novel')
        bounded.before_action(self.state, 'assembly', 'review_stage', dict(stage='candidates', token=attempt['artifact_hash']))
        attempt['status'] = 'rejected'
        self.state.commit()
        restored = State(self.directory)
        bounded.reconcile_review(restored)
        bounded.reconcile_review(restored)
        self.assertEqual(bounded.active_issue(restored)['consecutive_no_improvement'], 1)

    def test_real_02140_history_is_not_reset_or_terminated(self):
        audit = os.environ.get('BOUNDED_RECOVERY_AUDIT')
        if not audit or not Path(audit).is_absolute():
            self.fail('Set BOUNDED_RECOVERY_AUDIT to the external historical fixture directory')
        original = read(Path(audit) / 'consistent_snapshot.json')['runs']['redo_02140_20261103_v1']['documents']
        self.state.data = copy.deepcopy(original['state.json'])
        self.state.spec = copy.deepcopy(original['spec.json'])
        self.state.spec['workflow_convergence_v1']['upstream_recovery'] = bounded.VERSION
        current = copy.deepcopy(self.state.data['current'])
        store = bounded.initialize(self.state)
        old_rollbacks = [row for row in self.state.data['transactions'] if row.get('action') == 'rollback'
            and row.get('result', {}).get('status') == 'rolled_back']
        self.assertEqual(bounded.counts(self.state)['mm'], len(old_rollbacks))
        self.assertGreaterEqual(bounded.counts(self.state)['mm'], 2)
        self.assertEqual(self.state.data['current'], current)
        self.assertFalse(bounded.terminal(self.state))
        for transaction in old_rollbacks[:2]:
            self.assertTrue(any(phrase in transaction['arguments']['reason'] for phrase in
                ('no demonstrated MM-to-mesh contradiction', 'no observable body contradiction')))
            assessment = dict(self.assessment, responsible_stage='mm', defect=transaction['arguments']['reason'],
                repair_reason=transaction['arguments']['directive'])
            with self.subTest(transaction=transaction['id']), self.assertRaisesRegex(ValueError, 'No confirmed'):
                bounded.check_responsibility(self.state, 'mm', assessment)
        self.assertEqual(bounded.initialize(self.state), store)


class ControllerIntegrationTests(unittest.TestCase):
    def setUp(self):
        from test_review_efficiency_isolated import ControllerTests
        self.fixture = ControllerTests(methodName='runTest')
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.fixture.test_actual_controller_records_raw_debt_and_preserves_scope_metrics()
        self.controller, self.state = self.fixture.controller, self.fixture.state
        self.state.data['pending'] = dict(kind='escalation', from_stage='cleanup')
        self.state.commit()
        self.assessment = dict(issue_id='current', failure_kind='relation_uncertain', responsible_stage='cleanup',
            local_repair_status='exhausted', evidence_ids=['trellis_000'], defect='No supported local repair',
            repair_reason='No proof of upstream body defect', alternative_method='', upstream_defect_confirmed=False)

    def test_real_controller_finishes_without_forcing_rollback(self):
        attempts = copy.deepcopy(self.state.data['attempts'])
        result = self.controller.execute('global', 'pause_task', dict(reason='No evidenced feasible repair in this run',
            recovery_assessment=self.assessment))
        self.assertTrue(result['final_case_failure'])
        self.assertTrue(bounded.terminal(self.state))
        self.assertEqual(self.state.data['attempts'], attempts)

    def test_real_readonly_consultation_preserves_valid_artifacts(self):
        attempts = copy.deepcopy(self.state.data['attempts'])
        result = self.controller.execute('global', 'consult_role', dict(role='mm', symptoms=['visible_structure'], evidence_ids=['mm_000']))
        self.assertEqual(result['status'], 'awaiting_specialist_advice')
        self.assertEqual(self.state.data['attempts'], attempts)
        import workflow_actions_v1 as actions
        self.assertNotIn('execute_stage', actions.available(self.state, 'mm'))
        self.assertEqual(bounded.counts(self.state)['total'], 0)

    def test_real_controller_rejects_unsupported_mm_rollback(self):
        with self.assertRaisesRegex(ValueError, 'No confirmed'):
            self.controller.execute('global', 'rollback', dict(target='mm', reason='Candidates failed',
                directive='Reconsider upstream without any new proof of a body defect', evidence_ids=['mm_000'],
                recovery_assessment=dict(self.assessment, responsible_stage='mm')))
        self.assertEqual(self.state.latest('mm')['status'], 'accepted')


if __name__ == '__main__':
    unittest.main()
