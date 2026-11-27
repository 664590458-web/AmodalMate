from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import copy
from pathlib import Path
import unittest
from unittest.mock import patch

from common import digest, object_hash, read, save
from resource_budget import check
import deferred_validation_recovery_v1 as deferred
import legacy_runtime_recovery_v1 as legacy
import repair_tools_v1 as repair_tools
import resume_after_mm_fix_v1 as recovery
import resume_after_mm_fix_worker_v1 as worker
import stability_reliability_v1 as stability
import test_deferred_validation_recovery_v1 as deferred_fixture
import test_legacy_runtime_recovery_v1 as legacy_fixture
import test_execution_reliability_v1 as transport_fixture


class BudgetTests(unittest.TestCase):
    setUp = legacy_fixture.RecoveryTests.setUp
    seed = legacy_fixture.RecoveryTests.seed
    prepare_legacy = legacy_fixture.RecoveryTests.prepare_legacy
    register = legacy_fixture.RecoveryTests.register
    assembly = legacy_fixture.RecoveryTests.assembly
    review_assembly = legacy_fixture.RecoveryTests.review_assembly
    acceptance_review = legacy_fixture.RecoveryTests.acceptance_review

    def prepare(self):
        self.prepare_legacy()
        self.state.data.update(status='paused_resource_budget', stop_reason='old bounded budget exhausted',
            resource_budget_stop=dict(limit='reported_tokens', observed=8000001))
        self.state.commit()
        save(self.directory / 'agents/assembly/api_ledger.json', [dict(usage=dict(total_tokens=8000001))])
        self.allowance = dict(model_requests=12, reported_tokens=650000, elapsed_seconds=1200)
        return recovery.authorize(self.directory, '修复完就继续之前的例子跑', self.allowance)

    def test_preserves_counters_generations_original_files_and_stop_history(self):
        record = self.prepare()
        before = {name: digest(self.directory / name) for name in ('spec.json', 'release.json', 'agents/assembly/api_ledger.json')}
        controller = recovery.activate(self.directory)
        active = recovery.activation(self.directory)
        self.assertEqual(active['effective_limits']['reported_tokens'], 8650001)
        self.assertEqual(active['effective_limits']['model_requests'], 13)
        for key in ('mm_attempts', 'trellis_attempts'):
            self.assertEqual(active['effective_limits'][key], record['base']['limits'][key])
        self.assertIsNone(check(controller.state))
        self.assertEqual(controller.state.data['events'][-1]['previous_stop']['status'], 'paused_resource_budget')
        self.assertEqual(before, {name: digest(self.directory / name) for name in before})
        self.assertNotIn('resource_budget_stop', controller.state.data)
        self.assertEqual(controller.state.data['current'], read(recovery.record_directory(self.directory) / 'state_before.json')['current'])
        with self.assertRaises(ValueError):
            recovery.activate(self.directory)

    def test_waiting_time_does_not_consume_active_allowance(self):
        record = self.prepare()
        baseline = dict(model_requests=9, reported_tokens=100)
        for activated in (15000, 90000):
            limits = recovery.limits_for(record, baseline, activated, 1000)
            self.assertEqual(limits['elapsed_seconds'] - (activated - 1000), 1200)
            self.assertEqual(limits['model_requests'], 21)

    def test_allowance_is_bounded_and_cannot_add_generation(self):
        for allowance in ({}, dict(model_requests=1, reported_tokens=1, elapsed_seconds=0),
                dict(model_requests=121, reported_tokens=1, elapsed_seconds=1),
                dict(model_requests=True, reported_tokens=1, elapsed_seconds=1),
                dict(model_requests=1, reported_tokens=1, elapsed_seconds=1, mm_attempts=1)):
            with self.assertRaises(ValueError):
                recovery.validate_allowance(allowance)

    def test_changed_source_state_cannot_be_activated(self):
        self.prepare()
        state = read(self.directory / 'state.json')
        state['directive'] = 'state changed while waiting'
        save(self.directory / 'state.json', state)
        with self.assertRaisesRegex(ValueError, 'source state changed'):
            recovery.activate(self.directory)

    def test_changed_activation_cannot_expand_limits(self):
        self.prepare()
        recovery.activate(self.directory)
        path = recovery.record_directory(self.directory) / 'activation.json'
        active = read(path)
        active['effective_limits']['trellis_attempts'] += 1
        save(path, active)
        with self.assertRaises(ValueError):
            recovery.activation(self.directory)

    def test_started_transaction_and_completed_run_are_not_replayed(self):
        self.prepare_legacy()
        self.state.data.update(status='paused_needs_evidence')
        self.state.data['transactions'][0]['status'] = 'started'
        with self.assertRaisesRegex(ValueError, 'uncertain'):
            recovery.eligible(self.state)
        self.state.data['transactions'][0]['status'] = 'completed'
        self.state.data['status'] = 'complete'
        with self.assertRaises(ValueError):
            recovery.eligible(self.state)

    def test_only_failed_predispatch_external_request_can_resume(self):
        self.prepare_legacy()
        self.state.data.update(status='paused_external_service')
        self.state.data['transactions'].append(dict(status='failed', role='mm'))
        path = self.directory / 'agents/mm/api_ledger.json'
        save(path, [dict(status='failed', http_status=520, tool_executed=False)])
        recovery.eligible(self.state)
        save(path, [dict(status='failed', http_status=520, tool_executed=True)])
        with self.assertRaises(ValueError):
            recovery.eligible(self.state)
        save(path, [dict(status='failed', http_status=401, tool_executed=False)])
        with self.assertRaises(ValueError):
            recovery.eligible(self.state)

    def test_only_proven_failed_metadata_transaction_can_be_reconciled(self):
        self.prepare_legacy()
        self.state.data.update(status='paused_needs_evidence')
        arguments = dict(advice='Deferred checks failed at their contract check.', deferred_validation={'token': 'bound'})
        failure = dict(status='rejected_by_controller', reason='Approved repair region or execution contract changed', error_type='ValueError')
        self.state.data['transactions'] += [dict(id=1, role='assembly', action='return_advice', arguments=arguments, status='started'),
            dict(id=2, role='global', action='pause_task', status='completed')]
        self.state.data['histories']['assembly'].append(dict(action='return_advice', arguments=arguments, result=failure))
        self.assertEqual(recovery.failed_metadata_transactions(self.state)[0]['transaction_id'], 1)
        recovery.eligible(self.state)
        self.state.data['transactions'][-2]['action'] = 'execute_stage'
        with self.assertRaises(ValueError):
            recovery.eligible(self.state)

    def test_actual_diagnostic_worker_retains_permissions_and_uses_bound_wrapper(self):
        self.prepare()
        controller = recovery.activate(self.directory)
        result = controller.execute('assembly', 'diagnose', dict(reason='Inspect current complete B without changing geometry.',
            code='import json\nfrom pathlib import Path\njson.dump({"B_present":Path("/input/inputs/B_full.ply").exists()},open("/work/diagnosis.json","w"))\n'))
        diagnostic = controller.state.data['diagnostics'][-1]
        self.assertEqual(diagnostic['status'], 'completed', result)
        self.assertTrue(diagnostic['findings']['B_present'])
        job = read(self.directory / 'diagnostics' / diagnostic['id'] / 'diagnostic_job.json')
        self.assertEqual(job[recovery.POLICY], recovery.binding())
        self.assertEqual(job['bounded_resume_delegate'], 'legacy_runtime_worker_v1.py')
        self.assertEqual(job['bounded_resume_activation_sha256'], digest(recovery.record_directory(self.directory) / 'activation.json'))

    def test_worker_rejects_wrong_activation_before_dispatch(self):
        self.prepare()
        recovery.activate(self.directory)
        with self.assertRaisesRegex(ValueError, 'worker binding'):
            worker.run(dict(run_directory=str(self.directory), **{recovery.POLICY: recovery.binding()},
                bounded_resume_delegate='legacy_runtime_worker_v1.py', bounded_resume_activation_sha256='stale'))

    def test_actual_assembly_still_requires_independent_inspection_and_global_review(self):
        self.prepare()
        self.controller = recovery.activate(self.directory)
        self.state, self.backend = self.controller.state, self.controller.backend
        self.register()
        self.assertTrue(self.assembly()['hard_pass'])
        current = self.state.latest('assembly')
        job = read(self.directory / 'attempts' / current['id'] / 'worker_job.json')
        self.assertEqual(job[recovery.POLICY], recovery.binding())
        self.assertEqual(current['status'], 'awaiting_review')
        self.assertNotEqual(self.state.data['status'], 'complete')
        self.assertEqual(self.review_assembly()['status'], 'accepted')
        self.controller.execute('global', 'approve_handoff', dict(accepted=True,
            reason='Synthetic contact and alignment independently verified.', version_choice='prefer_current',
            acceptance_review=self.acceptance_review()))
        self.assertEqual(self.state.data['status'], 'complete')


class ContractTests(unittest.TestCase):
    setUp = deferred_fixture.RecoveryTests.setUp
    payload = deferred_fixture.RecoveryTests.payload

    def controller(self):
        self.state.spec[repair_tools.POLICY] = repair_tools.policy_binding()
        self.region['failure_refs'] = [{'evidence_id': 'diagnostic_current', 'binding': 'original'}]
        self.region['approved_contract_hash'] = object_hash([
            repair_tools.BASE_CONTRACT_HASH(self.region), self.region['failure_refs']])

        class Tail:
            def execute(self, role, action, args):
                return dict(status='advice_returned', advice=args['advice'])

        class Controller(recovery.ContinuationMixin, stability.StabilityMixin, repair_tools.RepairToolsMixin, Tail):
            pass

        controller = Controller.__new__(Controller)
        controller.state = self.state
        patched = patch.object(recovery, 'verify_binding', return_value={})
        patched.start()
        self.addCleanup(patched.stop)
        return controller

    def test_resolves_in_original_reference_scope_not_by_rewriting_hash(self):
        controller = self.controller()
        with self.assertRaisesRegex(ValueError, 'execution contract changed'):
            deferred.resolve(self.state, self.payload())
        original_region = copy.deepcopy(self.region)
        result = controller.execute('assembly', 'return_advice', dict(advice='Current static checks support resolution.',
            evidence_ids=['repair_000', 'assembly_003'], deferred_validation=self.payload()))
        self.assertTrue(result['deferred_validation']['eligible'])
        self.assertTrue(result['deferred_validation']['global_approval_required'])
        self.assertEqual(self.region, original_region)
        self.assertEqual(self.state.data['status'], 'active')
        self.assertEqual(self.state.data['versions'][0]['eligible'], False)
        self.assertFalse(result['deferred_validation']['new_geometric_evidence'])

    def test_real_failure_reference_changes_still_rejected(self):
        controller = self.controller()
        transaction = dict(id=7, status='started')
        self.state.data['transactions'] = [transaction]
        self.region['failure_refs'][0]['binding'] = 'actually_changed'
        with self.assertRaisesRegex(ValueError, 'execution contract changed'):
            controller.execute('assembly', 'return_advice', dict(advice='Invalid changed binding.',
                evidence_ids=['repair_000', 'assembly_003'], deferred_validation=self.payload()))
        self.assertEqual(len(self.state.data['versions']), 1)
        self.assertIs(self.state.data['transactions'][0], transaction)


    def test_wrong_role_cannot_resolve(self):
        controller = self.controller()
        with self.assertRaises(PermissionError):
            controller.execute('global', 'return_advice', dict(advice='Wrong role.', deferred_validation=self.payload()))

    def test_non_deferred_actions_do_not_change_contract_scope(self):
        controller = self.controller()
        original = deferred.collaboration.contract_hash
        controller.execute('assembly', 'return_advice', dict(advice='No resolution requested.'))
        self.assertIs(deferred.collaboration.contract_hash, original)
        self.assertEqual(len(self.state.data['versions']), 1)


class TransportTests(unittest.TestCase):
    setUp = transport_fixture.TransportTests.setUp
    transport = transport_fixture.TransportTests.transport

    def test_520_retries_are_predispatch_and_bounded_without_changing_frozen_defaults(self):
        original = recovery.transport.RETRY_STATUSES
        transport = self.transport([transport_fixture.Response(520), transport_fixture.Response()])
        with recovery.decision_scope():
            self.assertEqual(transport.request([], [])['status'], 'completed')
        self.assertEqual(len(transport.calls), 2)
        self.assertFalse(transport.calls[0]['tool_executed'])
        self.assertEqual(recovery.transport.RETRY_STATUSES, original)
        transport = self.transport([transport_fixture.Response(520)] * 4)
        with recovery.decision_scope(), self.assertRaises(recovery.transport.RequestUnavailable):
            transport.request([], [])
        self.assertEqual(len(transport.calls), 6)
        self.assertTrue(transport.calls[-1]['retry_exhausted'])

    def test_auth_failure_still_has_no_retry(self):
        transport = self.transport([transport_fixture.Response(401)])
        with recovery.decision_scope(), self.assertRaises(recovery.transport.RequestUnavailable):
            transport.request([], [])
        self.assertEqual(len(transport.calls), 1)

    def test_only_deferred_action_cache_gets_new_execution_policy_identity(self):
        import runtime
        changed = ['v11_engaged_slab_validation', 'assembly', 'evidence', 'return_advice', {'deferred_validation': {}}]
        ordinary = ['v11_engaged_slab_validation', 'assembly', 'evidence', 'execute_stage', {'stage': 'assembly'}]
        original_changed, original_ordinary = runtime.object_hash(changed), runtime.object_hash(ordinary)
        with recovery.decision_scope():
            self.assertNotEqual(runtime.object_hash(changed), original_changed)
            self.assertEqual(runtime.object_hash(ordinary), original_ordinary)
        self.assertEqual(runtime.object_hash(changed), original_changed)

if __name__ == '__main__':
    unittest.main()
