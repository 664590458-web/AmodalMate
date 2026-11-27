import copy
import unittest
from unittest.mock import patch

from common import HERE, ROLES, digest, object_hash, read, save, verify
import acceptance_reuse_v1 as reuse
import completion_uncertainty_v1 as uncertainty
import key_delivery_v1 as delivery
import trellis_shape_review_v1 as policy
import run_trellis_shape_review_v1 as entry
import test_geometry_consistency_v1 as fixtures
import test_authored_acceptance_v1 as acceptance_fixtures
import test_stage_workflow_v1 as workflow_fixtures


class ShapeReviewTests(unittest.TestCase):
    def setUp(self):
        fixtures.PolicyTests.setUp(self)
        self.state.spec.update(v1_collaboration=True,
            resource_limits=dict(model_requests=120, reported_tokens=4000000, elapsed_seconds=10800,
                                 mm_attempts=2, trellis_attempts=2))
        self.state.data['spec_hash'] = object_hash(self.state.spec)
        save(self.directory / 'spec.json', self.state.spec)
        self.state.commit()

    def enable(self, **kwargs):
        policy.initialize_shape_review(lambda: self.directory, **kwargs)
        self.controller = policy.Controller(self.directory)
        self.state = self.controller.state

    def produce_trellis(self, hard_pass=True):
        attempt = self.state.begin('mm', 'mm', 'default')
        self.state.produced(attempt, dict(hard_pass=True), {})
        self.state.review('mm', 'mm', attempt['artifact_hash'],
            dict(body_consistency=True, target_intent=True), 'Supported MM body.', [])
        self.state.approve_handoff('global', True, 'MM checked.')
        attempt = self.state.begin('trellis', 'trellis', 'default')
        self.state.produced(attempt, dict(hard_pass=hard_pass), {})
        return attempt

    def review(self, attempt, body=True, reason='Main walls and opening agree; small roughness is acceptable.'):
        return self.state.review('trellis', 'trellis', attempt['artifact_hash'],
            dict(body_consistency=body, target_intent=True), reason, [] if body else ['main_shape_mismatch'])

    def test_initialization_preserves_limits_and_freezes_inherited_features(self):
        before = copy.deepcopy(self.state.spec)
        self.enable()
        for key in ('numerical', 'resource_limits', 'generation_authorized'):
            self.assertEqual(self.state.spec[key], before[key])
        self.assertEqual(self.state.spec[policy.POLICY], policy.policy_binding())
        self.assertEqual(self.state.spec[reuse.POLICY], reuse.policy_binding())
        self.assertEqual(self.state.spec[uncertainty.POLICY], uncertainty.policy_binding())
        self.assertFalse(self.state.spec['structure_protection_v1'])
        self.assertIsInstance(self.controller.backend, reuse.Backend)
        self.assertEqual(self.state.data['spec_hash'], object_hash(self.state.spec))
        release = read(self.directory / 'release.json')
        for name in policy.FILES:
            self.assertEqual(release['files'][str(HERE / name)], digest(HERE / name))

    def test_debug_retention_option_is_forwarded_not_leaked_to_base_initializer(self):
        self.enable(keep_debug=True)
        self.assertTrue(self.state.spec[delivery.POLICY]['keep_debug'])

    def test_only_trellis_and_global_receive_policy_without_changing_evidence(self):
        self.enable()
        for role in ROLES:
            with self.subTest(role=role):
                parent = reuse.Controller(self.directory).snapshot(role)
                actual = self.controller.snapshot(role)
                expected = copy.deepcopy(parent)
                if role in ('trellis', 'global'):
                    expected[0]['content'] += '\n' + policy.INSTRUCTIONS
                self.assertEqual(actual, expected)

    def test_snapshot_does_not_mutate_parent(self):
        self.enable()
        original = [dict(role='system', content='original'),
                    dict(role='user', content=[dict(type='input_text', text='current evidence')])]
        before = copy.deepcopy(original)
        with patch.object(reuse.Controller, 'snapshot', return_value=original):
            self.controller.snapshot('trellis')
        self.assertEqual(original, before)

    def test_missing_binding_cannot_upgrade_an_existing_run(self):
        reuse.initialize_reuse(lambda: self.directory)
        before = {name: digest(self.directory / name) for name in ('state.json', 'spec.json', 'release.json')}
        with self.assertRaisesRegex(ValueError, 'explicit new-run'):
            policy.Controller(self.directory)
        verify(self.directory, before)
        reuse.Controller(self.directory)

    def test_started_paused_and_repeated_initialization_are_rejected_without_writes(self):
        original = copy.deepcopy(self.state.data)
        for mutation in (dict(transactions=[dict(id=0)]), dict(attempts=[dict(id='trellis_000')]),
                         dict(status='paused_needs_evidence')):
            with self.subTest(mutation=mutation):
                self.state.data = dict(copy.deepcopy(original), **mutation)
                self.state.commit()
                before = {name: digest(self.directory / name) for name in ('state.json', 'spec.json', 'release.json')}
                with self.assertRaisesRegex(ValueError, 'Initialization-only'):
                    self.enable()
                verify(self.directory, before)
        self.state.data = original
        self.state.commit()
        self.enable()
        before = {name: digest(self.directory / name) for name in ('state.json', 'spec.json', 'release.json')}
        with self.assertRaisesRegex(ValueError, 'Initialization-only'):
            self.enable()
        verify(self.directory, before)

    def test_policy_drift_is_rejected(self):
        self.enable()
        with patch.object(policy, 'INSTRUCTIONS', policy.INSTRUCTIONS + 'changed'):
            with self.assertRaisesRegex(ValueError, 'policy changed'):
                self.controller.snapshot('global')
            with self.assertRaisesRegex(ValueError, 'explicit new-run'):
                policy.Controller(self.directory)

    def test_major_mismatch_rejection_blocks_downstream_and_keeps_targeted_rework(self):
        self.enable()
        attempt = self.produce_trellis()
        reason = 'Observed straight walls and MM box contrast with strong taper in multiple mesh views.'
        self.assertEqual(self.review(attempt, False, reason)['status'], 'rejected')
        self.assertEqual(self.state.next_stage(), 'trellis')
        with self.assertRaises(PermissionError):
            self.state.begin('trellis', 'cleanup', 'default')
        with self.assertRaisesRegex(ValueError, 'Rework needs'):
            self.state.begin('trellis', 'trellis', 'default')
        retry = self.state.begin('trellis', 'trellis', 'default', dict(cause=reason,
            change='Use a supported targeted generation proposal.',
            expected_check='Compare main wall directions and opening with MM and the previous candidate.',
            evidence_ids=[attempt['id']]))
        self.assertEqual(attempt['status'], 'rejected')
        self.assertEqual(retry['status'], 'running')
        self.assertEqual(attempt['review']['reason'], reason)
        self.state.produced(retry, dict(hard_pass=True), {})
        self.assertEqual(retry['status'], 'awaiting_review')

    def test_small_discrepancy_and_unknown_details_can_pass_without_new_review_fields(self):
        self.enable()
        attempt = self.produce_trellis()
        self.assertEqual(self.review(attempt, reason='Main shape agrees; rounded edges are minor and hidden seam remains unknown.')['status'], 'accepted')
        self.assertEqual(self.state.next_stage(), 'cleanup')

    def test_shape_opinion_cannot_override_failed_hard_checks(self):
        self.enable()
        attempt = self.produce_trellis(hard_pass=False)
        self.assertEqual(self.review(attempt)['status'], 'rejected')

    def produce_solid(self):
        self.review(self.produce_trellis())
        for stage, rubric in (('cleanup', 'preservation'), ('scale', 'correspondence')):
            attempt = self.state.begin('trellis', stage, 'default')
            self.state.produced(attempt, dict(hard_pass=True), {})
            self.state.review('trellis', stage, attempt['artifact_hash'], {rubric: True}, 'Checked.', [])
        attempt = self.state.begin('trellis', 'solid', 'default')
        self.state.produced(attempt, dict(hard_pass=True), {})
        return attempt

    def test_processing_shape_failure_stops_solid_handoff(self):
        self.enable()
        attempt = self.produce_solid()
        result = self.state.review('trellis', 'solid', attempt['artifact_hash'],
            dict(material_structure=False), 'Solid processing closed the supported recess.', ['main_shape_mismatch'])
        self.assertEqual(result['status'], 'rejected')
        self.assertIsNone(self.state.data['pending'])
        self.assertEqual(self.state.next_stage(), 'solid')

    def test_global_can_return_weak_shape_review_without_new_approval_action(self):
        self.enable()
        attempt = self.produce_solid()
        self.state.review('trellis', 'solid', attempt['artifact_hash'],
            dict(material_structure=True), 'Still a housing; leave taper to downstream.', [])
        self.assertEqual(self.state.data['pending']['kind'], 'handoff')
        self.state.approve_handoff('global', False, 'Main-shape discrepancy remains unresolved.')
        self.state.rollback('global', 'trellis', 'Review deferred strong taper.',
            'Compare wall directions against MM and resolve the supported mismatch.')
        self.assertEqual(self.state.next_stage(), 'trellis')
        self.assertNotIn('trellis', self.state.data['handoffs'])
        self.assertEqual(attempt['review']['reason'], 'Still a housing; leave taper to downstream.')

    def test_existing_tokens_roles_and_execution_are_unchanged(self):
        self.enable()
        attempt = self.produce_trellis()
        with self.assertRaisesRegex(ValueError, 'token'):
            self.state.review('trellis', 'trellis', 'stale', dict(body_consistency=True, target_intent=True), 'shape', [])
        with self.assertRaises(PermissionError):
            self.state.review('assembly', 'trellis', attempt['artifact_hash'],
                dict(body_consistency=True, target_intent=True), 'shape', [])
        self.assertIs(policy.Controller.execute, reuse.Controller.execute)
        self.assertIs(policy.Controller.live, reuse.Controller.live)

    def test_policy_covers_perspective_tolerance_unknowns_and_existing_retry_limits(self):
        for text in ('camera/orientation differences', 'body_consistency=false', 'material_structure',
                     'Hidden/back-side details remain UNKNOWN', 'modest proportion differences',
                     'B-guided dimensional/interface adaptation remains allowed', 'No identical or seed-only reroll',
                     'newer is not automatically better', 'No additional approval round',
                     'qualitative agent judgment, not automatic shape certification'):
            self.assertIn(text, policy.INSTRUCTIONS)

    def test_entry_restores_parent_bindings_even_on_failure(self):
        previous = entry.original.LiveController, entry.original.initialize_delivery
        def main(argv):
            self.assertIs(entry.original.LiveController, entry.LiveController)
            self.assertIs(entry.original.initialize_delivery, policy.initialize_shape_review)
            raise RuntimeError('fixture failure')
        with patch.object(entry.original, 'main', side_effect=main):
            with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
                entry.main(['init'])
        self.assertEqual((entry.original.LiveController, entry.original.initialize_delivery), previous)

    def test_confirmed_entry_installs_and_restores_shape_review(self):
        from ops import confirmed_trellis_shape_review_v1 as confirmed
        previous = confirmed.original.LiveController, confirmed.original.initialize_delivery, confirmed.original.POLICY
        self.assertTrue(issubclass(confirmed.LiveController, policy.Controller))
        def main():
            self.assertIs(confirmed.original.initialize_delivery, policy.initialize_shape_review)
            self.assertIs(confirmed.original.LiveController, confirmed.LiveController)
            self.assertEqual(confirmed.original.POLICY, policy.POLICY)
            return 'fixture'
        with patch.object(confirmed.original, 'main', side_effect=main):
            self.assertEqual(confirmed.main(), 'fixture')
        self.assertEqual((confirmed.original.LiveController, confirmed.original.initialize_delivery, confirmed.original.POLICY), previous)


class PipelineCompatibilityTests(workflow_fixtures.WorkflowFixture):
    def setUp(self):
        with patch.object(acceptance_fixtures.policy, 'initialize_authored', policy.initialize_shape_review):
            acceptance_fixtures.IntegrationTests.setUp(self)
        self.controller = policy.Controller(self.directory)
        self.state, self.backend = self.controller.state, self.controller.backend

    register = acceptance_fixtures.IntegrationTests.register
    acceptance_review = acceptance_fixtures.IntegrationTests.acceptance_review

    def test_existing_cpu_assembly_acceptance_and_global_approval_still_work(self):
        acceptance_fixtures.IntegrationTests.test_full_cpu_pipeline_keeps_original_A_and_requires_global_coverage(self)
        self.assertEqual(self.state.spec[policy.POLICY], policy.policy_binding())
        self.assertIsInstance(self.backend, reuse.Backend)


if __name__ == '__main__':
    unittest.main()
