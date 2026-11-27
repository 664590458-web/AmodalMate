import copy
import unittest
from unittest.mock import patch

from common import HERE, ROLES, digest, object_hash, read, save, verify
import completion_uncertainty_v1 as policy
import request_content_schema_v1 as schema
import run_completion_uncertainty_v1 as entry
import test_geometry_consistency_v1 as fixtures


class UncertaintyPolicyTests(unittest.TestCase):
    def setUp(self):
        fixtures.PolicyTests.setUp(self)
        self.state.spec.update(v1_collaboration=True,
            resource_limits=dict(model_requests=120, reported_tokens=4000000, elapsed_seconds=10800,
                                 mm_attempts=2, trellis_attempts=2))
        self.state.data['spec_hash'] = object_hash(self.state.spec)
        save(self.directory / 'spec.json', self.state.spec)
        self.state.commit()

    def enable(self):
        policy.initialize_uncertainty(lambda: self.directory)
        self.controller = policy.Controller(self.directory)
        self.state = self.controller.state

    def produced(self, hard_pass=True):
        attempt = self.state.begin('mm', 'mm', 'default')
        self.state.produced(attempt, dict(hard_pass=hard_pass, checks={'visible_RGB_unchanged': hard_pass}), {})
        return attempt

    def review(self, attempt, body=True, intent=True):
        return self.state.review('mm', 'mm', attempt['artifact_hash'],
            dict(body_consistency=body, target_intent=intent),
            'The body is coherent. Occluded fixture detail remains unknown, not proven absent.', [])

    def test_initialization_preserves_limits_and_freezes_new_policy(self):
        before = copy.deepcopy(self.state.spec)
        self.enable()
        self.assertEqual(self.state.spec[policy.POLICY], policy.policy_binding())
        self.assertEqual(self.state.spec['numerical'], before['numerical'])
        self.assertEqual(self.state.spec['resource_limits'], before['resource_limits'])
        self.assertEqual(self.state.spec['generation_authorized'], before['generation_authorized'])
        self.assertEqual(self.state.spec[schema.POLICY], schema.policy_binding())
        self.assertFalse(self.state.spec['structure_protection_v1'])
        self.assertEqual(self.state.data['spec_hash'], object_hash(self.state.spec))
        release = read(self.directory / 'release.json')
        for name in policy.FILES:
            self.assertEqual(release['files'][str(HERE / name)], digest(HERE / name))

    def test_all_roles_receive_semantics_without_added_evidence_or_permissions(self):
        self.enable()
        for role in ROLES:
            with self.subTest(role=role):
                original = schema.Controller(self.directory).snapshot(role)
                actual = self.controller.snapshot(role)
                self.assertEqual(actual[0]['content'], original[0]['content'] + '\n' + policy.INSTRUCTIONS)
                self.assertEqual(actual[1:], original[1:])
        self.assertIn('UNKNOWN, not proven absent', policy.INSTRUCTIONS)
        self.assertIn('not a cleanup target or deletion permission', policy.INSTRUCTIONS)
        self.assertIn('model-authored prompt', policy.INSTRUCTIONS)
        self.assertIn('task_card.uncertain', policy.INSTRUCTIONS)

    def test_snapshot_does_not_mutate_parent_payload(self):
        self.enable()
        original = [dict(role='system', content='original'),
                    dict(role='user', content=[dict(type='input_text', text='current facts')])]
        before = copy.deepcopy(original)
        with patch.object(schema.Controller, 'snapshot', return_value=original):
            self.controller.snapshot('mm')
        self.assertEqual(original, before)

    def test_missing_binding_cannot_upgrade_an_old_run(self):
        schema.initialize_schema(lambda: self.directory)
        before = {name: digest(self.directory / name) for name in ('spec.json', 'state.json', 'release.json')}
        with self.assertRaisesRegex(ValueError, 'explicitly frozen'):
            policy.Controller(self.directory)
        verify(self.directory, before)
        schema.Controller(self.directory)

    def test_started_or_paused_runs_cannot_be_reinitialized(self):
        self.state.data['transactions'].append(dict(id=0, status='completed'))
        self.state.commit()
        before = {name: digest(self.directory / name) for name in ('spec.json', 'state.json', 'release.json')}
        with self.assertRaisesRegex(ValueError, 'Initialization-only'):
            self.enable()
        verify(self.directory, before)
        self.state.data['transactions'] = []
        self.state.data['status'] = 'paused_resource_budget'
        self.state.commit()
        with self.assertRaisesRegex(ValueError, 'Initialization-only'):
            self.enable()

    def test_second_initialization_and_policy_drift_are_rejected(self):
        self.enable()
        before = digest(self.directory / 'spec.json')
        with self.assertRaisesRegex(ValueError, 'Initialization-only'):
            self.enable()
        self.assertEqual(digest(self.directory / 'spec.json'), before)
        with patch.object(policy, 'INSTRUCTIONS', policy.INSTRUCTIONS + ' changed'):
            with self.assertRaisesRegex(ValueError, 'policy changed'):
                self.controller.snapshot('global')
            with self.assertRaisesRegex(ValueError, 'explicitly frozen'):
                policy.Controller(self.directory)

    def test_uncertainty_can_accompany_agent_acceptance_and_normal_handoff(self):
        self.enable()
        attempt = self.produced()
        self.assertEqual(self.review(attempt)['status'], 'accepted')
        self.assertEqual(self.state.data['pending']['kind'], 'handoff')
        self.assertNotIn('mm', self.state.data['handoffs'])
        self.state.approve_handoff('global', True, 'Proceed; hidden detail remains unknown.')
        self.assertEqual(self.state.next_stage(), 'trellis')
        self.assertEqual(self.state.data['handoffs']['mm'], attempt['artifact_hash'])
        self.assertIn('unknown', attempt['review']['reason'])

    def test_numerical_failure_is_not_overridden_by_positive_visual_review(self):
        self.enable()
        attempt = self.produced(hard_pass=False)
        self.assertEqual(self.review(attempt)['status'], 'rejected')
        self.assertIsNone(self.state.data['pending'])
        self.assertFalse(attempt['review']['numerical_override'])

    def test_negative_visual_review_is_not_automatically_rewritten(self):
        self.enable()
        attempt = self.produced()
        self.assertEqual(self.review(attempt, body=False)['status'], 'rejected')
        self.assertFalse(attempt['review']['verdicts']['body_consistency'])
        self.assertIsNone(self.state.data['pending'])

    def test_invalid_review_token_and_role_still_fail(self):
        self.enable()
        attempt = self.produced()
        with self.assertRaisesRegex(ValueError, 'token'):
            self.state.review('mm', 'mm', 'stale-token',
                dict(body_consistency=True, target_intent=True), 'Unknown detail.', [])
        with self.assertRaises(PermissionError):
            self.state.review('assembly', 'mm', attempt['artifact_hash'],
                dict(body_consistency=True, target_intent=True), 'Unknown detail.', [])

    def test_execute_and_live_are_inherited_without_acceptance_or_edit_overrides(self):
        self.assertIs(policy.Controller.execute, schema.Controller.execute)
        self.assertIs(policy.Controller.live, schema.Controller.live)
        self.assertFalse(policy.policy_binding()['unknown_detail_authorizes_deletion'])
        self.assertFalse(policy.policy_binding()['automatic_acceptance'])

    def test_cli_initializes_new_policy_and_restores_original_bindings(self):
        previous = entry.original_entry.Controller, entry.original_entry.initialize_fit_review
        with patch.object(entry, 'initialize_uncertainty') as initialize:
            entry.main(['init-new', '--preview', str(self.directory), '--gpu', '3', '--run-name', 'fixture_v1'])
            initialize.assert_called_once_with(entry.original_entry.initialize_approved,
                                               self.directory, '3', 'fixture_v1')
        self.assertEqual((entry.original_entry.Controller, entry.original_entry.initialize_fit_review), previous)


class ForegroundEntryTests(unittest.TestCase):
    def test_foreground_entry_uses_policy_and_restores_module_bindings(self):
        from ops import confirmed_uncertainty_v1 as foreground_entry
        original = foreground_entry.confirmed
        previous = original.initialize_schema, original.LiveController, original.prepare
        previous_fit = original.confirmed.confirmed.initialize_fit_review

        def check_bindings():
            self.assertIs(original.initialize_schema, policy.initialize_uncertainty)
            self.assertIs(original.LiveController, foreground_entry.LiveController)
            self.assertIn(policy.Controller, original.LiveController.__mro__)

        with patch.object(original, 'main', side_effect=check_bindings):
            foreground_entry.main()
        self.assertEqual((original.initialize_schema, original.LiveController, original.prepare), previous)
        self.assertIs(original.confirmed.confirmed.initialize_fit_review, previous_fit)


if __name__ == '__main__':
    unittest.main()
