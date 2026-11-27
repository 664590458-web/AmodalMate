import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

import assembly_fit_review_v1 as policy
import collaboration
from common import HERE, ROLES, digest, manifest, object_hash, read, save, verify
from regions import change_check
import run_fit_review_v1 as entry
import stage_workflow_v1 as workflow
from state import State
import test_geometry_consistency_v1 as fixtures
from workflow_efficiency_v1 import unpack


def proposal():
    return dict(problem='The generated channel does not accommodate B.',
        cause='A/B measurements support transverse resizing.',
        change='Adapt the cross-section to the complete B interface.',
        preserve=['Retain the recognizable sleeve body and its opening.'],
        expected_benefit='Allow the selected interfaces to fit.',
        risks='The exterior proportions will also change.',
        validation=['Review the actual body, walls and opening.'],
        exit_condition='Revise if the body is visibly broken or blocked.',
        execution=dict(operation='novel', code='import numpy as np\nprint(np.__version__)', reuse_diagnostics=[]))


class FitReviewTests(unittest.TestCase):
    def setUp(self):
        fixtures.PolicyTests.setUp(self)
        self.state.spec.update(v1_collaboration=True, structure_protection_v1=True)
        self.state.data['spec_hash'] = object_hash(self.state.spec)
        save(self.directory / 'spec.json', self.state.spec)
        self.state.commit()

    def enable(self):
        policy.initialize_fit_review(lambda: self.directory)
        self.controller = policy.Controller(self.directory)
        self.state = self.controller.state

    def test_new_run_disables_actual_budget_gate_without_changing_numeric_limits(self):
        numerical = copy.deepcopy(self.state.spec['numerical'])
        self.enable()
        self.assertIs(self.state.spec['structure_protection_v1'], False)
        self.assertEqual(self.state.spec[policy.POLICY], policy.policy_binding())
        self.assertEqual(self.state.spec['numerical'], numerical)
        self.assertEqual(self.state.data['attempts'], [])
        self.assertEqual(self.state.data['spec_hash'], object_hash(self.state.spec))
        release = read(self.directory / 'release.json')
        for filename, checksum in release['files'].items():
            self.assertEqual(digest(filename), checksum)
        self.assertIn(str(HERE / 'assembly_fit_review_v1.py'), release['files'])

    def test_plan_accepts_no_budget_and_rejects_old_contract_fields(self):
        with self.assertRaises(ValueError):
            collaboration.plan(self.state, proposal())
        self.enable()
        accepted = collaboration.plan(self.state, proposal())
        self.assertNotIn('structure_contract', accepted)
        old = proposal()
        old['structure_contract'] = dict(limits={})
        with self.assertRaises(ValueError):
            collaboration.plan(self.state, old)

    def test_existing_approval_needs_no_material_preflight(self):
        self.enable()
        plan = collaboration.plan(self.state, proposal())
        region = dict(repair_plan=plan, status='awaiting_global_review', coordinate_frame='A_native_mm',
            model_hash='current-model', volumes=[], evidence_ids=['current-evidence'])
        collaboration.approve_plan(self.state, region, True,
            dict(cause_supported=True, preservation_addressed=True, verification_executable=True))
        self.assertIn('approved_contract_hash', region)
        self.assertNotIn('structure_contract_locks', self.state.data)
        with self.assertRaises(ValueError):
            collaboration.approve_plan(self.state, region, True,
                dict(cause_supported=True, preservation_addressed=False, verification_executable=True))

    def test_qualitative_repair_review_works_without_structure_measurements(self):
        self.enable()
        plan = collaboration.plan(self.state, proposal())
        self.state.data['regions'].append(dict(region_id='region', repair_plan=plan, status='awaiting_global_review'))
        attempt = dict(region_id='region', receipt={})
        assessment = dict(plan_id=plan['plan_id'], checks={plan['validation'][0]: 'pass'},
            preservation='preserved', reason='Actual before/after views retain the sleeve and open channel.')
        result = collaboration.repair_review(self.state, attempt, assessment)
        self.assertEqual(result['preservation'], 'preserved')
        self.assertTrue(result['agent_assessment_not_numeric_certification'])
        assessment['preservation'] = 'degraded'
        self.assertEqual(collaboration.repair_review(self.state, attempt, assessment)['preservation'], 'degraded')

    def test_only_downstream_roles_receive_adaptation_guidance(self):
        self.enable()
        baseline = workflow.Controller(self.directory)
        for role in ROLES:
            with self.subTest(role=role):
                expected = baseline.snapshot(role)
                actual = self.controller.snapshot(role)
                self.assertEqual(actual[1:], expected[1:])
                if role in ('assembly', 'global'):
                    self.assertEqual(actual[0]['content'], expected[0]['content'] + '\n' + policy.INSTRUCTIONS)
                    body = unpack(json.loads(actual[1]['content'][0]['text']))
                    self.assertFalse(body['structure_protection_v1'])
                    self.assertNotIn('structure_contract', body)
                else:
                    self.assertEqual(actual, expected)

    def test_started_or_historical_runs_are_not_upgraded(self):
        self.state.data['transactions'].append(dict(id=0, status='completed'))
        self.state.commit()
        before = manifest(self.directory)
        with self.assertRaises(ValueError):
            self.enable()
        verify(self.directory, before)
        with self.assertRaises(ValueError):
            policy.Controller(self.directory)
        verify(self.directory, before)

    def test_prior_workflow_stays_budget_enabled(self):
        workflow.initialize_workflow(lambda: self.directory)
        before = manifest(self.directory)
        self.assertTrue(workflow.Controller(self.directory).state.spec['structure_protection_v1'])
        with self.assertRaises(ValueError):
            self.enable()
        verify(self.directory, before)

    def test_second_initialization_and_binding_drift_are_rejected(self):
        self.enable()
        before = manifest(self.directory)
        with self.assertRaises(ValueError):
            self.enable()
        verify(self.directory, before)
        with patch.object(policy, 'INSTRUCTIONS', policy.INSTRUCTIONS + ' drift'):
            with self.assertRaises(ValueError):
                policy.Controller(self.directory)
            with self.assertRaises(ValueError):
                self.controller.snapshot('assembly')

    def test_reenabling_budget_gate_cannot_silently_change_mode(self):
        self.enable()
        self.state.spec['structure_protection_v1'] = True
        with self.assertRaises(ValueError):
            self.controller.snapshot('global')

    def test_executor_and_final_acceptance_are_not_overridden(self):
        self.assertIs(policy.Controller.execute, workflow.Controller.execute)
        self.assertIs(policy.Controller.live, workflow.Controller.live)

    def test_cuboid_proportion_change_is_not_a_region_failure(self):
        original = trimesh.creation.box(extents=[2., 4., 2.])
        changed = original.copy()
        changed.vertices = np.asarray(changed.vertices) * [1.2, 1., 1.5]
        region = dict(status='approved', model_hash='model', region_id='region', coordinate_frame='A_native_mm',
            volumes=[dict(type='box', bounds_mm=[[-2., -3., -2.], [2., 3., 2.]])])
        result = change_check(original, changed, region, 'model')
        self.assertTrue(result['passed'])
        self.assertGreater(result['changed_fraction'], .05)
        self.assertFalse(result['legacy_5_percent_enforced'])
        region['volumes'][0]['bounds_mm'] = [[-.1, -.1, -.1], [.1, .1, .1]]
        self.assertFalse(change_check(original, changed, region, 'model')['passed'])

    def test_new_cli_uses_new_initializer_for_both_input_types(self):
        with patch.object(entry, 'initialize_fit_review') as initialize:
            entry.main(['init', '--case', 'ball'])
            initialize.assert_called_once_with(entry.initialize, 'ball', 'v1')
        with patch.object(entry, 'initialize_fit_review') as initialize:
            entry.main(['init-new', '--preview', '/tmp/readonly-preview', '--run-name', 'fit_example_v1'])
            initialize.assert_called_once_with(entry.initialize_approved, Path('/tmp/readonly-preview'), None, 'fit_example_v1')

    def test_status_uses_workflow_scheduler_and_does_not_run_models(self):
        for operation in ('status', 'run'):
            with self.subTest(operation=operation), patch.object(entry, 'read', return_value={policy.POLICY: {}}), \
                    patch.object(entry, 'WorkflowState') as state_type, patch.object(entry, 'Controller') as controller, \
                    patch('builtins.print'):
                entry.main([operation, '--case', 'ball'])
                state_type.assert_called_once()
                controller.assert_not_called()

    def test_legacy_status_uses_historical_state_without_upgrade(self):
        with patch.object(entry, 'read', return_value={}), patch.object(entry, 'HistoricalState') as historical, \
                patch.object(entry, 'Controller') as controller, patch('builtins.print'):
            entry.main(['status', '--case', 'ball'])
            historical.assert_called_once()
            controller.assert_not_called()


if __name__ == '__main__':
    unittest.main()
