from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from common import digest, object_hash, read, save
import mm_geometry_reasoning as geometry
import mm_review_geometry_v1 as reviewed
import mm_review_efficiency_v1 as policy
import mm_review_worker_v1 as worker
import stability_mm_colors_v1 as colors
import stability_runtime_v1 as runtime
import test_stability_runtime_v1 as fixtures
import test_body_repair_guidance_v1 as body_fixtures
import test_legacy_runtime_recovery_v1 as recovery_fixtures
from test_mm_geometry_reasoning import rectangle
from test_body_repair_guidance_v1 import body


class GeometryTests(unittest.TestCase):
    def evaluate(self, proposal, values):
        with reviewed.scope(), colors.scope():
            return geometry.evaluate(proposal, values)

    def test_valid_candidate_is_only_reviewable_not_accepted(self):
        proposal, values = rectangle()
        prediction, candidate = self.evaluate(proposal, values)
        self.assertTrue(prediction['applicable'])
        self.assertTrue(prediction['strict_applicable'])
        self.assertTrue(prediction['requires_body_review'])
        self.assertFalse(prediction['automatic_acceptance'])
        self.assertFalse(prediction['hidden_shape_proven'])
        np.testing.assert_array_equal(candidate[~values[1]], values[0][~values[1]])

    def test_numeric_failures_remain_visible_without_a_veto(self):
        proposal, values = rectangle()
        proposal['primitives'][0]['vertices'][0][1] += 4
        before, _ = geometry.evaluate(proposal, values)
        prediction, _ = self.evaluate(proposal, values)
        self.assertFalse(before['applicable'])
        self.assertTrue(prediction['applicable'])
        self.assertFalse(prediction['strict_applicable'])
        self.assertEqual(prediction['checks'], before['checks'])
        self.assertEqual(prediction['material_iou'], before['material_iou'])
        self.assertIn('geometric_relations', prediction['quality_warnings'])
        self.assertFalse(geometry.evaluate(proposal, values)[0]['applicable'])

    def test_hidden_pixels_and_baseline_do_not_change_geometric_evidence(self):
        proposal, values = rectangle()
        first, candidate = self.evaluate(proposal, values)
        values[0][values[1]] = [3, 8, 17]
        values[3][:] = 0
        second, changed = self.evaluate(proposal, values)
        self.assertEqual(first, second)
        np.testing.assert_array_equal(candidate, changed)

    def test_short_nonzero_edges_are_not_degenerate(self):
        proposal, values = rectangle()
        proposal['primitives'].append(dict(id='short_edge', kind='polygon',
            color=[160, 90, 30], vertices=[[40, 45], [41, 45], [41, 55], [40, 55]]))
        with self.assertRaisesRegex(ValueError, 'Degenerate'):
            geometry.evaluate(proposal, values)
        self.assertTrue(self.evaluate(proposal, values)[0]['applicable'])

    def test_true_degenerate_unknown_color_and_unknown_fields_stay_invalid(self):
        for failure in ('zero_edge', 'zero_area', 'nan', 'color', 'threshold'):
            with self.subTest(failure=failure):
                proposal, values = rectangle()
                if failure == 'zero_edge':
                    proposal['primitives'][0]['vertices'][1] = proposal['primitives'][0]['vertices'][0]
                elif failure == 'zero_area':
                    proposal['primitives'][0]['vertices'] = [[30, 30], [40, 30], [50, 30]]
                elif failure == 'nan':
                    proposal['primitives'][0]['vertices'][0][0] = float('nan')
                elif failure == 'color':
                    proposal['primitives'][0]['color'] = [1, 2, 3]
                else:
                    proposal['threshold'] = 0
                with self.assertRaises(ValueError):
                    self.evaluate(proposal, values)

    def test_more_than_sixteen_supported_primitives_are_bounded(self):
        proposal, values = rectangle()
        base = copy.deepcopy(proposal['primitives'][0])
        for index in range(19):
            proposal['primitives'].append(dict(base, id='face_' + str(index)))
        self.assertTrue(self.evaluate(proposal, values)[0]['applicable'])
        proposal['primitives'] += [dict(base, id='extra_' + str(index)) for index in range(45)]
        with self.assertRaisesRegex(ValueError, '64'):
            self.evaluate(proposal, values)

    def test_main_body_defect_cannot_be_accepted_by_old_body_review(self):
        from body_repair_guidance_v1 import assessment
        with self.assertRaisesRegex(ValueError, 'cannot be accepted'):
            assessment(body('main_shape_defect', 'mm_geometry_prior'), 'mm', True)

    def test_rewording_is_not_a_new_proposal_identity(self):
        proposal, values = rectangle()
        changed = copy.deepcopy(proposal)
        changed['hypothesis'] += ' Different wording only.'
        changed['uncertainties'] = ['The same unobserved termination is uncertain.']
        self.assertEqual(policy.proposal_identity(proposal), policy.proposal_identity(changed))


class ControllerTests(unittest.TestCase):
    def fixture(self):
        fixture, controller, source = fixtures.ControllerTests.fixture(self)
        controller.state.spec[policy.POLICY] = policy.policy_binding()
        save(controller.state.directory / 'spec.json', controller.state.spec)
        controller.state.data['spec_hash'] = object_hash(controller.state.spec)
        controller.state.commit()
        controller.__class__ = type('ReviewedFixtureController', (policy.ReviewMixin, controller.__class__), {})
        controller.backend.__class__ = type('ReviewedFixtureBackend', (policy.BackendMixin, controller.backend.__class__), {})
        return fixture, controller, source

    def reject(self, controller):
        attempt = controller.state.latest('mm')
        return controller.execute('mm', 'review_stage', dict(stage='mm', token=attempt['artifact_hash'],
            verdicts=dict(body_consistency=False, target_intent=False), reason='Synthetic main-body defect remains',
            symptoms=['main_shape_defect']))

    def test_real_worker_renders_candidate_and_independent_inspection_keeps_warnings(self):
        fixture, controller, source = self.fixture()
        proposal, values = rectangle()
        proposal['primitives'][0]['vertices'][0][1] += 4
        result = fixture.correct(controller, source, proposal)
        attempt = controller.state.latest('mm')
        self.assertTrue(result['hard_pass'], attempt['receipt'])
        self.assertEqual(attempt['status'], 'awaiting_review')
        prediction = attempt['receipt']['evidence']['independent_prediction']
        self.assertFalse(prediction['strict_applicable'])
        self.assertTrue(prediction['requires_body_review'])
        root = controller.backend.root(attempt)
        self.assertEqual(read(root.parents[2] / 'inspection_job.json')[policy.POLICY], policy.policy_binding())
        self.assertEqual(read(root / 'outputs/mm/geometry_prior/result.json')['selected'], 'agent_proposal')
        self.assertEqual(controller.trial_count(), 1)
        self.assertEqual(self.reject(controller)['status'], 'rejected')

    def test_actual_script_failure_reports_stderr_and_never_qualifies(self):
        fixture, controller, source = self.fixture()
        proposal, values = rectangle()
        result = fixture.correct(controller, source, proposal,
            code='from pathlib import Path\nPath("/input/outputs/mm/geometry_prior/proposal.json").read_text()\n')
        self.assertFalse(result['hard_pass'])
        detail = controller.state.latest('mm')['receipt']['evidence']['mm_review_efficiency']
        self.assertEqual(detail['category'], 'execution_failure')
        self.assertIn('FileNotFoundError', detail['execution_failure']['stderr_tail'])

    def test_two_failures_route_global_instead_of_running_third(self):
        fixture, controller, source = self.fixture()
        proposal, values = rectangle()
        fixture.correct(controller, source, proposal)
        self.reject(controller)
        source = controller.state.latest('mm')
        controller.execute('mm', 'retrieve_methods', dict(symptoms=['visible_geometry']))
        proposal['hypothesis'] += ' A changed independently evaluated proposal.'
        fixture.correct(controller, source, proposal)
        result = self.reject(controller)
        self.assertEqual(controller.state.role(), 'global')
        self.assertIn('efficiency_handoff', result)
        self.assertEqual(controller.trial_count(), 2)
        self.assertEqual(controller.state.data['status'], 'active')
        controller.execute('global', 'resume_specialist', dict(directive='Inspect retained proposals instead of new trials',
            mm_retry_extension=dict(reason='New supported structural approach', evidence_ids=[controller.state.latest('mm')['id']])))
        self.assertEqual(controller.trial_limit(), 3)
        controller.escalate_mm()
        with self.assertRaisesRegex(ValueError, 'One evidence-backed'):
            controller.execute('global', 'resume_specialist', dict(directive='Try another evidence-grounded repair once',
                mm_retry_extension=dict(reason='Repeat extension', evidence_ids=[controller.state.latest('mm')['id']])))

    def test_verified_proposal_reuse_requires_fresh_review_and_cannot_repeat(self):
        fixture, controller, source = self.fixture()
        proposal, values = rectangle()
        fixture.correct(controller, source, proposal)
        self.reject(controller)
        selected = controller.state.latest('mm')
        original_hash = selected['artifact_hash']
        args = dict(stage='mm', operation='geometry_prior', parameters=dict(prior=geometry.PRIOR, proposal_ref=selected['id']),
            plan=dict(cause='Retained agent proposal needs current body review', change='Reevaluate unchanged verified proposal',
                expected_check='Independent execution and MM body review', evidence_ids=[selected['id']]))
        result = controller.execute('mm', 'execute_stage', args)
        self.assertTrue(result['hard_pass'])
        self.assertEqual(controller.state.latest('mm')['status'], 'awaiting_review')
        self.assertEqual(selected['status'], 'rejected')
        self.assertEqual(selected['artifact_hash'], original_hash)
        self.assertEqual(controller.trial_count(), 1)
        self.reject(controller)
        args['plan']['evidence_ids'].append(controller.state.latest('mm')['id'])
        with self.assertRaisesRegex(ValueError, 'already received'):
            policy.reuse_proposal(controller.backend, args)

    def test_stale_reference_or_mutated_proposal_is_not_readable(self):
        fixture, controller, source = self.fixture()
        proposal, values = rectangle()
        fixture.correct(controller, source, proposal)
        self.reject(controller)
        attempt = controller.state.latest('mm')
        path = controller.backend.root(attempt) / 'outputs/mm/geometry_prior/proposal.json'
        self.assertEqual(len(policy.candidates(controller.backend)), 1)
        path.write_text('{}')
        self.assertEqual(policy.candidates(controller.backend), [])

    def test_policy_fingerprint_is_required_and_changes_are_rejected(self):
        fixture, controller, source = self.fixture()
        self.assertEqual(policy.verify_binding(controller.state.directory), policy.policy_binding())
        spec = read(controller.state.directory / 'spec.json')
        spec[policy.POLICY]['instructions_sha256'] = 'changed'
        save(controller.state.directory / 'spec.json', spec)
        with self.assertRaises((FileNotFoundError, ValueError)):
            policy.verify_binding(controller.state.directory)

    def test_worker_cannot_expand_to_trellis_or_arbitrary_delegate(self):
        fixture, controller, source = self.fixture()
        settings = dict(run_directory=str(controller.state.directory), stage='trellis',
            mm_review_delegate='stability_runtime_worker_v1.py', **{policy.POLICY: policy.policy_binding()})
        with self.assertRaisesRegex(ValueError, 'MM-only'):
            worker.run(settings)
        settings.update(stage='mm', mm_review_delegate='arbitrary.py')
        with self.assertRaisesRegex(ValueError, 'delegate'):
            worker.run(settings)


class FullControllerTests(unittest.TestCase):
    setUp = body_fixtures.BodyReviewTests.setUp
    produce = body_fixtures.BodyReviewTests.produce
    review = body_fixtures.BodyReviewTests.review

    def enable(self):
        policy.initialize_review(lambda: self.directory)
        self.controller = policy.Controller(self.directory)
        self.state = self.controller.state

    def test_full_pipeline_retains_body_rejection_and_current_review_contract(self):
        self.enable()
        self.produce()
        with self.assertRaisesRegex(ValueError, 'cannot be accepted'):
            self.review(description=body('main_shape_defect', 'mm_geometry_prior'))
        result = self.review(description=body('local_detail'))
        self.assertEqual(result['status'], 'accepted')
        messages = self.controller.snapshot('global')
        contexts = []
        for item in messages[1]['content']:
            if item.get('type') == 'input_text':
                try:
                    context = json.loads(item['text'])
                    contexts.append(context.get('snapshot', context))
                except ValueError:
                    pass
        contract = next(item['mm_geometry_reasoning_contract'] for item in contexts if 'mm_geometry_reasoning_contract' in item)
        self.assertIn('advisory', contract['fixed_checks'])
        self.assertEqual(read(self.directory / 'spec.json')[runtime.POLICY], runtime.policy_binding())
        self.assertEqual(policy.verify_binding(self.directory), policy.policy_binding())

    def test_new_policy_does_not_authorize_unapproved_generation(self):
        self.enable()
        self.assertFalse(self.state.spec.get('generation_authorized'))
        with self.assertRaises((ValueError, PermissionError)):
            self.controller.execute('mm', 'execute_stage', dict(stage='mm', operation='default',
                parameters=dict(prompt='Complete the visible body.')))


class EntryTests(unittest.TestCase):
    def test_new_entry_preserves_old_policy_and_dispatches_all_modes(self):
        from ops import mm_review_entry_v1 as entry
        import stability_batch_fixed_v1 as batch
        import serial_stability_reliability_v1 as serial
        import run_stability_reliability_v1 as single
        import confirmed_stability_reliability_v1 as confirmed
        original_binding = runtime.policy_binding()
        for mode, module in [('batch', batch), ('serial', serial)]:
            def check():
                self.assertIs(module.Controller, policy.ResidentController)
                self.assertIs(module.initialize_stability, policy.initialize_review)
                self.assertTrue(set(policy.FILES).issubset(module.FILES))
                self.assertEqual(module.__file__, entry.__file__)
                return 'bound'
            with patch.object(module, 'main', check):
                self.assertEqual(entry.main([mode, 'case']), 'bound')
        with patch.object(single, 'main', side_effect=lambda args: self.assertIs(single.initialize_stability, policy.initialize_review)):
            entry.main(['single', '--help'])
        with patch.object(confirmed, 'main', side_effect=lambda: self.assertIs(confirmed.initialize_stability, policy.initialize_review)):
            entry.main(['confirmed', '--help'])
        with self.assertRaisesRegex(ValueError, 'explicit authorization'):
            entry.main(['resume'])
        self.assertEqual(runtime.policy_binding(), original_binding)


class ContinuationTests(unittest.TestCase):
    setUp = recovery_fixtures.RecoveryTests.setUp
    seed = recovery_fixtures.RecoveryTests.seed
    register = recovery_fixtures.RecoveryTests.register
    assembly = recovery_fixtures.RecoveryTests.assembly
    review_assembly = recovery_fixtures.RecoveryTests.review_assembly
    acceptance_review = recovery_fixtures.RecoveryTests.acceptance_review
    prepare_legacy = recovery_fixtures.RecoveryTests.prepare_legacy

    def test_explicit_legacy_overlay_keeps_controls_and_existing_allowance(self):
        from ops.continue_mm_review_v1 import authorize
        import legacy_runtime_recovery_v1 as legacy
        self.prepare_legacy(activate=False)
        before = {name: digest(self.directory / name) for name in ('state.json', 'spec.json', 'release.json')}
        record = authorize(self.directory, 'User requests bounded body-first review for unfinished cases')
        self.assertFalse(record['added_budget'])
        self.assertEqual(before, {name: digest(self.directory / name) for name in before})
        legacy.activate(self.directory)
        controller = policy.legacy_controller(self.directory)
        self.assertEqual(controller.state.spec['resource_limits'], legacy.activation(self.directory)['effective_limits'])
        self.assertEqual(digest(self.directory / 'spec.json'), before['spec.json'])
        controller.snapshot('global')
        with self.assertRaises(ValueError):
            authorize(self.directory, 'Do not replay')


if __name__ == '__main__':
    unittest.main()
