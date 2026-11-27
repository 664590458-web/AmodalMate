import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import trimesh

from common import HERE, OWNERS, ROLES, STAGES, digest, manifest, object_hash, read, save
from runtime import Backend, Controller
from state import State
from autonomous import Evaluator, SCHEMA, SurfaceQuery, candidates, validate_type
from joint_interfaces import candidates as joint_candidates, inspect_candidates
from adapters import assemble
from regions import mesh_from, solid
from structure_guard import inspect_structure, validate_contract
import collaboration


def source_mesh(root, mesh):
    (root / 'outputs/solid_repair_final').mkdir(parents=True, exist_ok=True)
    (root / 'outputs/stage_repair').mkdir(parents=True, exist_ok=True)
    for relative in ('solid_repair_final/raw.npz', 'stage_repair/repaired.npz'):
        np.savez_compressed(root / 'outputs' / relative, vertices=mesh.vertices, faces=mesh.faces)
    save(root / 'outputs/scale_then_axis_v1/observation/scale_only.json', dict(scale_mm_per_model_unit=1.))


def relation(moving, fixed):
    moving_faces = np.flatnonzero(moving.face_normals[:, 0] > .99).tolist()
    fixed_faces = np.flatnonzero(fixed.face_normals[:, 0] < -.99).tolist()
    return dict(schema=SCHEMA, reason='Synthetic opposed surfaces support a contact relation.', candidates=[
        dict(id='contact', hypothesis='The two selected measured surfaces should touch without overlap.',
            A_features=dict(wall=moving_faces), B_features=dict(wall=fixed_faces),
            constraints=[dict(kind='surface_contact', a='wall', b='wall'),
                dict(kind='normal_alignment', a='wall', b='wall', relation='opposed', max_degrees=1.)])])


def pose(translation=None):
    return dict(candidate_id='contact', A_to_B_R=np.eye(3).tolist(), A_to_B_t_mm=translation or [0., 0., 0.])


def protection(mode='pose_or_interface', removed=0., added=0., displacement=0.):
    return dict(failure_mode=mode, evidence_ids=['candidates_000'],
        limits=dict(max_removed_mm3=removed, max_added_mm3=added, max_surface_displacement_mm=displacement),
        protected_features=[dict(kind='material', reason='The central body must remain material, not be carved away.',
            volumes=[dict(type='box', bounds_mm=[[-.25, -.25, -.25], [.25, .25, .25]])], max_changed_mm3=0.)])


class GenericGeometryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.moving = trimesh.creation.box(extents=[2., 2., 2.])
        self.fixed = self.moving.copy()
        self.fixed.apply_translation([2., 0., 0.])
        source_mesh(self.root, self.moving)
        (self.root / 'inputs').mkdir()
        self.fixed.export(self.root / 'inputs/B_full.ply')
        self.proposal = relation(self.moving, self.fixed)

    def freeze(self):
        return joint_candidates(self.root, 'unseen_fixture_relation', self.proposal)

    def test_unknown_type_can_freeze_current_AB_features(self):
        record = self.freeze()
        self.assertEqual(record['relation_schema'], SCHEMA)
        self.assertTrue(record['B_used'])
        self.assertFalse(record['fit_or_target_identity_certified'])
        save(self.root / 'worker_result.json', dict(completed=True))
        with patch('joint_interfaces.render_b', return_value='fixture.jpg'):
            result = inspect_candidates(self.root, self.root / 'inspection', 'unseen_fixture_relation')
        self.assertTrue(result['hard_pass'], result)

    def test_unknown_type_has_no_fabricated_default_solver(self):
        with self.assertRaisesRegex(ValueError, 'sandbox candidates'):
            joint_candidates(self.root, 'unseen_fixture_relation')

    def test_forged_or_stale_features_are_rejected(self):
        invalid = copy.deepcopy(self.proposal)
        invalid['candidates'][0]['A_features']['wall'] = [99999]
        with self.assertRaises(ValueError):
            candidates(self.root, invalid)
        self.freeze()
        self.fixed.apply_translation([.1, 0., 0.])
        self.fixed.export(self.root / 'inputs/B_full.ply')
        with self.assertRaisesRegex(ValueError, 'changed'):
            assemble(self.root, 'unseen_fixture_relation', [pose()])

    def test_no_contact_cannot_be_a_success_contract(self):
        self.proposal['candidates'][0]['constraints'] = self.proposal['candidates'][0]['constraints'][1:]
        with self.assertRaisesRegex(ValueError, 'contact'):
            self.freeze()

    def test_contact_threshold_and_pass_claims_cannot_be_overridden(self):
        self.proposal['candidates'][0]['constraints'][0]['max_mm'] = 1000
        with self.assertRaisesRegex(ValueError, 'fixed length'):
            self.freeze()
        self.proposal = relation(self.moving, self.fixed)
        self.freeze()
        forged = dict(pose(), passed=True)
        with self.assertRaises(ValueError):
            assemble(self.root, 'unseen_fixture_relation', [forged])

    def test_overlap_and_separation_fail_independent_checks(self):
        record = self.freeze()['candidates'][0]
        evaluator = Evaluator(self.moving, self.fixed, record)
        self.assertTrue(evaluator.evaluate(np.eye(3), np.zeros(3))['static_pass'])
        self.assertFalse(evaluator.evaluate(np.eye(3), np.array([-10., 0., 0.]))['static_pass'])
        penetrated = evaluator.evaluate(np.eye(3), np.array([.2, 0., 0.]))
        self.assertGreater(penetrated['full_B_overlap_mm3'], 0.)
        self.assertFalse(penetrated['static_pass'])

    def test_full_mesh_obstacle_not_only_feature_patch(self):
        self.fixed = trimesh.util.concatenate([self.fixed, trimesh.creation.box(extents=[.2, .2, .2])])
        self.fixed.export(self.root / 'inputs/B_full.ply')
        self.proposal = relation(self.moving, self.fixed)
        record = self.freeze()['candidates'][0]
        result = Evaluator(self.moving, self.fixed, record).evaluate(np.eye(3), np.zeros(3))
        self.assertFalse(result['static_pass'])
        self.assertGreater(result['full_B_overlap_mm3'], 0)

    def test_export_recheck_negative_controls_and_original_baseline(self):
        self.freeze()
        result = assemble(self.root, 'unseen_fixture_relation', [pose([-5., 0., 0.]), pose()])
        self.assertTrue(result['passed'], result)
        self.assertTrue(result['export_validation']['B_unchanged'])
        self.assertTrue(result['negative_controls']['separated_poses_rejected'])
        self.assertEqual(len(result['same_poses_original_baseline']), 2)
        self.assertFalse(result['relation_semantics_certified'])
        self.assertTrue((self.root / 'outputs/stage_assembly/assembly.glb').is_file())

    def test_nonrigid_pose_rejected(self):
        self.freeze()
        invalid = pose()
        invalid['A_to_B_R'] = (np.eye(3) * 1.1).tolist()
        with self.assertRaises(ValueError):
            assemble(self.root, 'unseen_fixture_relation', [invalid])

    def test_nonfinite_predicates_are_rejected(self):
        for number in (float('nan'), float('inf'), True):
            with self.subTest(number=number):
                self.proposal['candidates'][0]['constraints'][1]['max_degrees'] = number
                with self.assertRaisesRegex(ValueError, 'finite number'):
                    self.freeze()

    def test_frozen_measurements_cannot_be_replaced(self):
        frozen = self.freeze()
        frozen['candidates'][0]['constraints'][1]['max_degrees'] = 9.
        save(self.root / 'outputs/agent_frozen/candidates.json', frozen)
        with self.assertRaisesRegex(ValueError, 'changed'):
            assemble(self.root, 'unseen_fixture_relation', [pose()])

    def test_labels_are_not_paths(self):
        self.assertEqual(validate_type('previously_unseen_shape'), 'previously_unseen_shape')
        for value in ('../../escape', None, 'python:eval', '', 'A'*100):
            with self.assertRaises(ValueError):
                validate_type(value)

    def test_surface_query_matches_exhaustive_triangles(self):
        random = np.random.default_rng(42)
        mesh = trimesh.creation.icosphere(subdivisions=2)
        mesh.vertices[0] *= 20.
        points = random.normal(size=(50, 3)) * 3
        expected = trimesh.proximity.closest_point_naive(mesh, points)[1]
        actual = SurfaceQuery(mesh).closest(points)[1]
        np.testing.assert_allclose(actual, expected, atol=1e-10)


class StructureProtectionTests(unittest.TestCase):
    def setUp(self):
        self.original = trimesh.creation.box(extents=[2., 2., 2.])

    def test_identity_and_small_numeric_export_roundoff(self):
        after = self.original.copy()
        after.vertices += 1e-10
        self.assertTrue(inspect_structure(self.original, after, protection())['passed'])

    def test_uncertain_cause_cannot_authorize_cutting(self):
        with self.assertRaisesRegex(ValueError, 'do not authorize'):
            validate_contract(protection('uncertain', removed=1.))

    def test_allowed_region_does_not_allow_erasing_protected_material(self):
        cavity = trimesh.creation.box(extents=[.6, .6, .6])
        after = mesh_from(solid(self.original) - solid(cavity))
        result = inspect_structure(self.original, after, protection('local_geometry', removed=1., displacement=1.))
        self.assertTrue(result['checks']['cumulative_removed'])
        self.assertFalse(result['checks']['feature_00'])
        self.assertFalse(result['passed'])

    def test_filling_a_protected_void_fails(self):
        cavity = trimesh.creation.box(extents=[.6, .6, .6])
        hollow = mesh_from(solid(self.original) - solid(cavity))
        contract = protection('local_geometry', added=1., displacement=1.)
        contract['protected_features'][0]['kind'] = 'void'
        result = inspect_structure(hollow, self.original, contract)
        self.assertFalse(result['passed'])
        self.assertTrue(result['checks']['cumulative_added'])
        self.assertFalse(result['checks']['feature_00'])

    def void_fixture(self, kind):
        cavity = trimesh.creation.box(extents=[.6, .6, .6])
        hollow = mesh_from(solid(self.original) - solid(cavity))
        contract = protection('local_geometry', added=1., displacement=1.)
        contract['protected_features'][0].update(kind=kind,
            volumes=[dict(type='box', bounds_mm=[[-1, -1, -1], [1, 1, 1]])])
        return hollow, contract

    def test_existing_void_allows_material_inside_the_bounding_region(self):
        hollow, contract = self.void_fixture('existing_void')
        result = inspect_structure(hollow, hollow, contract)
        feature = result['protected_features'][0]
        self.assertTrue(result['passed'], result)
        self.assertGreater(feature['baseline_material_mm3'], 7.)
        self.assertAlmostEqual(feature['protected_volume_mm3'], .216, places=6)
        self.assertAlmostEqual(feature['value'], 0.)

    def test_empty_region_and_legacy_void_still_reject_mixed_regions(self):
        for kind in ('void', 'empty_region'):
            with self.subTest(kind=kind):
                hollow, contract = self.void_fixture(kind)
                result = inspect_structure(hollow, hollow, contract)
                feature = result['protected_features'][0]
                self.assertFalse(result['passed'])
                self.assertEqual(feature['failure_codes'], ['empty_region_contains_original_material'])
                self.assertEqual(feature['metric'], 'empty_region_occupied')
                self.assertAlmostEqual(result['cumulative_from_accepted_solid']['added_mm3'], 0.)

    def test_explicit_empty_region_still_accepts_a_truly_empty_region(self):
        hollow, contract = self.void_fixture('empty_region')
        contract['protected_features'][0]['volumes'][0]['bounds_mm'] = [[-.25] * 3, [.25] * 3]
        self.assertTrue(inspect_structure(hollow, hollow, contract)['passed'])
        self.assertFalse(inspect_structure(hollow, self.original, contract)['passed'])

    def test_existing_void_rejects_partial_filling_even_with_sufficient_total_budget(self):
        hollow, contract = self.void_fixture('existing_void')
        filler = trimesh.creation.box(extents=[.2, .2, .2])
        after = mesh_from(solid(hollow) + solid(filler))
        result = inspect_structure(hollow, after, contract)
        self.assertTrue(result['checks']['cumulative_added'])
        self.assertFalse(result['passed'])
        self.assertAlmostEqual(result['protected_features'][0]['value'], .008, places=6)
        self.assertEqual(result['protected_features'][0]['failure_codes'], ['protected_original_void_filled'])

    def test_existing_void_keeps_original_baseline_with_a_retained_version(self):
        hollow, contract = self.void_fixture('existing_void')
        result = inspect_structure(hollow, self.original, contract, previous=self.original)
        self.assertEqual(result['incremental_from_retained']['added_mm3'], 0.)
        self.assertAlmostEqual(result['protected_features'][0]['value'], .216, places=6)
        self.assertFalse(result['passed'])

    def test_existing_void_requires_nonempty_nonvacuous_protection(self):
        hollow, contract = self.void_fixture('existing_void')
        result = inspect_structure(self.original, self.original, contract)
        self.assertIn('no_protectable_empty_volume', result['protected_features'][0]['failure_codes'])
        contract['protected_features'][0]['max_changed_mm3'] = .3
        result = inspect_structure(hollow, hollow, contract)
        self.assertIn('vacuous_protection_limit', result['protected_features'][0]['failure_codes'])
        self.assertFalse(result['passed'])

    def test_existing_void_includes_exterior_air_only_inside_declared_region(self):
        contract = protection('local_geometry', added=1., displacement=1.)
        contract['protected_features'][0].update(kind='existing_void',
            volumes=[dict(type='box', bounds_mm=[[-2] * 3, [2] * 3])])
        self.assertTrue(inspect_structure(self.original, self.original, contract)['passed'])
        addition = trimesh.creation.box(extents=[.2, .2, .2])
        addition.apply_translation([1.5, 0., 0.])
        result = inspect_structure(self.original, mesh_from(solid(self.original) + solid(addition)), contract)
        self.assertFalse(result['checks']['feature_00'])

    def test_each_small_edit_still_counts_against_original(self):
        first = trimesh.creation.box(extents=[.1, 2., 2.])
        first.apply_translation([.95, 0., 0.])
        second = trimesh.creation.box(extents=[.1, 2., 2.])
        second.apply_translation([-.95, 0., 0.])
        previous = mesh_from(solid(self.original) - solid(first))
        after = mesh_from(solid(previous) - solid(second))
        contract = protection('local_geometry', removed=.5, displacement=.2)
        self.assertTrue(inspect_structure(self.original, previous, contract)['passed'])
        result = inspect_structure(self.original, after, contract, previous)
        self.assertLess(result['incremental_from_retained']['removed_mm3'], .5)
        self.assertGreater(result['cumulative_from_accepted_solid']['removed_mm3'], .5)
        self.assertFalse(result['passed'])

    def test_empty_or_vacuous_protection_is_not_a_certificate(self):
        contract = protection('local_geometry', removed=8., displacement=5.)
        self.assertFalse(inspect_structure(self.original, self.original, contract)['passed'])
        contract = protection()
        contract['protected_features'][0]['volumes'][0]['bounds_mm'] = [[10, 10, 10], [11, 11, 11]]
        self.assertFalse(inspect_structure(self.original, self.original, contract)['passed'])


class AutonomousWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.temporary.cleanup)
        self.run = Path(self.temporary.name)
        for side in ('A', 'B'):
            (self.run / ('input_' + side)).mkdir()
        for name in ('A_occluded.png', 'A_visible_white.png'):
            Image.new('RGB', (16, 16), 'brown').save(self.run / 'input_A' / name)
        Image.new('L', (16, 16), 0).save(self.run / 'input_A/occluder_mask.png')
        self.moving = trimesh.creation.box(extents=[2., 2., 2.])
        self.fixed = self.moving.copy()
        self.fixed.apply_translation([2., 0., 0.])
        self.fixed.export(self.run / 'input_B/B_full.ply')
        spec = dict(case_id='fixture', intent='Test independent unknown relation execution.',
            attachment_type='unseen_fixture_relation', imports={}, generation_authorized=False,
            v1_collaboration=True, autonomous_tools_v1=True, structure_protection_v1=True)
        self.state = State.create(self.run, spec)
        self.backend = Backend(self.state)
        for stage in STAGES[:5]:
            attempt = dict(id=stage + '_000', stage=stage, owner=OWNERS[stage], status='accepted',
                dependencies={}, artifact_hash=stage, receipt=dict(hard_pass=True, checks={}, media=[], evidence={}))
            self.state.data['attempts'].append(attempt)
            self.state.data['current'][stage] = attempt['id']
        root = self.backend.root(self.state.latest('solid'))
        source_mesh(root, self.moving)
        self.state.latest('solid')['files'] = manifest(root)
        self.state.latest('solid')['artifact_hash'] = object_hash(manifest(root))
        self.state.data['handoffs'] = dict(mm='fixture', trellis='fixture')
        for role in ROLES:
            save(self.run / 'memory' / role / 'catalog.json', dict(methods=[]))
        save(self.run / 'memory/global/cross_role_index.json', [])
        save(self.run / 'inputs.json', {side: manifest(self.run / ('input_' + side)) for side in ('A', 'B')})
        self.state.commit()
        self.controller = Controller(self.run)
        self.controller.state, self.controller.backend = self.state, self.backend

    def execute_novel(self, stage, filename, data):
        self.controller.execute('assembly', 'retrieve_methods', dict(symptoms=[]))
        code = 'import json\nfrom pathlib import Path\nPath("/work/' + filename + '").write_text(' + repr(json.dumps(data)) + ')\n'
        result = self.backend.execute('assembly', stage, operation='novel', code=code)
        self.assertTrue(result['hard_pass'], self.state.latest(stage)['receipt'])
        return self.state.latest(stage)

    def accept_candidate(self):
        attempt = self.execute_novel('candidates', 'candidates.json', relation(self.moving, self.fixed))
        self.state.review('assembly', 'candidates', attempt['artifact_hash'], {'target_identity': True},
            'Synthetic measured relation.', [], downstream_feedback=dict(usability='usable', severity='normal',
                hypothesis='Opposed faces support an identity-pose contact experiment.', repair_direction='Keep geometry unchanged.',
                preservation_risks='Do not remove the body to avoid collision.', evidence_ids=[attempt['id']]))

    def region(self, contract=None):
        return dict(coordinate_frame='A_native_mm', model_hash=self.backend.model_hash(),
            volumes=[dict(type='box', bounds_mm=[[-2, -2, -2], [2, 2, 2]])],
            reason='Measure an unchanged baseline; region permission is not shape certification.',
            evidence_ids=['candidates_000'], repair_plan=dict(problem='Fit needs actual independent measurement.',
                cause='Test the unchanged geometry first.', change='Identity repair for baseline assembly.',
                preserve=['Central material and original body'], expected_benefit='Measured fit without removing material.',
                risks='No admissible pose may exist.', validation=['Independent structure guard passes'],
                exit_condition='Retain the failure if the unchanged pose is infeasible.',
                execution=dict(operation='default', parameters={'repair_operation': 'identity'}),
                structure_contract=contract or protection()))

    def approve(self, proposal):
        result = self.controller.execute('assembly', 'propose_region', dict(proposal=proposal))
        self.controller.execute('global', 'review_region', dict(region_id=result['region']['region_id'],
            accepted=True, reason='Current baseline features and frozen obligations are independently measured.',
            plan_checks=dict(cause_supported=True, preservation_addressed=True, verification_executable=True)))
        return self.state.data['regions'][-1]

    def mixed_void_proposal(self, kind='void'):
        proposal = self.region()
        proposal['repair_plan']['structure_contract']['protected_features'].append(dict(kind=kind,
            reason='Preserve the original empty space inside the body search envelope.',
            volumes=copy.deepcopy(proposal['volumes']), max_changed_mm3=0.))
        return proposal

    def test_preflight_failure_is_actionable_and_corrected_retry_keeps_old_evidence(self):
        from task_card import evidence
        from knowledge.routing import evidence_key
        self.accept_candidate()
        before_key = evidence_key(self.state)
        source_hash = self.backend.model_hash()
        result = self.controller.execute('assembly', 'propose_region', dict(proposal=self.mixed_void_proposal()))
        self.assertEqual(result['status'], 'region_preflight_rejected')
        self.assertIsNone(self.state.data['pending'])
        self.assertIsNone(self.state.latest('repair'))
        self.assertEqual(self.backend.model_hash(), source_hash)
        failed = result['feedback']['failed_features'][0]
        self.assertEqual(failed['feature_index'], 1)
        self.assertEqual(failed['failure_codes'], ['empty_region_contains_original_material'])
        self.assertAlmostEqual(failed['baseline_material_mm3'], 8.)
        self.assertIn(result['evidence_id'], evidence(self.state))
        self.assertNotEqual(evidence_key(self.state), before_key)
        root = self.run / 'regions/revision_001'
        frozen = manifest(root)
        with self.assertRaisesRegex(PermissionError, 'not authorized by scheduler'):
            self.controller.execute('global', 'review_region', dict(region_id=result['region_id'], accepted=True, reason='No bypass'))
        with self.assertRaisesRegex(ValueError, 'Approve a combined'):
            self.backend.execute('assembly', 'repair', operation='approved')
        corrected = self.mixed_void_proposal('existing_void')
        corrected['evidence_ids'].append(result['evidence_id'])
        corrected['repair_plan']['structure_contract']['evidence_ids'].append(result['evidence_id'])
        accepted = self.approve(corrected)
        self.assertEqual(accepted['revision'], 2)
        self.assertTrue(accepted['structure_preflight']['passed'])
        self.assertEqual(manifest(root), frozen)
        self.assertEqual(self.state.data['regions'][0]['status'], 'preflight_rejected')
        repaired = self.backend.execute('assembly', 'repair', operation='approved')
        self.assertTrue(repaired['hard_pass'], self.state.latest('repair')['receipt'])
        self.assertEqual(self.backend.model_hash(), source_hash)

    def test_preflight_feedback_is_scoped_and_withheld_from_upstream_roles(self):
        import task_card
        self.accept_candidate()
        result = self.controller.execute('assembly', 'propose_region', dict(proposal=self.mixed_void_proposal()))
        self.state.data['pending'] = dict(kind='escalation')
        prepared = task_card.prepare(self.state, 'global', dict(expected_revision=0,
            confirmed=[dict(text='A declared empty region contains original material.', evidence_ids=[result['evidence_id']])],
            uncertain=[], obstacle='The preservation declaration requires clarification.',
            next_step=dict(owner='assembly', action='Correct the explicit protection kind.', expected_check='Independent preflight passes.'),
            evidence_ids=[result['evidence_id']]))
        task_card.publish(self.state, prepared)
        for role in ('assembly', 'global'):
            body = json.loads(self.controller.snapshot(role)[1]['content'][0]['text'])
            self.assertEqual(body['region_preflight_feedback'][0]['id'], result['evidence_id'])
        for role in ('mm', 'trellis'):
            body = json.loads(self.controller.snapshot(role)[1]['content'][0]['text'])
            self.assertNotIn('region_preflight_feedback', body)
            self.assertNotIn('regions', body)
            self.assertEqual(body['task_card']['status'], 'withheld_by_role_boundary')
            with self.assertRaises(ValueError):
                self.controller.forward_evidence(role, [result['evidence_id']])
        self.state.data['pending'] = dict(kind='escalation')
        self.state.rollback('global', 'candidates', 'Revisit candidate evidence.', 'Select current supported candidates.')
        self.assertNotIn(result['evidence_id'], task_card.evidence(self.state))
        self.assertEqual(task_card.region_failures(self.state), [])

    def test_identical_failed_preflight_is_cached_and_does_not_reset_progress(self):
        from knowledge.routing import evidence_key
        self.accept_candidate()
        proposal = self.mixed_void_proposal()
        self.controller.execute('assembly', 'propose_region', dict(proposal=proposal))
        key = evidence_key(self.state)
        with patch.object(self.backend, 'run_worker', side_effect=AssertionError('Repeated worker execution')):
            result = self.controller.execute('assembly', 'propose_region', dict(proposal=proposal))
        self.assertTrue(result['cached'])
        self.assertFalse(result['new_evidence'])
        self.assertEqual(len(self.state.data['regions']), 1)
        self.assertEqual(evidence_key(self.state), key)
        self.state.data['stalled_actions'] = 2
        self.state.progress(self.state.scope(), 'propose_region', result)
        self.assertEqual(self.state.data['stalled_actions'], 3)

    def test_reworded_same_failure_is_not_new_progress(self):
        self.accept_candidate()
        proposal = self.mixed_void_proposal()
        self.controller.execute('assembly', 'propose_region', dict(proposal=proposal))
        proposal['repair_plan']['structure_contract']['protected_features'][1]['reason'] += ' Reworded without new geometry.'
        result = self.controller.execute('assembly', 'propose_region', dict(proposal=proposal))
        self.assertFalse(result['new_evidence'])
        self.assertEqual(len(self.state.data['regions']), 2)

    def test_worker_failure_without_preflight_remains_retriable_but_not_approved(self):
        self.accept_candidate()
        with patch.object(self.backend, 'run_worker', return_value=17):
            result = self.controller.execute('assembly', 'propose_region', dict(proposal=self.mixed_void_proposal()))
        self.assertEqual(result['feedback']['error']['worker_exit_code'], 17)
        self.assertEqual(result['feedback']['failed_features'], [])
        self.assertIsNone(self.state.data['pending'])
        accepted = self.approve(self.mixed_void_proposal('existing_void'))
        self.assertEqual(accepted['revision'], 2)

    def test_tampered_preflight_feedback_is_not_current_evidence(self):
        import task_card
        self.accept_candidate()
        result = self.controller.execute('assembly', 'propose_region', dict(proposal=self.mixed_void_proposal()))
        self.state.data['regions'][-1]['feedback']['failed_features'] = []
        self.assertNotIn(result['evidence_id'], task_card.evidence(self.state))

    def test_unknown_empty_library_sandbox_to_final_review(self):
        self.accept_candidate()
        region = self.approve(self.region())
        self.assertTrue(region['structure_preflight']['passed'])
        result = self.backend.execute('assembly', 'repair', operation='approved')
        self.assertTrue(result['hard_pass'], self.state.latest('repair')['receipt'])
        repair = self.state.latest('repair')
        self.state.review('assembly', 'repair', repair['artifact_hash'], {'edit_fidelity': True}, 'Measured identity.', [],
            repair_assessment=dict(plan_id=region['repair_plan']['plan_id'], checks={'Independent structure guard passes': 'pass'},
                preservation='preserved', reason='Independent cumulative and feature measurements pass.'))
        attempt = self.execute_novel('assembly', 'poses.json', [pose()])
        self.state.review('assembly', 'assembly', attempt['artifact_hash'], {'target_fit': True}, 'Synthetic contact only.', [],
            comparison=dict(baseline_version=None, structure='preserved', fit='unknown', recommendation='prefer_current',
                reason='Actual measured static contact, not shape restoration.', evidence_ids=[attempt['id']]))
        self.state.approve_handoff('global', True, 'Synthetic measured relation with unchanged structure.', 'prefer_current')
        self.assertEqual(self.state.data['status'], 'complete')
        self.assertTrue(self.state.data['versions'][-1]['eligible'])
        self.assertEqual(len(self.state.data['experiences']), 2)

    def test_missing_structure_contract_cannot_be_approved(self):
        self.accept_candidate()
        proposal = self.region()
        del proposal['repair_plan']['structure_contract']
        with self.assertRaisesRegex(ValueError, 'structure_contract'):
            self.controller.execute('assembly', 'propose_region', dict(proposal=proposal))

    def test_verbal_preservation_cannot_override_failed_measurements(self):
        self.accept_candidate()
        region = self.approve(self.region())
        result = self.backend.execute('assembly', 'repair', operation='approved')
        self.assertTrue(result['hard_pass'])
        attempt = copy.deepcopy(self.state.latest('repair'))
        assessment = dict(plan_id=region['repair_plan']['plan_id'],
            checks={'Independent structure guard passes': 'pass'}, preservation='preserved',
            reason='A verbal claim must not override measured failure.')
        for guard in ({}, {'passed': False}):
            attempt['receipt']['repair_comparison']['structure_guard'] = guard
            with self.assertRaisesRegex(ValueError, 'verbal preservation'):
                collaboration.repair_review(self.state, attempt, assessment)

    def test_cannot_relax_preservation_after_first_local_approval(self):
        self.accept_candidate()
        contract = protection('local_geometry', removed=.1, displacement=.1)
        self.approve(self.region(contract))
        changed = copy.deepcopy(contract)
        changed['limits']['max_removed_mm3'] = 1.
        result = self.controller.execute('assembly', 'propose_region', dict(proposal=self.region(changed)))
        with self.assertRaisesRegex(ValueError, 'rewrite preservation'):
            self.controller.execute('global', 'review_region', dict(region_id=result['region']['region_id'], accepted=True,
                reason='This must not silently widen the contract.',
                plan_checks=dict(cause_supported=True, preservation_addressed=True, verification_executable=True)))

    def test_snapshot_advertises_novel_execution_not_nonexistent_default(self):
        body = json.loads(self.controller.snapshot('assembly')[1]['content'][0]['text'])
        self.assertTrue(body['generic_relation_required'])
        self.assertIn('operation=novel', body['scheduler_contract']['next_action'])
        self.assertIn('structure_contract', body)

    def test_new_type_initialization_requires_real_preview_approval(self):
        import run as launcher
        preview = self.run / 'preview'
        for side in ('A', 'B'):
            from common import copy_tree
            copy_tree(self.run / ('input_' + side), preview / ('input_' + side))
        (preview / 'input_A/prompt.txt').write_text('Observe and complete A.\n')
        save(preview / 'proposal.json', dict(attachment_type='unseen_fixture_relation', proposed_case_id='fixture',
            source_precision_audit_required=False, analytic_source_gate_pass=True,
            prediction_input_hashes={side: manifest(preview / ('input_' + side)) for side in ('A', 'B')}))
        save(preview / 'user_approval.json', dict(approved=False, user_statement='Synthetic test, not experiment permission.',
            proposal_sha256=digest(preview / 'proposal.json')))
        with self.assertRaisesRegex(ValueError, 'Explicit user approval'):
            launcher.initialize_approved(preview, '0', 'fixture_v1')
        save(preview / 'user_approval.json', dict(approved=True, user_statement='Synthetic fixture-only approval.',
            proposal_sha256=digest(preview / 'proposal.json')))
        with patch.object(launcher, 'HERE', self.run), patch.object(launcher, 'migrate'), patch.object(launcher, 'frozen_runtime', return_value={}):
            directory = launcher.initialize_approved(preview, '0', 'fixture_v1')
        initialized = State(directory)
        self.assertTrue(initialized.spec['autonomous_tools_v1'])
        self.assertTrue(initialized.spec['structure_protection_v1'])
        self.assertEqual(initialized.spec['attachment_type'], 'unseen_fixture_relation')
        self.assertEqual(initialized.data['attempts'], [])

    def test_conceptual_lookup_is_not_direct_execution_permission(self):
        save(self.run / 'memory/assembly/catalog.json', dict(methods=[dict(id='other_shape', owner='assembly',
            stages=['candidates'], attachment_type='spherical_socket_ball', tags=['contact'],
            description='Conceptual surface contact measurements from another shape.',
            conditions='Only spherical socket observations.', exclusions='No other shape replay.',
            executable=True, operation='sphere', maturity='provisional')]))
        result = self.controller.execute('assembly', 'retrieve_methods', dict(symptoms=['contact']))
        self.assertEqual(result['methods'], [])
        result = self.controller.execute('assembly', 'retrieve_methods', dict(symptoms=['contact'], conceptual=True))
        self.assertEqual(result['methods'][0]['id'], 'other_shape')
        self.assertFalse(result['methods'][0]['executable'])
        self.assertFalse(result['methods'][0]['applicability_confirmed'])
        self.assertTrue(self.controller.execute('assembly', 'retrieve_methods', dict(symptoms=['contact'], conceptual=True))['cached'])
        with self.assertRaisesRegex(ValueError, 'conceptual cross-type'):
            self.controller.execute('assembly', 'execute_known', dict(id='other_shape'))

    def test_sandbox_self_certification_is_rejected(self):
        self.controller.execute('assembly', 'retrieve_methods', dict(symptoms=[]))
        code = 'from pathlib import Path\nPath("/work/candidates.json").write_text(\'{"passed":true,"candidates":[]}\')\n'
        result = self.backend.execute('assembly', 'candidates', operation='novel', code=code)
        self.assertFalse(result['hard_pass'])
        self.assertEqual(self.state.latest('candidates')['status'], 'awaiting_review')


if __name__ == '__main__':
    unittest.main()
