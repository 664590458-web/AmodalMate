import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import trimesh

from common import HERE, OWNERS, ROLES, RUBRICS, STAGES, digest, manifest, object_hash, read, save
from runtime import Backend, Controller
from state import State
from exploration import profile
from test_recess import fixed_fixture
import collaboration

sys.path.insert(0, str(HERE))


class CollaborationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.temporary.cleanup)
        self.run = Path(self.temporary.name)
        cache = patch('numba.config.CACHE_DIR', str(self.run / 'render_cache'))
        cache.start()
        self.addCleanup(cache.stop)
        for side in ('A', 'B'):
            (self.run / ('input_' + side)).mkdir()
        for name in ('A_occluded.png', 'A_visible_white.png'):
            Image.new('RGB', (16, 16), 'brown').save(self.run / 'input_A' / name)
        Image.new('L', (16, 16), 0).save(self.run / 'input_A/occluder_mask.png')
        fixed_fixture().export(self.run / 'input_B/B_full.ply')
        spec = dict(case_id='fixture', intent='Preserve A while assessing joint fit.',
            attachment_type='rectangular_block_in_fixed_recess', generation_authorized=False,
            imports={}, v1_collaboration=True, acceptance_profile=profile())
        self.state = State.create(self.run, spec)
        self.backend = Backend(self.state)
        for stage in STAGES[:5]:
            row = dict(id=stage + '_000', stage=stage, owner=OWNERS[stage], status='accepted',
                dependencies={}, artifact_hash=stage, receipt=dict(hard_pass=True, media=[], evidence={}))
            self.state.data['attempts'].append(row)
            self.state.data['current'][stage] = row['id']
        root = self.backend.root(self.state.latest('solid'))
        mesh = trimesh.creation.box(extents=[24, 12, 10])
        (root / 'outputs/solid_repair_final').mkdir(parents=True)
        np.savez_compressed(root / 'outputs/solid_repair_final/raw.npz', vertices=mesh.vertices, faces=mesh.faces)
        save(root / 'outputs/scale_then_axis_v1/observation/scale_only.json', dict(scale_mm_per_model_unit=1.))
        self.state.latest('solid')['files'] = manifest(root)
        self.state.latest('solid')['artifact_hash'] = object_hash(manifest(root))
        self.state.data['handoffs'] = dict(mm='mm', trellis=self.state.latest('solid')['artifact_hash'])
        save(self.run / 'inputs.json', {side: manifest(self.run / ('input_' + side)) for side in ('A', 'B')})
        for role in ROLES:
            save(self.run / 'memory' / role / 'catalog.json', dict(methods=[]))
        save(self.run / 'memory/global/cross_role_index.json', [])
        self.state.commit()
        self.controller = Controller(self.run)
        self.controller.state = self.state
        self.controller.backend = self.backend

    def candidate(self, real=False):
        if real:
            return self.backend.execute('assembly', 'candidates')
        attempt = self.state.begin('assembly', 'candidates', 'default')
        root = self.backend.prepare(attempt)
        from joint_interfaces import candidates
        candidates(root, self.state.spec['attachment_type'])
        attempt['joint_AB_observed'] = True
        self.state.produced(attempt, dict(hard_pass=True, checks={'fixture': True}, media=[], evidence={}), manifest(root))

    def feedback(self, severity='normal'):
        return dict(usability='usable' if severity == 'normal' else 'upstream_rework', severity=severity,
            hypothesis='Joint features support a rigid-fit trial.', repair_direction='Try identity repair and rigid search first.',
            preservation_risks='Preserve the observed block body.', evidence_ids=[self.state.latest('candidates')['id']])

    def review(self, stage, **extras):
        attempt = self.state.latest(stage)
        return self.controller.execute('assembly', 'review_stage', dict(stage=stage, token=attempt['artifact_hash'],
            verdicts={key: True for key in RUBRICS[stage]}, reason='Synthetic current evidence.', symptoms=[], **extras))

    def accept_candidate(self):
        self.candidate()
        return self.review('candidates', downstream_feedback=self.feedback())

    def proposal(self, execution=None):
        return dict(coordinate_frame='A_native_mm', model_hash=self.backend.model_hash(),
            volumes=[dict(type='box', bounds_mm=[[-14, -8, -7], [14, 8, 7]])],
            reason='Current A/B evidence supports an identity baseline within this region.',
            evidence_ids=[self.state.latest('candidates')['id']],
            repair_plan=dict(problem='Fit has not yet been measured.', cause='Pose may explain the discrepancy.',
                change='Keep A unchanged and measure rigid fit.', preserve=['The entire observed body'],
                expected_benefit='Establish fit without unnecessary cutting.', risks='Fit may still be impossible.',
                validation=['Body remains unchanged', 'No edit outside the approved region'],
                exit_condition='Reconsider direction if rigid search fails.',
                execution=execution or dict(operation='default', parameters={'repair_operation': 'identity'})))

    def approve_region(self, execution=None):
        result = self.controller.execute('assembly', 'propose_region', dict(proposal=self.proposal(execution)))
        self.controller.execute('global', 'review_region', dict(region_id=result['region']['region_id'], accepted=True,
            reason='Preservation and verification are explicit.',
            plan_checks=dict(cause_supported=True, preservation_addressed=True, verification_executable=True)))
        return self.state.data['regions'][-1]

    def execute_repair(self, plan=None):
        return self.controller.execute('assembly', 'execute_stage', dict(stage='repair', operation='approved', plan=plan))

    def assessment(self, preservation='preserved', verdict='pass'):
        region = self.state.data['regions'][-1]
        return dict(plan_id=region['repair_plan']['plan_id'],
            checks={item: verdict for item in region['repair_plan']['validation']},
            preservation=preservation, reason='Checked independent same-camera comparison and numeric report.')

    def assembly(self, fit='unknown', structure='preserved'):
        rework = None if self.state.latest('assembly') is None else dict(cause='Retained geometry needs fresh assembly inspection',
            change='Search and validate the current restored A against complete B',
            expected_check='Current rigid-fit and collision checks', evidence_ids=[self.state.latest('repair')['id']])
        result = self.backend.execute('assembly', 'assembly', plan=rework)
        self.assertTrue(result['hard_pass'], self.state.latest('assembly')['receipt'])
        return self.review('assembly', comparison=dict(baseline_version=self.state.data.get('preferred_version'),
            structure=structure, fit=fit, recommendation='prefer_current', reason='Actual measured fit with preserved structure.',
            evidence_ids=[self.state.latest('assembly')['id']]))

    def finish_to_handoff(self):
        self.accept_candidate()
        self.approve_region()
        self.assertTrue(self.execute_repair()['hard_pass'])
        self.review('repair', repair_assessment=self.assessment())
        self.assembly()

    def test_feedback_is_required_and_normal_feedback_adds_no_handoff(self):
        self.candidate()
        with self.assertRaises(ValueError):
            self.review('candidates')
        self.assertEqual(self.state.latest('candidates')['status'], 'awaiting_review')
        self.review('candidates', downstream_feedback=self.feedback())
        self.assertEqual(self.state.next_stage(), 'repair')
        self.assertIsNone(self.state.data['pending'])
        self.assertEqual(self.state.data['downstream_feedback'][0]['basis'], collaboration.basis(self.state))

    def test_major_feedback_blocks_repair_until_global_direction(self):
        self.candidate()
        self.review('candidates', downstream_feedback=self.feedback('major'))
        self.assertEqual(self.state.role(), 'global')
        self.assertEqual(self.state.data['pending']['kind'], 'escalation')
        with self.assertRaises(PermissionError):
            self.controller.execute('assembly', 'propose_region', dict(proposal=self.proposal()))
        self.controller.execute('global', 'resume_specialist', dict(directive='Diagnose local versus upstream cause before any editing.'))
        self.assertEqual(self.state.role(), 'assembly')

    def test_feedback_requires_B_evidence_and_cannot_hide_uncertainty(self):
        self.candidate()
        for change in (dict(evidence_ids=['solid_000']), dict(evidence_ids=['invented']), dict(usability='uncertain')):
            feedback = dict(self.feedback(), **change)
            with self.assertRaises(ValueError):
                self.review('candidates', downstream_feedback=feedback)
        self.assertNotIn('downstream_feedback', self.state.data)

    def test_early_joint_diagnostic_can_escalate_before_candidate_freeze(self):
        result = self.backend.diagnostic('assembly', kind='inspect_b')
        self.assertEqual(result['status'], 'completed')
        self.controller.execute('assembly', 'escalate', dict(reason='Usability is uncertain.', target_stage='solid',
            suggested_action='Review whether the supported body permits the intended interface.',
            downstream_feedback=dict(usability='uncertain', severity='major', hypothesis='Need upstream structure diagnosis.',
                repair_direction='Inspect before editing.', preservation_risks='Blind carving could damage the body.',
                evidence_ids=[result['id']])))
        self.assertIsNone(self.state.latest('candidates'))
        self.assertEqual(self.state.role(), 'global')

    def test_region_requires_plan_and_approval_checks(self):
        self.accept_candidate()
        proposal = self.proposal()
        proposal.pop('repair_plan')
        with self.assertRaises(ValueError):
            self.controller.execute('assembly', 'propose_region', dict(proposal=proposal))
        result = self.controller.execute('assembly', 'propose_region', dict(proposal=self.proposal()))
        with self.assertRaises(ValueError):
            self.controller.execute('global', 'review_region', dict(region_id=result['region']['region_id'], accepted=True, reason='Approve'))
        self.assertEqual(self.state.data['regions'][-1]['status'], 'awaiting_global_review')

    def test_approved_operation_cannot_be_changed_inside_same_region(self):
        self.accept_candidate()
        self.approve_region()
        count = len(self.state.data['attempts'])
        for args in (dict(operation='default', parameters={'repair_operation': 'legacy_sphere_cavity'}),
                dict(operation='novel', code='print("different")'), dict(operation='approved', parameters={'repair_operation': 'identity'}),
                dict(operation='import')):
            with self.assertRaises(ValueError):
                self.backend.execute('assembly', 'repair', **args)
        self.assertEqual(len(self.state.data['attempts']), count)

    def test_region_or_B_change_invalidates_approval(self):
        self.accept_candidate()
        region = self.approve_region()
        original = copy.deepcopy(region['volumes'])
        region['volumes'][0]['bounds_mm'][0][0] -= 2
        with self.assertRaises(ValueError):
            self.execute_repair()
        region['volumes'] = original
        with (self.run / 'input_B/B_full.ply').open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaises(ValueError):
            self.execute_repair()

    def test_upstream_rollback_retires_preference_without_deleting_versions(self):
        self.accept_candidate()
        self.state.data['versions'] = [dict(id='version_000', eligible=True, basis=collaboration.basis(self.state))]
        self.state.data['preferred_version'] = 'version_000'
        self.state.data['pending'] = dict(kind='escalation', source_role='assembly')
        self.state.rollback('global', 'candidates', 'Reconsider the interface', 'Measure joint interfaces on current evidence again.')
        self.assertIsNone(self.state.data['preferred_version'])
        self.assertEqual(len(self.state.data['versions']), 1)
        self.assertFalse(collaboration.snapshot(self.state)['versions'][0]['compatible'])
        with self.assertRaises(ValueError):
            collaboration.version(self.state, 'version_000')

    def test_repair_has_independent_numeric_and_same_camera_comparison(self):
        self.accept_candidate()
        self.approve_region()
        result = self.execute_repair()
        self.assertTrue(result['hard_pass'])
        comparison = self.state.latest('repair')['receipt']['repair_comparison']
        self.assertTrue(comparison['independent_inspection'])
        self.assertEqual(comparison['added_mm3'], 0)
        self.assertEqual(comparison['removed_mm3'], 0)
        with Image.open(comparison['same_camera_comparison']) as image:
            self.assertEqual(image.size, (768, 560))
        self.assertTrue(comparison['semantic_preservation_not_certified'])

    def test_repair_reviews_exact_plan_and_rejects_damage(self):
        self.accept_candidate()
        self.approve_region()
        self.execute_repair()
        with self.assertRaises(ValueError):
            self.review('repair')
        malformed = self.assessment()
        malformed['checks'] = {'invented': 'pass'}
        with self.assertRaises(ValueError):
            self.review('repair', repair_assessment=malformed)
        result = self.review('repair', repair_assessment=self.assessment(preservation='degraded'))
        self.assertEqual(result['status'], 'rejected')
        self.assertEqual(self.state.next_stage(), 'repair')

    def test_same_plan_infrastructure_reinspection_preserves_geometry(self):
        self.accept_candidate()
        self.approve_region()
        self.execute_repair()
        attempt = self.state.latest('repair')
        self.state.review('assembly', 'repair', attempt['artifact_hash'], {'edit_fidelity': False},
            'Synthetic inspection environment failure', [], repair_assessment=self.assessment())
        root = self.backend.root(attempt)
        save(root / 'failure.json', dict(error_type='ModuleNotFoundError', reason="No module named 'numba'"))
        attempt['files'] = manifest(root)
        attempt['artifact_hash'] = object_hash(attempt['files'])
        self.state.commit()
        checksum = digest(root / 'outputs/stage_repair/repaired.npz')
        result = self.backend.execute('assembly', 'repair', operation='reinspect', plan=dict(
            cause='Recorded inspection environment failure', change='Reinspect unchanged output',
            expected_check='Fresh independent geometry inspection', evidence_ids=[attempt['id']]))
        self.assertTrue(result['hard_pass'], self.state.latest('repair')['receipt'])
        self.assertEqual(result['status'], 'awaiting_review')
        self.assertEqual(checksum, digest(self.backend.root(self.state.latest('repair')) / 'outputs/stage_repair/repaired.npz'))
        self.assertEqual(attempt['status'], 'rejected')

    def test_collaboration_context_stays_out_of_upstream_roles(self):
        self.accept_candidate()
        for role in ('mm', 'trellis', 'assembly'):
            body = json.loads(self.controller.snapshot(role)[1]['content'][0]['text'])
            self.assertTrue(body['v1_collaboration_enabled'])
            self.assertEqual('collaboration' in body, role == 'assembly')
        self.state.data['pending'] = dict(kind='escalation', source_role='assembly')
        body = json.loads(self.controller.snapshot('global')[1]['content'][0]['text'])
        self.assertEqual(body['collaboration']['workflow_version'], 'v1')

    def test_independent_comparison_does_not_trust_passing_executor_summary(self):
        self.accept_candidate()
        region = self.approve_region()
        self.execute_repair()
        root = self.backend.root(self.state.latest('repair'))
        arrays = np.load(root / 'outputs/stage_repair/repaired.npz')
        vertices = arrays['vertices'].copy()
        vertices[np.argmax(vertices[:, 0]), 0] += 6
        np.savez_compressed(root / 'outputs/stage_repair/repaired.npz', vertices=vertices, faces=arrays['faces'])
        self.assertTrue(read(root / 'outputs/stage_repair/results.json')['passed'])
        output = root / 'tamper_inspection'
        output.mkdir()
        from repair_comparison import inspect_repair
        comparison = inspect_repair(root, region, output)
        self.assertFalse(comparison['region_check']['passed'])
        self.assertGreater(comparison['region_check']['outside_approved_region_mm3'], 0)

    def test_novel_program_is_bound_to_approval_and_executed_unchanged(self):
        self.accept_candidate()
        program = "from shutil import copyfile\ncopyfile('/input/outputs/solid_repair_final/raw.npz', '/work/repaired.npz')\n"
        self.controller.execute('assembly', 'retrieve_methods', dict(symptoms=['preservation']))
        region = self.approve_region(dict(operation='novel', code=program, reuse_diagnostics=[]))
        with self.assertRaises(ValueError):
            self.backend.execute('assembly', 'repair', operation='novel', code=program + '\n')
        result = self.execute_repair()
        self.assertTrue(result['hard_pass'], self.state.latest('repair')['receipt'])
        self.assertEqual(region['repair_plan']['execution']['code'], program)
        shown = collaboration.public_region(region)
        self.assertNotIn('code', shown['repair_plan']['execution'])
        self.assertEqual(shown['repair_plan']['execution']['code_sha256'], object_hash(program))

    def test_actual_full_pipeline_requires_explicit_version_choice(self):
        self.candidate(real=True)
        self.assertTrue(self.state.latest('candidates')['joint_AB_observed'])
        self.review('candidates', downstream_feedback=self.feedback())
        self.approve_region()
        self.execute_repair()
        self.review('repair', repair_assessment=self.assessment())
        self.assembly()
        with self.assertRaises(ValueError):
            self.controller.execute('global', 'approve_handoff', dict(accepted=True, reason='Finish'))
        self.controller.execute('global', 'approve_handoff', dict(accepted=True, reason='Fit and structure reviewed.', version_choice='prefer_current'))
        self.assertEqual(self.state.data['status'], 'complete')
        self.assertEqual(self.state.data['preferred_version'], 'version_000')
        self.assertEqual(self.state.data['versions'][0]['comparison']['measured_baseline'], None)

    def test_no_measured_baseline_cannot_claim_fit_improvement(self):
        self.accept_candidate()
        self.approve_region()
        self.execute_repair()
        self.review('repair', repair_assessment=self.assessment())
        with self.assertRaises(ValueError):
            self.assembly(fit='improved')
        self.assertEqual(self.state.latest('assembly')['status'], 'awaiting_review')

    def test_degraded_structure_cannot_complete_despite_passing_collision(self):
        self.accept_candidate()
        self.approve_region()
        self.execute_repair()
        self.review('repair', repair_assessment=self.assessment())
        self.assembly(structure='degraded')
        self.assertFalse(self.state.data['versions'][0]['eligible'])
        with self.assertRaises(ValueError):
            self.controller.execute('global', 'approve_handoff', dict(accepted=True, reason='Collision passed', version_choice='prefer_current'))
        self.controller.execute('global', 'approve_handoff', dict(accepted=False, reason='Preserve as alternative only.', version_choice='retain_alternative'))
        self.assertNotIn('preferred_version', self.state.data)
        self.assertEqual(self.state.data['status'], 'active')

    def test_unknown_plan_checks_do_not_certify_final_recovery(self):
        self.accept_candidate()
        self.approve_region()
        self.execute_repair()
        self.review('repair', repair_assessment=self.assessment(verdict='unknown'))
        self.assembly()
        self.assertFalse(self.state.data['versions'][0]['eligible'])

    def test_retained_version_restores_bytes_but_requires_fresh_checks(self):
        self.finish_to_handoff()
        self.controller.execute('global', 'approve_handoff', dict(accepted=False, reason='Retain baseline before further investigation.', version_choice='retain_preferred'))
        original = self.state.data['versions'][0]
        source = self.backend.version_source(original['id'])
        checksum = digest(source / 'outputs/stage_repair/repaired.npz')
        self.controller.execute('global', 'restore_version', dict(version_id=original['id'], reason='Keep the measured baseline.',
            directive='Restore the retained model through a new region plan and independent checks.'))
        self.assertEqual(self.state.next_stage(), 'repair')
        self.assertEqual(self.state.data['regions'][-1]['status'], 'invalidated')
        with self.assertRaises(ValueError):
            self.execute_repair()
        self.approve_region(dict(operation='restore', version_id=original['id']))
        result = self.execute_repair(plan=dict(cause='Retain proven baseline', change='Restore exact prior repair bytes',
            expected_check='Fresh geometry and assembly checks', evidence_ids=[original['repair_attempt']]))
        self.assertTrue(result['hard_pass'], self.state.latest('repair')['receipt'])
        current = self.backend.root(self.state.latest('repair'))
        np.testing.assert_array_equal(np.load(current / 'outputs/stage_repair/repaired.npz')['vertices'],
            np.load(source / 'outputs/stage_repair/repaired.npz')['vertices'])
        self.assertEqual(checksum, digest(source / 'outputs/stage_repair/repaired.npz'))
        self.assertEqual(checksum, digest(current / 'outputs/stage_repair/repaired.npz'))
        self.assertEqual(self.state.latest('repair')['status'], 'awaiting_review')
        self.review('repair', repair_assessment=self.assessment())
        self.assembly(fit='equivalent')
        self.assertEqual(self.state.data['preferred_version'], original['id'])
        self.controller.execute('global', 'approve_handoff', dict(accepted=True, reason='Fresh checks passed.', version_choice='prefer_current'))
        self.assertEqual(self.state.data['preferred_version'], 'version_001')
        self.assertEqual(len(self.state.data['versions']), 2)

    def test_restore_rejects_tampered_artifacts_before_rollback(self):
        self.finish_to_handoff()
        self.controller.execute('global', 'approve_handoff', dict(accepted=False, reason='Retain this checkpoint.', version_choice='retain_preferred'))
        root = self.backend.version_source('version_000')
        (root / 'outputs/stage_repair/repaired.npz').write_bytes(b'tampered')
        before = copy.deepcopy(self.state.data)
        with self.assertRaises(ValueError):
            self.controller.execute('global', 'restore_version', dict(version_id='version_000', reason='Restore', directive='Restore and check the retained version.'))
        self.assertEqual(before, self.state.data)


if __name__ == '__main__':
    unittest.main()
