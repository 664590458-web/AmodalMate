import copy
import json
from pathlib import Path
import shutil
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import trimesh

from common import HERE, digest, load, manifest, object_hash, read, save
import body_repair_guidance_v1 as policy
import resource_budget
from state import State
import test_method_memory_v1 as fixtures


def body(kind='consistent', route='none'):
    return dict(classification=kind, evidence='Compare supported principal face and outer contour; local markings leave them unchanged.', repair_action=route)


class BodyReviewTests(unittest.TestCase):
    def setUp(self):
        fixtures.IntegrationTests.setUp(self)
        shutil.rmtree(self.directory / 'memory')
        shutil.copytree(self.master, self.directory / 'memory')
        self.state.spec.update(mm_geometry_prior_v1=True, mm_geometry_reasoning_v1=True,
            resource_limits=dict(model_requests=120, reported_tokens=4000000, elapsed_seconds=10800,
                                 mm_attempts=2, trellis_attempts=2))
        save(self.directory / 'spec.json', self.state.spec)
        self.state.data['spec_hash'] = object_hash(self.state.spec)
        self.state.commit()
        inputs = self.directory / 'input_A'
        inputs.mkdir()
        for name in ('A_occluded.png', 'A_visible_white.png'):
            Image.new('RGB', (64, 64), 'white').save(inputs / name)
        for name in ('A_visible_mask.png', 'occluder_mask.png'):
            Image.new('L', (64, 64), 0).save(inputs / name)
        save(inputs / 'camera.json', {})
        (inputs / 'prompt.txt').write_text('Complete visible A.')
        partner = self.directory / 'input_B'
        partner.mkdir()
        trimesh.creation.box(extents=[3, 4, 1]).export(partner / 'B_full.ply')
        save(self.directory / 'inputs.json', dict(A=manifest(inputs), B=manifest(partner)))

    def enable(self):
        policy.initialize_body_review(lambda: self.directory)
        self.controller = policy.Controller(self.directory)
        self.state = self.controller.state

    def produce(self, stage='mm', hard_pass=True):
        plan = None
        previous = self.state.latest(stage)
        if previous:
            plan = dict(cause='Previous body defect', change='Changed synthetic trial', expected_check='Compare body', evidence_ids=[previous['id']])
        attempt = self.state.begin('mm' if stage == 'mm' else 'trellis', stage, 'default', plan)
        root = self.controller.backend.prepare(attempt)
        if stage == 'mm':
            output = root / 'outputs/mm'
            output.mkdir(exist_ok=True)
            Image.new('RGB', (64, 64), 'white').save(output / 'A_completed.png')
        else:
            output = root / 'outputs/G4'
            output.mkdir(exist_ok=True)
            mesh = trimesh.creation.box()
            np.savez_compressed(output / 'raw.npz', vertices=mesh.vertices, faces=mesh.faces)
        self.state.produced(attempt, dict(hard_pass=hard_pass, media=[]), manifest(root))
        return attempt

    def review(self, stage='mm', accepted=True, description=None):
        attempt = self.state.latest(stage)
        return self.controller.execute('mm' if stage == 'mm' else 'trellis', 'review_stage', dict(
            stage=stage, token=attempt['artifact_hash'], verdicts=dict(body_consistency=accepted, target_intent=accepted),
            reason='Compare actual supported body and current result.', symptoms=[], body_assessment=description or body()))

    def partner(self):
        record = policy.partner_evidence(self.state)
        return dict(token=record['token'], observations=['B has broad planar faces.'],
                    constraints=['A needs a compatible supported mating region.'], uncertainties=['B alone does not establish hidden A shape.'])

    def handoff(self):
        return self.controller.execute('global', 'approve_handoff', dict(accepted=True,
            reason='Supported main body and partner interpretation reviewed.', body_assessment=body(), partner_review=self.partner()))

    def trellis_rejected_twice(self):
        self.produce()
        self.review()
        self.handoff()
        for unused in range(2):
            self.produce('trellis')
            self.review('trellis', False, body('main_shape_defect', 'mesh_geometry'))

    def test_initialize_freezes_policy_and_preserves_limits(self):
        before = copy.deepcopy(self.state.spec)
        self.enable()
        self.assertEqual(self.state.spec[policy.POLICY], policy.policy_binding())
        for key in ('resource_limits', 'numerical', 'generation_authorized'):
            self.assertEqual(before[key], self.state.spec[key])
        for filename, checksum in read(self.directory / 'release.json')['files'].items():
            self.assertEqual(digest(filename), checksum)

    def test_cannot_upgrade_historical_run(self):
        with self.assertRaises(ValueError):
            policy.Controller(self.directory)
        self.enable()
        self.produce()
        before = digest(self.directory / 'state.json'), digest(self.directory / 'spec.json')
        with self.assertRaises(ValueError):
            policy.initialize_body_review(lambda: self.directory)
        self.assertEqual(before, (digest(self.directory / 'state.json'), digest(self.directory / 'spec.json')))

    def test_main_defect_cannot_pass_or_omit_repair_direction(self):
        self.enable()
        self.produce()
        for value in (body('main_shape_defect', 'mm_geometry_prior'), body('unresolved', 'diagnose_geometry')):
            with self.assertRaisesRegex(ValueError, 'cannot be accepted'):
                self.review(description=value)
        with self.assertRaisesRegex(ValueError, 'repair or targeted'):
            self.review(accepted=False, description=body('main_shape_defect'))
        self.assertEqual(self.state.latest('mm')['status'], 'awaiting_review')

    def test_local_detail_passes_existing_review(self):
        self.enable()
        self.produce()
        result = self.review(description=body('local_detail'))
        self.assertEqual(result['status'], 'accepted')
        self.assertEqual(self.state.data['pending']['kind'], 'handoff')

    def test_hard_failure_not_overridden_by_body_assessment(self):
        self.enable()
        self.produce(hard_pass=False)
        result = self.review()
        self.assertEqual(result['status'], 'rejected')
        self.assertIsNone(result['geometric_repair_option'])

    def test_mm_rejection_exposes_actual_prior_operation(self):
        self.enable()
        self.produce()
        result = self.review(accepted=False, description=body('main_shape_defect', 'mm_geometry_prior'))
        self.assertEqual(result['status'], 'rejected')
        self.assertEqual(result['geometric_repair_option']['parameters'], {'prior': 'agent_geometry_v1'})
        self.assertEqual(self.state.data['status'], 'active')

    def test_global_gets_actual_B_but_mm_does_not(self):
        self.enable()
        self.produce()
        self.review()
        global_messages = self.controller.snapshot('global')
        global_context = json.loads(global_messages[1]['content'][-1]['text'])
        self.assertEqual(global_context['global_partner_evidence']['B_sha256'], digest(self.directory / 'input_B/B_full.ply'))
        mm_messages = self.controller.snapshot('mm')
        mm_context = json.loads(mm_messages[1]['content'][-1]['text'])
        self.assertNotIn('global_partner_evidence', mm_context)
        self.assertIsNone(mm_context['global_partner_guidance'])
        with Image.open(self.directory / 'body_partner_review/views.jpg') as image:
            self.assertEqual(image.size, (1152, 816))

    def test_global_handoff_requires_current_partner_evidence(self):
        self.enable()
        self.produce()
        self.review()
        bad = dict(self.partner(), token='stale')
        with self.assertRaisesRegex(ValueError, 'stale'):
            self.controller.execute('global', 'approve_handoff', dict(accepted=True, reason='Test', body_assessment=body(), partner_review=bad))
        self.handoff()
        self.assertEqual(self.state.role(), 'trellis')
        self.assertEqual(len(self.state.data['body_handoff_reviews']), 1)

    def test_partner_cache_bound_to_B_and_image(self):
        self.enable()
        first = policy.partner_evidence(self.state)
        with patch('body_partner_evidence_v1.load', side_effect=AssertionError('No rerender')):
            self.assertEqual(first, policy.partner_evidence(self.state))
        (self.directory / 'body_partner_review/views.jpg').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'evidence changed'):
            policy.partner_evidence(self.state)

    def test_B_mutation_is_not_a_cache_refresh(self):
        self.enable()
        policy.partner_evidence(self.state)
        (self.directory / 'input_B/B_full.ply').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Frozen artifact changed'):
            policy.partner_evidence(self.state)

    def test_global_rollback_passes_explicit_versioned_guidance(self):
        self.enable()
        self.produce()
        self.review()
        self.controller.execute('global', 'rollback', dict(target='mm', reason='Main plane changed.',
            directive='Use the observed face to formulate and test a geometry-prior correction.', b_guidance=self.partner()))
        self.assertEqual(self.state.role(), 'mm')
        guidance = policy.current_guidance(self.state)
        self.assertFalse(guidance['raw_B_forwarded'])
        self.assertEqual(guidance['author'], 'global')
        self.assertEqual(self.state.latest('mm')['status'], 'invalidated')
        self.state.latest('mm')['artifact_hash'] = 'new-output'
        self.assertIsNone(policy.current_guidance(self.state))

    def test_guidance_cannot_be_sent_to_other_role_or_by_mm(self):
        self.enable()
        self.produce()
        with self.assertRaises(PermissionError):
            self.controller.execute('mm', 'escalate', dict(reason='Need evidence', b_guidance=self.partner()))
        self.review()
        with self.assertRaises(PermissionError):
            self.controller.execute('global', 'consult_role', dict(role='trellis', symptoms=['shape'], b_guidance=self.partner()))

    def test_two_generations_do_not_block_cpu_mesh_repair(self):
        self.enable()
        self.trellis_rejected_twice()
        self.assertEqual(policy.check_budget(self.state, 'trellis', operation='default')['observed'], 2)
        self.assertIsNone(policy.check_budget(self.state, 'trellis', operation='novel'))
        self.assertIsNone(policy.check_budget(self.state, 'trellis', operation='known'))
        self.assertIsNone(policy.check_budget(self.state, 'trellis', operation='reinspect'))
        self.assertEqual(resource_budget.check(self.state, 'trellis', operation='novel')['observed'], 2)

    def test_cpu_repair_runs_sandbox_and_independent_inspection_after_budget(self):
        self.enable()
        self.trellis_rejected_twice()
        self.controller.execute('trellis', 'retrieve_methods', dict(symptoms=['main_shape_mismatch']))
        source = self.state.latest('trellis')
        plan = dict(cause='Synthetic already measured mesh retained for execution regression only.',
            change='Copy current mesh through CPU sandbox; this is not a semantic repair success.',
            expected_check='Original independent finite mesh check and fresh specialist review.', evidence_ids=[source['id']])
        code = 'from shutil import copyfile\ncopyfile("/input/outputs/G4/raw.npz", "/work/repaired.npz")\n'
        result = self.controller.execute('trellis', 'execute_stage', dict(stage='trellis', operation='novel', plan=plan, code=code))
        self.assertEqual(result['status'], 'awaiting_review', result)
        self.assertTrue(result['hard_pass'], self.state.latest('trellis')['receipt'])
        self.assertEqual(self.state.latest('trellis')['operation'], 'novel')
        self.assertEqual(policy.check_budget(self.state, 'trellis', operation='default')['observed'], 2)

    def test_total_wall_budget_still_applies_to_cpu_repair(self):
        self.enable()
        self.state.data['transactions'] = [dict(started_at=0)]
        result = policy.check_budget(self.state, 'trellis', operation='novel', now=20000)
        self.assertEqual(result['limit'], 'elapsed_seconds')

    def test_execute_known_dispatch_is_not_counted_as_default_generation(self):
        self.enable()
        self.trellis_rejected_twice()
        def dispatch(instance, role, action, args):
            self.assertEqual(action, 'execute_known')
            return dict(stop=resource_budget.check(instance.state, 'trellis', operation=None))
        with patch.object(policy.ReliableController, 'execute', dispatch):
            result = self.controller.execute('trellis', 'execute_known', dict(id='test_method'))
        self.assertIsNone(result['stop'])
        self.assertIs(resource_budget.check, policy.BASE_BUDGET_CHECK)

    def test_import_and_cpu_attempts_do_not_consume_new_generation_allowance(self):
        self.enable()
        self.state.data['attempts'] = [dict(stage='trellis', operation=operation) for operation in ('import', 'novel', 'known', 'reinspect')]
        self.assertIsNone(policy.check_budget(self.state, 'trellis', operation='default'))

    def test_global_cannot_accept_main_defect_even_with_valid_B_review(self):
        self.enable()
        self.produce()
        self.review()
        with self.assertRaisesRegex(ValueError, 'cannot be accepted'):
            self.controller.execute('global', 'approve_handoff', dict(accepted=True, reason='B can cover it',
                body_assessment=body('main_shape_defect', 'mm_geometry_prior'), partner_review=self.partner()))
        self.assertNotIn('mm', self.state.data['handoffs'])

    def test_B_guidance_snapshot_is_explicit_and_not_raw_B(self):
        self.enable()
        self.produce()
        self.review()
        self.controller.execute('global', 'rollback', dict(target='mm', reason='Review principal face',
            directive='Use geometric correction to continue the supported principal face.', b_guidance=self.partner()))
        messages = self.controller.snapshot('mm')
        context = json.loads(messages[1]['content'][-1]['text'])
        self.assertEqual(context['global_partner_guidance']['constraints'], self.partner()['constraints'])
        self.assertNotIn('global_partner_evidence', context)
        self.assertFalse(context['global_partner_guidance']['raw_B_forwarded'])
        workspace = self.controller.backend.root(self.state.latest('mm'))
        self.assertFalse((workspace / 'inputs/B_full.ply').exists())

    def test_bundled_task_card_does_not_bypass_review_and_remains_B_exposed(self):
        self.enable()
        self.produce()
        self.review()
        identity = self.state.latest('mm')['id']
        card = dict(expected_revision=0, confirmed=[dict(text='Visible body reviewed.', evidence_ids=[identity])],
            uncertain=[], obstacle='Partner relationship still needs assembly checks.',
            next_step=dict(owner='trellis', action='Generate coherent body', expected_check='Review actual main geometry'),
            evidence_ids=[identity])
        result = self.controller.execute('global', 'approve_handoff', dict(accepted=True, reason='Body checked',
            body_assessment=body(), partner_review=self.partner(), task_card=card))
        self.assertEqual(result['next_role'], 'trellis')
        self.assertTrue(self.state.data['task_cards'][-1]['B_informed'])

    def test_standalone_entry_uses_new_initializer_without_changing_old_entry(self):
        entry = load('tested_body_single_entry', HERE / 'run_body_repair_guidance_v1.py')
        previous = entry.original.LiveController, entry.original.initialize_delivery
        def inspect(arguments):
            self.assertEqual(arguments, ['status'])
            self.assertEqual(entry.original.LiveController, entry.LiveController)
            self.assertEqual(entry.original.initialize_delivery, policy.initialize_body_review)
        with patch.object(entry.original, 'main', side_effect=inspect):
            entry.main(['status'])
        self.assertEqual(previous, (entry.original.LiveController, entry.original.initialize_delivery))

    def test_regeneration_requires_specific_reason(self):
        with self.assertRaises(ValueError):
            policy.assessment(body('main_shape_defect', 'targeted_regeneration'), 'trellis', False)
        accepted = policy.assessment(dict(body('main_shape_defect', 'targeted_regeneration'),
            repair_reason='Missing supported body spans the input; no retained surfaces support a local reconstruction.'), 'trellis', False)
        self.assertIn('repair_reason', accepted)

    def test_work_package_cannot_hide_main_defect_pass(self):
        self.enable()
        self.produce()
        steps = [dict(action='review_stage', arguments=dict(stage='mm', token=self.state.latest('mm')['artifact_hash'],
            verdicts=dict(body_consistency=True, target_intent=True), reason='Unknown detail', symptoms=[],
            body_assessment=body('main_shape_defect', 'mm_geometry_prior'))),
            dict(action='execute_stage', arguments=dict(stage='trellis', operation='default', parameters={}))]
        result = self.controller.execute('mm', 'execute_stage', dict(stage='mm', operation='work_package', parameters=dict(steps=steps)))
        self.assertEqual(result['status'], 'work_package_stopped')
        self.assertIsNone(self.state.latest('trellis'))

    def test_geometry_pause_requires_repair_disposition(self):
        self.enable()
        self.produce()
        self.review(accepted=False, description=body('main_shape_defect', 'mm_geometry_prior'))
        self.controller.execute('mm', 'pause_task', dict(reason='Need global repair guidance'))
        with self.assertRaisesRegex(ValueError, 'explain attempted repair'):
            self.controller.execute('global', 'pause_task', dict(reason='No more generations'))
        with self.assertRaisesRegex(ValueError, 'No executed geometric repair'):
            self.controller.execute('global', 'pause_task', dict(reason='Done', repair_disposition=dict(attempted=True, reason='Claimed repair')))
        result = self.controller.execute('global', 'pause_task', dict(reason='Insufficient visible geometry',
            repair_disposition=dict(attempted=False, reason='No supported visible plane or curved boundary constrains a meaningful geometric trial.')))
        self.assertEqual(result['status'], 'paused_needs_evidence')

    def test_serial_entry_uses_new_policy_and_preserves_old_entry(self):
        entry = load('test_serial_body_entry', HERE / 'ops/serial_body_repair_v1.py')
        original_controller, original_file = entry.original.Controller, entry.original.__file__
        def inspect():
            self.assertEqual(entry.original.Controller, entry.Controller)
            self.assertEqual(entry.original.__file__, entry.__file__)
            self.assertEqual(entry.reliability.initialize_reliability, policy.initialize_body_review)
        with patch.object(entry.original, 'main', side_effect=inspect):
            entry.main()
        self.assertIs(entry.original.Controller, original_controller)
        self.assertEqual(entry.original.__file__, original_file)


if __name__ == '__main__':
    unittest.main()
