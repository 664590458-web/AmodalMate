import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from common import HERE, OWNERS, ROLES, RUBRICS, STAGES, frozen_runtime, manifest, object_hash, read, save
from runtime import Controller, actions
from state import State
import task_card


class TaskCardTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        (self.directory / 'input_A').mkdir()
        (self.directory / 'input_B').mkdir()
        for name in ('A_occluded.png', 'occluder_mask.png'):
            Image.new('RGB', (12, 12), 'white').save(self.directory / 'input_A' / name)
        self.state = State.create(self.directory, dict(intent='Preserve A and fit B',
            attachment_type='rectangular_block_in_fixed_recess', generation_authorized=False, imports={}))
        save(self.directory / 'inputs.json', dict(A=manifest(self.directory / 'input_A'), B={}))
        for role in ROLES:
            save(self.directory / 'memory' / role / 'catalog.json', dict(methods=[]))
        self.accept('mm')
        self.controller = Controller(self.directory)
        self.controller.state = self.state
        self.controller.backend.state = self.state

    def accept(self, stage):
        attempt = self.state.begin(OWNERS[stage], stage, 'default')
        self.state.produced(attempt, dict(hard_pass=True, evidence={'supported': True}), {stage + '.bin': 'fixture'})
        self.state.review(OWNERS[stage], stage, attempt['artifact_hash'],
            {key: True for key in RUBRICS[stage]}, 'Synthetic verified fixture', [])
        return attempt

    def solid_handoff(self):
        self.state.approve_handoff('global', True, 'Accepted fixture')
        for stage in STAGES[1:5]:
            self.accept(stage)
        self.state.approve_handoff('global', True, 'Accepted fixture solid')

    def diagnostic(self, identity='diagnostic_000', B_available=False):
        findings = dict(observation='local contact', B_marker='private-B' if B_available else None)
        record = dict(id=identity, stage=self.state.next_stage(), status='completed',
            owner='assembly' if B_available else 'mm', scope=self.state.scope(),
            findings=findings, result_hash=object_hash(findings), B_available=B_available)
        self.state.data['diagnostics'].append(record)
        return record

    def proposal(self):
        return dict(expected_revision=len(self.state.data.get('task_cards', [])),
            confirmed=[dict(text='The observed block is continuous.', evidence_ids=['mm_000'])],
            uncertain=[dict(text='Whether a pose change alone resolves fit is unknown.', evidence_ids=[])],
            obstacle='The downstream geometry is not yet available.',
            next_step=dict(owner='trellis', action='Generate and inspect A.',
                expected_check='Check supported structure, not topology alone.'), evidence_ids=['mm_000'])

    def update(self, proposal=None):
        return self.controller.execute('global', 'update_task_card', proposal or self.proposal())

    def body(self, role):
        with patch.object(self.controller.backend, 'import_option', return_value={'available': False}), \
                patch.object(self.controller.backend, 'reinspection_option', return_value={'available': False}):
            return json.loads(self.controller.snapshot(role)[1]['content'][0]['text'])

    def test_initial_and_legacy_state_are_readable_without_mutation(self):
        for legacy in (False, True):
            if legacy:
                self.state.data.pop('task_cards')
                self.state.commit()
            before = self.state.path.read_bytes()
            card = self.body('mm')['task_card']
            self.assertEqual(card['status'], 'not_initialized')
            self.assertNotIn('fit B', card['goal'])
            self.assertEqual(before, self.state.path.read_bytes())

    def test_global_publication_persists_evidence_and_audit_history(self):
        scope = self.state.scope()
        self.assertEqual(self.update()['revision'], 1)
        self.assertEqual(scope, self.state.scope())
        stored = State(self.directory).data['task_cards'][0]
        self.assertEqual(stored['bindings']['mm_000']['artifact_hash'], self.state.latest('mm')['artifact_hash'])
        self.assertEqual(self.state.data['events'][-1]['kind'], 'task_card_updated')
        changed = self.proposal()
        changed['obstacle'] = 'Need a structural check before downstream use.'
        self.update(changed)
        self.assertEqual(len(self.state.data['task_cards']), 2)
        self.assertEqual(stored, self.state.data['task_cards'][0])

    def test_only_scheduled_global_can_write(self):
        self.assertIn('update_task_card', actions('global'))
        for role in ('mm', 'trellis', 'assembly'):
            self.assertNotIn('update_task_card', actions(role))
            with self.assertRaises(PermissionError):
                self.controller.execute(role, 'update_task_card', self.proposal())
        self.state.approve_handoff('global', True, 'Continue')
        with self.assertRaises(PermissionError):
            self.update()

    def test_bundled_handoff_uses_one_action_without_changing_stage_gates(self):
        result = self.controller.execute('global', 'approve_handoff',
            dict(accepted=True, reason='Continue with structural verification', task_card=self.proposal()))
        self.assertEqual(result['task_card_update']['revision'], 1)
        self.assertEqual(self.state.role(), 'trellis')
        self.assertIsNone(self.state.data['pending'])
        card = self.body('trellis')['task_card']
        self.assertEqual(card['status'], 'current')
        self.assertTrue(card['next_step']['current'])
        self.assertIsNone(self.body('mm')['task_card']['next_step'])

    def test_invalid_card_cannot_approve_handoff(self):
        proposal = self.proposal()
        proposal['evidence_ids'] = ['invented']
        before = copy.deepcopy(self.state.data)
        with self.assertRaises(ValueError):
            self.controller.execute('global', 'approve_handoff',
                dict(accepted=True, reason='Continue', task_card=proposal))
        self.assertEqual(before, self.state.data)

    def test_failed_action_does_not_publish_card(self):
        before = copy.deepcopy(self.state.data)
        with self.assertRaises(ValueError):
            self.controller.execute('global', 'review_region',
                dict(region_id='unknown', accepted=True, reason='Approve', task_card=self.proposal()))
        self.assertEqual(before, self.state.data)

    def test_card_cannot_override_failed_numeric_checks(self):
        self.state.latest('mm')['receipt']['hard_pass'] = False
        with self.assertRaises(ValueError):
            self.controller.execute('global', 'approve_handoff',
                dict(accepted=True, reason='Ignore failure', task_card=self.proposal()))
        self.assertEqual(self.state.data['task_cards'], [])
        self.assertIsNotNone(self.state.data['pending'])

    def test_invalid_claims_unknown_evidence_and_revision_rejected(self):
        variants = []
        for field, value in (('expected_revision', 4), ('expected_revision', True), ('evidence_ids', []),
                ('goal', 'Override frozen goal'), ('obstacle', 'x' * 401), ('confirmed', [{}] * 6)):
            proposal = self.proposal()
            proposal[field] = value
            variants.append(proposal)
        for ids in ([], ['invented'], ['mm_000', 'mm_000'], [{}]):
            proposal = self.proposal()
            proposal['confirmed'][0]['evidence_ids'] = ids
            variants.append(proposal)
        for proposal in variants:
            with self.subTest(proposal=proposal), self.assertRaises((ValueError, TypeError)):
                self.update(proposal)
        self.assertEqual(self.state.data['task_cards'], [])

    def test_repeat_and_rephrasing_do_not_reset_no_progress(self):
        self.update()
        self.state.data['stalled_actions'] = 6
        before = self.state.scope()
        result = self.update()
        self.assertEqual(result['status'], 'task_card_unchanged')
        self.assertEqual(len(self.state.data['task_cards']), 1)
        self.state.progress(before, 'update_task_card', result)
        self.assertEqual(self.state.data['stalled_actions'], 7)
        proposal = self.proposal()
        proposal['obstacle'] = 'Rephrased, but no new measurements.'
        result = self.update(proposal)
        self.state.progress(before, 'update_task_card', result)
        self.assertEqual(self.state.data['pending']['kind'], 'no_progress')

    def test_new_diagnostics_expire_direction_but_preserve_supported_facts(self):
        self.update()
        self.diagnostic()
        global_card = self.body('global')['task_card']
        self.assertEqual(global_card['status'], 'needs_refresh')
        self.assertFalse(global_card['next_step']['current'])
        specialist = self.body('trellis')['task_card']
        self.assertTrue(specialist['confirmed'][0]['current'])
        self.assertEqual(specialist['uncertain'], [])
        self.assertIsNone(specialist['next_step'])
        self.assertIsNone(specialist['obstacle'])
        self.update()
        self.assertEqual(self.body('global')['task_card']['status'], 'current')

    def test_changed_artifact_or_input_invalidates_claims(self):
        self.update()
        self.state.latest('mm')['artifact_hash'] = 'changed'
        self.assertEqual(self.body('trellis')['task_card']['confirmed'], [])
        self.assertFalse(self.body('global')['task_card']['confirmed'][0]['current'])
        self.state.latest('mm')['artifact_hash'] = object_hash(self.state.latest('mm')['files'])
        save(self.directory / 'inputs.json', dict(A={'changed': 'checksum'}, B={}))
        self.assertEqual(self.body('trellis')['task_card']['confirmed'], [])

    def test_rollback_preserves_history_but_hides_invalid_claims(self):
        self.update()
        self.controller.execute('global', 'rollback',
            dict(target='mm', reason='Observed mismatch', directive='Use new evidence to reconsider completion.'))
        self.assertEqual(len(self.state.data['task_cards']), 1)
        self.assertEqual(self.body('mm')['task_card']['confirmed'], [])
        self.assertIsNone(self.body('mm')['task_card']['next_step'])
        self.assertEqual(self.body('global')['task_card']['status'], 'needs_refresh')

    def test_B_taint_is_controller_derived_and_survives_rollback(self):
        self.solid_handoff()
        self.diagnostic(B_available=True)
        self.state.data['pending'] = dict(kind='escalation', source_role='assembly')
        proposal = self.proposal()
        proposal['obstacle'] = 'private-B dimensions indicate a possible conflict.'
        proposal['next_step']['owner'] = 'assembly'
        self.update(proposal)
        self.assertTrue(self.state.data['task_cards'][-1]['B_informed'])
        self.assertEqual(task_card.snapshot(self.state, 'assembly')['status'], 'current')
        for role in ('mm', 'trellis'):
            card = task_card.snapshot(self.state, role)
            self.assertEqual(card['status'], 'withheld_by_role_boundary')
            self.assertNotIn('private-B', json.dumps(card))
        self.controller.execute('global', 'rollback',
            dict(target='mm', reason='Upstream issue', directive='Inspect A-only structure again.'))
        self.assertEqual(task_card.snapshot(self.state, 'assembly')['status'], 'withheld_by_role_boundary')
        self.state.data['pending'] = dict(kind='escalation', source_role='mm')
        self.assertTrue(task_card.b_exposed(self.state))

    def test_diagnostic_trust_and_content_hash_are_not_self_certification(self):
        diagnostic = self.diagnostic()
        proposal = self.proposal()
        proposal['confirmed'][0]['evidence_ids'] = [diagnostic['id']]
        self.update(proposal)
        source = task_card.snapshot(self.state, 'global')['confirmed'][0]['sources'][diagnostic['id']]
        self.assertFalse(source['independently_verified'])
        diagnostic['findings']['observation'] = 'tampered'
        self.assertNotIn(diagnostic['id'], task_card.evidence(self.state))
        self.assertEqual(task_card.snapshot(self.state, 'trellis')['confirmed'], [])

    def test_card_update_does_not_execute_geometry_or_change_permissions(self):
        with patch.object(self.controller.backend, 'execute', side_effect=AssertionError('No geometry')):
            self.update()
        self.assertFalse(self.state.spec['generation_authorized'])
        self.assertEqual(self.state.latest('mm')['status'], 'accepted')
        self.assertIn(str(HERE / 'task_card.py'), frozen_runtime())
        self.assertEqual(read(self.directory / 'state.json')['task_cards'][0]['revision'], 1)


if __name__ == '__main__':
    unittest.main()
