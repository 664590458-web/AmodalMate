import copy
from pathlib import Path
import tempfile
import unittest

from common import HERE, ROLES, object_hash, read, save
from memory_store import RoleMemory, classify
from state import State


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.root = Path(self.temporary.name)
        for role in ROLES:
            entries = [dict(id=role + str(index), owner=role, stages=['repair'] if role == 'assembly' else [role],
                tags=['hole'], conditions='Current A evidence', exclusions='No old dimensions', maturity='provisional') for index in range(7)]
            entries.append(dict(id=role + '_irrelevant', owner=role, stages=['repair'], tags=['unrelated']))
            save(self.root / role / 'catalog.json', dict(methods=entries))

    def tearDown(self):
        self.temporary.cleanup()

    def test_role_isolation_pagination_and_cache(self):
        memory = RoleMemory(self.root, 'assembly')
        first = memory.query('repair', ['hole'], 'spherical_socket_ball', 'hash')
        self.assertEqual(len(first['methods']), 5)
        self.assertEqual(first['next_offset'], 5)
        second = memory.query('repair', ['hole'], 'spherical_socket_ball', 'hash', 5)
        self.assertEqual(len(second['methods']), 2)
        self.assertIsNone(second['next_offset'])
        self.assertTrue(memory.query('repair', ['hole'], 'spherical_socket_ball', 'hash')['cached'])
        self.assertFalse(memory.query('repair', ['hole'], 'spherical_socket_ball', 'new_hash')['cached'])
        with self.assertRaises(PermissionError):
            memory.detail('mm0')
        with self.assertRaises(PermissionError):
            memory.query('mm', [], 'sphere', 'hash')

    def test_negative_maturity_not_self_promoted(self):
        memory = RoleMemory(self.root, 'assembly')
        entry = memory.remember(dict(description='Repair lesson', conditions='Measured small cavity',
            exclusions='Not global distortion', tags=['radial_fit']), dict(attempt='test'))
        self.assertEqual(entry['maturity'], 'provisional')
        with self.assertRaises(ValueError):
            memory.certify(entry['id'], [dict(hard_pass=False, review_status='accepted')])

    def test_owner_mapping(self):
        self.assertEqual(classify(dict(id='shell', stages=['trellis', 'solid'])), 'trellis')
        self.assertEqual(classify(dict(id='fit', stages=['repair', 'assembly'])), 'assembly')
        self.assertEqual(classify(dict(id='cause', stages=['mm', 'trellis'])), 'global')


class StateTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.root = Path(self.temporary.name)
        self.state = State.create(self.root, dict(case_id='test', intent='test', attachment_type='spherical_socket_ball'))

    def tearDown(self):
        self.temporary.cleanup()

    def mm(self, passed=True):
        attempt = self.state.begin('mm', 'mm', 'default')
        self.state.produced(attempt, dict(hard_pass=passed, checks={}, media=[]), {'test': 'hash'})
        return attempt

    def test_role_and_dependency_enforcement(self):
        with self.assertRaises(PermissionError):
            self.state.begin('assembly', 'mm', 'default')
        with self.assertRaises(PermissionError):
            self.state.begin('trellis', 'trellis', 'default')

    def test_numeric_failure_cannot_be_overridden(self):
        attempt = self.mm(False)
        self.state.review('mm', 'mm', attempt['artifact_hash'],
            dict(body_consistency=True, target_intent=True), 'claims success', [])
        self.assertEqual(attempt['status'], 'rejected')
        with self.assertRaises(PermissionError):
            self.state.approve_handoff('global', True, 'override')

    def test_handoff_before_next_role_and_stale_review(self):
        attempt = self.mm()
        with self.assertRaises(ValueError):
            self.state.review('mm', 'mm', 'stale', dict(body_consistency=True, target_intent=True), 'test', [])
        self.state.review('mm', 'mm', attempt['artifact_hash'], dict(body_consistency=True, target_intent=True), 'test', [])
        self.assertEqual(self.state.role(), 'global')
        with self.assertRaises(ValueError):
            self.state.begin('trellis', 'trellis', 'default')
        self.state.approve_handoff('global', True, 'handoff inspected')
        self.assertEqual(self.state.role(), 'trellis')
        self.state.begin('trellis', 'trellis', 'default')

    def test_rollback_invalidates_regions_without_resetting_budget(self):
        self.mm()
        self.state.data['regions'] = [dict(status='approved', model_hash='old')]
        self.state.data['pending'] = dict(kind='escalation')
        self.state.data['stalled_actions'] = 4
        self.state.rollback('global', 'mm', 'upstream target missing', 'Use observed symmetry instead of reroll')
        self.assertEqual(self.state.latest('mm')['status'], 'invalidated')
        self.assertEqual(self.state.data['regions'][0]['status'], 'invalidated')
        self.assertEqual(self.state.data['stalled_actions'], 4)
        self.assertEqual(State(self.root).data, self.state.data)

    def test_no_progress_is_shared_and_escalates(self):
        before = self.state.scope()
        for index in range(8):
            self.state.progress(before, 'retrieve_methods', {})
        self.assertEqual(self.state.role(), 'global')
        self.assertEqual(self.state.data['pending']['kind'], 'no_progress')
        self.state.progress(before, 'retrieve_methods', {})
        self.assertEqual(self.state.data['status'], 'paused_no_progress')

    def test_new_method_information_is_not_stagnation(self):
        self.state.data['no_progress_escalated'] = True
        before = self.state.scope()
        for index in range(12):
            self.state.progress(before, 'read_method', dict(new_information=True))
        self.assertEqual(self.state.data['status'], 'active')
        self.assertEqual(self.state.data['stalled_actions'], 0)
        self.assertFalse(self.state.data['no_progress_escalated'])
        for index in range(8):
            self.state.progress(before, 'read_method', dict(new_information=False))
        self.assertEqual(self.state.data['pending']['kind'], 'no_progress')
        self.assertEqual(self.state.data['status'], 'active')

    def test_global_consultation_can_return_before_pause(self):
        before = self.state.scope()
        for index in range(8):
            self.state.progress(before, 'read_diagnostic', {})
        self.state.progress(before, 'consult_role', dict(status='awaiting_specialist_advice'))
        self.assertEqual(self.state.data['status'], 'active')
        self.assertEqual(self.state.data['stalled_actions'], 9)
        for action in ['read_diagnostic', 'return_advice', 'resume_specialist']:
            self.state.progress(before, action, {})
        self.assertEqual(self.state.data['status'], 'active')
        self.state.progress(before, 'diagnose', dict(new_evidence=True))
        self.assertEqual(self.state.data['stalled_actions'], 0)
        self.assertNotIn('no_progress_consultation_limit', self.state.data)

    def test_consultation_cannot_refresh_shared_allowance(self):
        before = self.state.scope()
        for index in range(8):
            self.state.progress(before, 'read_diagnostic', {})
        for index in range(6):
            self.state.progress(before, 'consult_role', dict(status='awaiting_specialist_advice'))
        self.assertEqual(self.state.data['stalled_actions'], 14)
        self.assertEqual(self.state.data['status'], 'paused_no_progress')

    def test_failed_consultation_does_not_grant_allowance(self):
        before = self.state.scope()
        for index in range(8):
            self.state.progress(before, 'read_diagnostic', {})
        self.state.progress(before, 'consult_role', dict(status='rejected_by_controller'))
        self.assertEqual(self.state.data['status'], 'paused_no_progress')


if __name__ == '__main__':
    unittest.main()
