import copy
import unittest

from config import object_hash
from continue_region_v2 import revised_state


class ContinuationChecks(unittest.TestCase):
    def test_policy_migration_does_not_accept_or_rewrite_attempts(self):
        contract = dict(numerical=dict(collision_volume_mm3=1e-6))
        state = dict(status='paused_needs_evidence', current=dict(repair='attempts/repair_001', assembly=None),
            attempts=[dict(id='attempts/repair_001', status='rejected', receipt=dict(hard_pass=False))],
            events=[], stop_reason='Fixed-region failure', started_at=123.)
        originals = copy.deepcopy((contract, state))
        revised_contract, revised = revised_state(contract, state)
        self.assertEqual((contract, state), originals)
        self.assertEqual(revised['attempts'], state['attempts'])
        self.assertEqual(revised['current'], state['current'])
        self.assertEqual(revised['started_at'], 123.)
        self.assertEqual(revised['contract_hash'], object_hash(revised_contract))
        self.assertEqual(revised_contract['numerical'], contract['numerical'])
        self.assertFalse(revised_contract['edit_region_policy']['fixed_region_enforced'])
        self.assertEqual(revised['events'][-1]['previous_stop_reason'], state['stop_reason'])
        self.assertNotIn('stop_reason', revised)

    def test_no_silent_restart_of_other_states(self):
        with self.assertRaises(ValueError):
            revised_state({}, dict(status='complete'))
        with self.assertRaises(ValueError):
            revised_state({}, dict(status='paused_needs_evidence',
                current=dict(repair='repair', assembly=None), attempts=[dict(id='repair', status='accepted')]))


if __name__ == '__main__':
    unittest.main()
