import copy
import unittest

from config import object_hash
from continue_material_v3 import revised_state


class MaterialContinuationChecks(unittest.TestCase):
    def fixture(self):
        contract = dict(numerical=dict(maximum_local_edit_material_fraction=.05,
            radial_tolerance_mm=.001, collision_volume_mm3=1e-6),
            B_mutable=False, resource_policy=dict(repeated_action_limit=3))
        state = dict(status='paused_needs_evidence', current=dict(repair='repair', assembly='assembly'),
            attempts=[dict(id='repair', status='accepted'), dict(id='assembly', status='rejected')],
            events=[], stop_reason='Old material limit', started_at=123., rollbacks=[])
        return contract, state

    def test_migration_preserves_failed_assembly_and_checks(self):
        contract, state = self.fixture()
        originals = copy.deepcopy((contract, state))
        updated, resumed = revised_state(contract, state)
        self.assertEqual((contract, state), originals)
        for key in ('attempts', 'current', 'started_at', 'rollbacks'):
            self.assertEqual(resumed[key], state[key])
        self.assertIsNone(updated['numerical']['maximum_local_edit_material_fraction'])
        for key in ('radial_tolerance_mm', 'collision_volume_mm3'):
            self.assertEqual(updated['numerical'][key], contract['numerical'][key])
        self.assertEqual(updated['resource_policy'], contract['resource_policy'])
        self.assertFalse(updated['B_mutable'])
        self.assertEqual(resumed['contract_hash'], object_hash(updated))
        self.assertNotIn('stop_reason', resumed)
        self.assertEqual(resumed['events'][-1]['previous_stop_reason'], state['stop_reason'])

    def test_no_silent_acceptance_or_restart(self):
        for state_status, assembly_status in (('complete', 'accepted'), ('active', 'rejected'),
                ('paused_needs_evidence', 'accepted')):
            contract, state = self.fixture()
            state['status'] = state_status
            state['attempts'][-1]['status'] = assembly_status
            with self.assertRaises(ValueError):
                revised_state(contract, state)


if __name__ == '__main__':
    unittest.main()
