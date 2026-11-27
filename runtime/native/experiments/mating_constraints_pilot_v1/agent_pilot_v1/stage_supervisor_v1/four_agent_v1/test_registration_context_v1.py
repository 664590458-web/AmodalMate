import unittest

from authored_acceptance_v1 import INSTRUCTIONS
from test_workflow_runtime_v1 import RuntimeTests


class RegistrationContextTests(unittest.TestCase):
    def setUp(self):
        self.fixture = RuntimeTests(methodName='runTest')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_actual_authorized_snapshot_keeps_entire_canonical_contract(self):
        self.fixture.fixture.seed()
        for role in ('assembly', 'global'):
            messages = self.fixture.controller.snapshot(role)
            self.assertIn(INSTRUCTIONS, messages[0]['content'])
            for required in ('Definition fields:', 'counterexamples', 'translation_mm',
                    '/input/request.json', '"measurements"', '"case_id"', '"values"', 'A_faces', 'B_faces'):
                self.assertIn(required, messages[0]['content'])

    def test_upstream_snapshot_does_not_gain_pair_acceptance_policy(self):
        for role in ('mm', 'trellis'):
            self.assertNotIn(INSTRUCTIONS, self.fixture.controller.snapshot(role)[0]['content'])


if __name__ == '__main__':
    unittest.main()
