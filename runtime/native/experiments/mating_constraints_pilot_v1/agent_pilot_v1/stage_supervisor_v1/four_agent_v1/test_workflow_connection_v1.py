import copy
from types import SimpleNamespace
import unittest

from workflow_connection_v1 import contract, validate
from workflow_runtime_v1 import WorkflowMixin
from test_authored_acceptance_v1 import definition as acceptance_definition


def plan():
    return dict(evidence_ids=['candidates_000'], candidate_hash='current', relations=[dict(id='supported_relation',
        description='Supported corresponding features require a current measured relation.', measurements=['center_distance']),
        dict(id='platform_integrity', description='Independent source, collision and export checks must still pass.',
            measurements=[], executor_checks=['full_B_collision', 'proper_rigid_pose', 'B_immutable', 'source_binding', 'export_recheck'])])


class ConnectionContractTests(unittest.TestCase):
    def test_valid_custom_and_platform_checks_have_separate_coverage(self):
        self.assertEqual(validate(plan()), {'center_distance'})

    def test_prose_is_rejected_before_candidate_acceptance(self):
        value = plan()
        value['relations'][0]['measurements'] = ['Bore axis angle', 'Tilted and separated negative controls']
        with self.assertRaisesRegex(ValueError, 'not prose'):
            validate(value)

    def test_total_limit_matches_acceptance_definition(self):
        value = plan()
        value['relations'][0]['measurements'] = ['measure_' + str(index) for index in range(9)]
        with self.assertRaisesRegex(ValueError, '1..8'):
            validate(value)

    def test_unknown_platform_check_cannot_substitute_for_geometry(self):
        value = plan()
        value['relations'][1]['executor_checks'] = ['bore_coaxiality']
        with self.assertRaisesRegex(ValueError, 'custom geometric relations'):
            validate(value)

    def test_no_custom_measurements_cannot_pass_registration(self):
        value = plan()
        value['relations'] = value['relations'][1:]
        with self.assertRaisesRegex(ValueError, '1..8'):
            validate(value)

    def test_empty_and_duplicate_relations_rejected(self):
        value = plan()
        value['relations'][0]['measurements'] = []
        with self.assertRaises(ValueError):
            validate(value)
        value = plan()
        value['relations'].append(copy.deepcopy(value['relations'][0]))
        with self.assertRaises(ValueError):
            validate(value)

    def test_advertised_contract_explains_exact_registration_target(self):
        value = contract()
        self.assertEqual(value['registration_target'], 'definition.requirements[].id')
        self.assertTrue(value['declarations_are_not_passes'])
        self.assertIn('counterexamples', value['instructions'])

    def test_real_registration_coverage_does_not_require_platform_check_ids(self):
        controller = SimpleNamespace(state=SimpleNamespace(data={'workflow': {'connection_plan': plan()}},
            latest=lambda stage: {'artifact_hash': 'current'}))
        WorkflowMixin.check_connection_coverage(controller, {'parameters': {'definition': acceptance_definition()}})
        controller.state.data['workflow']['connection_plan']['relations'][0]['measurements'] = ['missing_measurement']
        with self.assertRaisesRegex(ValueError, 'definition.requirements: missing_measurement'):
            WorkflowMixin.check_connection_coverage(controller, {'parameters': {'definition': acceptance_definition()}})


if __name__ == '__main__':
    unittest.main()
