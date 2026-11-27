import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import review_efficiency_v1 as review
import workflow_contracts_v1 as contracts


class EvidenceSchemaTests(unittest.TestCase):
    def setUp(self):
        self.state = SimpleNamespace(spec={'workflow_convergence_v1': {'review_efficiency': review.VERSION}})

    def bound(self, schema, allowed=('diagnostic_current',)):
        with patch('workflow_evidence_v1.forwardable', return_value={identity: {} for identity in allowed}):
            return review.action_schema(self.state, 'trellis', 'review_stage', schema)

    def test_shared_array_detached_before_evidence_enum_binding(self):
        shared = copy.deepcopy(review.IDS)
        original = contracts.closed(dict(evidence_ids=shared, metric_ids=shared, feature_ids=shared))
        bound = self.bound(original)['properties']
        self.assertIsNot(bound['evidence_ids'], bound['metric_ids'])
        self.assertEqual(bound['evidence_ids']['items']['enum'], ['diagnostic_current'])
        self.assertNotIn('enum', bound['metric_ids']['items'])
        self.assertNotIn('enum', bound['feature_ids']['items'])
        contracts.validate(['shoulder_contour_deviation'], bound['metric_ids'], 'metric_ids')
        self.assertNotIn('enum', original['properties']['evidence_ids']['items'])

    def test_resolution_uses_independent_metric_array(self):
        fields = review.RESOLUTION['properties']
        self.assertIsNot(fields['evidence_ids'], fields['metric_ids'])
        self.assertEqual(fields['metric_ids']['minItems'], 1)
        self.assertEqual(fields['metric_ids']['maxItems'], 8)
        self.assertTrue(fields['metric_ids']['uniqueItems'])

    def test_empty_role_evidence_does_not_empty_metrics(self):
        shared = copy.deepcopy(review.IDS)
        fields = self.bound(contracts.closed(dict(evidence_ids=shared, metric_ids=shared)), ())['properties']
        self.assertEqual(fields['evidence_ids']['maxItems'], 0)
        self.assertEqual(fields['metric_ids']['maxItems'], 8)
        contracts.validate(['actual_plane_metric'], fields['metric_ids'], 'metric_ids')

    def test_nested_shared_schemas_keep_roles_separate(self):
        original = contracts.closed(dict(resolutions=contracts.field('array', items=review.RESOLUTION)))
        first = self.bound(original, ('role_a_current',))
        second = self.bound(original, ('role_b_current',))
        for result, expected in ((first, 'role_a_current'), (second, 'role_b_current')):
            fields = result['properties']['resolutions']['items']['properties']
            self.assertEqual(fields['evidence_ids']['items']['enum'], [expected])
            self.assertNotIn('enum', fields['metric_ids']['items'])
        self.assertNotIn('enum', review.RESOLUTION['properties']['evidence_ids']['items'])

    def test_role_restrictions_are_not_broadened(self):
        schema = self.bound(contracts.closed(dict(resolutions=contracts.field('array', items=review.RESOLUTION))))
        fields = schema['properties']['resolutions']['items']['properties']
        with self.assertRaises(contracts.ContractError):
            contracts.validate(['assembly_only_B'], fields['evidence_ids'], 'evidence_ids')
        contracts.validate(['current_numeric_metric'], fields['metric_ids'], 'metric_ids')

    def test_metric_shape_constraints_remain_strict(self):
        fields = self.bound(contracts.closed(dict(resolutions=contracts.field('array', items=review.RESOLUTION))))
        schema = fields['properties']['resolutions']['items']['properties']['metric_ids']
        for invalid in ([], ['same', 'same'], [''], [42], ['metric_' + str(number) for number in range(9)]):
            with self.subTest(invalid=invalid), self.assertRaises(contracts.ContractError):
                contracts.validate(invalid, schema, 'metric_ids')

    def test_review_evidence_excludes_mesh_and_mm_without_narrowing_other_fields(self):
        shared = copy.deepcopy(review.IDS)
        original = contracts.closed(dict(review_evidence_ids=shared, evidence_ids=shared, metric_ids=shared))
        with patch('workflow_diagnostics_v1.reusable_trials', return_value={'diagnostic_current': {}}):
            fields = self.bound(original, ('mm_000', 'solid_001', 'diagnostic_current'))['properties']
        self.assertEqual(fields['review_evidence_ids']['items']['enum'], ['diagnostic_current'])
        self.assertEqual(fields['evidence_ids']['items']['enum'], ['mm_000', 'solid_001', 'diagnostic_current'])
        self.assertNotIn('enum', fields['metric_ids']['items'])
        with self.assertRaises(contracts.ContractError):
            contracts.validate(['solid_001'], fields['review_evidence_ids'], 'review_evidence_ids')

    def test_review_diagnostic_binding_does_not_bypass_role_visibility(self):
        original = contracts.closed(dict(review_evidence_ids=review.IDS))
        with patch('workflow_diagnostics_v1.reusable_trials', return_value={'diagnostic_current': {}, 'hidden_B': {}}):
            fields = self.bound(original)['properties']
        self.assertEqual(fields['review_evidence_ids']['items']['enum'], ['diagnostic_current'])

    def test_actual_controller_review_schema_accepts_metric_names(self):
        import test_review_efficiency_isolated as fixtures
        import workflow_actions_v1 as actions
        fixture = fixtures.ControllerTests('test_actual_controller_records_raw_debt_and_preserves_scope_metrics')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.test_actual_controller_records_raw_debt_and_preserves_scope_metrics()
        attempt = fixture.state.latest('trellis')
        attempt['status'] = 'awaiting_review'
        fixture.state.commit()
        actual = actions.schema(fixture.state, 'trellis', 'review_stage')
        fields = actual['properties']['geometry_review']['properties']['resolutions']['items']['properties']
        self.assertIn(attempt['id'], fields['evidence_ids']['items']['enum'])
        self.assertNotIn('enum', fields['metric_ids']['items'])
        contracts.validate(['shoulder_contour_deviation', 'opposed_faces_0'], fields['metric_ids'], 'metric_ids')


if __name__ == '__main__':
    unittest.main()
