import copy
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

from precision_roundtrip_check_v1 import canonical_pair, precision_check
from test_precision_region_recovery_v1 import PrecisionTests


class RoundtripTests(PrecisionTests):
    def check(self, modified, region=None):
        return precision_check(self.original, modified, region or self.region, 'current', .001)

    def test_unit_roundtrip_is_canonicalized_without_changing_actual_mesh(self):
        modified = self.rounded.copy()
        modified.vertices = (modified.vertices / 46.08338393042033) * 46.08338393042033
        before = modified.vertices.copy()
        baseline, candidate, proof = canonical_pair(self.original, modified, .001)
        self.assertTrue(np.array_equal(candidate.vertices, self.rounded.vertices))
        self.assertTrue(np.array_equal(before, modified.vertices))
        self.assertTrue(proof['all_candidate_coordinates_verified'])
        self.assertTrue(np.array_equal(baseline.vertices, self.rounded.vertices))

    def test_not_arbitrary_snapping_of_double_precision_geometry(self):
        modified = self.rounded.copy()
        modified.vertices[0, 0] += 1e-9
        with self.assertRaisesRegex(ValueError, 'roundtrip noise'):
            canonical_pair(self.original, modified, .001)

    def test_candidate_with_real_float32_edit_still_fails_region(self):
        modified = self.rounded.copy()
        modified.vertices[modified.vertices[:, 0] < 1., 0] += .01
        modified.vertices = modified.vertices.astype(np.float32).astype(np.float64)
        self.assertFalse(self.check(modified)['passed'])

    def test_fallback_records_original_and_new_checks(self):
        failed = dict(passed=False, next_action='revise_region_or_operation', decision_basis='raw_region_check',
            precision_reconciliation=dict(applied=False))
        with patch('precision_roundtrip_check_v1.baseline_precision_check', return_value=copy.deepcopy(failed)):
            result = self.check(self.rounded)
        self.assertFalse(result['precision_reconciliation']['applied'])
        self.assertTrue(result['roundtrip_reconciliation']['applied'])
        self.assertLessEqual(result['roundtrip_reconciliation']['canonical_region_check']['outside_approved_region_mm3'], 1e-6)


if __name__ == '__main__':
    unittest.main()
