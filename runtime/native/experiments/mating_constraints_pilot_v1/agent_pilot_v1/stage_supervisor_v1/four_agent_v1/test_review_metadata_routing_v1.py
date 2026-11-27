import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import geometry_candidate_v1 as geometry
import preparation_backend_v1 as canonical
import workflow_diagnostics_v1 as diagnostics


class BackendRoutingTests(unittest.TestCase):
    def setUp(self):
        self.state = SimpleNamespace(directory='/unused', latest=lambda stage: dict(id='solid_001', status='awaiting_review'))

    def validate(self, audit=None):
        with patch.dict(sys.modules, {'backend': SimpleNamespace(Backend=object)}), \
                patch.object(diagnostics, 'reusable_trials', return_value=['diagnostic_019']), \
                patch.object(diagnostics, 'solid_audit_required', return_value=False):
            diagnostics.validate_solid_review(self.state, 'trellis', ['diagnostic_019'], audit, True)

    def test_generic_backend_collision_does_not_break_plain_review(self):
        with patch.object(canonical.Backend, 'diagnostic_trial') as checked:
            self.validate()
        checked.assert_called_once_with('trellis', 'diagnostic_019', require_current=True)

    def test_generic_backend_collision_does_not_break_audited_review(self):
        audit = dict(coverage='Principal interfaces measured', global_integrity='Current complete solid inspected',
            regions=[dict(id='surface', location='Whole supported surface', status='acceptable_detail',
                evidence_ids=['diagnostic_019'], resolution_check='Current section residuals')])
        with patch.object(canonical.Backend, 'diagnostic_trial') as checked:
            self.validate(audit)
        checked.assert_called_once_with('trellis', 'diagnostic_019', require_current=True)

    def test_role_and_current_artifact_guard_is_not_bypassed(self):
        with patch.object(canonical.Backend, 'diagnostic_trial', side_effect=PermissionError('wrong role')):
            with self.assertRaisesRegex(PermissionError, 'wrong role'):
                self.validate()

    def test_stale_evidence_still_rejected_before_backend_access(self):
        with patch.object(diagnostics, 'reusable_trials', return_value=[]), \
                patch.object(canonical.Backend, 'diagnostic_trial') as checked:
            with self.assertRaisesRegex(ValueError, 'current diagnostics'):
                diagnostics.validate_solid_review(self.state, 'trellis', ['diagnostic_019'], None, True)
        checked.assert_not_called()


class MetricSupportTests(unittest.TestCase):
    def measure(self, support, error=.01):
        metric = dict(id='projected_broad_face_contour', kind='body_deviation', source_mesh_sha256='mesh',
            error=error, reference_length=1., units='native', support=support)
        state = SimpleNamespace(data=dict(diagnostics=[dict(id='diagnostic_010', status='completed',
            scope='current', findings=dict(geometry_metrics=[metric]))]), scope=lambda: 'current')
        attempt = dict(stage='trellis', files={'outputs/G4/raw.npz': 'mesh'})
        return geometry.metrics(state, attempt, ['diagnostic_010'])

    def test_error_names_exact_diagnostic_metric_and_field(self):
        with self.assertRaisesRegex(ValueError, r'diagnostic_010.geometry_metrics\[projected_broad_face_contour\].support'):
            self.measure(dict(mesh_samples=1064, image_boundary_samples=1064))

    def test_positive_sample_count_remains_required(self):
        for samples in (0, -1, True, 10.5, '10'):
            with self.assertRaisesRegex(ValueError, 'positive integer'):
                self.measure(dict(samples=samples))

    def test_both_existing_supported_representations_are_preserved(self):
        for support in (dict(samples=2128, mesh_samples=1064, image_boundary_samples=1064),
                'Measured all current mesh and image boundary samples.'):
            self.assertTrue(self.measure(support)['projected_broad_face_contour']['passed'])

    def test_numeric_failure_is_not_relaxed_by_metadata(self):
        self.assertFalse(self.measure(dict(samples=2128), error=.04)['projected_broad_face_contour']['passed'])


if __name__ == '__main__':
    unittest.main()
