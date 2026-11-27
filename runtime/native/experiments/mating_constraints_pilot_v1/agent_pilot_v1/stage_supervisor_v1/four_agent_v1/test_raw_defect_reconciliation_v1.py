import copy
import unittest

import geometry_candidate_v1 as geometry
import review_efficiency_v1 as review
import test_review_efficiency_isolated as fixtures


class RawReconciliationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.ReviewTests('test_raw_plane_deferred_but_not_final_or_handoff')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def rejected_defect(self, kind='plane_deviation', category='surfaces'):
        fixture = self.fixture
        fixture.defect.update(kind=kind, category=category, responsible_stage='trellis',
            source_mesh_sha256=fixture.attempt['files']['outputs/G4/raw.npz'])
        fixture.report['defects'] = [copy.deepcopy(fixture.defect)]
        fixture.report['resolutions'] = []
        affected = next(row for row in fixture.report['categories'] if row['category'] == category)
        affected.update(status='fail', evidence_ids=['diagnostic_001'], metric_ids=['flat'])
        geometry.validate_geometry(fixture.state, fixture.report, False)
        fixture.attempt['geometry_review'] = {}
        review.record_review(fixture.state, fixture.report, fixture.attempt, 'rejected', {})
        fixture.report['defects'] = []
        fixture.report['resolutions'] = [dict(id='plane_1', evidence_ids=['diagnostic_001'],
            metric_ids=['flat'], explanation='Current observations and exact feature measurements establish correction.')]
        fixture.attempt.update(id='trellis_002', artifact_hash='corrected_artifact',
            files={'outputs/G4/raw.npz': 'corrected_mesh'})
        fixture.metric.update(source_mesh_sha256='corrected_mesh', error=.01)
        if kind in review.CRITICAL:
            fixture.metric['kind'] = 'body_deviation'
        affected['status'] = 'pass'

    def test_rejected_defect_reconciles_but_is_not_final(self):
        self.rejected_defect()
        self.fixture.accept()
        row = review.ledger(self.fixture.state)['plane_1']
        self.assertFalse(row['deferred'])
        self.assertTrue(row['requires_final_recheck'])
        self.assertIsNone(row['closed_at'])
        self.assertEqual(row['raw_reconciled_at'], 'corrected_artifact')
        self.assertFalse(self.fixture.attempt['geometry_review']['geometry_final_pass'])
        with self.assertRaisesRegex(ValueError, 'raw-reconciled'):
            review.assert_final_handoff(self.fixture.state)

    def test_all_raw_reconciliations_need_current_final_closure(self):
        self.rejected_defect()
        self.fixture.accept()
        self.fixture.final()
        resolution = self.fixture.report['resolutions'].pop()
        with self.assertRaisesRegex(ValueError, 'raw-reconciled'):
            self.fixture.accept()
        self.fixture.report['resolutions'] = [resolution]
        self.fixture.accept()
        self.fixture.attempt['status'] = 'accepted'
        review.assert_final_handoff(self.fixture.state)
        self.assertEqual(review.ledger(self.fixture.state)['plane_1']['closed_at'], 'solid_artifact')

    def test_deferred_defect_still_cannot_close_at_raw(self):
        self.fixture.deferred()
        self.fixture.accept()
        self.fixture.report['defects'] = []
        self.fixture.report['resolutions'] = [dict(id='plane_1', evidence_ids=['diagnostic_001'],
            metric_ids=['flat'], explanation='Attempt to close an already deferred defect prematurely.')]
        self.fixture.report['categories'][1]['status'] = 'pass'
        self.fixture.metric['error'] = .01
        with self.assertRaisesRegex(ValueError, 'Deferred defects close at final'):
            self.fixture.accept()

    def test_missing_duplicate_unknown_or_overlapping_ids_rejected(self):
        self.rejected_defect()
        report = copy.deepcopy(self.fixture.report)
        for resolutions in ([], report['resolutions'] * 2, [dict(report['resolutions'][0], id='unknown')]):
            with self.subTest(resolutions=resolutions):
                self.fixture.report['resolutions'] = resolutions
                with self.assertRaisesRegex(ValueError, 'exactly once'):
                    self.fixture.accept()
        self.fixture.report = report
        self.fixture.report['defects'] = [dict(self.fixture.defect, source_mesh_sha256='corrected_mesh')]
        with self.assertRaisesRegex(ValueError, 'exactly once'):
            self.fixture.accept()

    def test_stale_unrelated_failing_or_wrong_property_metric_rejected(self):
        self.rejected_defect()
        original = copy.deepcopy(self.fixture.metric)
        for changed in (dict(source_mesh_sha256='old'), dict(defect_id='different'), dict(kind='circle'), dict(error=.5)):
            self.fixture.metric.update(changed)
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                self.fixture.accept()
            self.fixture.metric.clear()
            self.fixture.metric.update(original)

    def test_diagnostic_id_is_not_a_metric_id(self):
        self.rejected_defect()
        self.fixture.report['resolutions'][0]['metric_ids'] = ['diagnostic_001']
        with self.assertRaisesRegex(ValueError, 'not diagnostic IDs. Available metrics: flat'):
            self.fixture.accept()

    def test_principal_defect_needs_current_body_measurement_and_category_pass(self):
        for kind in review.CRITICAL:
            with self.subTest(kind=kind):
                review.ledger(self.fixture.state).clear()
                self.rejected_defect(kind, 'main_shape')
                self.fixture.accept()
                self.assertTrue(review.ledger(self.fixture.state)['plane_1']['requires_final_recheck'])

    def test_still_missing_merged_or_blocked_structure_is_not_deferred(self):
        self.fixture.deferred()
        for kind in review.CRITICAL:
            self.fixture.report['defects'][0]['kind'] = kind
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, 'Critical structure'):
                self.fixture.accept()

    def test_failed_category_prevents_reconciliation(self):
        self.rejected_defect()
        self.fixture.report['categories'][1]['status'] = 'fail'
        with self.assertRaisesRegex(ValueError, 'category to pass'):
            self.fixture.accept()

    def test_raw_metrics_cannot_prove_final_mesh(self):
        self.rejected_defect()
        self.fixture.accept()
        self.fixture.final()
        self.fixture.metric['source_mesh_sha256'] = 'corrected_mesh'
        with self.assertRaises(ValueError):
            self.fixture.accept()

    def test_rollback_preserves_defect_and_requires_recheck(self):
        self.rejected_defect()
        self.fixture.accept()
        original_history = copy.deepcopy(review.ledger(self.fixture.state)['plane_1']['history'])
        review.after_action(self.fixture.state, 'global', 'rollback', dict(status='rolled_back'))
        row = review.ledger(self.fixture.state)['plane_1']
        self.assertTrue(row['requires_final_recheck'])
        self.assertEqual(row['history'], original_history)
        self.assertIsNone(row['raw_reconciled_at'])
        self.fixture.report['resolutions'] = []
        with self.assertRaisesRegex(ValueError, 'exactly once'):
            self.fixture.accept()

    def test_rejected_validation_does_not_modify_defect_ledger(self):
        self.rejected_defect()
        before = copy.deepcopy(review.ledger(self.fixture.state))
        self.fixture.report['resolutions'][0]['metric_ids'] = ['wrong']
        with self.assertRaises(ValueError):
            self.fixture.accept()
        self.assertEqual(review.ledger(self.fixture.state), before)

    def test_assembly_only_defect_cannot_be_reconciled_by_trellis(self):
        self.rejected_defect()
        review.ledger(self.fixture.state)['plane_1']['definition_role'] = 'assembly'
        with self.assertRaisesRegex(ValueError, 'exactly once'):
            self.fixture.accept()


if __name__ == '__main__':
    unittest.main()
